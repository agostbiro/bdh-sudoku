"""Run the model with learned tables of chains of Sudoku, and compare each run with the run
of the hand-written model for Sudoku alone.

    python model_run.py tables/small_soft0.1
    python model_run.py tables/full_causes size=full puzzles=1000

The first argument is a folder with files of `rate.py`, of `writes.py` or of `module.py`
(`save=`), or one such file. A file of `rate.py` has the tables of the three blocks of the
chain `conflict`. A file of `writes.py` has the two blocks of the chain `writes`, and with
`join=` those of `conflict` too. A file of `module.py` has the blocks of its chains: the
five of the chain `guess` with `chains=guess`. For each file, its tables go into the model
for three tasks in the place of the hand-written weights of these blocks. Each other weight
of the model is hand-written.
The word `hand` in the place of the folder runs the model with no learned table.

The arguments are key=value: `size` (small or full), `puzzles` (the number of puzzles: 2000),
`seed` (0) and `join` (a folder with files of `rate.py`: the tables of the first file of
the seed of a file go into the model too, in the place of the tables of the file for the
same blocks, and the line names this file as `joined`).

For 16 cells the puzzles are made up (`trained.sudoku_puzzles`, with 10% to
45% of the cells as clues): most have more than one answer, and the search makes guesses.
It takes back none of them in the 500 puzzles of the seed 0, so these runs do not need the
chain `conflict`: they say little of its tables. For 81 cells the puzzles are puzzles of the
second half of `data/train.csv`, which no training here gets. The search takes back guesses
there. No run reads `data/test.csv`.

A line has the counts of one file:

- `stopped`: the runs that stopped by themselves. `right`: the runs that ended with a grid
  that is a correct Sudoku and has the clues. `same_answer`: the runs with the answer of the
  hand-written model.
- `same_run`: the runs with the answer of the hand-written model, and with its number of
  guesses, of guesses taken back and of rounds (the rounds less those of the reading). The
  script compares these numbers, and not each guess of a run.
- `rounds`, `guesses`, `backs`: the mean of the runs of this model, and `alone_` those of
  the hand-written model for Sudoku alone, with the rounds of the reading added.
"""

import json
import pathlib
import re
import sys

import numpy as np

import answers
from bdh_sudoku.backtracking import circuit, inner, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel


def correct(digits, clues, order):
    """Return for each grid (grids, cells) if it is a correct Sudoku with the clues."""
    side = order * order
    digits = np.asarray(digits).reshape(len(digits), side, side)
    clues = np.asarray(clues).reshape(digits.shape)
    wanted = np.arange(1, side + 1)
    fine = ((clues == 0) | (clues == digits)).all(axis=(1, 2))
    fine &= (np.sort(digits, axis=2) == wanted).all(axis=(1, 2))
    fine &= (np.sort(digits, axis=1) == wanted[:, None]).all(axis=(1, 2))
    boxes = digits.reshape(len(digits), order, order, order, order).transpose(0, 1, 3, 2, 4)
    fine &= (np.sort(boxes.reshape(len(digits), side, side), axis=2) == wanted).all(axis=(1, 2))
    return fine


def tables_of(file, join=None):
    """Return the tables of a file, and the name of the file of `join` whose tables are with
    them: the first file of the folder `join` for the seed in the name of the file. Its
    tables come in the place of the tables of the file for the same blocks."""
    with np.load(file) as store:
        tables = {name: store[name] for name in store.files}
    if join is None:
        return tables, None
    seed = re.match(r"seed(\d+)", pathlib.Path(file).name)[1]
    (other, *_) = sorted(pathlib.Path(join).glob(f"seed{seed}_*.npz"))
    with np.load(other) as store:
        tables |= {name: store[name] for name in store.files}
    return tables, other.name


def main():
    source = sys.argv[1]
    options = dict(item.split("=") for item in sys.argv[2:])
    full = options.pop("size", "small") == "full"
    count, seed = int(options.pop("puzzles", "2000")), int(options.pop("seed", "0"))
    join = options.pop("join", None)
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    order = size.order
    if full:
        clues, _ = answers.puzzles_of(order, count, 1000 + seed, fresh=True)
    else:
        clues, _ = trained.sudoku_puzzles(count, order, 1000 + seed, least=0.1, most=0.45)
    alone = shared.solve_alone(FastKernel(circuit.build(order)), clues, shared.ROUNDS)
    reading = shared.reading_rounds(clues.shape[1])
    if source == "hand":
        files = [None]
    else:
        path = pathlib.Path(source)
        files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
    print(f"{'full' if full else 'small'} size, {count} puzzles, seed {seed}", flush=True)
    for file in files:
        model = shared.build(size.rows, size.columns, size.variables, size.clauses, order)
        joined = None
        if file is not None:
            tables, joined = tables_of(file, join)
            learned = {("sudoku", name): table for name, table in tables.items()}
            model = inner.wire(model, learned, size)
        result = shared.solve(FastKernel(model), clues, shared.ROUNDS)
        stopped = result.rounds > 0
        right = stopped & result.done & ~result.failed & correct(result.digits, clues, order)
        same = stopped & (result.digits == alone.digits).all(axis=1)
        same &= (result.done == alone.done) & (result.failed == alone.failed)
        run = same & (result.pushes == alone.pushes) & (result.pops == alone.pops)
        run &= result.rounds == alone.rounds + reading
        line = {"file": "hand" if file is None else file.name, "puzzles": len(clues)}
        line |= {"joined": joined} if join else {}
        line |= {"stopped": int(stopped.sum()), "right": int(right.sum())}
        line |= {"same_answer": int(same.sum()), "same_run": int(run.sum())}
        for name, mine, other in (
            ("rounds", result.rounds, alone.rounds + reading),
            ("guesses", result.pushes, alone.pushes),
            ("backs", result.pops, alone.pops),
        ):
            line[name] = round(float(np.mean(mine)), 2)
            line[f"alone_{name}"] = round(float(np.mean(other)), 2)
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
