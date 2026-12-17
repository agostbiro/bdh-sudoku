"""Run the model that chooses its guess with the four causes of a candidate
(`circuit.build` with an order of the classes of `choice.py`), and compare it with the
present hand-written model and with the normal program.

    python model.py size=full puzzles=2000 orders=all limit=1000000
    python model.py size=full puzzles=20000 compare=500
    python model.py size=full puzzles=all

The arguments are key=value: `size` (small or full), `puzzles` (2000), `seed` (0), `orders`
(an order of the classes as `both,cell,place,open`, more of them with `/` between them, or
`all` for each of the 24: the first one), `limit` (the most rounds of a run: 4,000,000),
`compare` (the number of puzzles whose guesses the script compares with the normal program:
0), `skip` (seeds of `count.py`: 0,1,2) and `threads` (those of the runs: each processor).

For 81 cells the puzzles are puzzles of the second half of `data/train.csv`: no count of
`count.py` for a training reads them. Each has one answer. The puzzles of the checks of
`count.py` with the seeds `skip` are left out: the four classes were chosen with tries on
these puzzles, so a run has some puzzles fewer than `puzzles`. With `puzzles=all` the
puzzles are each puzzle of the file, also those that a count read: this is a check that
each search ends with the answer, and no measure for puzzles that nothing here read. For
16 cells the puzzles are made up (`trained.sudoku_puzzles`, with 10% to 45% of the cells as
clues), and most have more than one answer. No run reads `data/test.csv`.

The first line is the present model, which guesses in the first cell with 2 candidates
(`classes` is null). Each other line is the model with one order of the classes:

- `neurons`, `weights`: the neurons of the model, and the edges of its graph gx.
- `stopped`: the runs that stopped by themselves before the limit. `right`: the runs that
  ended with a grid that is a correct Sudoku and has the clues. `same_answer`: the runs with
  the answer of the present model, where both runs stopped by themselves.
- `guesses`, `backs`, `rounds`: the guesses, the guesses taken back and the rounds of all
  runs. A run that the limit ended counts up to the limit.
- `x_active`, `y_active`: the share of the neurons with an input x above 0, and with an
  output y above 0, in a round: the mean of the runs.
- `compared`, `same_guesses`: the first puzzles of the run that stopped by themselves, and
  how many of them have, guess by guess, the guesses and the guesses taken back of
  `search.search` with this order.
"""

import json
import os
import sys
import time
import types

import numpy as np

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, choice, circuit, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel, solve
from bdh_sudoku.backtracking.search import search
from bdh_sudoku.grid import clues_agree


def correct(digits, clues, order):
    """Return for each grid (grids, cells) if it is a correct Sudoku with the clues."""
    side = order * order
    digits = np.asarray(digits).reshape(len(digits), side, side)
    wanted = np.arange(1, side + 1)
    fine = clues_agree(np.asarray(clues), digits.reshape(len(digits), -1))
    fine &= (np.sort(digits, axis=2) == wanted).all(axis=(1, 2))
    fine &= (np.sort(digits, axis=1) == wanted[:, None]).all(axis=(1, 2))
    boxes = digits.reshape(len(digits), order, order, order, order).transpose(0, 1, 3, 2, 4)
    fine &= (np.sort(boxes.reshape(len(digits), side, side), axis=2) == wanted).all(axis=(1, 2))
    return fine


def model_events(fast, clues, rounds):
    """Return the guesses of the model on a puzzle and the guesses that it takes back, in
    their order, in the form of the events of `search.search`."""
    groups = fast.model.groups
    cells, side = groups["decide"].shape
    numbers = np.concatenate([groups[name].ravel() for name in ("decide", "undecide")])
    y, _ = fast.record(clues, rounds, numbers)
    events = []
    for _, neuron in zip(*np.nonzero(y), strict=True):
        kind = "guess" if neuron < cells * side else "back"
        events.append((kind, *divmod(int(neuron) % (cells * side), side)))
    return events


# The number of the puzzles of a check of `count.py`.
LESSON = 2000
# The most puzzles of one call of the kernel: a run keeps the outputs of the answer neurons
# of each of them.
PART = 200_000
# What a run keeps of the result of each puzzle.
KEPT = ("digits", "rounds", "done", "failed", "pushes", "pops", "x_active", "y_active")


def run_model(fast, clues, limit, threads):
    """Run a model on each puzzle, `PART` puzzles at a time, and return the fields `KEPT`
    of `fast.solve` for all of them."""
    parts = [
        solve(fast, clues[begin : begin + PART], limit, threads)
        for begin in range(0, len(clues), PART)
    ]
    whole = {name: np.concatenate([getattr(part, name) for part in parts]) for name in KEPT}
    return types.SimpleNamespace(**whole)


def check_puzzles(count, seed, skip):
    """Return puzzles of the second half of `data/train.csv` (puzzles, cells), and the number
    of the puzzles that are left out: `count` puzzles, chosen at random with the seed, less
    those that are puzzles of a check of `count.py` with a seed of `skip`."""
    half, end = answers.most_puzzles(3), data.TRAIN_PUZZLES
    lines = answers.dataset_lines(count, 1000 + seed, half, end)
    tried = [answers.dataset_lines(LESSON, one, half, end) for one in skip]
    keep = ~np.isin(lines, np.concatenate(tried)) if tried else np.ones(len(lines), dtype=bool)
    clues = np.asarray(data.load_train(answers.TRAIN_FILE).clues)
    clues = clues.reshape(len(clues), -1)
    return clues[lines[keep]], int((~keep).sum())


def orders_of(text):
    """Return the orders of the classes that an argument names."""
    if text == "all":
        return choice.orders()
    return [choice.checked(one.split(",")) for one in text.split("/")]


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    order = 3 if options.pop("size", "small") == "full" else 2
    count, seed = options.pop("puzzles", "2000"), int(options.pop("seed", "0"))
    orders = orders_of(options.pop("orders", ",".join(choice.CLASSES)))
    limit, compare = int(options.pop("limit", shared.ROUNDS)), int(options.pop("compare", "0"))
    threads = int(options.pop("threads", os.cpu_count()))
    skip = [int(one) for one in options.pop("skip", "0,1,2").split(",") if one]
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    size, left_out = "full" if order == 3 else "small", 0
    if count == "all" and order == 3:
        clues = np.asarray(data.load_train(answers.TRAIN_FILE).clues)
        clues = clues.reshape(len(clues), -1)
        text = f"{size} size, {len(clues)} puzzles: the whole file"
    else:
        if order == 3:
            clues, left_out = check_puzzles(int(count), seed, skip)
        else:
            clues, _ = trained.sudoku_puzzles(int(count), order, 1000 + seed, least=0.1, most=0.45)
        text = f"{size} size, {len(clues)} puzzles, {left_out} left out, seed {seed}"
    if not len(clues):
        raise SystemExit("No puzzle is left for the run: each one is a puzzle of a check.")
    print(f"{text}, limit {limit}", flush=True)
    alone = None
    for classes in (None, *orders):
        begun = time.monotonic()
        fast = FastKernel(circuit.build(order, classes=classes))
        result = run_model(fast, clues, limit, threads)
        alone = result if alone is None else alone
        stopped = result.rounds > 0
        right = stopped & result.done & ~result.failed & correct(result.digits, clues, order)
        same = stopped & (alone.rounds > 0) & (result.digits == alone.digits).all(axis=1)
        same &= (result.done == alone.done) & (result.failed == alone.failed)
        line = {"classes": classes, "neurons": int(fast.model.count)}
        line |= {"weights": int(len(fast.model.gx_weight)), "puzzles": len(clues)}
        line |= {"stopped": int(stopped.sum()), "right": int(right.sum())}
        line |= {"same_answer": int(same.sum()), "guesses": int(result.pushes.sum())}
        line |= {"backs": int(result.pops.sum())}
        line |= {"rounds": int(np.where(stopped, result.rounds, limit).sum())}
        line |= {"x_active": round(float(result.x_active.mean()), 4)}
        line |= {"y_active": round(float(result.y_active.mean()), 4)}
        if compare and classes is not None:
            equal = 0
            for number in np.flatnonzero(stopped)[:compare].tolist():
                events = []
                search(clues[number], order, events, classes=classes)
                mine = model_events(fast, clues[number], int(result.rounds[number]))
                equal += mine == events
            line |= {"compared": int(min(compare, stopped.sum())), "same_guesses": equal}
        print(json.dumps(line | {"seconds": round(time.monotonic() - begun, 1)}), flush=True)


if __name__ == "__main__":
    main()
