"""Run the model that chooses its guess with a score that reads the graph of the causes
(`circuit.build` with a rule of `relayed.py`), and compare it with the present hand-written
model, with the model of the four classes of `choice.py`, and with a plain search.

    python model.py log=train_hear puzzles=200000 compare=2000 seeds=0

The arguments are key=value: `log` (the name of a log of `train.py`: train_small), `seeds`
(the seeds of the log whose score runs, or `all`: all), `puzzles` (2000, or `all`), `seed`
(that of the choice of the puzzles: 0), `limit` (the most rounds of a run: 4,000,000),
`compare` (the number of puzzles whose guesses the script compares with a plain search: 0),
`skip` (more seeds whose puzzles of a check are left out, as `7` or, for a check with
another number of puzzles than that of the log, as `7:1000`: none) and `threads` (those of
the runs: each processor).

The score of a seed is that of the last turn of its training that has a score. The size is
that of the log. The puzzles are those of `experiments/guess_learned/model.py` with the
same arguments: for 81 cells, puzzles of the second half of `data/train.csv`, which no
training reads, less the puzzles of the checks of the seeds of the log and of the seeds
`skip`. With `puzzles=all` the puzzles are each puzzle of the file, also those that a
training read: this is a check that each run ends with a correct grid, and no measure for
puzzles that no training read. For 16 cells the puzzles are made up
(`trained.sudoku_puzzles`). No run reads `data/test.csv`.

The first line is the present model, which guesses in the first cell with 2 candidates
(`rule` "present"). The second is the model with the four classes of `choice.py` (`rule`
"hand"). Each other line is the model with the score of a seed (`rule` "score"):

- `sends`, `marks`, `levels`: the numbers of what a candidate sends, of the marks and of the
  levels of the score.
- `neurons`, `weights`: the neurons of the model, and the edges of its graph gx.
- `stopped`: the runs that stopped by themselves before the limit. `right`: the runs that
  ended with a grid that is a correct Sudoku and has the clues. `same_answer`: the runs with
  the answer of the present model, where both runs stopped by themselves.
- `guesses`, `backs`, `rounds`: the guesses, the guesses taken back and the rounds of all
  runs. A run that the limit ended counts up to the limit.
- `x_active`, `y_active`: the share of the neurons with an input x above 0, and with an
  output y above 0, in a round: the mean of the runs.
- `compared`, `same_guesses`: the first puzzles of the run that stopped by themselves, and
  how many of them have, guess by guess, the guesses and the guesses taken back of the plain
  search with the score (`costed.rule_search`). The rules of this search are the causes
  that the answers of the puzzles of the seed give.
"""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, choice, circuit, costed, relayed, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel

HERE = Path(__file__).parent
LOGS = HERE / "logs"


def sibling(folder, name):
    """Return a script of another experiment as a module."""
    path = HERE.parent / folder / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{folder}_{name}_for_guess_relayed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# `correct`, `model_events` and `run_model` are those of the model of the four classes, and
# `unread_puzzles`, `split_of` and `skips_of` are those of the count in turns: the same
# puzzles.
CAUSES = sibling("guess_causes", "model")
TURNS = sibling("guess_turns", "searches")


def scores_of(name):
    """Return the size of a log of `train.py` (2 or 3), and for each of its seeds the lists
    of the score of its last turn."""
    head, *lines = (LOGS / f"{name}.log").read_text().splitlines()[1:]
    order = 3 if head.startswith("full size") else 2
    facts = [json.loads(line) for line in lines if line.startswith("{")]
    turns = [fact for fact in facts if fact["rule"] == "turn" and fact["score"] is not None]
    if any("by_hand" in turn for turn in turns):
        # A control of `train.py` with `kinds=cell`: its scores are for other kinds.
        raise SystemExit(f"The log `{name}` is of a control: this script has no model of it.")
    last = {}
    for turn in sorted(turns, key=lambda turn: turn["turn"]):
        last[turn["seed"]] = turn["score"]
    return order, dict(sorted(last.items()))


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    log, wanted = options.pop("log", "train_small"), options.pop("seeds", "all")
    count, seed = options.pop("puzzles", "2000"), int(options.pop("seed", "0"))
    limit, compare = int(options.pop("limit", shared.ROUNDS)), int(options.pop("compare", "0"))
    threads = int(options.pop("threads", os.cpu_count()))
    more = TURNS.skips_of(options.pop("skip", ""))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    order, scores = scores_of(log)
    lesson, check, seeds = TURNS.split_of(LOGS / f"{log}.log")
    skip = [*seeds, *more]
    if wanted != "all":
        scores = {int(one): scores[int(one)] for one in wanted.split(",")}
    if not scores:
        raise SystemExit(f"The log `{log}` has no score.")
    side, size, left_out = order * order, "full" if order == 3 else "small", 0
    if count == "all" and order == 3:
        clues = np.asarray(data.load_train(answers.TRAIN_FILE).clues)
        clues = clues.reshape(len(clues), -1)
        text = f"{size} size, {len(clues)} puzzles: the whole file"
    else:
        if order == 3:
            clues, left_out = TURNS.unread_puzzles(int(count), seed, skip, check)
        else:
            clues, _ = trained.sudoku_puzzles(int(count), order, 1000 + seed, least=0.1, most=0.45)
        text = f"{size} size, {len(clues)} puzzles, {left_out} left out, seed {seed}"
    if not len(clues):
        raise SystemExit("No puzzle is left for the run: each one is a puzzle of a check.")
    print(f"log {log}, {text}, limit {limit}", flush=True)
    models = [({"rule": "present"}, {}, None)]
    models.append(({"rule": "hand"}, {"classes": choice.CLASSES}, None))
    for one, lists in scores.items():
        found, _ = answers.causes(answers.puzzles_of(order, lesson, one)[1], order)
        graph = relayed.Graph(found, side**3)
        rule = relayed.Rule(graph, relayed.Score.of(graph.kinds, graph.steps, lists))
        line = {"rule": "score", "seed": one, "sends": len(rule.score.send_bias)}
        line |= {"marks": len(rule.score.bias), "levels": len(rule.score.levels)}
        models.append((line, {"score": rule}, found))
    alone = None
    for line, how, found in models:
        begun = time.monotonic()
        fast = FastKernel(circuit.build(order, **how))
        result = CAUSES.run_model(fast, clues, limit, threads)
        alone = result if alone is None else alone
        stopped = result.rounds > 0
        right = stopped & result.done & ~result.failed
        right &= CAUSES.correct(result.digits, clues, order)
        same = stopped & (alone.rounds > 0) & (result.digits == alone.digits).all(axis=1)
        same &= (result.done == alone.done) & (result.failed == alone.failed)
        line |= {"neurons": int(fast.model.count), "weights": int(len(fast.model.gx_weight))}
        line |= {"puzzles": len(clues), "stopped": int(stopped.sum()), "right": int(right.sum())}
        line |= {"same_answer": int(same.sum()), "guesses": int(result.pushes.sum())}
        line |= {"backs": int(result.pops.sum())}
        line |= {"rounds": int(np.where(stopped, result.rounds, limit).sum())}
        line |= {"x_active": round(float(result.x_active.mean()), 4)}
        line |= {"y_active": round(float(result.y_active.mean()), 4)}
        if compare and found is not None:
            tables = answers.search_tables(found, order)
            equal = 0
            for number in np.flatnonzero(stopped)[:compare].tolist():
                events = []
                state = answers.clue_state(clues[number], side)
                costed.rule_search(state, tables, side, how["score"], 10**9, events=events)
                mine = CAUSES.model_events(fast, clues[number], int(result.rounds[number]))
                equal += mine == events
            line |= {"compared": int(min(compare, stopped.sum())), "same_guesses": equal}
        print(json.dumps(line | {"seconds": round(time.monotonic() - begun, 1)}), flush=True)


if __name__ == "__main__":
    main()
