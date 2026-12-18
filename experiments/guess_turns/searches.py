"""Search puzzles that no count of a log of `count.py` read with the rules of the log.

    python searches.py log=count_full puzzles=20000 workers=40

The arguments are key=value: `log` (the name of a log of `count.py` for 81 cells), `puzzles`
(20000), `seed` (that of the choice of the puzzles: 0), `skip` (more seeds whose puzzles of a
check are left out, as `7` or, for a check with another number of puzzles than that of the
log, as `7:1000`: none), `turns` (`all`, or `last` for the last turn with classes of each
seed only: all), `limit` (the most guesses of a search: 20000) and `workers` (1).

The puzzles are puzzles of the second half of `data/train.csv`: no count of this experiment
reads them. The puzzles of the checks of the seeds of the log are left out, and those of the
seeds `skip`: the choices of this experiment were made with searches of those puzzles. So a
run has some puzzles fewer than `puzzles`. Other experiments read some of the puzzles of a
run: `experiments/guess_causes/logs/model_all.log` has a run of each puzzle of the file. The
log says how many puzzles a seed and its check have (`split_of`), so the script leaves out
the puzzles that the run of the log searched, and it finds the causes of that run. A turn of
the log with no classes has no searches. No run reads `data/test.csv`, and none reads the
teacher.

The lines: the searches with the rule of the present model and with the four classes of
`choice.py` (`rule` "present" and "hand"), and for each turn of each seed of the log the
searches with its classes (`rule` "turn"). `check` has the facts of the searches
(`patterns.searches`). The causes of the searches of a seed are those that the answers of
its puzzles give, as in `count.py`.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, patterns

LOGS = Path(__file__).parent / "logs"


def skips_of(text):
    """Return the seeds of an argument `skip`: `7,8:1000` is the seed 7, and the seed 8 with a
    check of 1,000 puzzles."""
    pairs = [tuple(int(part) for part in one.split(":")) for one in text.split(",") if one]
    if any(len(pair) > 2 for pair in pairs):
        raise SystemExit(f"The argument `skip` has seeds like 7 or 7:1000, and not `{text}`.")
    return [pair[0] if len(pair) == 1 else pair for pair in pairs]


def unread_puzzles(count, seed, skip, check):
    """Return puzzles of the second half of `data/train.csv` (puzzles, cells), and the number
    of the puzzles that are left out: `count` puzzles, chosen at random with the seed, less
    those that are puzzles of a check of `count.py` with a seed of `skip`. Such a check has
    `check` puzzles, or the number of a pair (seed, number) of `skip`: the puzzles of a seed
    depend on their number."""
    half, end = answers.most_puzzles(3), data.TRAIN_PUZZLES
    lines = answers.dataset_lines(count, 1000 + seed, half, end)
    pairs = sorted({one if isinstance(one, tuple) else (one, check) for one in skip})
    tried = [answers.dataset_lines(number, one, half, end) for one, number in pairs]
    keep = ~np.isin(lines, np.concatenate(tried)) if tried else np.ones(len(lines), dtype=bool)
    clues = np.asarray(data.load_train(answers.TRAIN_FILE).clues)
    clues = clues.reshape(len(clues), -1)
    return clues[lines[keep]], int((~keep).sum())


def split_of(path):
    """Return what a log of `count.py` says about its puzzles: the numbers of the puzzles of
    a seed and of its check (`lesson` and `check` in its first line of text), and its seeds."""
    head, *lines = Path(path).read_text().splitlines()[1:]
    found = re.search(r", lesson (\d+), check (\d+)$", head)
    if found is None:
        name = Path(path).stem
        raise SystemExit(f"The log `{name}` does not say the numbers of its puzzles.")
    facts = [json.loads(line) for line in lines if line.startswith("{")]
    return int(found[1]), int(found[2]), sorted({fact["seed"] for fact in facts})


def turns_of(name):
    """Return the lines of the turns of a log of `count.py` that have classes."""
    lines = (LOGS / f"{name}.log").read_text().splitlines()
    facts = [json.loads(line) for line in lines if line.startswith("{")]
    return [fact for fact in facts if fact["rule"] == "turn" and fact["classes"] is not None]


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    log, count = options.pop("log", "count_full"), int(options.pop("puzzles", "20000"))
    seed = int(options.pop("seed", "0"))
    more = skips_of(options.pop("skip", ""))
    last = options.pop("turns", "all") == "last"
    limit = int(options.pop("limit", answers.CHOICE["limit"]))
    workers = int(options.pop("workers", "1"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if not (LOGS / f"{log}.log").read_text().splitlines()[1].startswith("full size"):
        raise SystemExit(f"The log `{log}` is not of a count for 81 cells.")
    turns = turns_of(log)
    if not turns:
        raise SystemExit(f"The log `{log}` has no turn with classes.")
    lesson, check, seeds = split_of(LOGS / f"{log}.log")
    puzzles, left_out = unread_puzzles(count, seed, [*seeds, *more], check)
    if not len(puzzles):
        raise SystemExit("No puzzle is left for the run: each one is a puzzle of a check.")
    cap = turns[0]["cap"]
    print(f"log {log}, {len(puzzles)} puzzles, {left_out} left out, seed {seed}", flush=True)
    found = {}
    for one in sorted({turn["seed"] for turn in turns}):
        found[one], _ = answers.causes(answers.puzzles_of(3, lesson, one)[1], 3)

    def searched(classes, causes):
        return patterns.searches(puzzles, causes, 3, classes, cap, limit, workers)

    first = found[min(found)]
    form = patterns.Form(first, 9, cap)
    for rule in ("present", "hand"):
        classes = getattr(patterns, f"{rule}_classes")(form)
        print(json.dumps({"rule": rule, "check": searched(classes, first)}), flush=True)
    for turn in turns:
        final = turn["turn"] == max(one["turn"] for one in turns if one["seed"] == turn["seed"])
        if last and not final:
            continue
        line = {"rule": "turn", "seed": turn["seed"], "turn": turn["turn"], "cap": cap}
        line |= {"classes": len(turn["classes"])}
        line |= {"check": searched(turn["classes"], found[turn["seed"]])}
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
