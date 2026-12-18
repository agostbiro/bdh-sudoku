"""Search puzzles that no training of a log of `train.py` read with the scores of the log.

    python searches.py log=train_full puzzles=20000 workers=40

The arguments are key=value: `log` (the name of a log of `train.py` for 81 cells:
train_full), `puzzles` (20000), `seed` (that of the choice of the puzzles: 0), `skip` (more
seeds whose puzzles of a check are left out, as `7` or, for a check with another number of
puzzles than that of the log, as `7:1000`: none), `turns` (`all`, or `last` for the last
turn with a score of each seed only: all), `limit` (the most guesses of a search: 20000)
and `workers` (1).

The puzzles are puzzles of the second half of `data/train.csv`: no training of this
experiment reads them. The puzzles of the checks of the seeds of the log are left out, and
those of the seeds `skip`: the choices of this experiment were made with searches of those
puzzles. So a run has some puzzles fewer than `puzzles`. The puzzles of a check of a seed
below 1000 are another draw than those of a run, and the draw of a run with the seed s is
that of a check with the seed 1000 + s: `skip=1000:20000` leaves out the 20,000 puzzles of
a run with the seed 0. Other experiments read some of the
puzzles of a run: `experiments/guess_causes/logs/model_all.log` has a run of each puzzle of
the file. The log says how many puzzles a seed and its check have. With the same seeds and
numbers, the puzzles are those of `experiments/guess_turns/searches.py`.
A turn of the log with no score has no searches. No run reads `data/test.csv`, and none
reads the teacher.

The lines: the searches with the rule of the present model and with the four classes of
`choice.py` (`rule` "present" and "hand"), and for each turn of each seed of the log the
searches with the rule of its score (`rule` "turn", with the numbers of the marks and of the
levels of the score). `check` has the facts of the searches (`patterns.searches`). The
searches are plain searches (`patterns.rule_search`), and not runs of the model. The causes
of the searches of a seed are those that the answers of its puzzles give, as in `train.py`.
"""

import importlib.util
import json
import sys
from pathlib import Path

from bdh_sudoku.backtracking import answers, patterns, scored

HERE = Path(__file__).parent
LOGS = HERE / "logs"


def sibling(folder, name):
    """Return a script of another experiment as a module."""
    path = HERE.parent / folder / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{folder}_{name}_for_guess_learned", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# `unread_puzzles`, `split_of` and `skips_of` are those of the count in turns: the same
# puzzles.
TURNS = sibling("guess_turns", "searches")


def turns_of(name):
    """Return the lines of the turns of a log of `train.py` that have a score."""
    lines = (LOGS / f"{name}.log").read_text().splitlines()
    facts = [json.loads(line) for line in lines if line.startswith("{")]
    return [fact for fact in facts if fact["rule"] == "turn" and fact["score"] is not None]


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    log, count = options.pop("log", "train_full"), int(options.pop("puzzles", "20000"))
    seed = int(options.pop("seed", "0"))
    more = TURNS.skips_of(options.pop("skip", ""))
    last = options.pop("turns", "all") == "last"
    limit = int(options.pop("limit", answers.CHOICE["limit"]))
    workers = int(options.pop("workers", "1"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if not (LOGS / f"{log}.log").read_text().splitlines()[1].startswith("full size"):
        raise SystemExit(f"The log `{log}` is not of a training for 81 cells.")
    turns = turns_of(log)
    if not turns:
        raise SystemExit(f"The log `{log}` has no turn with a score.")
    lesson, check, seeds = TURNS.split_of(LOGS / f"{log}.log")
    puzzles, left_out = TURNS.unread_puzzles(count, seed, [*seeds, *more], check)
    if not len(puzzles):
        raise SystemExit("No puzzle is left for the run: each one is a puzzle of a check.")
    print(f"log {log}, {len(puzzles)} puzzles, {left_out} left out, seed {seed}", flush=True)
    found = {}
    for one in sorted({turn["seed"] for turn in turns}):
        found[one], _ = answers.causes(answers.puzzles_of(3, lesson, one)[1], 3)

    def searched(classes, causes):
        return patterns.searches(puzzles, causes, 3, classes, 9, limit, workers)

    first = found[min(found)]
    form = patterns.Form(first, 9, 9)
    for rule in ("present", "hand"):
        classes = getattr(patterns, f"{rule}_classes")(form)
        print(json.dumps({"rule": rule, "check": searched(classes, first)}), flush=True)
    for turn in turns:
        final = turn["turn"] == max(one["turn"] for one in turns if one["seed"] == turn["seed"])
        if last and not final:
            continue
        score = scored.Score.of(9, turn["score"])
        line = {"rule": "turn", "seed": turn["seed"], "turn": turn["turn"]}
        line |= {"marks": len(score.bias), "levels": len(score.levels)}
        causes = found[turn["seed"]]
        line |= {"check": searched(score.classes(patterns.Form(causes, 9, 9)), causes)}
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
