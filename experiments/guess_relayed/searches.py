"""Search puzzles that no training of some logs read, with the scores of the logs.

    python searches.py logs=train_hear,train_read learned=train_full,train_more seed=2 \
        turns=last skip=1000:20000,1001:20000 workers=40

The arguments are key=value: `logs` (names of logs of `train.py` of this folder for 81
cells: train_hear), `learned` (names of logs of `experiments/guess_learned/train.py` for 81
cells, whose scores of four causes are searched too: none), `puzzles` (20000), `seed` (that
of the choice of the puzzles: 0), `skip` (more seeds whose puzzles of a check are left out,
as `7` or, for a check with another number of puzzles than that of the logs, as `7:1000`:
none), `turns` (`all`, or `last` for the last turn with a score of each seed only: last),
`limit` (the most guesses of a search: 20000) and `workers` (1).

The puzzles are puzzles of the second half of `data/train.csv`: no training reads them. The
puzzles of the checks of the seeds of the logs are left out, and those of the seeds `skip`.
So a run has some puzzles fewer than `puzzles`. The puzzles of a check of a seed below 1000
are another draw than those of a run, and the draw of a run with the seed s is that of a
check with the seed 1000 + s: `skip=1000:20000` leaves out the 20,000 puzzles of a run with
the seed 0. With the same seeds and numbers, the puzzles are those of
`experiments/guess_learned/searches.py`. No run reads `data/test.csv`, and none reads the
teacher.

The lines: the searches with the rule of the present model and with the four classes of
`choice.py` (`rule` "present" and "hand"), for each turn of each seed of a log of this
folder the searches with its score (`rule` "turn", with the numbers of what the score sends,
of its marks and of its levels), and the same for each log of the learned score (`rule`
"learned"). `check` has the facts of the searches (`costed.searches`, `patterns.searches`).
The searches are plain searches, and not runs of the model. The causes of the searches of a
seed are those that the answers of its puzzles give, as in `train.py`.
"""

import importlib.util
import json
import sys
from pathlib import Path

from bdh_sudoku.backtracking import answers, costed, patterns, relayed, scored

HERE = Path(__file__).parent
LOGS = HERE / "logs"
LEARNED = HERE.parent / "guess_learned" / "logs"


def sibling(folder, name):
    """Return a script of another experiment as a module."""
    path = HERE.parent / folder / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{folder}_{name}_for_guess_relayed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# `unread_puzzles`, `split_of` and `skips_of` are those of the count in turns: the same
# puzzles.
TURNS = sibling("guess_turns", "searches")


def turns_of(path, last):
    """Return the lines of the turns of a log of a training that have a score: each one,
    or with `last` the last one of each seed."""
    if not path.read_text().splitlines()[1].startswith("full size"):
        raise SystemExit(f"The log `{path.stem}` is not of a training for 81 cells.")
    facts = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    turns = [fact for fact in facts if fact["rule"] == "turn" and fact["score"] is not None]
    if not turns:
        raise SystemExit(f"The log `{path.stem}` has no turn with a score.")
    final = {}
    for turn in turns:
        final[turn["seed"]] = max(final.get(turn["seed"], 0), turn["turn"])
    return [turn for turn in turns if not last or turn["turn"] == final[turn["seed"]]]


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    logs = [name for name in options.pop("logs", "train_hear").split(",") if name]
    learned = [name for name in options.pop("learned", "").split(",") if name]
    count, seed = int(options.pop("puzzles", "20000")), int(options.pop("seed", "0"))
    more = TURNS.skips_of(options.pop("skip", ""))
    last = options.pop("turns", "last") == "last"
    limit = int(options.pop("limit", answers.CHOICE["limit"]))
    workers = int(options.pop("workers", "1"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    paths = [LOGS / f"{name}.log" for name in logs] + [LEARNED / f"{name}.log" for name in learned]
    if not paths:
        raise SystemExit("The run needs a log.")
    turns = {path: turns_of(path, last) for path in paths}
    splits = [TURNS.split_of(path) for path in paths]
    if len({split[:2] for split in splits}) != 1:
        raise SystemExit("The logs do not have the same numbers of puzzles.")
    lesson, check = splits[0][:2]
    seeds = sorted({one for split in splits for one in split[2]})
    puzzles, left_out = TURNS.unread_puzzles(count, seed, [*seeds, *more], check)
    if not len(puzzles):
        raise SystemExit("No puzzle is left for the run: each one is a puzzle of a check.")
    names = ",".join(path.stem for path in paths)
    print(f"logs {names}, {len(puzzles)} puzzles, {left_out} left out, seed {seed}", flush=True)
    found = {}
    for one in sorted({turn["seed"] for mine in turns.values() for turn in mine}):
        found[one], _ = answers.causes(answers.puzzles_of(3, lesson, one)[1], 3)
    first = found[min(found)]
    form = patterns.Form(first, 9, 9)
    for rule in ("present", "hand"):
        classes = getattr(patterns, f"{rule}_classes")(form)
        facts = patterns.searches(puzzles, first, 3, classes, 9, limit, workers)
        print(json.dumps({"rule": rule, "check": facts}), flush=True)
    for path, mine in turns.items():
        for turn in mine:
            causes = found[turn["seed"]]
            line = {"log": path.stem, "seed": turn["seed"], "turn": turn["turn"]}
            if path.parent == LOGS:
                # A control has kinds that are chosen by hand (`train.py`).
                kind = relayed.cell_kinds(causes, 9) if turn.get("by_hand") == "cell" else None
                graph = relayed.Graph(causes, 729, kind)
                score = relayed.Score.of(graph.kinds, graph.steps, turn["score"])
                line = {"rule": "turn"} | line | {"sends": len(score.send_bias)}
                line |= {"marks": len(score.bias), "levels": len(score.levels)}
                line["check"] = costed.searches(puzzles, causes, 3, score, limit, workers, kind)
            else:
                score = scored.Score.of(9, turn["score"])
                line = {"rule": "learned"} | line
                line |= {"marks": len(score.bias), "levels": len(score.levels)}
                classes = score.classes(patterns.Form(causes, 9, 9))
                line["check"] = patterns.searches(puzzles, causes, 3, classes, 9, limit, workers)
            print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
