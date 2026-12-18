"""Learn a score that reads the graph of the causes, in turns, and search puzzles of a check
with the score of each turn (`costed.learned_rule`).

    python train.py size=full seeds=0,1,2 workers=40 device=cuda

The arguments are key=value: `size` (small or full), `seeds` (0), `lesson` (the number of
the puzzles of a seed: 2000), `check` (the number of the puzzles of the check: 2000),
`workers` (the number of the processes: 1), `device` (that of the fit: cpu, or cuda for the
graphics card), `kinds` (graph, or cell for a control), `loss` (state or group: the form of
the loss, `costed.targets_of`), and these numbers of
`costed.NUMBERS`: `turns`, `sends`, `marks`, `steps`, `batch`, `scale`, `top`, `fine`,
`classes`, `bins`, `puzzles`, `states`, `tried`, `limit` and `least`. With `sends=0` the
net reads only: a net of one round.

With `kinds=graph` the kinds of the causes are those that the graph of the causes gives
(`relayed.kinds_of`). `kinds=cell` is a control with two kinds that are chosen by hand
(`relayed.cell_kinds`): the causes of a cell, and each other cause. This is the layout of
the net of `experiments/guess_learned`. Each line of a turn of such a run has `by_hand`.

With `loss=state`, each state counts the same in the loss of a fit, and the target of a
candidate is the logarithm of its cost: the first form of this experiment. With
`loss=group`, each group of each state counts the same, and the target of a group is the
logarithm of the mean of its costs. Each line of a turn of such a run has `loss_form`.

For each seed, the puzzles of a training and their answers give the causes
(`answers.causes`), and the training runs with these puzzles and these causes. The puzzles
of a seed and of its check are those of `experiments/guess_learned/train.py` with the same
seed: for 81 cells the puzzles of a training are of the first half of `data/train.csv`, and
those of the check of the second half, which no training reads.

No run reads `data/test.csv`, and none reads the teacher: the rule function of the normal
search program. Each search is a plain search that is written by hand, with the causes as
its rules.

The lines of a seed:

- `rule` "present": the searches of the puzzles of the check with the rule of the present
  model, as classes of patterns (`patterns.present_classes`).
- `rule` "hand": the same with the four classes of `choice.py` (`patterns.hand_classes`).
- `rule` "turn": a turn of the training, with its facts (`costed.learned_rule`) and the
  searches of the puzzles of the check with the score of the turn. `kinds` has the number
  of the causes of each kind that the graph of the causes gives. `seconds` is the time of
  the whole training of the seed, with each of its turns.

`check` has the facts of the searches (`costed.searches`): the `puzzles`, the `guesses`,
the guesses taken back (`backs`), the searches that ended with a full grid (`solved`) and
those that ended at the limit of the guesses (`capped`). `causes` is the number of the
causes that the answers give, and `known` says if they are the causes of the rules of
Sudoku: a check of the causes with a table of the rules, which the training does not read.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

from bdh_sudoku.backtracking import answers, costed, patterns, relayed

HERE = Path(__file__).parent
WHOLE = ("turns", "sends", "marks", "steps", "batch", "scale", "top", "fine", "classes", "bins")
WHOLE += ("puzzles", "states", "tried", "limit", "least")


def sibling(folder, name):
    """Return a script of another experiment as a module."""
    path = HERE.parent / folder / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{folder}_{name}_for_guess_relayed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# `check_puzzles` and the largest seed are those of the learned score: the same puzzles.
LEARNED = sibling("guess_learned", "train")


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    order = 3 if options.pop("size", "small") == "full" else 2
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, check = int(options.pop("lesson", "2000")), int(options.pop("check", "2000"))
    workers, device = int(options.pop("workers", "1")), options.pop("device", "cpu")
    kinds, loss = options.pop("kinds", "graph"), options.pop("loss", "state")
    numbers = {name: int(options.pop(name)) for name in WHOLE if name in options}
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if not all(0 <= seed < LEARNED.CHECK for seed in seeds):
        raise SystemExit(f"A seed is from 0 to {LEARNED.CHECK - 1}.")
    if kinds not in ("graph", "cell"):
        raise SystemExit("The argument `kinds` is graph or cell.")
    if loss not in costed.LOSSES:
        raise SystemExit("The argument `loss` is state or group.")
    numbers = costed.NUMBERS | numbers
    side, limit = order * order, numbers["limit"]
    size = "full" if order == 3 else "small"
    print(f"{size} size, {numbers}, device {device}, lesson {lesson}, check {check}", flush=True)
    for seed in seeds:
        quiz, grids = answers.puzzles_of(order, lesson, seed)
        found, _ = answers.causes(grids, order)
        known = sorted(found) == answers.known_causes(order)
        fresh = LEARNED.check_puzzles(order, check, seed)
        form = patterns.Form(found, side, side)
        line = {"seed": seed, "causes": len(found), "known": known}
        if form.most == 3:
            for rule in ("present", "hand"):
                classes = getattr(patterns, f"{rule}_classes")(form)
                facts = patterns.searches(fresh, found, order, classes, side, limit, workers)
                print(json.dumps(line | {"rule": rule, "check": facts}), flush=True)
        kind, more = None, {}
        if kinds == "cell":
            kind, more = relayed.cell_kinds(found, side), {"by_hand": "cell"}
        begun = time.monotonic()
        if loss != "state":
            more |= {"loss_form": loss}
        places = (quiz, grids, found, order, seed, workers, device, kind, loss)
        _, facts = costed.learned_rule(*places, **numbers)
        spent = round(time.monotonic() - begun, 1)
        graph = relayed.Graph(found, side**3, kind)
        for turn in facts["turns"]:
            mine = line | {"rule": "turn", "few_clues": facts["few_clues"]} | more
            mine |= {"kinds": facts["kinds"]} | turn
            if turn["score"] is not None:
                score = relayed.Score.of(graph.kinds, graph.steps, turn["score"])
                mine["check"] = costed.searches(fresh, found, order, score, limit, workers, kind)
            print(json.dumps(mine | {"seconds": spent}), flush=True)


if __name__ == "__main__":
    main()
