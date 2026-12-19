"""Learn a score of a candidate from the cost of a first guess, in turns, and search puzzles
of a check with the score of each turn (`learned.learned_score`).

    python train.py size=full seeds=0,1,2 workers=40

The arguments are key=value: `size` (small or full), `seeds` (0), `lesson` (the number of
the puzzles of a seed: 2000), `check` (the number of the puzzles of the check: 2000),
`workers` (the number of the processes: 1), and these numbers of `learned.NUMBERS`: `turns`,
`marks`, `steps`, `near`, `width`, `scale`, `fine`, `classes`, `puzzles`, `states`, `tried`,
`limit` and `least`.

For each seed, the puzzles of a training and their answers give the causes
(`answers.causes`), and the training runs with these puzzles and these causes. For 81 cells
the puzzles are those of the first half of `data/train.csv`. The puzzles of the check are of
the second half: the training does not read them. They are the puzzles of the checks of
`experiments/guess_causes/count.py` with the same seed. For 16 cells the puzzles are made
up, and the puzzles of the check are puzzles with few clues that are made from the answers
of other made-up puzzles: a made-up puzzle with one answer needs no guess.

No run reads `data/test.csv`, and none reads the teacher: the rule function of the normal
search program. Each search is a plain search that is written by hand, with the causes as
its rules.

The lines of a seed:

- `rule` "present": the searches of the puzzles of the check with the rule of the present
  model, as classes of patterns (`patterns.present_classes`).
- `rule` "hand": the same with the four classes of `choice.py` (`patterns.hand_classes`).
- `rule` "turn": a turn of the training, with its facts (`learned.learned_score`) and the
  searches of the puzzles of the check with the score of the turn. `seconds` is the time of
  the whole training of the seed, with each of its turns.

`check` has the facts of the searches (`patterns.searches`): the `puzzles`, the `guesses`,
the guesses taken back (`backs`), the searches that ended with a full grid (`solved`) and
those that ended at the limit of the guesses (`capped`). `causes` is the number of the
causes that the answers give, and `known` says if they are the causes of the rules of
Sudoku: a check of the causes with a table of the rules, which the training does not read.
"""

import json
import sys
import time

import numpy as np

from bdh_sudoku.backtracking import answers, learned, patterns, scored

WHOLE = ("turns", "marks", "steps", "scale", "fine", "classes")
WHOLE += ("puzzles", "states", "tried", "limit", "least")
# The puzzles with few clues of a check of 16 cells have random numbers of their own.
CHECK = 1000


def check_puzzles(order, count, seed):
    """Return the puzzles of the check of a seed (puzzles, cells)."""
    quiz, grids = answers.puzzles_of(order, count, seed, fresh=True)
    if order == 3:
        return np.asarray(quiz)
    rng = np.random.default_rng([seed + CHECK, 23])
    return answers.few_clues(np.asarray(grids), rng, *answers.CHOICE["clues"])


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    order = 3 if options.pop("size", "small") == "full" else 2
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, check = int(options.pop("lesson", "2000")), int(options.pop("check", "2000"))
    workers = int(options.pop("workers", "1"))
    numbers = {name: int(options.pop(name)) for name in WHOLE if name in options}
    numbers |= {name: float(options.pop(name)) for name in ("near", "width") if name in options}
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if not all(0 <= seed < CHECK for seed in seeds):
        raise SystemExit(f"A seed is from 0 to {CHECK - 1}.")
    numbers = learned.NUMBERS | numbers
    side, limit = order * order, numbers["limit"]
    size = "full" if order == 3 else "small"
    print(f"{size} size, {numbers}, lesson {lesson}, check {check}", flush=True)
    for seed in seeds:
        quiz, grids = answers.puzzles_of(order, lesson, seed)
        found, _ = answers.causes(grids, order)
        known = sorted(found) == answers.known_causes(order)
        fresh = check_puzzles(order, check, seed)
        form = patterns.Form(found, side, side)
        line = {"seed": seed, "causes": len(found), "known": known}

        def searched(classes):
            return patterns.searches(fresh, found, order, classes, side, limit, workers)

        if form.most == 3:
            for rule in ("present", "hand"):
                classes = getattr(patterns, f"{rule}_classes")(form)
                print(json.dumps(line | {"rule": rule, "check": searched(classes)}), flush=True)
        begun = time.monotonic()
        _, facts = learned.learned_score(quiz, grids, found, order, seed, workers, **numbers)
        spent = round(time.monotonic() - begun, 1)
        for turn in facts["turns"]:
            mine = line | {"rule": "turn", "few_clues": facts["few_clues"]} | turn
            if turn["score"] is not None:
                score = scored.Score.of(side, turn["score"])
                mine["check"] = searched(score.classes(form))
            print(json.dumps(mine | {"seconds": spent}), flush=True)


if __name__ == "__main__":
    main()
