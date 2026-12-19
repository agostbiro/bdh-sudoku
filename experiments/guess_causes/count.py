"""Count what a first guess costs in each of the four classes of a candidate, and print the
order of the classes that the count gives (`answers.choice_costs`).

    python count.py size=full seeds=0,1,2 workers=36

The arguments are key=value: `size` (small or full), `seeds` (0; each seed is from 0 to
999), `lesson` (the number of the puzzles of a seed: 2000), `workers` (the number of the
processes: 1), and each number of `answers.CHOICE`: `puzzles`, `states`, `tried`, `limit`,
`least` and `clear`.

For each seed, the puzzles of a training and their answers give the causes
(`answers.causes`), and the count runs two times with these causes: for these puzzles, and
for as many puzzles of a check (`fresh`). For 81 cells the puzzles are those of the first
half of `data/train.csv`, and those of the check are of the second half: no count of a
training reads them, and the checks of two seeds can share a few of them. For 16 cells the
puzzles are made up, those of the check with another seed, and a puzzle of the training can
come again in the check (`answers.puzzles_of`). The count of a check has random numbers of
its own: its seed is the seed plus `CHECK`, which is above each seed of a training.

No run reads `data/test.csv`, and none reads the teacher: the rule function of the normal
search program. The searches of the count are plain searches that are written by hand,
with the causes as their rules.

A line has the facts of one count (`answers.choice_costs`), and:

- `seed`, `fresh`, and `seconds`,
- `causes`: the number of the causes that the answers give, and `known`: if they are the
  causes of the rules of Sudoku. `known` is a check of the causes, with a table of the
  rules. The count does not read it.
"""

import json
import sys
import time

from bdh_sudoku.backtracking import answers

WHOLE = ("puzzles", "states", "tried", "limit", "least")
# The count of a check has the seed of its line plus this number for its random numbers.
CHECK = 1000


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    order = 3 if options.pop("size", "small") == "full" else 2
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, workers = int(options.pop("lesson", "2000")), int(options.pop("workers", "1"))
    numbers = {name: int(options.pop(name)) for name in WHOLE if name in options}
    numbers |= {"clear": float(options.pop("clear"))} if "clear" in options else {}
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if not all(0 <= seed < CHECK for seed in seeds):
        raise SystemExit(f"A seed is from 0 to {CHECK - 1}: a check has the seed plus {CHECK}.")
    print(f"{'full' if order == 3 else 'small'} size, {answers.CHOICE | numbers}", flush=True)
    for seed in seeds:
        quiz, grids = answers.puzzles_of(order, lesson, seed)
        found, _ = answers.causes(grids, order)
        known = sorted(found) == answers.known_causes(order)
        for fresh in (False, True):
            if fresh:
                quiz, grids = answers.puzzles_of(order, lesson, seed, fresh=True)
            begun = time.monotonic()
            mine = seed + CHECK if fresh else seed
            _, facts = answers.choice_costs(quiz, grids, found, order, mine, workers, **numbers)
            line = {"seed": seed, "fresh": fresh, "causes": len(found), "known": known}
            line |= facts | {"seconds": round(time.monotonic() - begun, 1)}
            print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
