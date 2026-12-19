"""Count how often the ways of some made-up mazes give each link of the grid.

    python links.py size=full counts=250,500,1000,2000 draws=40

The arguments are key=value: `size` (small or full: small), `counts` (the numbers of the
mazes of a lesson: 250,500,1000,2000), and `draws` (the number of the lessons of each
count, with the seeds 0, 1, and so on: 40). A count and `draws` are 1 or more, and no
argument can be there twice.

A link is a pair of two cells of which the second follows the first in a way
(`maze_answers.links`). The search for the links is not told which cells are neighbors.
With ways enough, the links are the pairs of two neighbors of the grid. With too few, some
are missing. The lesson of a training then fails with a reason before a training starts
if a step of a way of the mazes of its test is no link (`inner.maze_links`). The test has
a fifth as many mazes, and one or more. No training runs here.

A line has the counts for one number of mazes, over the draws:

- `known`: the lessons with each pair of two neighbors of the grid as the links.
- `misfits`: the lessons with a step of a way of the test that is no link. No training
  would start.
- `other`: the lessons that passed the check with fewer links than the grid has. A
  training would start with them. This count compares the links with the grid (`known`
  of the facts of a lesson), which no training reads.
- `links_least`: the smallest number of links of a lesson, of `links_grid` of the grid.
"""

import json
import sys
import time

from bdh_sudoku.backtracking import inner, maze_answers, shared


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        # A dictionary would keep the last one only, with no check of the first.
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    counts = [int(count) for count in options.pop("counts", "250,500,1000,2000").split(",")]
    draws = int(options.pop("draws", "40"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in {"counts": min(counts), "draws": draws}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    whole = int(maze_answers.known_links(size.rows, size.columns).sum())
    print(f"{size_name} size, {size.rows} rows, {size.columns} columns, draws {draws}", flush=True)
    for count in counts:
        start = time.perf_counter()
        line = {"mazes": count, "draws": draws, "known": 0, "misfits": 0, "other": 0}
        least = whole
        for seed in range(draws):
            found = inner.maze_links(size, count, seed)
            if "failed" in found:
                line["misfits"] += 1
                _, ways = maze_answers.planted(count, size, seed)
                links = int(maze_answers.links(ways, size.rows * size.columns).sum())
            else:
                line["known" if found["facts"]["known"] else "other"] += 1
                links = found["facts"]["links"]
            least = min(least, links)
        line |= {"links_least": least, "links_grid": whole}
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
