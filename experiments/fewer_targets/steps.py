"""Count how often the steps of the ways of some made-up mazes have the rule of the grid in
common, and nothing more.

    python steps.py size=full counts=250,500,1000,2000 draws=40

The arguments are key=value: `size` (small or full: small), `counts` (the numbers of the
mazes of a lesson: 250,500,1000,2000), and `draws` (the number of the lessons of each
count, with the seeds 0, 1, and so on: 40) or `seeds` (the seeds of the lessons, with a
comma). A count and `draws` are 1 or more, and a seed is 0 or more. An argument that is
there twice is an error, and so is `draws` with `seeds`.

A training of `inner.train` with the seed s has the lesson of the maze with the seed
s + 10, at the size of its model and, for a chain with `small`, at the small size. So
`seeds=10,11,12,13,14,15` has the lessons of the trainings with the seeds 0 to 5.

A step of a way enters a cell. A count over the steps into a cell finds the neurons of
the state that were on in each of them, and those that were on in none
(`maze_answers.moves`). It is not told what a neighbor or a free cell is. With ways
enough, it finds the rule of the grid: the search was in a neighbor of the cell, and the
cell was free. With too few, the steps into a cell have more in common, by chance: a
rule that is too narrow. The lesson of a training then fails with a reason before a
training starts if a step of a way of the mazes of its test does not have each of these
things (`inner.maze_moves`). The test has a fifth as many mazes, and one or more. No
training runs here.

A line has the counts for one number of mazes, over the draws:

- `rule`: the lessons whose steps have the rule of the grid in common, and nothing more.
- `no_links`: the lessons with a step of a way of the test that is no link: the pair of
  its two cells is in no way of the training (`inner.maze_links`). No training would
  start.
- `strays`: the lessons that pass this check of the links, with a step of a way of the
  test that does not have what the steps of the training have in common. No training
  would start.
- `other`: the lessons that passed both checks with other common things than the rule of
  the grid. A training would start with them.
- `needs_most`: the largest number, over the lessons, of the pairs of a cell and a
  neuron that was on in each step into the cell. A neuron counts once for each cell that
  it is such a neuron for, so the number can be larger than the number of the neurons.
  The rule of the grid has one pair for each cell (`needs_grid`): the cell with the
  neuron that says that it is free.

The check of a lesson is no proof that its rule is right: a lesson can pass it with a
rule that is too narrow, with few mazes or with mazes that are all alike. The counts are
those of these draws of `maze_answers.planted`.
"""

import json
import sys
import time

from bdh_sudoku.backtracking import inner, maze_answers, shared


def kind_of(size, count, seed):
    """Return the kind of the lesson of a seed (a key of a line), and the number of the
    pairs of a cell and a neuron that was on in each step into the cell."""
    found = inner.maze_moves(size, count, seed)
    if "failed" not in found:
        return ("rule" if found["facts"]["rule"] else "other"), found["facts"]["needs"]
    common = maze_answers.moves(*maze_answers.planted(count, size, seed))
    needs = int(sum(table.sum() for table in common["always"].values()))
    links = inner.maze_links(size, count, seed)
    return ("no_links" if "failed" in links else "strays"), needs


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    counts = [int(count) for count in options.pop("counts", "250,500,1000,2000").split(",")]
    if "draws" in options and "seeds" in options:
        raise SystemExit("The arguments `draws` and `seeds` are not for one run.")
    given = options.pop("seeds", None)
    draws = int(options.pop("draws", "40"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in {"counts": min(counts), "draws": draws}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    seeds = list(range(draws)) if given is None else [int(seed) for seed in given.split(",")]
    if min(seeds) < 0 or len(set(seeds)) < len(seeds):
        raise SystemExit("A seed of `seeds` is 0 or more, and it is there once.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    drawn = f"draws {draws}" if given is None else f"seeds {given}"
    print(f"{size_name} size, {size.rows} rows, {size.columns} columns, {drawn}", flush=True)
    for count in counts:
        start = time.perf_counter()
        line = {"mazes": count, "draws": len(seeds)}
        line |= {"rule": 0, "no_links": 0, "strays": 0, "other": 0}
        most = 0
        for seed in seeds:
            kind, needs = kind_of(size, count, seed)
            line[kind] += 1
            most = max(most, needs)
        line |= {"needs_most": most, "needs_grid": size.rows * size.columns}
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
