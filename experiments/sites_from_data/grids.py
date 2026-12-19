"""Count how often the links of the ways of a lesson of the maze give the rows and the
columns of the grid.

    python grids.py size=full counts=100,250,500,1000,2000,4000 draws=40

The arguments are key=value: `size` (small or full: small), `counts` (the numbers of the
mazes of a lesson: 250,500,1000,2000), and `draws` (the number of the lessons of each
count, with the seeds 0, 1, and so on: 40). A count and `draws` are 1 or more. An
argument that is there twice is an error.

The chain `moves` of the maze shares its weights between the cells: a cell is a site. A
weight has a class: the groups and the kinds of its two neurons, and how many rows and how
many columns the site of the one is from the site of the other, with the direction. Each
weight of a class has the same value. So the training needs a row and a column for each
cell. They came from the sizes of the model. They now come from the links of the ways of
the lesson (`maze_answers.grid_of`, the sites "links"): two cells with a link are one step
apart. The function is not told the rows and the columns. Links that are not those of a
grid are an error with a reason, and so are links that are a grid with other rows and
columns than the model: the chain then has no training (`inner._link_sites`).

A lesson is the lesson of a training (`inner.maze_moves`): mazes with a way each, their
links, what the steps into a cell have in common, and the two checks with a fifth as many
other mazes. No training runs here.

A count is of the lessons of one size. A training of `moves` of a model with the small
sizes has one such lesson. A training of a larger model has two, with the same number of
mazes and the same seed (`Chain.small`): the lesson of the small sizes for the descent,
and the lesson of the model for the check of the weights. The script does not count the
two lessons of one training together.

A line has the counts for one number of mazes, over the draws:

- `failed`: the lessons that fail a check of the lesson: a step of a way of the test is
  no link, or does not have what the steps of the training have in common. No chain would
  train with such a lesson. The script does not look at its links.
- `grid`: the lessons that pass these checks and whose links give each cell the row and
  the column that it has in the model.
- `no_grid`: the lessons that pass these checks with links that are no grid: a link is
  missing. The chain `moves` would have no training with such a lesson. Before the sites
  came from the links, a training went on with it.
- `other`: the lessons that pass these checks with links that are a grid, and not the one
  of the model. With other rows or columns than the model, the chain `moves` would have no
  training with such a lesson.
- `rule` of the lessons under `grid`: those in which the steps have the rule of the grid
  in common and nothing more. A lesson under `grid` that is not one of these has the
  targets of a rule that is too narrow, and a training would go on with it.
"""

import json
import sys
import time

import numpy as np

from bdh_sudoku.backtracking import inner, maze_answers, shared


def kind_of(size, count, seed):
    """Return the kind of the lesson of a seed (a key of a line), and if what its steps
    have in common is the rule of the grid."""
    found = inner.maze_moves(size, count, seed)
    if "failed" in found:
        return "failed", False
    try:
        spots = maze_answers.grid_of(found["links"])
    except maze_answers.NoGrid:
        return "no_grid", False
    cells = np.arange(size.rows * size.columns)
    known = np.stack([cells // size.columns, cells % size.columns], axis=1)
    return ("grid" if np.array_equal(spots, known) else "other"), found["facts"]["rule"]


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
    draws = int(options.pop("draws", "40"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in {"counts": min(counts), "draws": draws}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    print(f"{size_name} size, {size.rows} rows, {size.columns} columns, draws {draws}", flush=True)
    for count in counts:
        start = time.perf_counter()
        line = {"mazes": count, "draws": draws, "grid": 0, "failed": 0, "no_grid": 0, "other": 0}
        rule = 0
        for seed in range(draws):
            kind, whole = kind_of(size, count, seed)
            line[kind] += 1
            rule += kind == "grid" and whole
        line["rule"] = rule
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
