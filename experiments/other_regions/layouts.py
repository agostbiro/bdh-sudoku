"""Count, for layouts of regions, the sets that the search for the causes finds in their
answers: how many layouts give the sets of their rules and no more.

    python layouts.py size=small
    python layouts.py size=full seeds=150 trades=4,6,8,10,14,20,30 answers=120

A lesson with no teacher starts with a search in the answers of its puzzles
(`answers.causes`): it returns each set of candidates of which each answer has exactly one.
The rules of a grid give such sets: the digits of a cell, and the places of a digit in a
row, a column or a region (`regions.rules`). The model has one place for each of them, and
no more: 64 for 16 cells, and 324 for 81 cells. The answers of a layout can have more such
sets than its rules give. Two regions and some rows can leave two cells that always have
the same digit, or a set of cells with each digit once that is no row, no column and no
region. The search finds these sets too. The chain `conflict` has no training with more
sets than places, or with a number of sets for which an inner group has no whole number
of neurons (`inner._answer_sites`).

The task of this folder asks for more than places: a layout whose answers give the sets
of its rules and no more, with another set for each rule. The causes of a lesson are then
the rules of the hand-written model of the regions, which is the check of a training.
This script counts how many layouts are so. A layout under `other` with as many sets as
places is not so, and the model still has the places for it.

- `size=small`: each way to cut the grid of 4 by 4 cells into 4 regions of 4 cells, each of
  one piece, with each of its answers. The layout of the task at this size is not among
  them: two of its regions are not one piece (`regions.SMALL`).
- `size=full`: layouts of `regions.layout(9, seed, trades)` for the seeds 0 to `seeds` - 1
  and each number of `trades`, with `answers` random answers each (`regions.grids`, the
  seed 0). A search that finds more than `limit` sets stops (2000). The layouts of a seed
  are steps of one random walk: the layout of 4 trades is on the way to that of 6. The
  size small has only the arguments `size` and `limit`.

A line has a layout whose answers give the sets of its rules and no more: `regions`, and
`boxes`, the number of its regions that are boxes of Sudoku. With `size=full` also `seed`
and `trades`. The last line has the totals: `layouts`, `no_answer` (layouts with no answer,
or with one: the small size only), `rules` (the layouts of the lines), `sudoku` (those of
them that are the boxes of Sudoku), `again` (the layouts of the full size that got more
answers), `never` (the layouts with a candidate that none of the answers has: the search
for the sets does not run for them), `other` (the layouts with other sets than those of
their rules, by the number of their sets, and `over` for those over the limit).

A layout can have fewer different sets than places: two of its regions are rows, and a set
of a region is then the set of a row. Its answers can still give as many sets as the model
has places, with sets that its rules do not name: it is then under `other`.

With few answers a set can have one candidate in each of them by chance. So a layout of
the full size that the script counts under `other` could have the sets of its rules only.
A layout of a line has them for sure: each set of the rules is found with any answers.

The search does not run if none of the answers has one of the candidates. With the drawn
answers of the full size this can be chance, so such a layout gets 4 times as many
answers, once: the first of them are the answers that it had. If a candidate is still in
none of them, the layout is under `never`. At the small size the answers are each answer
of the layout: under `never`, no answer has the candidate.
`workers` is the number of processes: that of the processors.
"""

import collections
import itertools
import json
import multiprocessing
import os
import sys

import numpy as np

import regions
from bdh_sudoku.backtracking import answers


def latin(side):
    """Return each grid (grids, cells) with each digit once in each row and each column."""
    lines = list(itertools.permutations(range(1, side + 1)))
    found = []

    def walk(rows):
        if len(rows) == side:
            found.append([digit for row in rows for digit in row])
            return
        for line in lines:
            if all(line[column] != row[column] for row in rows for column in range(side)):
                walk([*rows, line])

    walk([])
    return np.array(found)


def _shapes(start, free, side):
    """Return each set of `side` free cells of one piece that has the cell `start`."""
    found = set()

    def grow(cells):
        if len(cells) == side:
            found.add(tuple(sorted(cells)))
            return
        for cell in cells:
            for other in regions._near(cell, side):
                if other in free and other not in cells:
                    grow(cells | {other})

    grow(frozenset([start]))
    return sorted(found)


def cuts(side, free=None):
    """Yield each way to cut a grid into regions of `side` cells, each of one piece."""
    free = frozenset(range(side * side)) if free is None else free
    if not free:
        yield ()
        return
    for shape in _shapes(min(free), free, side):
        for rest in cuts(side, free - set(shape)):
            yield (shape, *rest)


def count_of(layout, grids, limit):
    """Return the number of the sets that the search finds in the answers `grids` of a
    layout, and if they are those of its rules. The number is None over `limit`, and 0 if
    none of the answers has one of the candidates: the search does not run then."""
    side = len(layout)
    seen = np.zeros((side * side, side), dtype=bool)
    seen[np.arange(side * side), np.asarray(grids) - 1] = True
    if not seen.all():
        return 0, False
    try:
        found, _ = answers.causes(grids, int(round(side**0.5)), limit=limit)
    except answers.TooFew:
        return None, False
    return len(found), sorted(sorted(cause) for cause in found) == regions.rules(layout)


def different(layout):
    """Return the number of the different sets of the rules of a layout."""
    return len({tuple(rule) for rule in regions.rules(layout)})


def boxes_of(layout):
    """Return the number of the regions of a layout that are boxes of Sudoku."""
    boxes = {frozenset(box) for box in regions.boxes(len(layout))}
    return sum(frozenset(region) in boxes for region in layout)


def _full(job):
    seed, trades, count, limit = job
    layout = regions.layout(9, seed, trades)
    sets, same = count_of(layout, regions.grids(layout, count, 0), limit)
    again = sets == 0
    if again:
        # None of the answers has one of the candidates: more answers, once.
        count *= 4
        sets, same = count_of(layout, regions.grids(layout, count, 0), limit)
    return seed, trades, layout, count, sets, same, again


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=", 1) for item in sys.argv[1:])
    size = options.pop("size", "small")
    if size not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    if size == "small" and set(options) - {"limit"}:
        # The small size takes each layout with each answer: these would have no effect.
        name = sorted(set(options) - {"limit"})[0]
        raise SystemExit(f"The size small has no argument `{name}`.")
    seeds, count = int(options.pop("seeds", "150")), int(options.pop("answers", "120"))
    trades = [int(number) for number in options.pop("trades", "4,6,8,10,14,20,30").split(",")]
    limit, workers = int(options.pop("limit", "2000")), int(options.pop("workers", os.cpu_count()))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    numbers = {"seeds": seeds, "answers": count, "limit": limit, "workers": workers}
    for name, number in (numbers | {"trades": min(trades)}).items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    if len(set(trades)) < len(trades):
        raise SystemExit("A number of trades is there twice.")
    totals = {"layouts": 0, "no_answer": 0, "rules": 0, "sudoku": 0, "again": 0, "never": 0}
    other = collections.Counter()
    if size == "small":
        print("small size: each layout of 4 regions, with each of its answers", flush=True)
        grids = latin(4)
        found = []
        for layout in cuts(4):
            fine = regions.fits(grids, layout)
            sets, same = (None, False) if fine.sum() < 2 else count_of(layout, grids[fine], limit)
            found.append((layout, int(fine.sum()), sets, same, {}, False))
    else:
        head = f"full size: {seeds} seeds, trades {','.join(map(str, trades))}, {count} answers"
        print(f"{head}, limit {limit}", flush=True)
        jobs = [(seed, number, count, limit) for seed in range(seeds) for number in trades]
        if workers > 1:
            with multiprocessing.get_context("forkserver").Pool(workers) as pool:
                made = pool.map(_full, jobs)
        else:
            made = [_full(job) for job in jobs]
        found = [
            (layout, drawn, sets, same, {"seed": seed, "trades": number}, again)
            for seed, number, layout, drawn, sets, same, again in made
        ]
    for layout, grids_of, sets, same, where, again in found:
        totals["layouts"] += 1
        totals["again"] += again
        if grids_of < 2:
            totals["no_answer"] += 1
        elif sets == 0:
            totals["never"] += 1
        elif same:
            totals["rules"] += 1
            totals["sudoku"] += boxes_of(layout) == len(layout)
            line = where | {"answers": grids_of, "sets": sets, "boxes": boxes_of(layout)}
            print(json.dumps(line | {"regions": [list(region) for region in layout]}), flush=True)
        else:
            other["over" if sets is None else str(sets)] += 1
    order = sorted(other, key=lambda name: (name == "over", int(name) if name != "over" else 0))
    totals["other"] = {name: other[name] for name in order}
    print(f"totals {json.dumps(totals)}", flush=True)


if __name__ == "__main__":
    main()
