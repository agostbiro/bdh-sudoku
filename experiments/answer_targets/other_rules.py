"""Run the search for the causes of a conflict (`answers.causes`) with the answers of small
puzzles that have other rules than Sudoku.

    python other_rules.py

Each puzzle has a grid of 4 by 4 cells with the digits 1 to 4, each digit once in each row
and in each column. A puzzle can have more rules: each digit once in each region of a list
of regions of 4 cells. The answers are all grids that keep the rules. The search gets these
grids and nothing else.

- `latin`: no region. `boxes`: the 4 boxes of Sudoku.
- `jigsaw`: 4 regions of another shape. `diagonals`: the 4 boxes and the 2 diagonals.

A line has the number of answers, the number of the sets that the search returns, and their
kinds: the candidates of a `cell`, or those of one digit in a `row`, a `column` or a `region`
of the puzzle. Each other set is `other`: it has one candidate in each answer, and it is no
rule of the list.
"""

import itertools
import json

import numpy as np

import answers

SIDE = 4
BOXES = ((0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15))
PUZZLES = {
    "latin": (),
    "boxes": BOXES,
    "jigsaw": ((0, 1, 2, 5), (3, 6, 7, 11), (4, 8, 9, 12), (10, 13, 14, 15)),
    "diagonals": (*BOXES, (0, 5, 10, 15), (3, 6, 9, 12)),
}


def grids_of(regions):
    """Return each grid (grids, 16) with each digit once in each row, in each column and in
    each region."""
    lines = list(itertools.permutations(range(1, SIDE + 1)))
    found = []

    def walk(rows):
        if len(rows) == SIDE:
            flat = [digit for row in rows for digit in row]
            if all(len({flat[cell] for cell in region}) == SIDE for region in regions):
                found.append(flat)
            return
        for line in lines:
            if all(line[column] != row[column] for row in rows for column in range(SIDE)):
                walk([*rows, line])

    walk([])
    return np.array(found)


def kind_of(cause, regions):
    """Return the kind of a set of candidates (cell * 4 + digit): "cell", "row", "column",
    "region" or "other"."""
    cells = sorted({candidate // SIDE for candidate in cause})
    if len(cause) != SIDE:
        return "other"
    if len(cells) == 1:
        return "cell"
    if len({candidate % SIDE for candidate in cause}) != 1 or len(cells) != SIDE:
        return "other"
    if len({cell // SIDE for cell in cells}) == 1:
        return "row"
    if len({cell % SIDE for cell in cells}) == 1:
        return "column"
    return "region" if tuple(cells) in {tuple(sorted(region)) for region in regions} else "other"


def count(regions):
    """Return the facts of the search for the puzzle with these regions."""
    grids = grids_of(regions)
    found, _ = answers.causes(grids, 2)
    kinds = [kind_of(cause, regions) for cause in found]
    return {"answers": len(grids), "sets": len(found)} | {
        kind: kinds.count(kind) for kind in sorted(set(kinds))
    }


def main():
    for name, regions in PUZZLES.items():
        print(f"{name}: {json.dumps(count(regions))}", flush=True)


if __name__ == "__main__":
    main()
