"""Print which causes of a conflict the inner neurons of saved trainings read.

    python look.py tables/small_soft0.1

The argument is a folder with files of `rate.py` (`save=`). A file has the tables of one
training in the form of the model. An inner neuron that is in use reads some candidates.
The script names the set of these candidates with the rules of Sudoku: the candidates of a
`cell`, or those of one digit in a `row`, a `column` or a `box`. Each other set is `other`.
This is a check only: no training reads these names.

A line has the name of a file and the number of the inner neurons in use of each kind. The
last line counts the files with the same numbers.
"""

import collections
import json
import pathlib
import sys

import numpy as np


def kind_of(candidates, order):
    """Return the kind of the cause with these candidates (cell * side + digit): "cell",
    "row", "column" or "box", or "other" if the set is no cause of Sudoku."""
    side = order * order
    cells = sorted({candidate // side for candidate in candidates})
    digits = sorted({candidate % side for candidate in candidates})
    if len(candidates) != side:
        return "other"
    if len(cells) == 1:
        return "cell"
    if len(digits) != 1 or len(cells) != side:
        return "other"
    rows, columns = {cell // side for cell in cells}, {cell % side for cell in cells}
    boxes = {(cell // side // order, cell % side // order) for cell in cells}
    for name, units in (("row", rows), ("column", columns), ("box", boxes)):
        if len(units) == 1:
            return name
    return "other"


def kinds(tables):
    """Return the number of the inner neurons in use of each kind, for the tables of one
    training: a neuron is a line of the table of `empty_cell` or of `no_place`, and its
    last number is its threshold."""
    count = collections.Counter()
    for name in ("empty_cell", "no_place"):
        table = np.asarray(tables[name])
        order = round((table.shape[1] - 1) ** (1 / 6))
        for line in table:
            reads = np.flatnonzero(line[:-1]).tolist()
            if reads:
                count[kind_of(reads, order)] += 1
    return dict(sorted(count.items()))


def main():
    folder = pathlib.Path(sys.argv[1])
    same = collections.Counter()
    for file in sorted(folder.glob("*.npz")):
        with np.load(file) as store:
            count = kinds({name: store[name] for name in store.files})
        same[json.dumps(count)] += 1
        print(f"{file.name}: {json.dumps(count)}")
    for count, files in same.most_common():
        print(f"{files} files: {count}")


if __name__ == "__main__":
    main()
