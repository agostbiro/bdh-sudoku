"""The puzzles of a Sudoku with other regions than the boxes, and their answers.

A grid has `side` rows and columns, and each cell is in one **region** of `side` cells.
An answer has each digit once in each row, in each column and in each region. A puzzle
has some digits of an answer (its clues), and exactly one answer.

This file is the data of the task: it makes puzzles and answers. It gives no target of a
neuron and no state of a search, and no training reads its rules: a training gets the
puzzles and the answers. `rules` is for a check of what a training found.
"""

import multiprocessing

import numpy as np

# The regions of the small grid (4 by 4 cells): the boxes of Sudoku one row down. Two of
# them have the halves of the last row and of the first row, so they are not one piece each.
# Those of the full grid (9 by 9 cells) are `layout(9, 11, 6)`: 5 boxes of Sudoku and 4
# other regions. `layouts.py` says why these two.
SMALL = ((4, 5, 8, 9), (6, 7, 10, 11), (0, 1, 12, 13), (2, 3, 14, 15))
FULL = (
    (0, 1, 9, 10, 11, 18, 19, 20, 21),
    (2, 3, 4, 5, 12, 13, 14, 22, 23),
    (6, 7, 8, 15, 16, 17, 24, 25, 26),
    (27, 28, 29, 30, 31, 36, 37, 38, 45),
    (32, 39, 40, 41, 46, 47, 48, 49, 50),
    (33, 34, 35, 42, 43, 44, 51, 52, 53),
    (54, 55, 56, 63, 64, 65, 72, 73, 74),
    (57, 58, 59, 66, 67, 68, 75, 76, 77),
    (60, 61, 62, 69, 70, 71, 78, 79, 80),
)
# The kinds of puzzles: those of a training, of its test, and of a comparison of models.
# Each kind has random numbers of its own, so no kind gets the puzzles of another seed of
# another kind. A puzzle has the generator of its seed, the side, its kind and its number
# (`_puzzle`). NumPy fills a short key of a generator with zeros: the generator of the
# trades of `layout`, with the key of a seed and the side, is that of the first puzzle of
# a training of this seed.
KINDS = ("training", "test", "comparison")


def boxes(side):
    """Return the boxes of Sudoku as regions: the cells of each box."""
    order = int(round(side**0.5))
    cells = np.arange(side * side).reshape(order, order, order, order)
    return tuple(tuple(int(c) for c in box) for box in cells.swapaxes(1, 2).reshape(side, side))


def _near(cell, side):
    row, column = divmod(cell, side)
    if row:
        yield cell - side
    if row < side - 1:
        yield cell + side
    if column:
        yield cell - 1
    if column < side - 1:
        yield cell + 1


def _joined(cells, side):
    """Return True if the cells are one piece: each can be reached from each other one
    through cells of the set that share an edge."""
    cells = set(cells)
    seen, front = set(), [next(iter(cells))]
    while front:
        cell = front.pop()
        if cell not in seen:
            seen.add(cell)
            front += [other for other in _near(cell, side) if other in cells]
    return seen == cells


def layout(side, seed, swaps=200):
    """Return regions for a grid: the boxes of Sudoku after `swaps` random trades. A trade
    gives a cell of one region to a region next to it, for a cell of that region, if both
    regions are still one piece each. A layout with no answer is not returned: the function
    then makes the next one.

    The trades are one random walk of a seed: the layout of fewer trades is a step on the
    way to the layout of more trades. The walk has the random numbers of the first puzzle
    of a training of the seed (see `KINDS`): it makes no puzzle and no answer with them."""
    rng = np.random.default_rng([seed, side])
    while True:
        region = np.empty(side * side, dtype=np.int64)
        for number, cells in enumerate(boxes(side)):
            region[list(cells)] = number
        done = 0
        while done < swaps:
            first = int(rng.integers(side * side))
            others = [cell for cell in _near(first, side) if region[cell] != region[first]]
            if not others:
                continue
            a, b = int(region[first]), int(region[others[int(rng.integers(len(others)))]])
            # A cell of the region b that touches the region a, and is not next to `first`
            # only: the trade gives `first` to b, and this cell to a.
            back = [
                int(cell)
                for cell in np.flatnonzero(region == b)
                if any(region[other] == a and other != first for other in _near(int(cell), side))
            ]
            if not back:
                continue
            second = back[int(rng.integers(len(back)))]
            region[first], region[second] = b, a
            fine = all(_joined(np.flatnonzero(region == one), side) for one in (a, b))
            if fine:
                done += 1
            else:
                region[first], region[second] = a, b
        regions = tuple(
            tuple(int(cell) for cell in np.flatnonzero(region == number))
            for number in range(side)
        )
        if _grid(regions, np.random.default_rng([seed, side, 7]), tries=20) is not None:
            return regions


def _cover(regions):
    """Return the puzzle as an exact cover: for each rule the candidates that can fill it,
    and for each candidate its four rules. A candidate is a digit in a cell, with the
    number cell * side + digit. A rule: a cell has a digit, and a row, a column or a
    region has a digit one time."""
    side = len(regions)
    region = {cell: number for number, cells in enumerate(regions) for cell in cells}
    rules_of = {}
    for cell in range(side * side):
        row, column = divmod(cell, side)
        for digit in range(side):
            rules_of[cell * side + digit] = (
                ("cell", cell),
                ("row", row, digit),
                ("column", column, digit),
                ("region", region[cell], digit),
            )
    fill = {}
    for candidate, some in rules_of.items():
        for rule in some:
            fill.setdefault(rule, set()).add(candidate)
    return fill, rules_of


def _choose(fill, rules_of, candidate):
    """Put a candidate in the grid: its rules leave, and so does each candidate that one of
    them had. Return what left, for `_undo`."""
    gone = []
    for rule in rules_of[candidate]:
        for other in fill[rule]:
            for more in rules_of[other]:
                if more != rule:
                    fill[more].remove(other)
        gone.append(fill.pop(rule))
    return gone


def _undo(fill, rules_of, candidate, gone):
    for rule in reversed(rules_of[candidate]):
        fill[rule] = gone.pop()
        for other in fill[rule]:
            for more in rules_of[other]:
                if more != rule:
                    fill[more].add(other)


class _TooLong(Exception):
    """A search took more steps than it may."""


def _search(fill, rules_of, chosen, limit, rng=None, steps=None):
    """Count the ways to fill each rule that is left, and `limit` at most: the search takes
    the rule with the fewest candidates, and tries each of them (in a random order with
    `rng`). With the limit 1, `chosen` has the candidates of the first way at the end.
    With `steps`, a list of one number, the search takes this many steps at most, and one
    more is a `_TooLong`."""
    if not fill:
        return 1
    if steps is not None:
        steps[0] -= 1
        if steps[0] < 0:
            raise _TooLong
    rule = min(fill, key=lambda one: len(fill[one]))
    options = sorted(fill[rule])
    if rng is not None:
        options = [options[place] for place in rng.permutation(len(options))]
    total = 0
    for candidate in options:
        gone = _choose(fill, rules_of, candidate)
        chosen.append(candidate)
        total += _search(fill, rules_of, chosen, limit - total, rng, steps)
        if total >= limit:
            return total
        chosen.pop()
        _undo(fill, rules_of, candidate, gone)
    return total


def _given(puzzle, regions):
    """Return the exact cover of a puzzle after its clues, or None if two clues break a
    rule. A clue that is no digit of the grid is a `ValueError`: its number would be the
    number of a digit of another cell."""
    side = len(regions)
    if any(not 0 <= int(value) <= side or int(value) != value for value in puzzle):
        raise ValueError(f"A clue is a digit from 1 to {side}, or 0 for no clue.")
    fill, rules_of = _cover(regions)
    for cell, value in enumerate(puzzle):
        if value:
            candidate = cell * side + int(value) - 1
            if any(rule not in fill or candidate not in fill[rule] for rule in rules_of[candidate]):
                return None
            _choose(fill, rules_of, candidate)
    return fill, rules_of


def solutions(puzzle, regions, limit=2):
    """Return the number of grids that fit a puzzle, and `limit` at most: a plain search
    with the rows, the columns and the regions. It says if a puzzle has one answer. The
    limit is 1 or more."""
    if limit < 1:
        raise ValueError("The limit of a count of answers is 1 or more.")
    given = _given(puzzle, regions)
    return 0 if given is None else _search(*given, [], limit)


def _grid(regions, rng, tries=None):
    """Return a random answer (cells,): the search of `solutions` with the candidates of
    a rule in a random order. A search that takes more than 2,000 steps starts again,
    with other random numbers. None if the regions have no answer, or with `tries` after
    `tries` + 1 searches that took too long."""
    side, starts = len(regions), 0
    while True:
        chosen = []
        try:
            if not _search(*_cover(regions), chosen, 1, rng, [2000]):
                return None
        except _TooLong:
            starts += 1
            if tries is not None and starts > tries:
                return None
            continue
        grid = np.zeros(side * side, dtype=np.int64)
        grid[np.array(chosen) // side] = np.array(chosen) % side + 1
        return grid


def grids(regions, count, seed):
    """Return `count` random answers (count, cells), with the random numbers of the
    puzzles of a training (`puzzles`)."""
    return puzzles(regions, count, seed, least=1.0, most=1.0)[1]


def _dig(answer, regions, keep, rng):
    """Return a puzzle of an answer: its cells lose their digits one by one, in a random
    order, if the puzzle keeps one answer, until `keep` cells have a clue or each cell had
    its turn."""
    puzzle = answer.copy()
    clues = len(puzzle)
    for cell in rng.permutation(len(puzzle)):
        if clues <= keep:
            break
        digit, puzzle[cell] = puzzle[cell], 0
        if solutions(puzzle, regions) == 1:
            clues -= 1
        else:
            puzzle[cell] = digit
    return puzzle


def _puzzle(job):
    """Return one puzzle and its answer. The random numbers are those of its seed, its
    kind and its number: the puzzles of a call do not depend on the number of processes."""
    regions, seed, kind, number, least, most, one = job
    rng = np.random.default_rng([seed, len(regions), kind, number])
    answer = _grid(regions, rng)
    keep = int(round(float(rng.uniform(least, most)) * len(answer)))
    if one:
        return _dig(answer, regions, keep, rng), answer
    puzzle = np.zeros_like(answer)
    cells = rng.permutation(len(answer))[:keep]
    puzzle[cells] = answer[cells]
    return puzzle, answer


def puzzles(regions, count, seed, kind="training", least=0.3, most=0.6, workers=1, one=True):
    """Return `count` puzzles with one answer each (count, cells), and their answers. A
    puzzle starts as a random answer and loses digits (`_dig`) until a share of its cells
    between `least` and `most`, drawn for each puzzle, has a clue: fewer clues than that
    are not tried, and a puzzle can keep more. The value 0 is a cell with no clue. `kind`
    is one of `KINDS`, and `workers` the number of processes.

    Without `one`, a puzzle has the digits of this share of the cells of the answer, at
    random, and it can have more answers than this one: no search counts them."""
    jobs = [
        (regions, seed, KINDS.index(kind), number, least, most, one) for number in range(count)
    ]
    if workers > 1 and count > 1:
        # A new process starts from a server with one thread: a fork of this process
        # could copy a lock that one of its threads holds.
        with multiprocessing.get_context("forkserver").Pool(workers) as pool:
            made = pool.map(_puzzle, jobs, chunksize=max(1, count // (8 * workers)))
    else:
        made = [_puzzle(job) for job in jobs]
    quiz, answers = zip(*made, strict=True)
    return np.stack(quiz), np.stack(answers)


def fits(grids, regions, clues=None):
    """Return for each grid (grids,) if it is an answer: each digit once in each row, in
    each column and in each region. With `clues`, the puzzle of each grid, also if the grid
    has each clue of its puzzle."""
    grids = np.asarray(grids)
    if clues is not None:
        clues = np.asarray(clues)
        return fits(grids, regions) & ((clues == 0) | (clues == grids)).all(axis=1)
    side = len(regions)
    square = grids.reshape(len(grids), side, side)
    whole = np.arange(1, side + 1)
    fine = (np.sort(square, axis=2) == whole).all(axis=(1, 2))
    fine &= (np.sort(square, axis=1) == whole[:, None]).all(axis=(1, 2))
    parts = grids[:, np.array(regions)]
    return fine & (np.sort(parts, axis=2) == whole).all(axis=(1, 2))


def rules(regions):
    """Return the sets of candidates of which an answer has exactly one, by the rules:
    those of each cell, and those of each digit in each row, column and region. A candidate
    has the number cell * side + digit. This is for a check of what a search found in the
    answers: no training reads it."""
    side = len(regions)
    cells = np.arange(side * side).reshape(side, side)
    found = [[cell * side + digit for digit in range(side)] for cell in range(side * side)]
    for unit in (*cells, *cells.T, *(np.array(sorted(region)) for region in regions)):
        found += [[int(cell) * side + digit for cell in unit] for digit in range(side)]
    return sorted(sorted(cause) for cause in found)
