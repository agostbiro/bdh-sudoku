"""The choice of a guess from the four causes of a candidate.

The search of `circuit.py` guesses the smallest digit of the first cell with 2 candidates,
or of the first open cell if no cell has 2. This module has a second rule of the guess for
the same search. It reads more of the state.

A **candidate** is a digit in a cell. A **cause** is a set of candidates of which the
answer has exactly one: the candidates of a cell, and the places of a digit in a row, in a
column and in a box. A candidate is in four causes: that of its cell, and three others. A
cause with exactly 2 candidates is a **pair**: if one of the two is wrong, the other one is
right.

A candidate that is alive, in a cell with 2 or more candidates, has one of four classes
(`CLASSES`):

- "both": its cell is a pair, and exactly one of its three other causes is a pair.
- "cell": its cell is a pair, and none of its three other causes is one.
- "place": each other candidate with a pair. Its cell has more than 2 candidates and one or
  more of its other causes are pairs, or its cell is a pair and two or three of its other
  causes are pairs.
- "open": no cause of the candidate is a pair.

The guess is the first candidate of the best class that a candidate of the state has: the
first in the order of the cells, and then of the digits. An **order** of the classes says
which class is the best: the four names, the best first. The four classes are chosen by
hand. The order can come from a count of the cost of a guess (`answers.choice_costs`). The
count reads puzzles and their answers, and no teacher: the rule function of the normal
search program.

`classes_of` and `choose` are the rule as a normal program, and `search.search` runs a
search with it. `wire` gives a circuit the neurons of the rule: `circuit.build` and
`circuit.rules` use it if they get an order of the classes. The search of the model is the
same, and so are its memory and its timing.

The neurons, in the order of the rounds after the candidates (`ROLES` has each group):

1. Counters. `two_up`, `three_up` and `four_up` count the candidates of a cell, and
   `two_places`, `three_places` and `four_places` the places of a digit in a row, a column
   or a box. The counter `k_up` is the number of the candidates less k - 1, or 0. A sum of
   three counters says if a cause is a pair, with no neuron of its own: two - 2 * three +
   four is 1 for exactly 2 candidates, and 0 for each other number.
2. Marks of a candidate: `in_open`, `no_pair`, `cell_pair` and `cell_only`. The class of a
   candidate is a sum of its marks (`MARKS`), again with no neuron of its own.
3. `absent[j]` is 1 if no candidate has one of the j + 1 best classes. The last one says
   that there is no guess: `can_branch` is 1 if it is 0.
4. `pick` is 1 for each candidate of the best class that a candidate has. `pick_over` takes
   away what `pick` has above 1 while the search is not at rest.
5. `cell_pick` says if a cell has a picked candidate, and `first_cell` (6.) is 1 for a
   cell with no picked candidate in a cell before it.
7. `branch` is 1 for the guess: the first picked candidate of the first cell that has one.

The number of a line is the number of rounds after a change of the candidates in which the
group has its last change. The search does not read `can_branch` before the round 5 after
the last change of the candidates, and `branch` not before the round 8 (`parts.Search`, with
the window of `circuit.py`). So a group that the search reads must have its last change by
then: `can_branch` is in the round 4 here, and `branch` in the round 7. While the search is
not at rest, the groups hold numbers of different rounds. `branch` is then still 0 or 1 for
each candidate. The neuron `decide` of the search needs this: with a `branch` of 2 it would
write a guess with no pulse of the search.

The measurements are in `experiments/guess_causes`.
"""

import itertools

import numpy as np

from bdh_sudoku.backtracking import circuit, parts

# The classes of a candidate. This order is the one that the count of the cost of a guess
# gives at 81 cells (`answers.choice_costs`, `experiments/guess_causes`).
CLASSES = ("both", "cell", "place", "open")

# The class of a candidate as a sum of its marks: the weight of each mark.
MARKS = {
    "both": {"cell_pair": 1, "cell_only": -2},
    "cell": {"cell_only": 1},
    "place": {"in_open": 1, "no_pair": -1, "cell_pair": -1, "cell_only": 1},
    "open": {"no_pair": 1},
}

# The role of each group of neurons of `wire`. A model with this rule has no group `pair`,
# `open`, `pick_pair` and `pick_open`.
ROLES = {
    "four_up": "Positive if a cell has 4 or more candidates.",
    "two_places": "Positive if a digit has 2 or more places in a row, a column or a box.",
    "three_places": "Positive if it has 3 or more places.",
    "four_places": "Positive if it has 4 or more places.",
    "in_open": "1 if the candidate is alive, in a cell with 2 or more candidates.",
    "no_pair": "1 if it is so, and no cause of the candidate has exactly 2 candidates.",
    "cell_pair": (
        "Positive if the candidate is alive and its cell has 2 candidates: 2 if none of its "
        "three other causes has 2 candidates, 1 if one of them has, 0 with more."
    ),
    "cell_only": "1 if `cell_pair` is 2.",
    "absent": "1 if no candidate has one of the best classes: the best, the 2 best, and so on.",
    "pick": "Positive for each candidate of the best class that a candidate has.",
    "pick_over": "What `pick` has above 1, while the search is not at rest.",
    "cell_pick": "Positive if a cell has a picked candidate.",
    "first_cell": "1 if no cell before this one has a picked candidate.",
    "branch": "1 for the next guess: the first picked candidate of the first cell with one.",
}
ROLES = {
    name: role
    for name, role in circuit.ROLES.items()
    if name not in ("pair", "open", "pick_pair", "pick_open")
} | ROLES


def checked(classes):
    """Return an order of the classes as a tuple: each name of `CLASSES` one time, the best
    class first. Another value is a `ValueError`."""
    classes = tuple(classes)
    if sorted(classes) != sorted(CLASSES):
        text = "An order of the classes of a guess has each of these names one time"
        raise ValueError(f"{text}: {', '.join(CLASSES)}.")
    return classes


def orders():
    """Return each order of the classes: 24 tuples."""
    return list(itertools.permutations(CLASSES))


def _unit_table(order):
    """Return the three units of each cell (cells, 3): its row, its column and its box, as
    lines of `circuit.units`."""
    side = order * order
    unit_cells = circuit.units(order)
    table = np.zeros((side * side, 3), dtype=np.int64)
    for kind in range(3):
        lines = np.arange(kind * side, (kind + 1) * side)
        table[unit_cells[lines], kind] = lines[:, None]
    return table


def class_table(alive, counts, pairs):
    """Return the class of each candidate: the place of its class in `CLASSES`, or -1 for a
    candidate with no class. The three tables have one form: `alive` is True for a candidate
    that is alive, `counts` is the number of the candidates of its cell, and `pairs` is the
    number of its three other causes that have exactly 2 candidates."""
    alive, counts, pairs = np.broadcast_arrays(np.asarray(alive, dtype=bool), counts, pairs)
    can, cell = alive & (counts >= 2), counts == 2
    result = np.full(alive.shape, -1, dtype=np.int64)
    result[can & ~cell & (pairs == 0)] = CLASSES.index("open")
    result[can & (cell | (pairs > 0))] = CLASSES.index("place")
    result[can & cell & (pairs == 0)] = CLASSES.index("cell")
    result[can & cell & (pairs == 1)] = CLASSES.index("both")
    return result


def classes_of(alive, order=3):
    """Return the class of each candidate of a state (cells, side): the place of its class
    in `CLASSES`, or -1 for a candidate with no class. `alive` (cells, side) is True for
    each candidate that is alive. It can have more axes in front, for more states."""
    alive = np.asarray(alive, dtype=bool)
    counts = alive.sum(axis=-1)[..., None]
    places = alive[..., circuit.units(order), :].sum(axis=-2)  # (units, digits)
    pairs = (places[..., _unit_table(order), :] == 2).sum(axis=-2)  # (cells, digits)
    return class_table(alive, counts, pairs)


def choose(alive, order=3, classes=CLASSES):
    """Return the guess of a state as a pair of a cell and a digit, both from 0: the first
    candidate of the best class that a candidate has. Return None if no candidate has a
    class: no cell has 2 or more candidates."""
    mine = classes_of(alive, order).ravel()
    side = order * order
    for name in checked(classes):
        found = np.flatnonzero(mine == CLASSES.index(name))
        if len(found):
            return int(found[0]) // side, int(found[0]) % side
    return None


def roles(alive, order=3, classes=CLASSES):
    """Return the output of each group of `wire` at a rest of the search, as a normal program:
    a dictionary from the name of a group to whole numbers in the form of the group. `alive`
    (cells, side) is True for each candidate that is alive. It can have more axes in front,
    for more states: each table then has them too."""
    classes = checked(classes)
    alive = np.asarray(alive, dtype=bool)
    counts = alive.sum(axis=-1)
    places = alive[..., circuit.units(order), :].sum(axis=-2)
    mine = classes_of(alive, order)
    here = {name: mine == CLASSES.index(name) for name in CLASSES}
    result = {}
    for least, word in enumerate(("two", "three", "four"), 2):
        result[f"{word}_up"] = np.maximum(counts - least + 1, 0)
        result[f"{word}_places"] = np.maximum(places - least + 1, 0)
    result |= {"in_open": mine >= 0, "no_pair": here["open"], "cell_only": here["cell"]}
    result["cell_pair"] = 2 * here["cell"] + here["both"]
    # `there[..., j]` says if a candidate has the class j of the order.
    there = np.stack([here[name].any(axis=(-2, -1)) for name in classes], axis=-1)
    result["absent"] = ~np.logical_or.accumulate(there, axis=-1)
    best = there & (np.cumsum(there, axis=-1) == 1)
    pick = np.zeros_like(alive)
    for place, name in enumerate(classes):
        pick |= here[name] & best[..., place, None, None]
    has = pick.any(axis=-1)
    first_cell = np.cumsum(has, axis=-1) - has == 0
    first_digit = pick & (np.cumsum(pick, axis=-1) == 1)
    result |= {"pick": pick, "pick_over": np.zeros_like(pick), "cell_pick": pick.sum(axis=-1)}
    result |= {"first_cell": first_cell, "branch": first_digit & (has & first_cell)[..., None]}
    result["can_branch"] = there.any(axis=-1, keepdims=True)
    return {name: np.asarray(table, dtype=np.int64) for name, table in result.items()}


def wire(c, cand, order, classes):
    """Give a circuit the neurons that choose the guess with an order of the classes, and
    return the groups `branch` and `can_branch`.

    `c` is a `parts.Circuit` or a `parts.Task`, and `cand` has its neurons (cells, side)
    that are 1 for each candidate that is alive. The text of the module has the rounds.
    """
    classes = checked(classes)
    g, one, plain = c.g, c.one, c.plain
    side = order * order
    cells = side * side
    unit_cells = circuit.units(order)
    member = np.zeros((3 * side, cells), dtype=np.int64)
    member[np.arange(3 * side)[:, None], unit_cells] = 1
    same_cell = np.eye(cells, dtype=np.int64)
    same_digit = np.eye(side, dtype=np.int64)
    # of_units[(cell, digit), (unit, digit)] is 1 if the cell is in the unit.
    of_units = np.kron(member.T, same_digit)

    # --- Round 1: the counters ---
    # A counter is the number of the candidates of its cause less a threshold, or 0.
    ups = [plain(name, cells) for name in ("two_up", "three_up", "four_up")]
    places = [plain(name, 3 * side, side) for name in ("two_places", "three_places", "four_places")]
    for least, (up, place) in enumerate(zip(ups, places, strict=True), 2):
        g.excite(up[:, None], cand)
        g.excite(up, one, 1 - least)
        g.excite_matrix(place, cand, of_units.T)
        g.excite(place, one, 1 - least)

    # --- Round 2: the marks of a candidate ---
    # For a cell with n candidates: `opened` is 1 if n is 2 or more, and `pair` is 1 if n is
    # exactly 2. Each is a sum of counters, and so is `pairs`, the number of the three other
    # causes of a candidate that have exactly 2 candidates. With `alive`, the candidate:
    #   in_open   = relu(alive + opened - 1)
    #   no_pair   = relu(alive + opened - 1 - pair - pairs)
    #   cell_pair = relu(2 * alive + 2 * pair - 2 - pairs)
    #   cell_only = relu(alive + pair - 1 - pairs)
    opened, pair, exact = (1, -1, 0), (1, -2, 1), (1, -2, 1)
    marks = {}
    forms = {
        "in_open": (1, opened, 0, -1),
        "no_pair": (1, tuple(a - b for a, b in zip(opened, pair, strict=True)), -1, -1),
        "cell_pair": (2, tuple(2 * weight for weight in pair), -1, -2),
        "cell_only": (1, pair, -1, -1),
    }
    for name, (alive, of_cell, of_pairs, threshold) in forms.items():
        mark = marks[name] = plain(name, cells, side)
        g.excite(mark, cand, alive)
        g.excite(mark, one, threshold)
        for up, place, weight, part in zip(ups, places, of_cell, exact, strict=True):
            if weight:
                g.excite(mark, up[:, None], weight)
            if of_pairs:
                g.excite_matrix(mark, place, of_pairs * part * of_units)

    def read(target, weights, factor=1):
        """Give `target` the sum of the marks of each candidate with these weights."""
        for name, weight in weights.items():
            if weight:
                g.excite(target, marks[name], factor * weight)

    def total(names, ranks=None):
        """Return the weights of the marks in the sum of some classes of a candidate. With
        `ranks`, each class counts with its rank."""
        weights = dict.fromkeys(marks, 0)
        for name in names:
            for mark, weight in MARKS[name].items():
                weights[mark] += weight * (1 if ranks is None else ranks[name])
        return weights

    # --- Round 3: is a class there? ---
    # `absent[j]` is 1 if no candidate has one of the j + 1 best classes. A class of a
    # candidate is 0 or 1, so the sum of the classes of all candidates is a whole number.
    absent = plain("absent", len(classes))
    g.excite(absent, one)
    for count in range(len(classes)):
        read(absent[count], total(classes[: count + 1]), -1)

    # --- Round 4: the candidates of the best class ---
    # A class has a rank: 4 for the best one, down to 1. A candidate of the rank r is
    # picked if no candidate has a class above it: if `absent` is 1 for the 4 - r best
    # classes. `absent` falls with the number of the classes, so the sum of its first three
    # neurons is 4 - r or more exactly then. For a candidate with no class the rank is 0.
    #   pick      = relu(absent[0] + absent[1] + absent[2] + rank - 3)
    #   pick_over = relu(absent[0] + absent[1] + absent[2] + rank - 4)
    # At a rest, `pick` is 0 or 1 and `pick_over` is 0. While the search is not at rest,
    # the classes are newer than `absent`, and `pick` can be up to 4: `pick` less
    # `pick_over` is still 0 or 1.
    ranks = {name: len(classes) - place for place, name in enumerate(classes)}
    pick = plain("pick", cells, side)
    over = plain("pick_over", cells, side)
    for neurons, threshold in ((pick, 1 - len(classes)), (over, -len(classes))):
        for count in range(len(classes) - 1):
            g.excite(neurons, absent[count])
        g.excite(neurons, one, threshold)
        read(neurons, total(classes, ranks))
    can_branch = plain("can_branch")
    g.excite(can_branch, one)
    g.excite(can_branch, absent[-1], -1)

    # --- Rounds 5 to 7: the first picked candidate ---
    cell_pick = plain("cell_pick", cells)
    g.excite(cell_pick[:, None], pick)
    g.excite(cell_pick[:, None], over, -1)
    first_cell = plain("first_cell", cells)
    g.excite(first_cell, one)
    g.excite_matrix(first_cell, cell_pick, -np.tri(cells, k=-1, dtype=np.int64))
    branch = plain("branch", cells, side)
    first_digit = np.kron(same_cell, parts.first_of(side))
    g.excite_matrix(branch, pick, first_digit)
    g.excite_matrix(branch, over, -first_digit)
    g.excite(branch, first_cell[:, None])
    g.excite(branch, one, -1)
    return branch, can_branch
