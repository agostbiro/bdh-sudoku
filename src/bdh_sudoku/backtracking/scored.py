"""The choice of a guess with a learned score of a candidate.

`choice.py` has four classes of candidates, chosen by hand, and `patterns.py` lets a count
make the classes. Here no class is given. A small net gives each candidate a **cost**: a
whole number that says how long the search is expected to be after this guess. The guess is
a candidate with a small cost. Gradient descent sets the weights of the net, from the costs
of searches (`learned.py`), and `wire` puts the net into the model as neurons.

A **candidate** is a digit in a cell. A **cause** is a set of candidates of which the answer
has exactly one: the candidates of a cell, and the places of a digit in a row, in a column
and in a box. A candidate is in four causes: that of its cell, and three others.

The net of a `Score` reads the number of the candidates of each of the four causes of a
candidate, in this form:

- A **counter** of a cause, for each k from 2 to the side: the number of the candidates of
  the cause less k - 1, or 0. The counters of a cause say its number exactly. They have no
  cap, and no weight that is learned.
- A **mark** of a candidate is a relu of a sum: the counters of its cell and the sums of
  the counters of its three other causes, each with a weight, and a bias. The three other
  causes share their weights. A candidate has a mark only if it is alive, in a cell with 2
  or more candidates.
- The **cost** of a candidate is a sum of its marks with weights.
- The **levels** are rising thresholds of the cost. The **class** of a candidate is the
  number of the levels that its cost is above: 0 is the best class. With no level, each
  candidate has the class 0, and the guess is the first candidate.

The guess is the first candidate of the best class that a candidate of the state has: the
first in the order of the cells, and then of the digits. Each weight is a whole number, and
no sum of the rule is above 2**52 in size (`Score.largest`): a score with larger numbers is
an error. So the model and a normal program get the same guess, also with a kernel that
counts with floats.

`classes_of` and `choose` are the rule as a normal program, and `Score.classes` gives it as
the classes of `patterns.py`, for the plain search `patterns.rule_search`. `wire` gives a
circuit the neurons of the rule. The neurons, in the order of the rounds after the
candidates (`ROLES` has each group):

1. The counters: `count_up` for the cells, `count_places` for the places of a digit in a
   row, a column or a box.
2. `in_open` is 1 for a candidate that is alive, in a cell with 2 or more candidates.
   `mark` has the marks of each candidate.
3. `level[j]` is positive if the candidate has a mark and its cost is not above the level j,
   and 0 if not. `no_open` is 1 if no candidate is in `in_open`: there is no guess.
4. `absent[j]` is 1 if no candidate has a cost that is not above the level j. `can_branch`
   is 1 if there is a guess.
5. The **bound** of a state is the first level that is not absent: the level of the best
   class that a candidate has. `pick` is positive for each candidate with a mark whose cost
   is not above the bound: the candidates of the best class. `pick_over` is what `pick` has
   above 1: `pick` less `pick_over` is 1 for a picked candidate, and 0 for each other one.
6. `cell_pick` is the number of the picked candidates of a cell, and `first_cell` (7.) is 1
   for a cell with no picked candidate in a cell before it.
8. `branch` is 1 for the guess: the first picked candidate of the first cell that has one.

The number of a line is the number of rounds after a change of the candidates in which the
group has its last change. `branch` has its last change one round later than with
`choice.wire`: the levels are neurons of their own. While the search is not at rest, the
groups hold numbers of different rounds. `branch` is then still 0 or 1 for each candidate.

A level has one neuron for each candidate, and one more. So a rule with many classes is a
model with many neurons: 81 cells have 729 candidates.
"""

import dataclasses

import numpy as np

from bdh_sudoku.backtracking import circuit, parts

# The role of each group of neurons of `wire`. A model with this rule has no group `two_up`,
# `three_up`, `pair`, `open`, `pick_pair` and `pick_open`.
ROLES = {
    "count_up": "For each k from 2: the number of the candidates of a cell less k - 1, or 0.",
    "count_places": (
        "For each k from 2: the number of the places of a digit in a row, a column or a box "
        "less k - 1, or 0."
    ),
    "in_open": "1 if the candidate is alive, in a cell with 2 or more candidates.",
    "mark": "The marks of a candidate: each one a relu of a sum of counters of its causes.",
    "level": (
        "For each level: the level plus 1 less the cost of the candidate, or 0. It is "
        "positive if the candidate has a mark and its cost is not above the level."
    ),
    "no_open": "1 if no candidate is alive in a cell with 2 or more candidates: no guess.",
    "absent": "For each level: 1 if no candidate has a cost that is not above the level.",
    "pick": (
        "The bound of the state plus 1 less the cost of the candidate, or 0: positive for "
        "each candidate of the best class that a candidate has."
    ),
    "pick_over": "What `pick` has above 1.",
    "cell_pick": "The number of the picked candidates of a cell.",
    "first_cell": "1 if no cell before this one has a picked candidate.",
    "branch": "1 for the next guess: the first picked candidate of the first cell with one.",
}
_OLD = ("two_up", "three_up", "pair", "open", "pick_pair", "pick_open")
ROLES = {name: role for name, role in circuit.ROLES.items() if name not in _OLD} | ROLES


_TABLES = ("marks", "bias", "out", "levels")
# The largest size of a sum of the rule of a score. Each sum of the program and of the
# neurons is then a whole number that 64 bits hold, and that a float with 53 bits holds too:
# a kernel that counts with floats gives the same guess.
LARGEST = 2**52


def _whole(name, table):
    """Return a table of a score as 64-bit whole numbers. A number that is no whole number,
    or one above `LARGEST` in size, is an error."""
    table = np.asarray(table)
    if not table.size:
        return table.astype(np.int64)
    numbers = table.ravel().tolist()
    whole = np.issubdtype(table.dtype, np.integer) or table.dtype == object
    if not whole or not all(type(one) is int for one in numbers):
        raise ValueError(f"The numbers `{name}` of a score are whole numbers.")
    if max(abs(one) for one in numbers) > LARGEST:
        raise ValueError(f"The numbers `{name}` of a score are too large.")
    return table.astype(np.int64)


def counters(counts, side):
    """Return the counters of causes with these numbers of candidates: a new last axis
    (side - 1,), for k from 2 to the side. The counter k is the number less k - 1, or 0."""
    counts = np.asarray(counts, dtype=np.int64)[..., None]
    return np.maximum(counts - np.arange(1, side), 0)


def inputs(cell, others, side):
    """Return what the marks of candidates read (..., 2 * (side - 1)): the counters of the
    cell, then the sums of the counters of the other causes. `cell` has the number of the
    candidates of the cell of each candidate, and `others` (..., causes) those of its other
    causes."""
    code = [counters(cell, side), counters(others, side).sum(axis=-2)]
    return np.concatenate(code, axis=-1)


@dataclasses.dataclass(frozen=True, eq=False)
class Score:
    """The weights of the score of a candidate for a Sudoku with the side `side`: whole
    numbers.

    `marks` (marks, 2 * (side - 1)) has the weights of each mark: first those of the counters
    of the cell, for k from 2 to the side, then those of the sums of the counters of the
    three other causes. `bias` (marks,) has the bias of each mark, `out` (marks,) the weight
    of each mark in the cost, and `levels` the rising thresholds of the cost.
    """

    side: int
    marks: np.ndarray
    bias: np.ndarray
    out: np.ndarray
    levels: np.ndarray

    def __post_init__(self):
        for name in _TABLES:
            object.__setattr__(self, name, _whole(name, getattr(self, name)))
        count = len(self.bias)
        fine = self.marks.shape == (count, 2 * (self.side - 1)) and self.out.shape == (count,)
        if not fine or self.bias.ndim != 1 or self.levels.ndim != 1:
            raise ValueError("The tables of a score do not have the forms of its marks.")
        if (self.levels[1:] <= self.levels[:-1]).any():
            raise ValueError("The levels of a score rise.")
        if self.largest() > LARGEST:
            raise ValueError("The numbers of a score are too large: a sum of its rule is.")

    @classmethod
    def of(cls, side, lists):
        """Return the score of the lists of `lists`. A score with no mark has an empty list
        of marks."""
        tables = {name: np.asarray(lists[name]) for name in _TABLES}
        if not tables["marks"].size:
            tables["marks"] = np.zeros((0, 2 * (side - 1)), dtype=np.int64)
        return cls(side, *tables.values())

    def largest(self):
        """Return a number that no sum of the rule is above in size, as a whole number of
        Python, which has no largest number: the sum of a mark with its gate, a cost, and a
        cost with a level or with the bound of a state."""
        steps = [self.side - k + 1 for k in range(2, self.side + 1)]
        most = steps + [3 * step for step in steps]
        mark, cost = 0, 0
        tables = zip(self.marks.tolist(), self.bias.tolist(), self.out.tolist(), strict=True)
        for weights, bias, out in tables:
            mine = sum(abs(weight) * high for weight, high in zip(weights, most, strict=True))
            mark = max(mark, mine + abs(bias))
            cost += abs(out) * (mine + abs(bias))
        level = max((abs(one) for one in self.levels.tolist()), default=0)
        return 2 * (self.side + 1) * (mark + 1) + 8 * (cost + level + 1)

    def lists(self):
        """Return the tables of the score as lists, for a text file."""
        return {name: getattr(self, name).tolist() for name in _TABLES}

    def counters(self, counts):
        """Return the counters of causes with these numbers of candidates (`counters`)."""
        return counters(counts, self.side)

    def costs(self, cell, others):
        """Return the cost of candidates. `cell` has the number of the candidates of the
        cell of each one, and `others` (..., 3) those of its three other causes."""
        marks = inputs(cell, others, self.side) @ self.marks.T + self.bias
        return np.maximum(marks, 0) @ self.out

    def classes_of(self, cell, others):
        """Return the class of candidates: the number of the levels that the cost of each
        one is above. The class 0 is the best one."""
        return (self.costs(cell, others)[..., None] > self.levels).sum(axis=-1)

    def bounds(self):
        """Return the levels, and one more number that no cost of a candidate is above: the
        bound of a state in which each level is absent. It is the largest cost of a
        candidate with a mark, or the last level if that is larger."""
        cell, *others = np.indices((self.side,) * 4).reshape(4, -1) + 1
        high = int(self.costs(cell[cell >= 2], np.stack(others, axis=-1)[cell >= 2]).max())
        last = [max(high, int(self.levels[-1]))] if len(self.levels) else [high]
        return np.concatenate([self.levels, last])

    def classes(self, form):
        """Return the rule as classes of the patterns of `form`, the best first, for
        `patterns.rule_search`: a `patterns.Form` with the side as its cap. A class that no
        pattern has is left out."""
        if form.cap != self.side or form.side != self.side or form.most != 3:
            raise ValueError("The form has the side as its cap, and three other causes.")
        names = form.names(fewer=True)
        table = np.ones((len(names), 4), dtype=np.int64)
        for row, name in zip(table, names, strict=True):
            cell, _, others = name.partition(":")
            row[0] = int(cell)
            if others:
                row[-len(others) :] = [int(sign) for sign in others]
        mine = self.classes_of(table[:, 0], table[:, 1:])
        groups = [[] for _ in range(len(self.levels) + 1)]
        for name, number in zip(names, mine.tolist(), strict=True):
            groups[number].append(name)
        return [group for group in groups if group]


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


def classes_of(alive, score, order=3):
    """Return the class of each candidate of a state (cells, side): 0 for the best class, or
    -1 for a candidate with no class. `alive` (cells, side) is True for each candidate that
    is alive. It can have more axes in front, for more states."""
    alive = np.asarray(alive, dtype=bool)
    counts = alive.sum(axis=-1)[..., None]
    places = alive[..., circuit.units(order), :].sum(axis=-2)  # (units, digits)
    others = np.moveaxis(places[..., _unit_table(order), :], -2, -1)  # (cells, digits, 3)
    mine = score.classes_of(np.broadcast_to(counts, alive.shape), others)
    return np.where(alive & (counts >= 2), mine, -1)


def choose(alive, score, order=3):
    """Return the guess of a state as a pair of a cell and a digit, both from 0: the first
    candidate of the best class that a candidate has. Return None if no candidate has a
    class: no cell has 2 or more candidates."""
    mine = classes_of(alive, score, order).ravel()
    if (mine < 0).all():
        return None
    side = order * order
    first = int(np.flatnonzero(mine == mine[mine >= 0].min())[0])
    return first // side, first % side


def _gates(score):
    """Return a number for each mark that is above each sum of counters with its weights."""
    least = np.arange(2, score.side + 1)
    most = np.concatenate([score.side - least + 1, 3 * (score.side - least + 1)])
    return 1 + np.maximum(score.marks, 0) @ most + np.maximum(score.bias, 0)


def roles(alive, score, order=3):
    """Return the output of each group of `wire` at a rest of the search, as a normal program:
    a dictionary from the name of a group to whole numbers in the form of the group. `alive`
    (cells, side) is True for each candidate that is alive. It can have more axes in front,
    for more states: each table then has them too."""
    alive = np.asarray(alive, dtype=bool)
    counts = alive.sum(axis=-1)
    places = alive[..., circuit.units(order), :].sum(axis=-2)
    mine = classes_of(alive, score, order)
    there = mine >= 0
    result = {"count_up": np.moveaxis(score.counters(counts), -1, -2)}
    result["count_places"] = np.moveaxis(score.counters(places), -1, -3)
    others = np.moveaxis(places[..., _unit_table(order), :], -2, -1)
    code = [
        np.broadcast_to(score.counters(counts)[..., None, :], (*alive.shape, order * order - 1)),
        score.counters(others).sum(axis=-2),
    ]
    marks = np.maximum(np.concatenate(code, axis=-1) @ score.marks.T + score.bias, 0)
    result["in_open"] = there
    result["mark"] = np.moveaxis(marks * there[..., None], -1, -3)
    # For a candidate with a mark, `level[j]` is the level j plus 1 less the cost, or 0.
    costs = marks @ score.out
    room = np.where(there[..., None], score.levels + 1 - costs[..., None], 0)
    result["level"] = np.maximum(np.moveaxis(room, -1, -3), 0)
    absent = ~(result["level"] > 0).any(axis=(-2, -1))
    none = ~there.any(axis=(-2, -1))[..., None]
    result |= {"no_open": none, "absent": absent}
    # The bound: the first level that is not absent. `pick` is the bound plus 1 less the
    # cost, or 0.
    bound = score.bounds()[absent.sum(axis=-1)]
    room = np.where(there, bound[..., None, None] + 1 - costs, 0)
    result |= {"pick": np.maximum(room, 0), "pick_over": np.maximum(room - 1, 0)}
    pick = room > 0
    has = pick.any(axis=-1)
    first_cell = np.cumsum(has, axis=-1) - has == 0
    first_digit = pick & (np.cumsum(pick, axis=-1) == 1)
    result["cell_pick"] = pick.sum(axis=-1)
    result |= {"first_cell": first_cell, "branch": first_digit & (has & first_cell)[..., None]}
    result["can_branch"] = ~none
    return {name: np.asarray(table, dtype=np.int64) for name, table in result.items()}


def wire(c, cand, order, score):
    """Give a circuit the neurons that choose the guess with a score, and return the groups
    `branch` and `can_branch`.

    `c` is a `parts.Circuit` or a `parts.Task`, and `cand` has its neurons (cells, side)
    that are 1 for each candidate that is alive. The text of the module has the rounds.
    """
    g, one, plain = c.g, c.one, c.plain
    side = order * order
    if score.side != side:
        raise ValueError(f"The score is for a Sudoku with the side {score.side}.")
    cells = side * side
    steps, count, levels = side - 1, len(score.bias), len(score.levels)
    unit_cells = circuit.units(order)
    member = np.zeros((3 * side, cells), dtype=np.int64)
    member[np.arange(3 * side)[:, None], unit_cells] = 1
    same_cell = np.eye(cells, dtype=np.int64)
    same_digit = np.eye(side, dtype=np.int64)
    # of_units[(cell, digit), (unit, digit)] is 1 if the cell is in the unit.
    of_units = np.kron(member.T, same_digit)

    # --- Round 1: the counters ---
    # The counter k of a cause is the number of its candidates less k - 1, or 0.
    ups = plain("count_up", steps, cells)
    places = plain("count_places", steps, 3 * side, side)
    for step in range(steps):
        g.excite(ups[step][:, None], cand)
        g.excite(ups[step], one, -1 - step)
        g.excite_matrix(places[step], cand, of_units.T)
        g.excite(places[step], one, -1 - step)

    # --- Round 2: the marks of a candidate ---
    # `opened` is 1 for a cell with 2 or more candidates: the first counter less the second
    # one. With `alive`, the candidate:
    #   in_open = relu(alive + opened - 1)
    #   mark    = relu(sum of the counters with the weights + bias + gate * (alive + opened - 2))
    # The gate of a mark is above each such sum: a candidate that is not in `in_open` has no
    # mark.
    in_open = plain("in_open", cells, side)
    g.excite(in_open, cand)
    g.excite(in_open, ups[0][:, None])
    if steps > 1:
        g.excite(in_open, ups[1][:, None], -1)
    g.excite(in_open, one, -1)
    marks = plain("mark", count, cells, side)
    gates = _gates(score)
    for number in range(count):
        mark, gate = marks[number], int(gates[number])
        weights = score.marks[number].copy()
        weights[0] += gate
        if steps > 1:
            weights[1] -= gate
        g.excite(mark, cand, gate)
        g.excite(mark, one, int(score.bias[number]) - 2 * gate)
        for step in range(steps):
            if weights[step]:
                g.excite(mark, ups[step][:, None], int(weights[step]))
            if weights[steps + step]:
                g.excite_matrix(mark, places[step], int(weights[steps + step]) * of_units)

    def threshold(neurons, top, rest):
        """neurons = relu(top * in_open - cost + rest - (top - 1)): with a mark, rest + 1
        less the cost. With no mark, the cost is 0, and the sum is 0 or less if `rest` is not
        above `top` - 1. An edge with the weight 0 is no edge."""
        for source, weight in ((in_open, top), (one, rest - (top - 1))):
            if weight:
                g.excite(neurons, source, weight)
        for mark, weight in zip(marks, score.out.tolist(), strict=True):
            if weight:
                g.excite(neurons, mark, -weight)

    # --- Round 3: the levels ---
    # A candidate with a mark is under the level j if its cost is not above it:
    #   level[j] = relu(top * in_open - cost + levels[j] - (top - 1))
    # `top` is the last level plus 1. With a mark, `level[j]` is levels[j] + 1 - cost, or 0:
    # 1 or more if the cost is not above the level.
    bounds = score.bounds()
    under = plain("level", levels, cells, side)
    for number in range(levels):
        threshold(under[number], int(bounds[levels - 1]) + 1, int(bounds[number]))

    # --- Rounds 3 and 4: is a class there? ---
    # `no_open` is 1 if no candidate has a mark, and `absent[j]` if no candidate is under
    # the level j. A candidate under a level is under each level after it: `absent` falls.
    no_open = plain("no_open")
    g.excite(no_open, one)
    g.excite(no_open, in_open, -1)
    absent = plain("absent", levels)
    for number in range(levels):
        g.excite(absent[number], one)
        g.excite(absent[number], under[number], -1)
    can_branch = plain("can_branch")
    g.excite(can_branch, one)
    g.excite(can_branch, no_open, -1)

    # --- Round 5: the candidates of the best class ---
    # The bound of the state is the first level that is not absent: the first level, plus
    # the step to the next level for each level that is absent. The last step goes to a
    # number that no cost is above (`Score.bounds`).
    #   pick      = relu(top * in_open - cost + bound - (top - 1))
    #   pick_over = the same sum less 1
    # `top` is the last bound plus 1. With a mark, `pick` is bound + 1 - cost, or 0: `pick`
    # less `pick_over` is 1 if the cost is not above the bound, and 0 if it is. While the
    # search is not at rest, the costs are newer than `absent`: the difference is still 0
    # or 1.
    pick = plain("pick", cells, side)
    pick_over = plain("pick_over", cells, side)
    for neurons, more in ((pick, 0), (pick_over, 1)):
        threshold(neurons, int(bounds[-1]) + 1, int(bounds[0]) - more)
        for number in range(levels):
            if bounds[number + 1] > bounds[number]:
                g.excite(neurons, absent[number], int(bounds[number + 1] - bounds[number]))

    # --- Rounds 6 to 8: the first picked candidate ---
    cell_pick = plain("cell_pick", cells)
    g.excite(cell_pick[:, None], pick)
    g.excite(cell_pick[:, None], pick_over, -1)
    first_cell = plain("first_cell", cells)
    g.excite(first_cell, one)
    g.excite_matrix(first_cell, cell_pick, -np.tri(cells, k=-1, dtype=np.int64))
    branch = plain("branch", cells, side)
    first_digit = np.kron(same_cell, parts.first_of(side))
    g.excite_matrix(branch, pick, first_digit)
    g.excite_matrix(branch, pick_over, -first_digit)
    g.excite(branch, first_cell[:, None])
    g.excite(branch, one, -1)
    return branch, can_branch
