"""The choice of a guess with a score that reads the graph of the causes.

`scored.py` has a score of a candidate from a small net. A person chose what that net reads:
the number of the candidates of the cell of a candidate, and those of its three other causes,
with weights for the cell and other weights for the three. Here the layout of the net comes
from the causes alone, with a rule that knows no cell, no row and no box.

A **candidate** is a digit in a cell. A **cause** is a set of candidates of which the answer
has exactly one (`answers.causes` finds the causes from answers). The **graph** of the causes
has each candidate and each cause, and joins a cause with its candidates.

- The **kind** of a cause (`kinds_of`). Two causes are of one kind if the graph looks the
  same from both: no number of shared candidates with the causes of each kind tells them
  apart. The causes of one kind share their weights. For the causes of Sudoku the rule finds
  three kinds: the cells, the places of a digit in a row or in a column, and the places of
  a digit in a box. Rows and columns are one kind, because the graph is the same with rows
  and columns exchanged.
- A **counter** of a cause, for each k from 2: the number of the candidates of the cause
  less k - 1, or 0. The counters of a cause with one candidate or more say its number
  exactly. A cause with no candidate has the counters of a cause with one: each is 0.
- A candidate is **open** if it is alive and each of its causes has 2 or more candidates:
  it can be a guess. At a rest of the search of Sudoku these are the candidates of the cells
  with 2 or more candidates.
- What a candidate **reads**: for each kind, the sum of the counters of its causes of this
  kind.
- What a candidate **sends**: some numbers, each a relu of a sum of what it reads, with
  weights and a bias. A candidate that is not open sends 0.
- What a cause **relays**: the sum of what its candidates send.
- What a candidate **hears**: for each kind, the sum of what its causes of this kind relay.
  So a candidate hears of the causes of the other candidates of its own causes: one step
  further in the graph than it reads.
- A **mark** of a candidate is a relu of a sum of what it reads and what it hears, with
  weights and a bias. A candidate that is not open has no mark.
- The **cost** of a candidate is a sum of its marks with weights. The **levels** are rising
  thresholds of the cost, and the **class** of a candidate is the number of the levels that
  its cost is above: 0 is the best class.

The guess is the first open candidate of the best class that an open candidate has, in the
order of the candidates. A `Score` has the weights: whole numbers. No sum of the rule is
above 2**52 in size, so the model and a normal program get the same guess, also with a kernel
that counts with floats. Two sums of `wire` are not in this bound: those of `no_open` and of
`absent`, which are 1 less a sum of numbers that are 0 or more. Such a sum is 1 if each
number is 0, and 0 or less if not, also with floats that are not exact. A score with no
number to send is a net of one round: its marks read only.

`Rule` is the rule as a normal program. `wire` gives a circuit the neurons of the rule. The
neurons, in the order of the rounds after the candidates (`ROLES` has each group):

1. `count_cause` has the counters of each cause.
2. `in_open` is 1 for an open candidate. `sent` has what each candidate sends.
3. `relay` has what each cause relays. `big_open` is `BIG` times `in_open`.
4. `mark` has the marks of each candidate.
5. `level[j]` is positive if the candidate has a mark and its cost is not above the level j.
6. `absent[j]` is 1 if no candidate has a cost that is not above the level j.
7. `big_absent[j]` is `BIG` times `absent[j]`.
8. `pick` is positive for each open candidate whose cost is not above the bound of the
   state: the first level that is not absent. `pick_over` is what `pick` has above 1.
9. `cell_pick` is the number of the picked candidates of a cell, and `first_cell` (10.) is 1
   for a cell with no picked candidate in a cell before it.
11. `branch` is 1 for the guess: the first picked candidate of the first cell that has one.

`no_open` (3.) and `can_branch` (4.) say if there is a guess. The number of a line is the
number of rounds after a change of the candidates in which the group has its last change.
`branch` has its last change 3 rounds later than with `scored.wire`, so the search of this
model waits 3 rounds longer for a rest (`MORE`).

A weight of an edge of the C kernel has 32 bits. A cost is a larger number, so a threshold
of a cost is two edges: one from a neuron that is 1, and one from a neuron that is `BIG`
(`big_one`, `big_open` and `big_absent`).

The neurons do not depend on the score. A `Form` has the numbers of the sent numbers, of
the marks and of the levels, and `wire` with a form makes these neurons for each score: a
model can have them before a training. Seven groups of them are **blocks** (`BLOCKS`): a
block gets each of its input weights from a rule, as a table (`tables`). Three blocks have
the graph of the causes in their weights (`count_cause`, `in_open`, `relay`), and four
have the weights of the score (`sent`, `mark`, `level`, `pick`). Each other edge of `wire`
is the same for each rule: the neurons that are `BIG` times another one, `no_open`,
`absent`, `can_branch`, and the neurons that choose the first picked candidate. So a
training that gives a rule gives a model with a form its weights, and no neuron:
`trained.wire` puts the tables of a rule in the place of those of another rule.
"""

import dataclasses

import numpy as np

from bdh_sudoku.backtracking import circuit, parts
from bdh_sudoku.backtracking.graph import Sparse

# The role of each group of neurons of `wire`. A model with this rule has no group `two_up`,
# `three_up`, `pair`, `open`, `pick_pair` and `pick_open`.
ROLES = {
    "count_cause": "For each k from 2: the number of the candidates of a cause less k - 1, or 0.",
    "in_open": "1 if the candidate is alive and each of its causes has 2 or more candidates.",
    "big_one": "The number `BIG`, for the thresholds that do not fit into one edge.",
    "big_open": "`BIG` times `in_open`.",
    "sent": "What a candidate sends: each number a relu of a sum of counters of its causes.",
    "relay": "What a cause relays: for each number, the sum of what its candidates send.",
    "mark": (
        "The marks of a candidate: each one a relu of a sum of counters of its causes and of "
        "what its causes relay."
    ),
    "level": (
        "For each level: the level plus 1 less the cost of the candidate, or 0. It is "
        "positive if the candidate has a mark and its cost is not above the level."
    ),
    "no_open": "1 if no candidate is open: there is no guess.",
    "absent": "For each level: 1 if no candidate has a cost that is not above the level.",
    "big_absent": "`BIG` times `absent`.",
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

# The blocks of the net: the groups of neurons that get their input weights from a rule
# (`tables`), and the groups that they read. The neuron that is 1 is one more source of each
# block, after these: `one` of a circuit, and `on` of a task of a circuit for some tasks.
BLOCKS = {
    "count_cause": (("count_cause",), ("cand",)),
    "in_open": (("in_open",), ("cand", "count_cause")),
    "sent": (("sent",), ("count_cause", "cand", "big_one")),
    "relay": (("relay",), ("sent",)),
    "mark": (("mark",), ("count_cause", "relay", "cand", "big_one")),
    "level": (("level",), ("mark", "in_open", "big_open", "big_one")),
    "pick": (
        ("pick", "pick_over"),
        ("mark", "in_open", "big_open", "absent", "big_absent", "big_one"),
    ),
}

_TABLES = ("send", "send_bias", "marks", "bias", "out", "levels")
# The largest size of a sum of the rule of a score (`scored.LARGEST`).
LARGEST = 2**52
# A weight of an edge fits into 32 bits.
EDGE = 2**31 - 1
# A threshold above `EDGE` is two edges: one of them from a neuron that is `BIG`.
BIG = 2**20
# The rounds that the search of a model with this rule waits longer for a rest than
# `circuit.WINDOW`: `branch` has its last change in the round 11 after a change of the
# candidates, and the search reads it 3 rounds after the window.
MORE = 3


def kinds_of(member):
    """Return the kind of each cause (causes,): whole numbers from 0.

    `member` (causes, candidates) is 1 where a cause has a candidate. Two causes start with
    one kind if they have the same number of candidates. A turn then gives each cause a
    sign: its kind, and for each cause that shares a candidate with it, the number of the
    shared candidates and the kind of that cause. Causes with the same sign are of one kind.
    The turns end when no turn makes more kinds. This is the colour refinement of a graph: it
    reads the causes only, and it knows no cell, no row and no box. The kinds are in the
    order of their signs, so the same causes in another order get the same kinds.
    """
    member = np.asarray(member, dtype=np.int64)
    shared = member @ member.T
    np.fill_diagonal(shared, 0)
    sizes = member.sum(axis=1)
    kind = np.unique(sizes, return_inverse=True)[1].reshape(-1)
    while True:
        signs = []
        for cause in range(len(member)):
            near = np.flatnonzero(shared[cause])
            pairs = zip(shared[cause, near].tolist(), kind[near].tolist(), strict=True)
            signs.append((int(kind[cause]), tuple(sorted(pairs))))
        names = {sign: place for place, sign in enumerate(sorted(set(signs)))}
        new = np.array([names[sign] for sign in signs], dtype=np.int64)
        if len(names) == len(set(kind.tolist())):
            return new
        kind = new


def cell_kinds(found, width):
    """Return two kinds of causes that are chosen by hand, for a control: 0 for a cause
    whose candidates are the digits of one cell, and 1 for each other cause. `width` is the
    number of the candidates of a cell. The net of `scored.py` has this layout: weights for
    the cell of a candidate, and other weights for its three other causes together."""
    return [int(len({int(one) // width for one in cause}) > 1) for cause in found]


def _given(kind, count):
    """Return kinds that are given by hand as numbers (causes,). The kinds are the whole
    numbers from 0 to the largest one, and each of them is the kind of a cause."""
    given = list(kind)
    numbers = [int(one) for one in given]
    names = sorted(set(numbers))
    if len(numbers) != count or names != list(range(len(names))) or numbers != given:
        raise ValueError("The kinds of a graph are whole numbers from 0, one for each cause.")
    return np.array(numbers, dtype=np.int64)


class Graph:
    """The graph of the causes of a task with `size` candidates.

    `member` (causes, candidates) is 1 where a cause has a candidate. `kind` has the kind of
    each cause (`kinds_of`) and `kinds` their number. `most` is the number of the candidates
    of the largest cause, and `steps` the number of the counters of a cause: `most` - 1.
    `slots[kind]` is the most causes of a kind that one candidate has, and `causes_of` the
    number of the causes of each candidate. With `kind`, the kinds are these numbers, given
    by hand, and not those of `kinds_of`: a control.
    """

    def __init__(self, found, size, kind=None):
        found = [[int(one) for one in cause] for cause in found]
        if not found or not all(found):
            raise ValueError("A graph has one cause or more, and each cause has a candidate.")
        for cause in found:
            if len(set(cause)) != len(cause) or not all(0 <= one < size for one in cause):
                raise ValueError("A cause has each of its candidates one time.")
        self.size, self.found = int(size), found
        count = len(found)
        self.member = np.zeros((count, self.size), dtype=np.int64)
        for number, cause in enumerate(found):
            self.member[number, cause] = 1
        self.kind = kinds_of(self.member) if kind is None else _given(kind, count)
        self.kinds = int(self.kind.max()) + 1
        self.most = int(self.member.sum(axis=1).max())
        self.steps = self.most - 1
        if self.steps < 1:
            raise ValueError("A cause of a graph has 2 or more candidates.")
        # of_kind[kind] (causes, candidates): the table `member` for the causes of a kind.
        self.of_kind = [self.member * (self.kind == one)[:, None] for one in range(self.kinds)]
        self.slots = np.array([int(one.sum(axis=0).max()) for one in self.of_kind])
        self.causes_of = self.member.sum(axis=0)
        # The candidates of each cause, and the causes of each kind of each candidate, as
        # tables of numbers. A place with nothing has a number after the last one.
        self._causes = np.full((count, self.most), self.size, dtype=np.int64)
        for number, cause in enumerate(found):
            self._causes[number, : len(cause)] = cause
        self._mine = []
        for kind in range(self.kinds):
            table = np.full((self.size, int(self.slots[kind])), count, dtype=np.int64)
            for candidate in range(self.size):
                mine = np.flatnonzero(self.of_kind[kind][:, candidate])
                table[candidate, : len(mine)] = mine
            self._mine.append(table)
        self._all = np.concatenate(self._mine, axis=1)
        self._least = np.arange(1, self.most, dtype=np.float64)

    def counts(self, flat):
        """Return the number of the candidates of each cause of one state (causes,)."""
        return np.append(flat, False)[self._causes].sum(axis=1)

    def open(self, flat, counts):
        """Return which candidates of one state are open (candidates,)."""
        return flat & np.append(counts >= 2, True)[self._all].all(axis=1)

    def by_kind(self, table, rows=None):
        """Sum a table of the causes (causes, n) over the causes of each kind of each
        candidate: (candidates, kinds * n). With `rows`, for these candidates only."""
        table = np.concatenate([table, np.zeros((1, table.shape[1]), dtype=table.dtype)])
        tables = self._mine if rows is None else [mine[rows] for mine in self._mine]
        return np.concatenate([table[mine].sum(axis=1) for mine in tables], axis=1)

    def reads(self, counts, rows=None):
        """Return what each candidate of one state reads (candidates, kinds * steps), as
        floats that are whole numbers. With `rows`, for these candidates only."""
        return self.by_kind(np.maximum(counts[:, None] - self._least, 0), rows)

    def relays(self, sent):
        """Return what each cause relays (causes, n) of what the candidates send
        (candidates, n)."""
        sent = np.concatenate([sent, np.zeros((1, sent.shape[1]), dtype=sent.dtype)])
        return sent[self._causes].sum(axis=1)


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


@dataclasses.dataclass(frozen=True, eq=False)
class Score:
    """The weights of a score for a graph with `kinds` kinds of causes and `steps` counters
    of a cause: whole numbers.

    `send` (sends, kinds * steps) has the weights of each number that a candidate sends: for
    each kind, those of the sums of the counters, for k from 2. `send_bias` (sends,) has
    their biases. `marks` (marks, kinds * steps + kinds * sends) has the weights of each
    mark: first those of what the candidate reads, then for each kind those of what it
    hears. `bias` (marks,) has the bias of each mark, `out` (marks,) the weight of each mark
    in the cost, and `levels` the rising thresholds of the cost.
    """

    kinds: int
    steps: int
    send: np.ndarray
    send_bias: np.ndarray
    marks: np.ndarray
    bias: np.ndarray
    out: np.ndarray
    levels: np.ndarray

    def __post_init__(self):
        for name in _TABLES:
            object.__setattr__(self, name, _whole(name, getattr(self, name)))
        reads, sends, count = self.kinds * self.steps, len(self.send_bias), len(self.bias)
        fine = self.send.shape == (sends, reads) and self.out.shape == (count,)
        fine = fine and self.marks.shape == (count, reads + self.kinds * sends)
        if not fine or self.bias.ndim != 1 or self.levels.ndim != 1 or self.send_bias.ndim != 1:
            raise ValueError("The tables of a score do not have the forms of its marks.")
        if (self.levels[1:] <= self.levels[:-1]).any():
            raise ValueError("The levels of a score rise.")

    @classmethod
    def of(cls, kinds, steps, lists):
        """Return the score of the lists of `lists`. A score with nothing to send, or with
        no mark, has empty lists."""
        tables = {name: np.asarray(lists[name]) for name in _TABLES}
        reads = kinds * steps
        if not tables["send"].size:
            tables["send"] = np.zeros((0, reads), dtype=np.int64)
        if not tables["marks"].size:
            width = reads + kinds * len(tables["send_bias"])
            tables["marks"] = np.zeros((0, width), dtype=np.int64)
        return cls(kinds, steps, *tables.values())

    def lists(self):
        """Return the tables of the score as lists, for a text file."""
        return {name: getattr(self, name).tolist() for name in _TABLES}


@dataclasses.dataclass(frozen=True)
class Form:
    """The numbers of the neurons of the net that a score gives: those of the numbers that a
    candidate sends, of the marks of a candidate, and of the levels. A model with a form
    has these neurons for each score. A score with fewer of them leaves neurons of `sent`,
    `mark` and `level` with no weight (`tables`), and a score with more does not fit the
    form (`holds`)."""

    sends: int
    marks: int
    levels: int

    def __post_init__(self):
        for name in ("sends", "marks", "levels"):
            number = getattr(self, name)
            if type(number) is not int or number < 0:
                raise ValueError(f"The number `{name}` of a form is a whole number, 0 or more.")

    @classmethod
    def of(cls, score):
        """Return the form of a score: it has no neuron more than the score needs."""
        return cls(len(score.send_bias), len(score.bias), len(score.levels))

    def holds(self, score):
        """Return if a model with this form has the neurons of a score."""
        mine = Form.of(score)
        fine = mine.sends <= self.sends and mine.marks <= self.marks
        return fine and mine.levels <= self.levels


def form_of(groups):
    """Return the form of the net of a model from its groups: a dictionary from the short
    name of a group to its neurons. Return None if the model has no such net."""
    names = ("sent", "mark", "level")
    if any(name not in groups for name in (*names, "count_cause", "relay", "pick_over")):
        return None
    return Form(*(int(np.shape(groups[name])[0]) for name in names))


def sizes_of(graph, form):
    """Return the number of the neurons of each group of the blocks of the net (`BLOCKS`),
    for a graph and a form: a dictionary from the name of a group to its number."""
    size, causes = graph.size, len(graph.member)
    sizes = {"cand": size, "count_cause": graph.steps * causes, "in_open": size}
    sizes |= {"big_one": 1, "big_open": size, "sent": form.sends * size}
    sizes |= {"relay": form.sends * causes, "mark": form.marks * size}
    sizes |= {"level": form.levels * size, "absent": form.levels, "big_absent": form.levels}
    return sizes | {"pick": size, "pick_over": size, "one": 1}


def _most(weights, slots, most):
    """Return two whole numbers of Python for a sum of what a candidate reads, with the
    weights (kinds * steps,): a number that the sum is not above, and one that no part of
    the sum is above in size. A candidate has `slots[kind]` causes of a kind at most, and a
    cause has 0 to `most` candidates."""
    steps = most - 1
    high, size = 0, 0
    for kind, count in enumerate(slots):
        mine = weights[kind * steps : (kind + 1) * steps]
        sums = [
            sum(weight * max(number - step, 0) for step, weight in enumerate(mine, start=1))
            for number in range(most + 1)
        ]
        high += count * max(sums)
        size += count * sum(abs(weight) * (most - step) for step, weight in enumerate(mine, 1))
    return high, size


def heard_high(sent_high, slots, most):
    """Return a number that what a candidate hears is not above, for each kind and each sent
    number: a list in the order of the weights of a mark. `sent_high` has a number that each
    sent number is not above."""
    return [count * most * high for count in slots for high in sent_high]


def mark_most(weights, bias, reads, slots, most, heard):
    """Return two whole numbers of Python for the sum of a mark with these weights and this
    bias: a number that the sum is not above, and one that no part of the sum is above in
    size. `heard` is the list of `heard_high`."""
    high, size = _most(weights[:reads], slots, most)
    pairs = list(zip(weights[reads:], heard, strict=True))
    high += sum(max(mine, 0) * top for mine, top in pairs) + max(bias, 0)
    size += sum(abs(mine) * top for mine, top in pairs) + abs(bias)
    return high, size


class Rule:
    """A score for a graph, as a normal program: the cost and the class of each candidate
    of a state, and the guess.

    `bounds` has the levels, and one more number that no cost is above. `send_gates` and
    `mark_gates` have a number for each sent number and for each mark that is above each of
    its sums. A score whose tables do not fit the graph is a `ValueError`, and so is one
    with a sum above `LARGEST`, or with a weight of an edge above `EDGE`. The sums are
    those of the rule and of the neurons of `wire`: a cell of the model has `Graph.most`
    candidates at most, and the neurons of a cell add what `pick` and `pick_over` have for
    each of them.
    """

    def __init__(self, graph, score):
        if (score.kinds, score.steps) != (graph.kinds, graph.steps):
            raise ValueError("The score is for a graph with other kinds or other counters.")
        self.graph, self.score = graph, score
        slots, most = [int(one) for one in graph.slots], graph.most
        reads, sends = graph.kinds * graph.steps, len(score.send_bias)
        send, send_bias = score.send.tolist(), score.send_bias.tolist()
        marks, bias, out = score.marks.tolist(), score.bias.tolist(), score.out.tolist()
        # The number of the edges of a gate, times the largest number of its source: the
        # candidate, the two first counters of each cause, and the neuron that is 1.
        wait = 2 + int(graph.causes_of.max()) * (2 * most - 2)
        sent_high, sizes = [], []
        for weights, one in zip(send, send_bias, strict=True):
            high, size = _most(weights, slots, most)
            sent_high.append(high + max(one, 0))
            sizes.append(size + abs(one) + (sent_high[-1] + 1) * wait)
        heard = heard_high(sent_high, slots, most)
        mark_high, cost = [], 0
        for weights, one, weight in zip(marks, bias, out, strict=True):
            high, size = mark_most(weights, one, reads, slots, most, heard)
            mark_high.append(high)
            sizes.append(size + (high + 1) * wait)
            cost += abs(weight) * high
        level = max((abs(one) for one in score.levels.tolist()), default=0)
        last = max([cost, *score.levels.tolist()[-1:]])
        # `pick` and `pick_over` of a candidate are not above the last bound plus 1 plus the
        # size of a cost, and `cell_pick` and `branch` add those of the candidates of a cell.
        picks = 2 * most * (last + 1 + cost) + 2
        self.largest = max([8 * (cost + level + 1), picks, BIG, *sizes])
        if self.largest > LARGEST:
            raise ValueError("The numbers of a score are too large: a sum of its rule is.")
        self.send_gates = [high + 1 for high in sent_high]
        self.mark_gates = [high + 1 for high in mark_high]
        edges = [abs(one) for one in out]
        for gate, weights in [*zip(self.send_gates, send), *zip(self.mark_gates, marks)]:
            edges.append(gate + max((abs(one) for one in weights), default=0))
        # A weight of `_heavy` is two edges, and the second one has the weight divided by
        # `BIG`: the bias of a gated neuron with its gate. A threshold of a cost is such a
        # weight too. It is below 2**51 in size, because the sums are not above `LARGEST`.
        causes = int(graph.causes_of.max())
        pairs = [*zip(send_bias, self.send_gates), *zip(bias, self.mark_gates)]
        heavy = [abs(one) + gate * (1 + causes) for one, gate in pairs]
        if max(edges, default=0) > EDGE or max(heavy, default=0) // BIG > EDGE:
            raise ValueError("The numbers of a score are too large: a weight of an edge is.")
        self.bounds = np.concatenate([score.levels, np.array([last], dtype=np.int64)])
        # The tables as floats: each sum is a whole number below 2**53, so a float has it
        # exactly, and a product of matrices with floats is fast.
        self._send, self._send_bias = score.send.T.astype(float), score.send_bias.astype(float)
        self._marks, self._bias = score.marks.T.astype(float), score.bias.astype(float)
        self._out, self._sends = score.out.astype(float), sends

    def costs(self, flat):
        """Return the cost of each candidate of one state (candidates,) as whole numbers,
        and which candidates are open. A candidate that is not open has the cost 0."""
        graph = self.graph
        flat = np.asarray(flat, dtype=bool)
        counts = graph.counts(flat)
        can = graph.open(flat, counts)
        # Only an open candidate sends, and only an open candidate has marks.
        rows = np.flatnonzero(can)
        code = graph.reads(counts, rows)
        if self._sends:
            sent = np.zeros((graph.size, self._sends))
            sent[rows] = np.maximum(code @ self._send + self._send_bias, 0)
            code = np.concatenate([code, graph.by_kind(graph.relays(sent), rows)], axis=1)
        cost = np.zeros(graph.size, dtype=np.int64)
        marks = np.maximum(code @ self._marks + self._bias, 0)
        cost[rows] = np.rint(marks @ self._out).astype(np.int64)
        return cost, can

    def classes_of(self, flat):
        """Return the class of each candidate of one state (candidates,): the number of the
        levels that its cost is above, or -1 for a candidate that is not open."""
        cost, can = self.costs(flat)
        mine = np.searchsorted(self.score.levels, cost, side="left")
        return np.where(can, mine, -1)

    def choose(self, flat):
        """Return the guess of one state: the first open candidate of the best class that
        an open candidate has. Return None if no candidate is open."""
        mine = self.classes_of(flat)
        can = np.flatnonzero(mine >= 0)
        if not len(can):
            return None
        return int(can[np.argmin(mine[can])])

    def roles(self, alive, width, form=None):
        """Return the output of each group of `wire` at a rest of the search, as a normal
        program: a dictionary from the name of a group to whole numbers in the form of the
        group. `alive` (candidates,) is True for each candidate that is alive, and `width`
        is the number of the candidates of a cell. With `form`, the groups have the
        neurons of this form: a neuron that the score does not use is 0. For `absent` it
        is 1, because no candidate is under a level that is not there, and for `big_absent`
        it is `BIG`."""
        graph, score = self.graph, self.score
        flat = np.asarray(alive, dtype=bool).reshape(-1)
        counts = graph.counts(flat)
        can = graph.open(flat, counts)
        code = graph.reads(counts)
        result = {"count_cause": np.maximum(counts[None, :] - graph._least[:, None], 0)}
        result |= {"in_open": can, "big_one": BIG, "big_open": BIG * can}
        sent = np.maximum(code @ self._send + self._send_bias, 0) * can[:, None]
        relay = graph.relays(sent)
        code = np.concatenate([code, graph.by_kind(relay)], axis=1)
        marks = np.maximum(code @ self._marks + self._bias, 0) * can[:, None]
        result |= {"sent": sent.T, "relay": relay.T, "mark": marks.T}
        # For a candidate with a mark, `level[j]` is the level j plus 1 less the cost, or 0.
        costs = np.rint(marks @ self._out).astype(np.int64)
        room = np.where(can[None, :], score.levels[:, None] + 1 - costs[None, :], 0)
        result["level"] = np.maximum(room, 0)
        absent = ~(result["level"] > 0).any(axis=1)
        none = not can.any()
        result |= {"no_open": none, "absent": absent, "big_absent": BIG * absent}
        # The bound: the first level that is not absent. `pick` is the bound plus 1 less
        # the cost, or 0.
        bound = int(self.bounds[int(absent.sum())])
        room = np.where(can, bound + 1 - costs, 0).reshape(-1, width)
        result |= {"pick": np.maximum(room, 0), "pick_over": np.maximum(room - 1, 0)}
        pick = room > 0
        has = pick.any(axis=1)
        first_cell = np.cumsum(has) - has == 0
        first = pick & (np.cumsum(pick, axis=1) == 1)
        result["cell_pick"] = pick.sum(axis=1)
        result |= {"first_cell": first_cell, "branch": first & (has & first_cell)[:, None]}
        result["can_branch"] = not none
        result = {name: np.asarray(table, dtype=np.int64) for name, table in result.items()}
        if form is not None:
            if not form.holds(score):
                raise ValueError("The form has too few neurons for the score.")
            lines = {"sent": form.sends, "relay": form.sends, "mark": form.marks}
            lines |= {"level": form.levels, "absent": form.levels, "big_absent": form.levels}
            fill = {"absent": 1, "big_absent": BIG}
            for name, count in lines.items():
                table = result[name]
                more = np.full((count - len(table), *table.shape[1:]), fill.get(name, 0))
                result[name] = np.concatenate([table, more.astype(np.int64)])
        return result


def flat(graph):
    """Return the rule of a score with no weight for a graph: each open candidate has the
    cost 0, and the guess is the first open candidate. A model with a form has this rule
    before a training."""
    return Rule(graph, Score.of(graph.kinds, graph.steps, {name: [] for name in _TABLES}))


class _Entries:
    """The weights of one block, as they are added: the first column of each source."""

    def __init__(self, name, sizes):
        targets, sources = BLOCKS[name]
        self.start, self.shape = {}, [sum(sizes[target] for target in targets), 0]
        for source in (*sources, "one"):
            self.start[source] = self.shape[1]
            self.shape[1] += sizes[source]
        self.parts = ([], [], [])

    def add(self, rows, source, columns, weights):
        """Add `weights` to the weights of the neurons `rows` from the neurons `columns`
        of the group `source`. The three arrays broadcast together."""
        columns = np.asarray(columns, dtype=np.int64) + self.start[source]
        arrays = np.broadcast_arrays(rows, columns, np.asarray(weights, dtype=np.int64))
        for part, array in zip(self.parts, arrays, strict=True):
            part.append(np.ravel(array).astype(np.int64))

    def heavy(self, rows, small, large, columns, weights):
        """Add `weights` times the neurons `columns` of the group `small` to the input of
        the neurons `rows`. The neurons of `large` are `BIG` times those of `small`: a
        weight above 32 bits is two edges. Both have the sign of the weight, so no part
        of the sum is above it in size."""
        weights = np.asarray(weights, dtype=np.int64)
        high = np.abs(weights) // BIG * np.sign(weights)
        self.add(rows, small, columns, weights - high * BIG)
        self.add(rows, large, columns, high)

    def table(self):
        return Sparse.of(self.shape, *self.parts)


def tables(rule, form=None):
    """Return the weights of each block of `BLOCKS` for a rule: a dictionary from the name
    of a block to a table (`graph.Sparse`). A row is a neuron of the block, in the order of
    its groups, and a column is a neuron of its sources, in their order, with the neuron
    that is 1 as the last one. A weight that is not 0 is one edge of the model. With
    `form`, the tables are for a model with the neurons of this form. A neuron of `sent`,
    `mark` or `level` that the score does not use has no weight. The block `relay` has the
    weights of the graph for each number of the form: the neuron of a number that the score
    does not send sums outputs that are 0. A form that does not hold the score is a
    `ValueError`."""
    graph, score = rule.graph, rule.score
    form = Form.of(score) if form is None else form
    if not form.holds(score):
        raise ValueError("The form has too few neurons for the score.")
    size, steps, kinds, causes = graph.size, graph.steps, graph.kinds, len(graph.member)
    sends, count, levels = len(score.send_bias), len(score.bias), len(score.levels)
    reads = kinds * steps
    sizes = sizes_of(graph, form)
    blocks = {name: _Entries(name, sizes) for name in BLOCKS}
    # Each pair of a cause and one of its candidates, with the kind of the cause.
    cause, member = np.nonzero(graph.member)
    kind = graph.kind[cause]
    every, each = np.arange(size), np.arange(causes)

    # --- The graph: the counters, the open candidates, and what a cause relays ---
    # The counter k of a cause is the number of its candidates less k - 1, or 0. A cause is
    # **opened** if it has 2 or more candidates: its first counter less its second one is
    # then 1, and 0 if not. With `alive`, the candidate, and n, the number of its causes:
    #   in_open = relu(alive + the number of its opened causes - n)
    for step in range(steps):
        blocks["count_cause"].add(step * causes + cause, "cand", member, 1)
        blocks["count_cause"].add(step * causes + each, "one", 0, -1 - step)
    opened = blocks["in_open"]
    opened.add(every, "cand", every, 1)
    opened.add(member, "count_cause", cause, 1)
    if steps > 1:
        opened.add(member, "count_cause", causes + cause, -1)
    opened.add(every, "one", 0, -graph.causes_of)
    for number in range(form.sends):
        blocks["relay"].add(number * causes + cause, "sent", number * size + member, 1)

    def gated(block, first, weights, bias, gate):
        """neurons = relu(what the candidate reads with the weights + bias
        + gate * (alive + the number of its opened causes - 1 - n)).
        The gate is above each such sum: a candidate that is not open has 0. `first` is
        the row of the neuron of the first candidate."""
        for step in range(steps):
            mine = weights[kind * steps + step] + (gate if step == 0 else -gate if step == 1 else 0)
            block.add(first + member, "count_cause", step * causes + cause, mine)
        block.add(first + every, "cand", every, gate)
        block.heavy(first + every, "one", "big_one", 0, int(bias) - gate * (1 + graph.causes_of))

    # --- What a candidate sends, and its marks ---
    for number in range(sends):
        gate = rule.send_gates[number]
        gated(blocks["sent"], number * size, score.send[number], score.send_bias[number], gate)
    places = np.arange(sends)
    for number in range(count):
        gate, first = rule.mark_gates[number], number * size
        gated(blocks["mark"], first, score.marks[number, :reads], score.bias[number], gate)
        heard = score.marks[number, reads:].reshape(kinds, sends)[kind]
        columns = places[None, :] * causes + cause[:, None]
        blocks["mark"].add(first + member[:, None], "relay", columns, heard)

    def threshold(block, first, top, rest):
        """neurons = relu(top * in_open - cost + rest - (top - 1)): with a mark, rest + 1
        less the cost. With no mark, the cost is 0, and the sum is 0 or less if `rest` is not
        above `top` - 1. A weight of 0 is no edge."""
        block.heavy(first + every, "in_open", "big_open", every, top)
        block.heavy(first + every, "one", "big_one", 0, rest - (top - 1))
        columns = np.arange(count)[None, :] * size + every[:, None]
        block.add(first + every[:, None], "mark", columns, -score.out[None, :])

    # --- The levels ---
    # A candidate with a mark is under the level j if its cost is not above it:
    #   level[j] = relu(top * in_open - cost + levels[j] - (top - 1))
    # `top` is the last level plus 1. With a mark, `level[j]` is levels[j] + 1 - cost, or 0:
    # 1 or more if the cost is not above the level.
    bounds = [int(one) for one in rule.bounds.tolist()]
    for number in range(levels):
        threshold(blocks["level"], number * size, bounds[levels - 1] + 1, bounds[number])

    # --- The candidates of the best class ---
    # The bound of the state is the first level that is not absent: the first level, plus
    # the step to the next level for each level that is absent. The last step goes to a
    # number that no cost is above (`Rule.bounds`).
    #   pick      = relu(top * in_open - cost + bound - (top - 1))
    #   pick_over = the same sum less 1
    # `top` is the last bound plus 1. With a mark, `pick` is bound + 1 - cost, or 0: `pick`
    # less `pick_over` is 1 if the cost is not above the bound, and 0 if it is. While the
    # search is not at rest, the costs are newer than `absent`, and a neuron that is `BIG`
    # times another one is one round behind it. `pick_over` has each edge of `pick`, and one
    # more with the weight -1 from the neuron that is 1: the difference is 0 or 1 in each
    # round. The search needs this: a guess that is above 1 would count as a guess with no
    # pulse of the search.
    pick = blocks["pick"]
    for first in (0, size):
        threshold(pick, first, bounds[-1] + 1, bounds[0])
        for number in range(levels):
            step = bounds[number + 1] - bounds[number]
            pick.heavy(first + every, "absent", "big_absent", number, step)
    pick.add(size + every, "one", 0, -1)
    return {name: block.table() for name, block in blocks.items()}


def wire(c, cand, rule, form=None):
    """Give a circuit the neurons that choose the guess with a rule, and return the groups
    `branch` and `can_branch`.

    `c` is a `parts.Circuit` or a `parts.Task`, and `cand` has its neurons (cells, width)
    that are 1 for each candidate that is alive, in the order of the candidates of the
    graph. The text of the module has the rounds. With `form`, the circuit gets the neurons
    of this form: more than the score needs, or as many. The blocks of `BLOCKS` get the
    weights of `tables`, and each other edge is the same for each rule.
    """
    g, one, plain = c.g, c.one, c.plain
    graph, score = rule.graph, rule.score
    form = Form.of(score) if form is None else form
    cand = np.asarray(cand)
    if cand.ndim != 2 or cand.size != graph.size:
        raise ValueError(f"The rule is for a task with {graph.size} candidates.")
    if cand.shape[1] > graph.most:
        # The bound of the sums of a cell is for `most` candidates (`Rule`).
        raise ValueError(f"The rule is for cells with {graph.most} candidates at most.")
    cells, width = cand.shape
    size, causes, levels = graph.size, len(graph.member), form.levels
    weights = tables(rule, form)

    # --- The neurons of the blocks, and those that are `BIG` times another one ---
    groups = {"cand": cand.reshape(-1), "one": one}
    groups["count_cause"] = plain("count_cause", graph.steps, causes)
    groups["in_open"] = in_open = plain("in_open", size)
    groups["big_one"] = big_one = plain("big_one")
    g.excite(big_one, one, BIG)
    groups["big_open"] = big_open = plain("big_open", size)
    g.excite(big_open, in_open, BIG)
    groups["sent"] = plain("sent", form.sends, size)
    groups["relay"] = plain("relay", form.sends, causes)
    groups["mark"] = plain("mark", form.marks, size)
    groups["level"] = under = plain("level", levels, size)

    # --- Rounds 3 to 7: is a class there? ---
    # `no_open` is 1 if no candidate is open, and `absent[j]` if no candidate is under the
    # level j. A candidate under a level is under each level after it: `absent` falls.
    no_open = plain("no_open")
    g.excite(no_open, one)
    g.excite(no_open, in_open, -1)
    groups["absent"] = absent = plain("absent", levels)
    groups["big_absent"] = big_absent = plain("big_absent", levels)
    for number in range(levels):
        g.excite(absent[number], one)
        g.excite(absent[number], under[number], -1)
        g.excite(big_absent[number], absent[number], BIG)
    can_branch = plain("can_branch")
    g.excite(can_branch, one)
    g.excite(can_branch, no_open, -1)

    # --- Rounds 8 to 11: the first candidate of the best class ---
    groups["pick"] = pick = plain("pick", cells, width)
    groups["pick_over"] = pick_over = plain("pick_over", cells, width)
    cell_pick = plain("cell_pick", cells)
    g.excite(cell_pick[:, None], pick)
    g.excite(cell_pick[:, None], pick_over, -1)
    first_cell = plain("first_cell", cells)
    g.excite(first_cell, one)
    g.excite_matrix(first_cell, cell_pick, -np.tri(cells, k=-1, dtype=np.int64))
    branch = plain("branch", cells, width)
    first_digit = np.kron(np.eye(cells, dtype=np.int64), parts.first_of(width))
    g.excite_matrix(branch, pick, first_digit)
    g.excite_matrix(branch, pick_over, -first_digit)
    g.excite(branch, first_cell[:, None])
    g.excite(branch, one, -1)

    # --- The weights of the blocks ---
    for name, table in weights.items():
        targets, sources = BLOCKS[name]
        rows = np.concatenate([np.ravel(groups[target]) for target in targets])
        columns = np.concatenate([np.ravel(groups[source]) for source in (*sources, "one")])
        g.excite(rows[table.rows], columns[table.columns], table.values)
    return branch, can_branch
