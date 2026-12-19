"""Tests of the choice of a guess with a score that reads the graph of the causes
(`relayed.py`).

The tests compare the rule with a slow form of its text, and the model with the plain search
of `costed.py`, guess by guess. The scores of these tests are made up: random whole numbers.
`tests/test_costed.py` has the scores that a training makes.
"""

import itertools
import json
import types

import numpy as np
import pytest
from made_up import random_clues, random_solutions
from test_choice import HARD, depths, model_events, random_states, small_puzzles
from test_scored import correct, made_up_score

from bdh_sudoku.backtracking import answers, choice, circuit, costed, relayed
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.backtracking.fast import FastKernel, reference_checksums, solve

LIMIT = 1_000_000

# The groups of neurons of `relayed.wire`, in the order of their rounds.
NEW = ("count_cause", "in_open", "sent", "big_one", "relay", "big_open", "no_open", "mark")
NEW += ("can_branch", "level", "absent", "big_absent", "pick", "pick_over", "cell_pick")
NEW += ("first_cell", "branch")


def graph_of(order):
    """Return the graph of the causes of a Sudoku."""
    return relayed.Graph(answers.known_causes(order), (order * order) ** 3)


def slow_costs(graph, score, alive):
    """Return the cost of each open candidate of a state, from the text of `relayed.py`:
    a dictionary from the number of a candidate to a whole number of Python."""
    alive = [bool(one) for one in np.asarray(alive).ravel()]
    found, kind = graph.found, graph.kind.tolist()
    count = [sum(alive[one] for one in cause) for cause in found]
    mine = [[c for c, cause in enumerate(found) if one in cause] for one in range(graph.size)]

    def by_kind(one, table):
        """Sum the lines of a table of the causes over the causes of each kind."""
        code = []
        for k in range(graph.kinds):
            lines = [table[c] for c in mine[one] if kind[c] == k]
            code += [sum(column) for column in zip(*lines, strict=True)] or [0] * len(table[0])
        return code

    counters = [[max(number - k + 1, 0) for k in range(2, graph.most + 1)] for number in count]
    is_open = [alive[one] and all(count[c] >= 2 for c in mine[one]) for one in range(graph.size)]
    pairs = list(zip(score.send.tolist(), score.send_bias.tolist(), strict=True))
    sent = []
    for one in range(graph.size):
        code = by_kind(one, counters)
        sums = [sum(w * r for w, r in zip(row, code, strict=True)) + bias for row, bias in pairs]
        sent.append([max(number, 0) if is_open[one] else 0 for number in sums])
    relay = [[sum(sent[one][m] for one in cause) for m in range(len(pairs))] for cause in found]
    costs = {}
    for one in range(graph.size):
        if is_open[one]:
            code = by_kind(one, counters) + (by_kind(one, relay) if pairs else [])
            cost = 0
            tables = (getattr(score, name).tolist() for name in ("marks", "bias", "out"))
            for row, bias, out in zip(*tables, strict=True):
                cost += out * max(sum(w * r for w, r in zip(row, code, strict=True)) + bias, 0)
            costs[one] = cost
    return costs


def made_up_rule(order, sends, marks, levels, seed):
    """Return a rule with random weights, and with `levels` levels at most, each one the
    cost of some candidate of a random state: a cost can then be a level exactly."""
    graph = graph_of(order)
    rng = np.random.default_rng(seed)
    reads = graph.kinds * graph.steps
    tables = [rng.integers(-4, 5, size=(sends, reads)), rng.integers(-6, 7, size=sends)]
    tables += [rng.integers(-4, 5, size=(marks, reads + graph.kinds * sends))]
    tables += [rng.integers(-6, 7, size=marks), rng.integers(-3, 4, size=marks)]
    plain = relayed.Rule(graph, relayed.Score(graph.kinds, graph.steps, *tables, []))
    costs = []
    for state in random_states(30, order, seed=seed + 100):
        cost, can = plain.costs(state.ravel())
        costs += cost[can].tolist()
    costs = np.unique(costs)
    chosen = np.unique(rng.choice(costs, size=min(levels, len(costs)), replace=False))
    return relayed.Rule(graph, relayed.Score(graph.kinds, graph.steps, *tables, chosen))


def plain_events(puzzle, order, rule):
    """Return the events of the plain search with a rule for a puzzle, and if it ends with
    one candidate in each cell."""
    side = order * order
    tables = answers.search_tables(rule.graph.found, order)
    events = []
    state = answers.clue_state(puzzle, side)
    full = costed.rule_search(state, tables, side, rule, LIMIT, events=events)[2]
    return events, full


def test_the_kinds_of_the_causes_of_sudoku():
    for order in (2, 3):
        side = order * order
        found = answers.known_causes(order)
        graph = relayed.Graph(found, side**3)
        # The kinds: the cells, the rows together with the columns, and the boxes.
        names = []
        for cause in found:
            cells, digits = zip(*(divmod(one, side) for one in cause), strict=True)
            rows, columns = zip(*(divmod(cell, side) for cell in cells), strict=True)
            if len(set(cells)) == 1:
                names.append(0)
            elif len(set(digits)) == 1 and 1 in (len(set(rows)), len(set(columns))):
                names.append(1)
            else:
                names.append(2)
        assert graph.kind.tolist() == names and graph.kinds == 3
        assert np.bincount(graph.kind).tolist() == [side * side, 2 * side * side, side * side]
        assert graph.slots.tolist() == [1, 2, 1] and (graph.causes_of == 4).all()
        assert (graph.most, graph.steps) == (side, side - 1)
        # The same causes in another order, with other numbers of the candidates, have the
        # same kinds: the rule reads the graph only.
        rng = np.random.default_rng(order)
        order_of, name_of = rng.permutation(len(found)), rng.permutation(side**3)
        mixed = [[int(name_of[one]) for one in found[cause]] for cause in order_of]
        assert relayed.Graph(mixed, side**3).kind.tolist() == graph.kind[order_of].tolist()


def test_the_kinds_of_other_graphs():
    # A Latin square has the causes of Sudoku but for the boxes. A cell, a row and a
    # column then look the same from the graph: one kind.
    side = 4
    cells = [[(row * side + column) * side + d for d in range(side)] for row in range(side)
             for column in range(side)]
    rows = [[(row * side + column) * side + d for column in range(side)] for row in range(side)
            for d in range(side)]
    columns = [[(row * side + column) * side + d for row in range(side)]
               for column in range(side) for d in range(side)]
    latin = relayed.Graph(cells + rows + columns, side**3)
    assert latin.kinds == 1 and latin.slots.tolist() == [3]
    # Causes with other numbers of candidates are of other kinds.
    sizes = relayed.Graph([[0, 1], [1, 2, 3], [4, 5], [5, 6, 7]], 8)
    assert sizes.kind.tolist() == [0, 1, 0, 1] and (sizes.most, sizes.steps) == (3, 2)
    assert sizes.causes_of.tolist() == [1, 2, 1, 1, 1, 2, 1, 1]
    # Three causes in a line: the one in the middle shares a candidate with two causes.
    line = relayed.kinds_of(np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]))
    assert line.tolist() == [0, 1, 0]
    # A way of five causes: a turn tells the ends and their neighbours apart from the
    # middle, and a second turn changes nothing more.
    way = np.zeros((5, 6), dtype=int)
    for cause in range(5):
        way[cause, cause : cause + 2] = 1
    assert relayed.kinds_of(way).tolist() == [0, 1, 2, 1, 0]
    # Two causes that share two candidates, and two that share one: the number of the
    # shared candidates tells the two pairs apart.
    pairs = relayed.Graph([[0, 1, 2], [1, 2, 3], [4, 5, 6], [6, 7, 8]], 9)
    assert pairs.kind.tolist() == [1, 1, 0, 0] and pairs.slots.tolist() == [2, 2]
    for wrong in ([], [[]], [[0, 0]], [[0, 8]], [[-1, 0]]):
        with pytest.raises(ValueError, match="A graph has one cause|has each of its candidates"):
            relayed.Graph(wrong, 8)
    with pytest.raises(ValueError, match="A cause of a graph has 2 or more candidates"):
        relayed.Graph([[0], [1]], 2)


def test_kinds_that_are_chosen_by_hand():
    for order in (2, 3):
        side = order * order
        found = answers.known_causes(order)
        kind = relayed.cell_kinds(found, side)
        graph = relayed.Graph(found, side**3, kind)
        # Two kinds: the causes of a cell, and each other cause. A candidate has one cause
        # of the first kind and three of the second.
        assert graph.kind.tolist() == kind and graph.kinds == 2
        assert graph.slots.tolist() == [1, 3]
        assert np.bincount(graph.kind).tolist() == [side * side, 3 * side * side]
        for cause, one in zip(found, kind, strict=True):
            assert (one == 0) == (len({candidate // side for candidate in cause}) == 1)
        # The causes of a cell are one kind of the graph too: the rule finds them.
        mine = graph_of(order)
        assert (mine.kind == 0).tolist() == (graph.kind == 0).tolist() and mine.kinds == 3
        # What a candidate reads of the second kind is the sum for its three other causes.
        flat = random_states(1, order, seed=order).reshape(-1)
        counts = graph.counts(flat)
        assert counts.tolist() == mine.counts(flat).tolist()
        reads, three = graph.reads(counts), mine.reads(counts)
        steps = side - 1
        assert reads.shape == (side**3, 2 * steps)
        assert (reads[:, :steps] == three[:, :steps]).all()
        assert (reads[:, steps:] == three[:, steps : 2 * steps] + three[:, 2 * steps :]).all()
    # The kinds are whole numbers from 0, one for each cause, and each number is a kind.
    found = answers.known_causes(2)
    for wrong in ([0] * 5, [0, 2] * 32, [0.5] * 64, [-1] + [0] * 63):
        with pytest.raises(ValueError, match="whole numbers from 0, one for each cause"):
            relayed.Graph(found, 64, wrong)
    assert relayed.Graph(found, 64, np.array([1, 0] * 32)).kinds == 2


def test_what_a_candidate_reads_and_what_a_cause_relays():
    for order in (2, 3):
        graph = graph_of(order)
        side = order * order
        for state in random_states(6, order, seed=order):
            flat = state.ravel()
            counts = graph.counts(flat)
            assert counts.tolist() == [int(flat[cause].sum()) for cause in graph.found]
            is_open = graph.open(flat, counts)
            reads = graph.reads(counts)
            assert reads.shape == (side**3, 3 * (side - 1))
            # A cause with no candidate has the counters of a cause with one: what a
            # candidate reads is the same for both.
            assert (graph.reads(np.maximum(counts, 1)) == reads).all()
            for one in range(0, side**3, 7):
                mine = [c for c, cause in enumerate(graph.found) if one in cause]
                assert is_open[one] == (flat[one] and all(counts[c] >= 2 for c in mine))
                for kind in range(3):
                    causes = [c for c in mine if graph.kind[c] == kind]
                    for step in range(side - 1):
                        slow = sum(max(counts[c] - step - 1, 0) for c in causes)
                        assert reads[one, kind * (side - 1) + step] == slow
            sent = np.arange(2 * side**3).reshape(side**3, 2)
            relay = graph.relays(sent)
            assert relay.tolist() == [sent[cause].sum(axis=0).tolist() for cause in graph.found]
            heard = graph.by_kind(relay)
            assert heard.shape == (side**3, 6)
            mine = [c for c, cause in enumerate(graph.found) if 5 in cause and graph.kind[c] == 1]
            assert heard[5, 2:4].tolist() == relay[mine].sum(axis=0).tolist() and len(mine) == 2


def test_a_score_has_whole_numbers_and_the_forms_of_its_tables():
    send, send_bias = np.ones((2, 6), dtype=int), np.zeros(2, dtype=int)
    marks, bias, out = np.ones((3, 12), dtype=int), np.zeros(3, dtype=int), np.ones(3, dtype=int)
    tables = (send, send_bias, marks, bias, out)
    score = relayed.Score(3, 2, send.tolist(), send_bias, marks, bias, out, [3, 5])
    assert score.marks.dtype == score.levels.dtype == score.send.dtype == np.int64
    assert score.levels.tolist() == [3, 5]
    for name in ("send", "marks", "levels", "send_bias"):
        wrong = dict(zip(relayed._TABLES, [*tables, [3]], strict=True))
        wrong[name] = np.asarray(wrong[name]) + 0.5
        with pytest.raises(ValueError, match=f"`{name}` of a score are whole numbers"):
            relayed.Score(3, 2, *wrong.values())
    for wrong in (
        (send[:, :5], send_bias, marks, bias, out),
        (send, send_bias[:1], marks, bias, out),
        (send, send_bias, marks[:, :11], bias, out),
        (send, send_bias, marks, bias[:2], out),
        (send, send_bias, marks, bias, out[:2]),
    ):
        with pytest.raises(ValueError, match="do not have the forms of its marks"):
            relayed.Score(3, 2, *wrong, [3])
    with pytest.raises(ValueError, match="do not have the forms of its marks"):
        relayed.Score(3, 3, *tables, [3])
    for levels in ([3, 3], [5, 3], [-(2**51), 2**51, 0]):
        with pytest.raises(ValueError, match="The levels of a score rise"):
            relayed.Score(3, 2, *tables, levels)
    for wrong in (np.array([2**63, 1, 1], dtype=np.uint64), [2**64, 1, 1], [-(2**70), 1, 1]):
        with pytest.raises(ValueError, match="`out` of a score are too large"):
            relayed.Score(3, 2, send, send_bias, marks, bias, wrong, [])
    with pytest.raises(ValueError, match="`bias` of a score are whole numbers"):
        relayed.Score(3, 2, send, send_bias, marks, np.array([True, False, True]), out, [])
    # A score comes back from the lists of a text file, also one with nothing to send and
    # one with no mark.
    reads_only = relayed.Score(3, 2, send[:0], [], marks[:, :6], bias, out, [])
    none = relayed.Score(3, 2, send, send_bias, marks[:0], [], [], [-1])
    for one in (score, reads_only, none):
        back = relayed.Score.of(3, 2, json.loads(json.dumps(one.lists())))
        assert back.lists() == one.lists()
        assert all(getattr(back, n).shape == getattr(one, n).shape for n in relayed._TABLES)
    assert reads_only.send.shape == (0, 6) and none.marks.shape == (0, 12)
    with pytest.raises(ValueError, match="`out` of a score are whole numbers"):
        relayed.Score.of(3, 2, score.lists() | {"out": [1, 2.0, 1]})


def test_the_cost_and_the_class_of_a_candidate():
    for order, sends, seed in ((2, 3, 1), (2, 0, 2), (3, 2, 3)):
        rule = made_up_rule(order, sends, 4, 5, seed)
        graph, score = rule.graph, rule.score
        seen, classes = [], set()
        for state in random_states(8, order, seed=20 + seed):
            flat = state.ravel()
            slow = slow_costs(graph, score, flat)
            cost, can = rule.costs(flat)
            assert cost.dtype == np.int64 and np.flatnonzero(can).tolist() == sorted(slow)
            assert cost[can].tolist() == [slow[one] for one in sorted(slow)]
            assert not cost[~can].any()
            seen += list(slow.values())
            # A cost that is a level exactly is not above it.
            mine = rule.classes_of(flat)
            levels = score.levels.tolist()
            for one in range(graph.size):
                right = sum(slow[one] > level for level in levels) if one in slow else -1
                assert mine[one] == right
            classes |= set(mine.tolist())
            # The guess: the first open candidate of the best class that a candidate has.
            guess = rule.choose(flat)
            if not slow:
                assert guess is None
            else:
                best = min(mine[one] for one in slow)
                assert guess == min(one for one in slow if mine[one] == best)
        assert len(set(seen)) > 10 and len(classes) > 4
        assert classes <= set(range(-1, len(score.levels) + 1))
        assert np.isin(score.levels, seen).any()
        # The bounds: the levels, and a number that no cost is above.
        assert rule.bounds[:-1].tolist() == score.levels.tolist()
        assert rule.bounds[-1] >= max(max(seen), score.levels[-1])
        assert rule.bounds.dtype == np.int64
    # A state with one candidate or none in each cell has no guess.
    single = np.eye(4, dtype=bool)[np.zeros(16, dtype=int)]
    assert made_up_rule(2, 2, 3, 2, 0).choose(single.ravel()) is None


def test_a_candidate_hears_one_step_further_than_it_reads():
    # Two states in which the candidate 0 reads the same, but a candidate of its row has
    # another number of candidates in its cell.
    graph = graph_of(2)
    alive = np.ones(64, dtype=bool)
    other = alive.copy()
    # The candidate of the digit 0 in the cell 1 is in the row cause of the candidate 0.
    # Without the digit 1 of the cell 1, this candidate reads less. The candidate 0 reads
    # the same: the cell 1 is no cause of its own, and the taken candidate is of another
    # digit.
    other[1 * 4 + 1] = False
    counts, fewer = graph.counts(alive), graph.counts(other)
    assert (graph.reads(counts)[0] == graph.reads(fewer)[0]).all()
    assert (graph.reads(counts)[4] != graph.reads(fewer)[4]).any()
    reads = graph.kinds * graph.steps
    send = np.zeros((1, reads), dtype=int)
    send[0, 0] = 1  # The first counter of the cell of a candidate.
    marks = np.zeros((1, reads + 3), dtype=int)
    marks[0, reads + 1] = 1  # What the causes of the kind of rows and columns relay.
    hears = relayed.Rule(graph, relayed.Score(3, 3, send, [0], marks, [0], [1], []))
    assert hears.costs(alive)[0][0] != hears.costs(other)[0][0]
    # A net that reads only gives the candidate 0 the same cost in both states.
    rule = made_up_rule(2, 0, 4, 0, 5)
    assert rule.costs(alive)[0][0] == rule.costs(other)[0][0]


def test_a_rule_with_a_sum_that_is_too_large_is_an_error():
    graph = graph_of(2)
    reads = graph.kinds * graph.steps
    zero = np.zeros((1, reads), dtype=int)
    one = np.zeros((1, reads + 3), dtype=int)
    one[0, 0] = 1
    fine = relayed.Rule(graph, relayed.Score(3, 3, zero, [1], one, [0], [1], []))
    assert type(fine.largest) is int and fine.largest <= relayed.LARGEST == 2**52
    assert relayed.EDGE == 2**31 - 1 and relayed.BIG == 2**20
    with pytest.raises(ValueError, match="other kinds or other counters"):
        relayed.Rule(graph_of(3), fine.score)
    # A cost of 2**54: a float does not hold that cost and that cost plus 1 apart.
    with pytest.raises(ValueError, match="too large: a sum of its rule is"):
        relayed.Rule(graph, relayed.Score(3, 3, zero, [1], one, [2**27], [2**27], []))
    with pytest.raises(ValueError, match="too large: a sum of its rule is"):
        relayed.Rule(graph, relayed.Score(3, 3, zero, [1], one, [0], [1], [2**50]))
    # A weight of an edge has 32 bits: the gate of a mark, with the weight of a counter.
    with pytest.raises(ValueError, match="too large: a weight of an edge is"):
        relayed.Rule(graph, relayed.Score(3, 3, zero, [1], one * 2**30, [0], [1], []))
    with pytest.raises(ValueError, match="too large: a weight of an edge is"):
        relayed.Rule(graph, relayed.Score(3, 3, zero, [1], one, [0], [2**31], []))
    # What a candidate hears is large if what the others send is: 16 candidates of a kind
    # with 2 causes, each with 2**24 to send, times a weight of 2**6.
    heard = np.zeros((1, reads + 3), dtype=int)
    heard[0, reads + 1] = 2**6
    with pytest.raises(ValueError, match="too large: a weight of an edge is"):
        relayed.Rule(graph, relayed.Score(3, 3, zero, [2**24], heard, [0], [1], []))
    # The neurons of a cell add what `pick` has for each of its candidates. One mark
    # that is 2**24 - 1 for each open candidate, with the weight -2**25: `pick` is
    # 2**50 - 2**26 + 1, and 9 of them are above 2**53. Half of that mark is not too large.
    for order in (2, 3):
        wide = graph_of(order)
        none = np.zeros((0, wide.kinds * wide.steps), dtype=int)
        flat = np.zeros((1, wide.kinds * wide.steps), dtype=int)
        large = relayed.Score(3, wide.steps, none, [], flat, [2**24 - 1], [-(2**25)], [])
        with pytest.raises(ValueError, match="too large: a sum of its rule is"):
            relayed.Rule(wide, large)
        kept = relayed.Score(3, wide.steps, none, [], flat, [2**20], [-(2**25)], [])
        cost = 2**45
        assert relayed.Rule(wide, kept).largest == 2 * wide.most * (2 * cost + 1) + 2
        # A level raises the last bound, and with it each `pick`.
        level = relayed.Score(3, wide.steps, none, [], flat, [2**20], [-(2**25)], [3 * cost])
        assert relayed.Rule(wide, level).largest == 2 * wide.most * (4 * cost + 1) + 2
    # A bias is two edges if it is above 32 bits, and the second one has the bias divided
    # by `BIG`: a bias of -3 * 2**50 has no such edge, and one of -2**50 has.
    none, flat = np.zeros((0, reads), dtype=int), np.zeros((1, reads), dtype=int)
    relayed.Rule(graph, relayed.Score(3, 3, none, [], flat, [-(2**50)], [1], []))
    with pytest.raises(ValueError, match="too large: a weight of an edge is"):
        relayed.Rule(graph, relayed.Score(3, 3, none, [], flat, [-3 * 2**50], [1], []))
    with pytest.raises(ValueError, match="too large: a weight of an edge is"):
        relayed.Rule(graph, relayed.Score(3, 3, flat, [-3 * 2**50], one, [0], [1], []))
    # The edge has the bias less the gate times 1 plus the number of the causes of a
    # candidate: with a gate of 1 and 4 causes, 5 less than the bias.
    relayed.Rule(graph, relayed.Score(3, 3, none, [], flat, [-(2**51) + 6], [1], []))
    with pytest.raises(ValueError, match="too large: a weight of an edge is"):
        relayed.Rule(graph, relayed.Score(3, 3, none, [], flat, [-(2**51) + 5], [1], []))
    # The gates are above each sum of their neurons, in each state.
    rule = made_up_rule(2, 3, 4, 3, 7)
    sent, marks = 0, 0
    for state in random_states(60, 2, seed=8):
        roles = rule.roles(state.ravel(), 4)
        assert (roles["sent"] < np.array(rule.send_gates)[:, None]).all()
        assert (roles["mark"] < np.array(rule.mark_gates)[:, None]).all()
        sent, marks = max(sent, int(roles["sent"].max())), max(marks, int(roles["mark"].max()))
        assert max(int(np.abs(table).max()) for table in roles.values()) <= rule.largest
    assert sent > 0 and marks > 0


def test_the_roles_of_the_neurons_of_a_rule():
    for order, sends, marks, levels, seed in ((2, 2, 3, 4, 9), (3, 2, 4, 3, 10), (2, 0, 2, 0, 11)):
        side = order * order
        rule = made_up_rule(order, sends, marks, levels, seed)
        graph, score = rule.graph, rule.score
        count = len(score.levels)
        model = build(order, score=rule)
        for state in random_states(12, order, seed=50 + seed):
            flat = state.ravel()
            mine = rule.roles(flat, side)
            assert set(mine) == set(NEW)
            for name in NEW:
                assert mine[name].dtype == np.int64
                assert mine[name].shape == model.groups[name].shape, name
            slow = slow_costs(graph, score, flat)
            is_open = np.isin(np.arange(graph.size), list(slow))
            counts = graph.counts(flat)
            for step in range(graph.steps):
                assert (mine["count_cause"][step] == np.maximum(counts - step - 1, 0)).all()
            assert (mine["in_open"] == is_open).all()
            assert (mine["big_open"] == relayed.BIG * is_open).all()
            assert mine["big_one"] == relayed.BIG
            # What a cause relays is the sum of what its candidates send.
            assert not mine["sent"][:, ~is_open].any() and (mine["sent"] >= 0).all()
            for number, cause in enumerate(graph.found):
                assert (mine["relay"][:, number] == mine["sent"][:, cause].sum(axis=1)).all()
            # The cost of a candidate with a mark is the sum of its marks with the weights.
            costs = np.tensordot(score.out, mine["mark"], axes=1)
            assert all(costs[one] == cost for one, cost in slow.items())
            assert not mine["mark"][:, ~is_open].any() and (mine["mark"] >= 0).all()
            classes = rule.classes_of(flat)
            for level in range(count):
                room = np.where(is_open, score.levels[level] + 1 - costs, 0)
                assert (mine["level"][level] == np.maximum(room, 0)).all()
                assert ((mine["level"][level] > 0) == (is_open & (classes <= level))).all()
            assert mine["no_open"] == int(not slow)
            under = [bool((is_open & (classes <= level)).any()) for level in range(count)]
            assert mine["absent"].tolist() == [int(not one) for one in under]
            assert (mine["big_absent"] == relayed.BIG * mine["absent"]).all()
            best = classes[is_open].min() if slow else -2
            picked = (classes == best).reshape(-1, side)
            bound = rule.bounds[max(best, 0)]
            room = np.where(is_open, bound + 1 - costs, 0).reshape(-1, side)
            assert (mine["pick"] == np.maximum(room, 0)).all()
            assert (mine["pick_over"] == np.maximum(room - 1, 0)).all()
            assert (mine["pick"] - mine["pick_over"] == picked).all()
            assert (mine["cell_pick"] == picked.sum(axis=1)).all()
            first = np.flatnonzero(picked.any(axis=1))
            first = first[0] if len(first) else side * side
            assert (mine["first_cell"] == (np.arange(side * side) <= first)).all()
            guess = rule.choose(flat)
            assert mine["can_branch"] == int(guess is not None)
            assert mine["branch"].sum() == (guess is not None)
            assert guess is None or mine["branch"].ravel()[guess] == 1


def scaled(rule, marks_by, out_by):
    """Return a rule with each mark `marks_by` times as large, and each weight of the cost
    `out_by` times: each cost and each level is then both times as large, and the classes
    are the same."""
    lists = rule.score.lists()
    lists["marks"] = [[marks_by * one for one in row] for row in lists["marks"]]
    lists["bias"] = [marks_by * one for one in lists["bias"]]
    lists["out"] = [out_by * one for one in lists["out"]]
    lists["levels"] = [marks_by * out_by * one for one in lists["levels"]]
    graph = rule.graph
    return relayed.Rule(graph, relayed.Score.of(graph.kinds, graph.steps, lists))


def heavy(rule):
    """Return a rule with the same classes and the largest numbers that a rule can have:
    first the marks, then the weights of the cost, each time the largest power of 2. Its
    gates and its thresholds are numbers that one edge does not hold."""

    def most(make):
        by = 1
        while True:
            try:
                make(2 * by)
            except ValueError:
                return by
            by *= 2

    marks_by = most(lambda by: scaled(rule, by, 1))
    return scaled(rule, marks_by, most(lambda by: scaled(rule, marks_by, by)))


def test_the_groups_and_the_times_of_a_rule():
    latest = 0
    for order, sends, marks, levels in ((2, 2, 3, 4), (3, 3, 5, 2), (2, 0, 2, 3)):
        side = order * order
        cells = side * side
        rule = heavy(made_up_rule(order, sends, marks, levels, seed=12))
        count, causes = len(rule.score.levels), 4 * cells
        assert count > 0
        present, model = build(order), build(order, score=rule)
        old = {"two_up", "three_up", "pair", "open", "pick_pair", "pick_open"}
        assert set(present.groups) - set(model.groups) == old
        assert set(model.groups) - set(present.groups) == set(NEW) - set(present.groups)
        assert set(relayed.ROLES) - set(model.groups) == {"on"}
        assert set(model.groups) <= set(relayed.ROLES)
        for name, shape in (
            ("count_cause", (side - 1, causes)),
            ("sent", (sends, cells * side)),
            ("relay", (sends, causes)),
            ("mark", (marks, cells * side)),
            ("level", (count, cells * side)),
            ("absent", (count,)),
            ("big_absent", (count,)),
            ("big_open", (cells * side,)),
            ("no_open", ()),
            ("big_one", ()),
        ):
            assert model.groups[name].shape == shape
        # The new groups: side - 1 counters for each cause, what each candidate sends and
        # each cause relays, the marks, `in_open` and `big_open`, 1 neuron of each level for
        # each candidate and 2 more, and the neurons of the pick. The search looks back
        # for `MORE` rounds more: its delay line has this many neurons more.
        new = (side - 1) * causes + sends * (cells * side + causes)
        new += (marks + 2 + count) * cells * side + 2 * count + 2
        new += 2 * cells * side + 2 * cells
        assert model.count - present.count == new + relayed.MORE - (2 + 4) * cells
        assert model.groups["activity"].shape == (circuit.WINDOW + relayed.MORE,)
        assert present.groups["activity"].shape == (circuit.WINDOW,)
        # The rounds after a change of the candidates in which a group has its last change.
        # `big_one` reads the neuron that is 1 only: it has no change.
        names = [name for name in NEW if model.groups[name].size and name != "big_one"]
        rounds = depths(model, ["cand", *names])
        assert (rounds["count_cause"], rounds["in_open"], rounds["big_open"]) == (1, 2, 3)
        assert (rounds["no_open"], rounds["can_branch"]) == (3, 4)
        if sends:
            assert (rounds["sent"], rounds["relay"], rounds["mark"]) == (2, 3, 4)
        else:
            assert rounds["mark"] == 2
        # A threshold that one edge holds reads no neuron that is `BIG` times another: its
        # group then has its last change a round sooner than the text of the module says.
        last = {"level": 5, "absent": 6, "big_absent": 7, "pick": 8, "pick_over": 8}
        last |= {"cell_pick": 9, "first_cell": 10, "branch": 11}
        assert all(rounds[name] <= at for name, at in last.items())
        assert rounds["absent"] == rounds["level"] + 1 == rounds["big_absent"] - 1
        assert rounds["branch"] == rounds["pick"] + 3 == rounds["pick_over"] + 3
        latest = max(latest, rounds["branch"])
        # The search reads `can_branch` in the last round of its window or later, and
        # `branch` 3 rounds after that or later (`parts.Search`): each has its last change
        # by then. The window of this model is `MORE` rounds longer.
        window = circuit.WINDOW + relayed.MORE
        assert rounds["can_branch"] <= window and rounds["pick"] <= window
        assert rounds["branch"] <= window + 3
        # Each weight of the model is a whole number of 32 bits, also those of thresholds
        # that are larger numbers.
        assert max(abs(one) for one in rule.bounds.tolist()) > 2**33
        for weights in (model.gx_weight, model.gy_weight):
            assert weights.dtype == np.int64 and (weights != 0).all()
            assert np.abs(weights).max() <= relayed.EDGE
        # Such a threshold is two edges: one from the neuron that is 1, below `BIG` in size,
        # and one from the neuron that is `BIG`. Both have the sign of the threshold, so no
        # part of a sum is above the sum in size.
        one, big = int(model.groups["bias"]), int(model.groups["big_one"])
        pairs = 0
        for name in ("sent", "mark", "level", "pick", "pick_over"):
            for target in model.groups[name].ravel()[::5].tolist():
                mine = model.gx_target == target
                small = model.gx_weight[mine & (model.gx_source == one)]
                large = model.gx_weight[mine & (model.gx_source == big)]
                assert len(large) <= 1 and (np.abs(small) < relayed.BIG).all()
                if len(large):
                    assert (small * large[0] >= 0).all()
                    pairs += len(small)
        assert pairs > 20
    # The last change of a guess is in the round 11 for a rule with large thresholds.
    assert latest == 11
    with pytest.raises(ValueError, match="an order of the classes or a score, and not both"):
        build(2, classes=choice.CLASSES, score=rule)


def test_a_rule_in_a_model_needs_the_causes_of_its_sudoku():
    rule = made_up_rule(2, 1, 2, 1, 0)
    tables = rule.score.lists()
    # A rule for 16 cells in a model of 81 cells.
    with pytest.raises(ValueError, match="needs the causes of this Sudoku"):
        build(3, score=rule)
    # A graph with as many candidates and other causes: one cause, with which the search
    # of the model would not end, or the causes of Sudoku with two candidates exchanged.
    found = [list(cause) for cause in answers.known_causes(2)]
    moved = [[{0: 5, 5: 0}.get(one, one) for one in cause] for cause in found]
    # A cause two times is one cause more: its graph has more neurons than the model has.
    for other in ([[0, 1, 2, 3]], found[:-1], moved, [*found, found[0]], [*found, found[5][::-1]]):
        graph = relayed.Graph(other, 64)
        lists = tables if graph.kinds == 3 else {name: [] for name in tables}
        mine = relayed.Rule(graph, relayed.Score.of(graph.kinds, graph.steps, lists))
        with pytest.raises(ValueError, match="needs the causes of this Sudoku"):
            build(2, score=mine)
    # The causes in another order, and the candidates of a cause in another order, are the
    # same causes.
    again = relayed.Graph([cause[::-1] for cause in found[::-1]], 64)
    assert sorted(np.bincount(again.kind).tolist()) == [16, 16, 32]
    build(2, score=relayed.Rule(again, rule.score))
    # `wire` itself: the neurons of the candidates are those of the graph, in cells with as
    # many candidates as the largest cause at most.
    stub = types.SimpleNamespace(g=None, one=None, plain=None)
    for shape in ((16, 3), (81, 9), (64,)):
        with pytest.raises(ValueError, match="The rule is for a task with 64 candidates"):
            relayed.wire(stub, np.zeros(shape, dtype=int), rule)
    with pytest.raises(ValueError, match="for cells with 4 candidates at most"):
        relayed.wire(stub, np.zeros((8, 8), dtype=int), rule)


def test_a_rule_needs_a_search_that_waits_longer():
    # A search that tasks share has one window, and this rule needs a longer one: with a
    # search of the window of the other rules, the rules of Sudoku do not take it.
    rule = made_up_rule(2, 1, 2, 1, 0)
    for window in (circuit.WINDOW, circuit.WINDOW + relayed.MORE - 1):
        short = types.SimpleNamespace(window=window)
        with pytest.raises(ValueError, match="needs a search that waits longer"):
            circuit.rules(None, None, 2, search=short, score=rule)
        with pytest.raises(ValueError, match="needs a search that waits longer"):
            circuit.rules(None, None, 2, search=short, form=relayed.Form(1, 1, 1))
    # The window of the model of this rule is `MORE` rounds longer than that of the model
    # of a score of `scored.py`: a guess comes this many rounds later after a rest.
    assert relayed.MORE == 3
    clues = np.zeros(16, dtype=np.uint8)
    for sends in (0, 2):
        rule = made_up_rule(2, sends, 3, 2, 1)
        fast = FastKernel(build(2, score=rule))
        result = solve(fast, clues[None], LIMIT)
        groups = fast.model.groups
        numbers = np.concatenate([groups[name].ravel() for name in ("cand", "decide")])
        y, _ = fast.record(clues, int(result.rounds[0]), numbers)
        cand, decide = y[:, : groups["cand"].size], y[:, groups["cand"].size :]
        fired = np.flatnonzero(decide.any(axis=1))
        changed = np.flatnonzero((cand[1:] != cand[:-1]).any(axis=1)) + 1
        # From the last change of the candidates before a guess to the guess: the window
        # and the 4 rounds of the pulses of a guess, or more.
        waits = [int(at - changed[changed < at].max()) for at in fired.tolist()]
        assert len(waits) > 3 and min(waits) >= circuit.WINDOW + relayed.MORE + 3


@pytest.mark.parametrize(
    ("sends", "marks", "levels", "seed", "large"),
    [
        (3, 5, 4, 0, False),
        (2, 3, 7, 1, False),
        (0, 4, 3, 2, False),
        (3, 4, 0, 3, False),
        (1, 1, 1, 4, False),
        (2, 4, 5, 5, True),
        (0, 3, 4, 6, True),
    ],
)
def test_the_model_makes_the_guesses_of_the_plain_search(sends, marks, levels, seed, large):
    puzzles = small_puzzles(150, seed=2)
    present = solve(FastKernel(build(2)), puzzles, LIMIT)
    rule = made_up_rule(2, sends, marks, levels, seed)
    if large:
        small, rule = rule, heavy(rule)
        state = random_states(1, 2, seed=1)[0].ravel()
        assert (rule.classes_of(state) == small.classes_of(state)).all()
        assert max(rule.mark_gates) > 2**29
    fast = FastKernel(build(2, score=rule))
    result = solve(fast, puzzles, LIMIT)
    assert (result.rounds > 0).all()
    for number, puzzle in enumerate(puzzles):
        events, full = plain_events(puzzle, 2, rule)
        kinds = [kind for kind, _, _ in events]
        assert (result.pushes[number], result.pops[number]) == (
            kinds.count("guess"),
            kinds.count("back"),
        )
        # The model guesses the same digits in the same cells, in the same order.
        assert model_events(fast, puzzle, int(result.rounds[number])) == events
        assert result.done[number] == full and result.failed[number] == (not full)
        if full:
            assert correct(result.digits[number], puzzle, 2)
        else:
            assert not result.digits[number].any()
    # A puzzle has an answer for this model if it has one for the present model.
    assert np.array_equal(result.done, present.done) and 0 < result.done.sum() < 150
    assert result.pushes.sum() > 150
    if large:
        # The sums of this model are large numbers: both kernels give the same ones.
        assert 2**48 < rule.largest <= relayed.LARGEST
        for number in range(8):
            rounds = int(result.rounds[number])
            sums = fast.checksums(puzzles[number], rounds)
            assert np.array_equal(sums, reference_checksums(fast, puzzles[number], rounds))


def test_the_neurons_of_a_rule_are_their_roles_at_a_rest():
    cases = [(2, made_up_rule(2, 2, 4, 5, seed), small_puzzles(40, seed=5)) for seed in (4, 5)]
    cases.append((2, heavy(made_up_rule(2, 2, 3, 4, 6)), small_puzzles(30, seed=6)))
    full = random_clues(random_solutions(3, seed=3), seed=4, smallest=20, largest=28)
    cases.append((3, made_up_rule(3, 2, 4, 4, 6), full))
    most = 0
    for order, rule, puzzles in cases:
        side = order * order
        fast = FastKernel(build(order, score=rule))
        groups = fast.model.groups
        result = solve(fast, puzzles, LIMIT)
        names = ["cand", "decide", "push", *NEW]
        numbers = np.concatenate([groups[name].ravel() for name in names])
        ends = np.cumsum([groups[name].size for name in names])
        rests = 0
        # The groups that the search reads when it starts a guess, and those before them.
        early = [name for name in NEW if name not in ("cell_pick", "first_cell", "branch")]
        for number, puzzle in enumerate(puzzles):
            y, _ = fast.record(puzzle, int(result.rounds[number]), numbers)
            parts = dict(zip(names, np.split(y, ends[:-1], axis=1), strict=True))
            # In each round, also when the search is not at rest: a guess is 0 or 1, and so
            # is a pick less what it has above 1.
            assert parts["branch"].max() <= 1
            assert set(np.unique(parts["pick"] - parts["pick_over"]).tolist()) <= {0, 1}
            most = max(most, int(parts["pick"].max()))
            # The round before each guess, and the last round: each group is its role.
            fired = np.flatnonzero(parts["decide"].any(axis=1))
            for at in [*(fired - 1).tolist(), len(y) - 1]:
                mine = rule.roles(parts["cand"][at] > 0, side)
                assert all((parts[name][at] == mine[name].ravel()).all() for name in NEW)
                rests += 1
            # The first pulse of a guess is 3 rounds before the guess. The search reads
            # `can_branch` in the round before this pulse: the groups up to the round 8 are
            # their roles there already.
            pulses = np.flatnonzero(parts["push"][:, 0])
            assert (pulses + 3 == fired).all()
            for at in (pulses - 1).tolist():
                mine = rule.roles(parts["cand"][at] > 0, side)
                assert all((parts[name][at] == mine[name].ravel()).all() for name in early)
                assert parts["can_branch"][at].tolist() == [1]
        assert rests > 2 * len(puzzles)
    # A pick is above 1 in some rounds: `pick_over` is needed.
    assert most > 1


def test_the_model_of_81_cells_with_the_largest_picks():
    # One mark that is the same for each open candidate, with a weight below 0 in the cost:
    # each open candidate is picked, and `pick` is twice the size of the cost. A cell adds
    # 9 of them. With the largest such numbers that a rule can have, the model still makes
    # the guesses of the plain search, and both kernels give the same sums.
    graph = graph_of(3)
    none, flat = np.zeros((0, 24), dtype=int), np.zeros((1, 24), dtype=int)
    rule = heavy(relayed.Rule(graph, relayed.Score(3, 8, none, [], flat, [1], [-1], [])))
    cost = int(rule.bounds[-1])
    assert rule.largest == 18 * (2 * cost + 1) + 2 and 2**51 < rule.largest <= 2**52
    with pytest.raises(ValueError, match="too large: a sum of its rule is"):
        scaled(rule, 1, 2)
    fast = FastKernel(build(3, score=rule))
    puzzles = random_clues(random_solutions(4, seed=5), seed=6, smallest=20, largest=26)
    puzzles = np.concatenate([puzzles, np.zeros((1, 81), dtype=np.uint8)])
    result = solve(fast, puzzles, LIMIT)
    assert (result.rounds > 0).all() and result.done.all() and result.pushes.sum() > 60
    for number, puzzle in enumerate(puzzles):
        events, full = plain_events(puzzle, 3, rule)
        assert full and model_events(fast, puzzle, int(result.rounds[number])) == events
        rounds = min(int(result.rounds[number]), 400)
        sums = fast.checksums(puzzle, rounds)
        assert np.array_equal(sums, reference_checksums(fast, puzzle, rounds))
    # With no clue each cell has 9 candidates: in the round before the first guess, the
    # neurons of each cell add 9 picks.
    names = ("decide", "pick", "pick_over", "cell_pick", "branch")
    groups = fast.model.groups
    numbers = np.concatenate([groups[name].ravel() for name in names])
    y, _ = fast.record(puzzles[-1], int(result.rounds[-1]), numbers)
    ends = np.cumsum([groups[name].size for name in names])
    decide, pick, over, cell, branch = np.split(y, ends[:-1], axis=1)
    at = int(np.flatnonzero(decide.any(axis=1))[0]) - 1
    assert (pick[at] == 2 * cost + 1).all() and (over[at] == 2 * cost).all()
    assert (cell[at] == 9).all() and branch[at].tolist() == [1] + [0] * 728


@pytest.mark.parametrize(("sends", "marks", "levels", "seed"), [(2, 5, 4, 0), (0, 3, 6, 1)])
def test_the_model_of_81_cells_with_a_rule(sends, marks, levels, seed):
    rule = made_up_rule(3, sends, marks, levels, seed)
    fast, present = FastKernel(build(3, score=rule)), FastKernel(build(3))
    hard = np.array([int(character) for character in HARD], dtype=np.uint8)
    no_solution = hard.copy()
    no_solution[1] = 2
    clues = random_clues(random_solutions(8, seed=8), seed=9, smallest=20, largest=30)
    puzzles = np.concatenate([clues, [hard, no_solution, np.zeros(81, dtype=np.uint8)]])
    result, other = solve(fast, puzzles, LIMIT), solve(present, puzzles, LIMIT)
    assert (result.rounds > 0).all()
    for number, puzzle in enumerate(puzzles):
        events, full = plain_events(puzzle, 3, rule)
        kinds = [kind for kind, _, _ in events]
        assert (result.pushes[number], result.pops[number]) == (
            kinds.count("guess"),
            kinds.count("back"),
        )
        assert model_events(fast, puzzle, int(result.rounds[number])) == events
        assert result.done[number] == full
        assert not full or correct(result.digits[number], puzzle, 3)
    assert result.failed.tolist() == [False] * 8 + [False, True, False]
    assert np.array_equal(result.done, other.done) and result.pops[8] > 20
    # The puzzle with one answer has the answer of the present model. Its search is another.
    assert np.array_equal(result.digits[8], other.digits[8])
    assert (result.pushes[8], result.pops[8]) != (other.pushes[8], other.pops[8])
    # The synapses alone hold the state of the search: with each y set to 0 at each rest,
    # the model gives the same result.
    wiped = solve(fast, puzzles, LIMIT, wipe=True)
    for name in ("digits", "done", "failed", "pushes", "pops"):
        assert np.array_equal(getattr(result, name), getattr(wiped, name))
    assert np.array_equal(wiped.wipes, result.pushes + result.pops + 1)
    # The properties of the family, as for the present model: whole numbers on edges.
    model = fast.model
    for weights in (model.gx_weight, model.gy_weight):
        assert weights.dtype == np.int64 and (weights != 0).all()
    assert model.token_emb.shape == (10, 28) and model.encoder.shape == (28, model.count)
    assert len(list(itertools.pairwise(rule.bounds))) == len(rule.score.levels)


# ---- A model with a form: the neurons of the net before a score --------------------------------


def block_outputs(rule, form, state, width):
    """Return, for each block of the net, the outputs that its neurons have with the tables
    of a rule in a state, and the outputs that the rule gives them as a normal program. The
    output of a neuron is the relu of the sum of its row for the outputs of its sources."""
    roles = rule.roles(state, width, form)
    roles |= {"cand": np.asarray(state, dtype=np.int64), "one": np.int64(1)}
    result = {}
    for name, table in relayed.tables(rule, form).items():
        targets, sources = relayed.BLOCKS[name]
        given = np.concatenate([np.ravel(roles[source]) for source in (*sources, "one")])
        wanted = np.concatenate([np.ravel(roles[target]) for target in targets])
        result[name] = (np.maximum(table.times(given), 0), wanted)
    return result


@pytest.mark.parametrize(
    ("order", "sends", "marks", "levels", "seed", "large"),
    [
        (2, 2, 4, 5, 0, False),
        (2, 0, 3, 2, 1, False),
        (2, 3, 2, 0, 2, False),
        (2, 2, 3, 4, 6, True),
        (3, 2, 3, 3, 3, False),
    ],
)
def test_the_tables_of_a_rule_give_the_outputs_of_its_blocks(
    order, sends, marks, levels, seed, large
):
    side = order * order
    rule = made_up_rule(order, sends, marks, levels, seed)
    rule = heavy(rule) if large else rule
    graph, mine = rule.graph, relayed.Form.of(rule.score)
    assert (mine.sends, mine.marks) == (sends, marks) and mine.levels <= levels
    wide = relayed.Form(mine.sends + 2, mine.marks + 3, mine.levels + 2)
    states = random_states(10, order, seed=seed + 7).reshape(10, -1)
    for form in (None, mine, wide):
        tables = relayed.tables(rule, form)
        assert list(tables) == list(relayed.BLOCKS)
        sizes = relayed.sizes_of(graph, mine if form is None else form)
        for name, table in tables.items():
            targets, sources = relayed.BLOCKS[name]
            rows = sum(sizes[target] for target in targets)
            assert table.shape == (rows, sum(sizes[source] for source in (*sources, "one")))
            # A weight is one edge of the model: it fits into 32 bits, and none is 0.
            assert (table.values != 0).all() and (np.abs(table.values) <= relayed.EDGE).all()
            places = table.rows * table.shape[1] + table.columns
            assert len(np.unique(places)) == len(places)
        opened = 0
        for state in states:
            for name, (outputs, wanted) in block_outputs(rule, form, state, side).items():
                assert np.array_equal(outputs, wanted), name
                opened += int(name == "in_open" and wanted.sum())
        assert opened > 20
    # A neuron that the score does not use has no weight: its row is empty.
    tables = relayed.tables(rule, wide)
    for name, used in (("sent", mine.sends), ("mark", mine.marks), ("level", mine.levels)):
        assert (tables[name].rows < used * graph.size).all()
    # The three blocks of the graph are the same for each score with these causes: also
    # for a score that sends fewer numbers.
    other = relayed.tables(made_up_rule(order, max(sends - 1, 0), marks, levels, seed + 50), wide)
    for name in ("count_cause", "in_open", "relay"):
        assert np.array_equal(tables[name].dense(), other[name].dense())
    assert not np.array_equal(tables["mark"].dense(), other["mark"].dense())
    if large:
        # Some thresholds of this rule are two edges: one from a neuron that is `BIG`.
        start = sum(sizes[name] for name in ("mark", "in_open", "big_open"))
        assert (tables["level"].columns == start).any() and max(rule.mark_gates) > 2**29


def group_of_each(model):
    """Return the name of the group of each neuron of a model."""
    names = np.empty(model.count, dtype=object)
    for name, numbers in model.groups.items():
        names[np.ravel(numbers)] = name
    return names


def edges_of(model):
    """Return the edges of the graph gx of a model: (target, source, weight)."""
    parts = (model.gx_target, model.gx_source, model.gx_weight)
    return set(zip(*(part.tolist() for part in parts), strict=True))


def test_a_model_with_a_form_has_the_same_neurons_for_each_score():
    rule, other = made_up_rule(2, 2, 4, 5, 0), made_up_rule(2, 1, 2, 1, 1)
    form = relayed.Form(3, 5, 6)
    empty = build(2, form=form)
    groups = empty.groups
    sizes = {name: groups[name].shape for name in ("sent", "relay", "mark", "level", "absent")}
    assert sizes == {"sent": (3, 64), "relay": (3, 64), "mark": (5, 64), "level": (6, 64)} | {
        "absent": (6,)
    }
    assert relayed.form_of(groups) == form and relayed.form_of(build(2).groups) is None
    # The blocks of the net: a pair of a group that learns and a group that it reads.
    pairs = set()
    for targets, sources in relayed.BLOCKS.values():
        pairs |= {(target, source) for target in targets for source in (*sources, "bias")}
    names = group_of_each(empty)
    plain = edges_of(empty)
    for score in (rule, other):
        model = build(2, score=score, form=form)
        assert model.count == empty.count and list(model.groups) == list(groups)
        assert all(np.array_equal(model.groups[name], groups[name]) for name in groups)
        for name in ("gy_target", "gy_value", "gy_weight", "gs_value", "gs_key", "drive"):
            assert np.array_equal(getattr(model, name), getattr(empty, name)), name
        # Each edge that is not in both models is an edge of a block.
        apart = edges_of(model) ^ plain
        assert len(apart) > 1000
        assert {(names[target], names[source]) for target, source, _ in apart} <= pairs
    # With no form, the model has the neurons that its score needs, and no other one.
    tight = build(2, score=rule, form=relayed.Form.of(rule.score))
    assert edges_of(build(2, score=rule)) == edges_of(tight) and tight.count < empty.count


def test_a_model_with_a_form_and_no_score_guesses_the_first_open_candidate():
    graph = graph_of(2)
    flat = relayed.flat(graph)
    assert flat.bounds.tolist() == [0] and relayed.Form.of(flat.score) == relayed.Form(0, 0, 0)
    for state in random_states(30, 2, seed=3).reshape(30, -1):
        can = np.flatnonzero(graph.open(state, graph.counts(state)))
        assert flat.choose(state) == (int(can[0]) if len(can) else None)
    puzzles = small_puzzles(80, seed=4)
    for form in (relayed.Form(0, 0, 0), relayed.Form(2, 3, 4)):
        fast = FastKernel(build(2, form=form))
        result = solve(fast, puzzles, LIMIT)
        assert (result.rounds > 0).all() and result.pushes.sum() > 80
        for number, puzzle in enumerate(puzzles):
            events, full = plain_events(puzzle, 2, flat)
            assert model_events(fast, puzzle, int(result.rounds[number])) == events
            assert result.done[number] == full


@pytest.mark.parametrize("large", [False, True])
def test_a_model_with_more_neurons_than_its_score_needs(large):
    # The neurons that the score does not use have no weight, and the model makes the
    # guesses of the plain search: also in each round of the neurons, at each rest.
    rule = made_up_rule(2, 2, 4, 5, 3)
    rule = heavy(rule) if large else rule
    form = relayed.Form(4, 7, 9)
    puzzles = small_puzzles(60, seed=8)
    fast = FastKernel(build(2, score=rule, form=form))
    groups = fast.model.groups
    result = solve(fast, puzzles, LIMIT)
    assert (result.rounds > 0).all() and result.pushes.sum() > 60
    names = ["cand", "decide", *NEW]
    numbers = np.concatenate([groups[name].ravel() for name in names])
    ends = np.cumsum([groups[name].size for name in names])
    rests = 0
    for number, puzzle in enumerate(puzzles):
        events, full = plain_events(puzzle, 2, rule)
        assert model_events(fast, puzzle, int(result.rounds[number])) == events
        assert result.done[number] == full
        if number < 12:
            y, _ = fast.record(puzzle, int(result.rounds[number]), numbers)
            parts = dict(zip(names, np.split(y, ends[:-1], axis=1), strict=True))
            fired = np.flatnonzero(parts["decide"].any(axis=1))
            for at in [*(fired - 1).tolist(), len(y) - 1]:
                mine = rule.roles(parts["cand"][at] > 0, 4, form)
                assert all((parts[name][at] == mine[name].ravel()).all() for name in NEW)
                rests += 1
    assert rests > 20


def test_a_form_that_does_not_fit_is_an_error():
    rule = made_up_rule(2, 2, 4, 3, 0)
    exact = relayed.Form.of(rule.score)
    assert exact == relayed.Form(2, 4, 3) and exact.holds(rule.score)
    state = random_states(1, 2, seed=1)[0].ravel()
    for small in (relayed.Form(1, 4, 3), relayed.Form(2, 3, 3), relayed.Form(2, 4, 2)):
        assert not small.holds(rule.score)
        for use in (relayed.tables, lambda *given: given[0].roles(state, 4, given[1]), None):
            with pytest.raises(ValueError, match="The form has too few neurons for the score"):
                build(2, score=rule, form=small) if use is None else use(rule, small)
    for wrong in ((-1, 0, 0), (1, 2.0, 3), (1, 2, True), (1, None, 2)):
        with pytest.raises(ValueError, match="of a form is a whole number, 0 or more"):
            relayed.Form(*wrong)
    # A form is for the net of this module: not for the classes of `choice.py`, and not for
    # a score of `scored.py`.
    with pytest.raises(ValueError, match="A form is for a model with the net of"):
        build(2, classes=choice.CLASSES, form=exact)
    with pytest.raises(ValueError, match="A form is for a model with the net of"):
        build(2, score=made_up_score(4, 3, 2, 0), form=exact)
    # A model with a form has the causes of its Sudoku: a rule with other causes does not
    # fit it, with a form too.
    with pytest.raises(ValueError, match="needs the causes of this Sudoku"):
        build(3, score=rule, form=exact)
