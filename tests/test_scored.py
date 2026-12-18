"""Tests of the choice of a guess with a score of a candidate (`scored.py`).

The tests compare the rule with a slow form of its text, and the model with the plain search
of `patterns.py`, guess by guess. The scores of these tests are made up: random whole
numbers. `tests/test_learned.py` has the scores that a training makes.
"""

import itertools
import json

import numpy as np
import pytest
from made_up import random_clues, random_solutions
from test_choice import HARD, causes_of, depths, model_events, random_states, small_puzzles

from bdh_sudoku.backtracking import answers, choice, circuit, patterns, scored
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.backtracking.fast import FastKernel, reference_checksums, solve

LIMIT = 1_000_000

# The groups of neurons of `scored.wire`, in the order of their rounds.
NEW = ("count_up", "count_places", "in_open", "mark", "level", "no_open")
NEW += ("absent", "can_branch", "pick", "pick_over", "cell_pick", "first_cell", "branch")


def made_up_score(side, marks, levels, seed):
    """Return a score with random weights, and with `levels` levels at most, each one the
    cost of some candidate: a cost can then be a level exactly."""
    rng = np.random.default_rng(seed)
    weights = rng.integers(-4, 5, size=(marks, 2 * (side - 1)))
    bias, out = rng.integers(-6, 7, size=marks), rng.integers(-3, 4, size=marks)
    plain = scored.Score(side, weights, bias, out, np.zeros(0, dtype=np.int64))
    cells = rng.integers(2, side + 1, size=400)
    others = rng.integers(1, side + 1, size=(400, 3))
    costs = np.unique(plain.costs(cells, others))
    chosen = np.unique(rng.choice(costs, size=min(levels, len(costs)), replace=False))
    return scored.Score(side, weights, bias, out, chosen)


def slow_cost(score, cell, others):
    """Return the cost of a candidate from the text of `scored.py`: `cell` is the number of
    the candidates of its cell, and `others` has the numbers of its three other causes."""
    side = score.side

    def counters(count):
        return [max(count - k + 1, 0) for k in range(2, side + 1)]

    code = counters(cell) + [sum(three) for three in zip(*map(counters, others), strict=True)]
    cost = 0
    for weights, bias, out in zip(score.marks, score.bias, score.out, strict=True):
        mark = sum(int(weight) * one for weight, one in zip(weights, code, strict=True))
        cost += int(out) * max(mark + bias, 0)
    return int(cost)


def slow_classes(alive, score, order):
    """Return the class of each candidate of a state (cells, side), or -1."""
    result = np.full(alive.shape, -1)
    for cell, digit in zip(*np.nonzero(alive), strict=True):
        mine, *others = [
            sum(alive[place] for place in cause) for cause in causes_of(cell, digit, order)
        ]
        if mine >= 2:
            cost = slow_cost(score, mine, others)
            result[cell, digit] = sum(cost > level for level in score.levels.tolist())
    return result


def correct(grid, clues, order):
    """Return if a grid is an answer of a puzzle."""
    side = order * order
    lines = np.asarray(grid)[circuit.units(order)]
    full = (np.sort(lines, axis=1) == np.arange(1, side + 1)).all()
    return bool(full and (grid[clues > 0] == clues[clues > 0]).all())


def test_a_score_has_whole_numbers_and_the_forms_of_its_marks():
    marks, bias, out = np.ones((2, 6), dtype=int), np.zeros(2, dtype=int), np.ones(2, dtype=int)
    score = scored.Score(4, marks.tolist(), bias, out, [3, 5])
    assert score.marks.dtype == score.levels.dtype == np.int64 and score.levels.tolist() == [3, 5]
    # A score with no level and one with no mark: each candidate has the class 0.
    flat = scored.Score(4, marks, bias, out, [])
    assert flat.classes_of([2, 4], [[2, 2, 3]] * 2).tolist() == [0, 0]
    none = scored.Score(4, np.zeros((0, 6), dtype=int), [], [], [-1])
    assert none.costs(3, [2, 2, 4]) == 0 and none.classes_of(3, [2, 2, 4]) == 1
    with pytest.raises(ValueError, match="`marks` of a score are whole numbers"):
        scored.Score(4, marks + 0.5, bias, out, [3])
    with pytest.raises(ValueError, match="`levels` of a score are whole numbers"):
        scored.Score(4, marks, bias, out, [3.0])
    for wrong in ((marks[:, :5], bias, out), (marks, bias[:1], out), (marks, bias, out[:1])):
        with pytest.raises(ValueError, match="do not have the forms of its marks"):
            scored.Score(4, *wrong, [3])
    with pytest.raises(ValueError, match="do not have the forms of its marks"):
        scored.Score(9, marks, bias, out, [3])
    for levels in ([3, 3], [5, 3], [-(2**51), 2**51, 0]):
        with pytest.raises(ValueError, match="The levels of a score rise"):
            scored.Score(4, marks, bias, out, levels)
    # A score comes back from the lists of a text file, also one with no mark.
    for one in (score, flat, none):
        back = scored.Score.of(4, json.loads(json.dumps(one.lists())))
        assert back.lists() == one.lists() and back.marks.shape == one.marks.shape
        assert back.marks.dtype == back.levels.dtype == np.int64
    assert none.marks.shape == (0, 6) and none.lists()["marks"] == []
    # A list with a number that is no whole number is an error, and not a number near it.
    lists = score.lists()
    for name, wrong in (("marks", [[1, 1, 1, 1, 1, 1.5]] * 2), ("out", [1, 2.0])):
        with pytest.raises(ValueError, match=f"`{name}` of a score are whole numbers"):
            scored.Score.of(4, lists | {name: wrong})
    with pytest.raises(ValueError, match="`bias` of a score are whole numbers"):
        scored.Score(4, marks, np.array([True, False]), out, [3])


def test_a_score_with_a_sum_that_is_too_large_is_an_error():
    marks, zero = np.ones((2, 6), dtype=int), np.zeros(2, dtype=int)
    # A number that 64 bits with a sign do not hold is no other number.
    for wrong in (np.array([2**63, 1], dtype=np.uint64), [2**64, 1], [-(2**70), 1]):
        with pytest.raises(ValueError, match="`out` of a score are too large"):
            scored.Score(4, marks, zero, wrong, [])
    with pytest.raises(ValueError, match="`levels` of a score are too large"):
        scored.Score(4, marks, zero, [1, 1], [2**62, -(2**62) - 1])
    assert scored.LARGEST == 2**52
    # Each number is small, but the cost is 32 marks of 2**28 times 2**30: 2**63.
    wide = np.tile([0, 2**28, -(2**28), 0, 0, 0], (32, 1))
    with pytest.raises(ValueError, match="too large: a sum of its rule is"):
        scored.Score(4, wide, np.zeros(32, dtype=int), np.full(32, 2**30), [])
    # A cost of -2**54: a float does not hold that cost and that cost plus 1 apart.
    with pytest.raises(ValueError, match="too large: a sum of its rule is"):
        scored.Score(4, [[0] * 6], [2**27], [-(2**27)], [0])
    # The number that no sum is above: for one mark, the sum of the weights times the
    # largest counters (3, 2, 1 for the cell and 9, 6, 3 for the other causes), the bias,
    # and this times the weight in the cost.
    one = scored.Score(4, [[1, -2, 0, 0, 3, 0]], [-5], [-7], [-40, 11])
    mark = 1 * 3 + 2 * 2 + 3 * 6 + 5
    assert one.largest() == 2 * 5 * (mark + 1) + 8 * (7 * mark + 40 + 1)
    assert type(one.largest()) is int and scored.Score(4, marks[:0], [], [], []).largest() == 18
    # The largest sum of the neurons of this score is not above it, in each state.
    states = random_states(40, 2, seed=1)
    roles = [scored.roles(alive, one, 2) for alive in states]
    assert max(int(np.abs(part[name]).max()) for part in roles for name in NEW) < one.largest()


def test_the_model_of_a_score_with_large_sums_in_both_kernels():
    # Two marks with large weights in the cost take each other back: each cost is that of
    # the small marks, but a sum of the model is near 2**50 on its way. The model makes the
    # guesses of the plain search, and both kernels give the same numbers.
    small = made_up_score(4, 3, 3, 0)
    large = np.array([[2**16, 0, 0, 0, 0, 0]] * 2)
    marks = np.concatenate([large[:1], small.marks, large[1:]])
    bias = [0, *small.bias.tolist(), 0]
    out = [2**30, *small.out.tolist(), -(2**30)]
    score = scored.Score(4, marks, bias, out, small.levels)
    assert 2**50 < score.largest() <= scored.LARGEST
    form = patterns.Form(answers.known_causes(2), 4, 4)
    assert score.classes(form) == small.classes(form) and len(score.classes(form)) > 1
    puzzles = small_puzzles(40, seed=3)
    fast, less = FastKernel(build(2, score=score)), FastKernel(build(2, score=small))
    result, right = solve(fast, puzzles, LIMIT), solve(less, puzzles, LIMIT)
    assert np.array_equal(result.pushes, right.pushes) and result.pushes.sum() > 40
    assert np.array_equal(result.digits, right.digits) and result.done.any()
    for number, puzzle in enumerate(puzzles[:12]):
        rounds = int(result.rounds[number])
        assert model_events(fast, puzzle, rounds) == plain_events(puzzle, 2, small)[0]
        sums = fast.checksums(puzzle, rounds)
        assert np.array_equal(sums, reference_checksums(fast, puzzle, rounds))
    # With weights 16 times as large, the sums are too large, and the score is an error.
    with pytest.raises(ValueError, match="too large: a sum of its rule is"):
        scored.Score(4, np.where(marks == 2**16, 2**20, marks), bias, out, small.levels)


def test_the_cost_and_the_class_of_a_candidate():
    rng = np.random.default_rng(0)
    for side, seed in ((4, 1), (9, 2), (9, 3)):
        score = made_up_score(side, 5, 4, seed)
        assert score.counters([0, 1, 2, side]).tolist() == [
            [max(count - k + 1, 0) for k in range(2, side + 1)] for count in (0, 1, 2, side)
        ]
        cells = rng.integers(1, side + 1, size=300)
        others = rng.integers(0, side + 1, size=(300, 3))
        costs, classes = score.costs(cells, others), score.classes_of(cells, others)
        slow = [slow_cost(score, int(cell), three) for cell, three in zip(cells, others.tolist())]
        assert costs.tolist() == slow and costs.dtype == np.int64 and len(set(slow)) > 20
        # A cost that is a level exactly is not above it.
        assert classes.tolist() == [sum(cost > level for level in score.levels) for cost in slow]
        assert set(classes.tolist()) == set(range(len(score.levels) + 1))
        assert np.isin(score.levels, costs).any()
        # The three other causes share their weights: their order does not count.
        assert (score.costs(cells, others[:, ::-1]) == costs).all()
        # More axes in front.
        many = score.costs(cells.reshape(3, 100), others.reshape(3, 100, 3))
        assert (many == costs.reshape(3, 100)).all()
        # The bounds: the levels, and a number that no cost of a candidate with a mark is
        # above. Such a candidate is in a cell with 2 or more candidates, and each of its
        # other causes has 1 or more.
        threes = itertools.combinations_with_replacement(range(1, side + 1), 3)
        real = [slow_cost(score, cell, three) for three in threes for cell in range(2, side + 1)]
        bounds = score.bounds()
        assert bounds[:-1].tolist() == score.levels.tolist() and bounds.dtype == np.int64
        assert bounds[-1] == max(real) > score.levels[-1]
        tables = (score.marks, score.bias, score.out)
        assert scored.Score(side, *tables, []).bounds().tolist() == [max(real)]
        # A last level above each cost is the last bound too.
        above = [int(score.levels[0]), max(real) + 5]
        assert scored.Score(side, *tables, above).bounds().tolist() == [*above, max(real) + 5]


def test_the_classes_of_a_state_and_the_guess():
    for order, seed in ((2, 4), (3, 5)):
        side = order * order
        score = made_up_score(side, 4, 5, seed)
        states = random_states(12, order, seed=30 + order)
        many = scored.classes_of(states, score, order)
        with_class = 0
        for number, state in enumerate(states):
            slow = slow_classes(state, score, order)
            mine = scored.classes_of(state, score, order)
            assert (mine == slow).all() and (many[number] == slow).all()
            with_class += int((slow >= 0).sum())
            # The guess: the first candidate of the best class that a candidate has.
            guess = scored.choose(state, score, order)
            if (slow < 0).all():
                assert guess is None
            else:
                first = np.argwhere(slow == slow[slow >= 0].min())[0]
                assert guess == (int(first[0]), int(first[1]))
        assert with_class > 200
        # A state with one candidate or none in each cell has no guess.
        single = np.eye(side, dtype=bool)[np.zeros(side * side, dtype=int)]
        assert scored.choose(single, score, order) is None


def test_the_rule_as_classes_of_patterns():
    for order, seed in ((2, 6), (3, 7), (3, 8)):
        side = order * order
        score = made_up_score(side, 4, 6, seed)
        found = answers.known_causes(order)
        form = patterns.Form(found, side, side)
        rule = score.classes(form)
        names = [name for group in rule for name in group]
        assert sorted(names) == sorted(form.names(fewer=True)) and all(rule)
        assert len(rule) <= len(score.levels) + 1
        ranks = form.ranks(rule)
        shown = set()
        for state in random_states(10, order, seed=40 + seed):
            slow = slow_classes(state, score, order).ravel()
            codes = form.codes(state.ravel())
            assert ((codes >= 0) == (slow >= 0)).all()
            there = slow >= 0
            # The same order of the candidates: a better class is a better rank.
            pairs = set(zip(slow[there].tolist(), ranks[codes[there]].tolist(), strict=True))
            shown |= pairs
        classes, mine = zip(*sorted(shown), strict=True)
        assert len(set(classes)) == len(shown) == len(set(mine)) > 2 and list(mine) == sorted(mine)
    cells = [cause for cause in found if cause[0] // 9 == cause[1] // 9]
    for cap, causes in ((3, found), (9, cells)):
        with pytest.raises(ValueError, match="the side as its cap, and three other causes"):
            score.classes(patterns.Form(causes, 9, cap))


def test_the_roles_of_the_neurons_of_a_score():
    for order, marks, levels, seed in ((2, 3, 4, 9), (3, 4, 3, 10), (2, 2, 0, 11)):
        side = order * order
        score = made_up_score(side, marks, levels, seed)
        count = len(score.levels)
        states = random_states(20, order, seed=50 + seed)
        many = scored.roles(states, score, order)
        assert set(many) == set(NEW)
        model = build(order, score=score)
        for number, state in enumerate(states):
            mine = scored.roles(state, score, order)
            for name in NEW:
                assert (mine[name] == many[name][number]).all() and mine[name].dtype == np.int64
                assert mine[name].shape == (model.groups[name].shape or (1,)), name
            slow = slow_classes(state, score, order)
            cells, places = state.sum(axis=1), state[circuit.units(order)].sum(axis=1)
            for step in range(side - 1):
                assert (mine["count_up"][step] == np.maximum(cells - step - 1, 0)).all()
                assert (mine["count_places"][step] == np.maximum(places - step - 1, 0)).all()
            assert (mine["in_open"] == (slow >= 0)).all()
            # The cost of a candidate with a mark is the sum of its marks with the weights.
            costs = np.tensordot(score.out, mine["mark"], axes=1)
            for cell, digit in zip(*np.nonzero(slow >= 0), strict=True):
                four = causes_of(cell, digit, order)
                three = [sum(state[place] for place in cause) for cause in four]
                assert costs[cell, digit] == slow_cost(score, three[0], three[1:])
            assert not mine["mark"][:, slow < 0].any() and (mine["mark"] >= 0).all()
            # A level of a candidate with a mark: the level plus 1 less the cost, or 0.
            for level in range(count):
                room = np.where(slow >= 0, score.levels[level] + 1 - costs, 0)
                assert (mine["level"][level] == np.maximum(room, 0)).all()
                assert ((mine["level"][level] > 0) == ((slow >= 0) & (slow <= level))).all()
            assert mine["no_open"].tolist() == [int(not (slow >= 0).any())]
            under = [bool(((slow >= 0) & (slow <= level)).any()) for level in range(count)]
            assert mine["absent"].tolist() == [int(not one) for one in under]
            best = slow[slow >= 0].min() if (slow >= 0).any() else -2
            picked = slow == best
            # The bound is the level of the best class that a candidate has. The last class
            # has no level: its bound is a number that no cost is above.
            bound = score.bounds()[max(best, 0)]
            assert not (slow >= 0).any() or costs[slow >= 0].max() <= score.bounds()[-1]
            room = np.where(slow >= 0, bound + 1 - costs, 0)
            assert (mine["pick"] == np.maximum(room, 0)).all()
            assert (mine["pick_over"] == np.maximum(room - 1, 0)).all()
            assert (mine["pick"] - mine["pick_over"] == picked).all()
            assert (mine["cell_pick"] == picked.sum(axis=1)).all()
            first = np.flatnonzero(picked.any(axis=1))
            first = first[0] if len(first) else side * side
            assert (mine["first_cell"] == (np.arange(side * side) <= first)).all()
            guess = scored.choose(state, score, order)
            assert mine["can_branch"].tolist() == [int(guess is not None)]
            assert mine["branch"].sum() == (guess is not None)
            assert guess is None or mine["branch"][guess] == 1


def test_the_groups_and_the_times_of_a_score():
    for order, marks, levels in ((2, 3, 4), (3, 5, 2), (2, 1, 0)):
        side = order * order
        cells = side * side
        score = made_up_score(side, marks, levels, seed=12)
        count = len(score.levels)
        present, model = build(order), build(order, score=score)
        old = {"two_up", "three_up", "pair", "open", "pick_pair", "pick_open"}
        assert set(present.groups) - set(model.groups) == old
        assert set(model.groups) - set(present.groups) == set(NEW) - set(present.groups)
        assert set(scored.ROLES) - set(model.groups) == {"on"}
        assert set(model.groups) <= set(scored.ROLES)
        for name, shape in (
            ("count_up", (side - 1, cells)),
            ("count_places", (side - 1, 3 * side, side)),
            ("mark", (marks, cells, side)),
            ("level", (count, cells, side)),
            ("absent", (count,)),
            ("no_open", ()),
        ):
            assert model.groups[name].shape == shape
        # The new groups: side - 1 counters for each of 4 * cells causes, the marks and
        # `in_open`, 1 neuron of each level for each candidate and 1 more, and the neurons
        # of the pick.
        new = (side - 1) * 4 * cells + (marks + 1 + count) * cells * side + count + 1
        new += 2 * cells * side + 2 * cells
        assert model.count - present.count == new - (2 + 4) * cells
        # The search does not read `can_branch` before the round 5 after the last change of
        # the candidates, and `branch` not before the round 8 (`parts.Search`, with the
        # window of `circuit.py`): each has its last change by then.
        gone = set() if count else {"level", "absent"}
        names = ["cand", *(name for name in NEW if name not in gone)]
        rounds = depths(model, list(names))
        assert (rounds["count_up"], rounds["count_places"]) == (1, 1)
        assert (rounds["in_open"], rounds["mark"], rounds["no_open"]) == (2, 2, 3)
        assert rounds["can_branch"] == 4 <= circuit.WINDOW
        if count:
            assert (rounds["level"], rounds["absent"]) == (3, 4)
            assert (rounds["pick"], rounds["pick_over"]) == (5, 5)
            assert (rounds["cell_pick"], rounds["first_cell"], rounds["branch"]) == (6, 7, 8)
        else:
            assert (rounds["pick"], rounds["cell_pick"], rounds["branch"]) == (3, 4, 6)
        assert rounds["branch"] <= circuit.WINDOW + 3
        # Each weight of the model is a whole number.
        for weights in (model.gx_weight, model.gy_weight):
            assert weights.dtype == np.int64 and (weights != 0).all()
    with pytest.raises(ValueError, match="The score is for a Sudoku with the side 4"):
        build(3, score=score)
    with pytest.raises(ValueError, match="an order of the classes or a score, and not both"):
        build(2, classes=choice.CLASSES, score=score)


def plain_events(puzzle, order, score):
    """Return the events of the plain search with a score for a puzzle, and if it ends with
    one candidate in each cell."""
    side = order * order
    found = answers.known_causes(order)
    tables, form = answers.search_tables(found, order), patterns.Form(found, side, side)
    events = []
    state = answers.clue_state(puzzle, side)
    ranks = form.ranks(score.classes(form))
    full = patterns.rule_search(state, tables, form, ranks, LIMIT, events=events)[2]
    return events, full


@pytest.mark.parametrize(
    ("marks", "levels", "seed", "shift"),
    [
        (5, 4, 0, None),
        (3, 7, 1, None),
        (1, 1, 2, None),
        (4, 0, 3, None),
        (4, 3, 4, -1),
        (4, 3, 5, 0),
    ],
)
def test_the_model_makes_the_guesses_of_the_plain_search(marks, levels, seed, shift):
    puzzles = small_puzzles(150, seed=2)
    present = solve(FastKernel(build(2)), puzzles, LIMIT)
    score = made_up_score(4, marks, levels, seed)
    if shift is not None:
        # One more mark that is 1 for each candidate moves each cost and each level by the
        # same number: the rule is the same, and the last level is -1 or 0. Sums of the
        # levels then have a weight 0, which is no edge of the model.
        form = patterns.Form(answers.known_causes(2), 4, 4)
        before, move = score.classes(form), shift - int(score.levels[-1])
        marks = np.concatenate([score.marks, np.zeros((1, 6), dtype=np.int64)])
        bias, out = [*score.bias.tolist(), 1], [*score.out.tolist(), move]
        score = scored.Score(4, marks, bias, out, score.levels + move)
        assert score.classes(form) == before and len(before) > 1 and score.levels[-1] == shift
    fast = FastKernel(build(2, score=score))
    result = solve(fast, puzzles, LIMIT)
    assert (result.rounds > 0).all()
    for number, puzzle in enumerate(puzzles):
        events, full = plain_events(puzzle, 2, score)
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
    # A puzzle has an answer for this model if it has one for the present model. A puzzle
    # of 16 cells needs few guesses that the search takes back: the test of 81 cells has
    # those.
    assert np.array_equal(result.done, present.done) and 0 < result.done.sum() < 150
    assert result.pushes.sum() > 150


def test_the_neurons_of_a_score_are_their_roles_at_a_rest():
    cases = [(2, made_up_score(4, 4, 5, seed), small_puzzles(40, seed=5)) for seed in (4, 5)]
    full = random_clues(random_solutions(3, seed=3), seed=4, smallest=20, largest=28)
    cases.append((3, made_up_score(9, 4, 4, 6), full))
    most = 0
    for order, score, puzzles in cases:
        fast = FastKernel(build(order, score=score))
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
                alive = parts["cand"][at].reshape(groups["cand"].shape) > 0
                mine = scored.roles(alive, score, order)
                assert all((parts[name][at] == mine[name].ravel()).all() for name in NEW)
                rests += 1
            # The first pulse of a guess is 3 rounds before the guess. The search reads
            # `can_branch` in the round before this pulse: the groups up to the round 5 are
            # their roles there already.
            pulses = np.flatnonzero(parts["push"][:, 0])
            assert (pulses + 3 == fired).all()
            for at in (pulses - 1).tolist():
                alive = parts["cand"][at].reshape(groups["cand"].shape) > 0
                mine = scored.roles(alive, score, order)
                assert all((parts[name][at] == mine[name].ravel()).all() for name in early)
                assert parts["can_branch"][at].tolist() == [1]
        assert rests > 2 * len(puzzles)
    # A pick is above 1 in some rounds: `pick_over` is needed.
    assert most > 1


@pytest.mark.parametrize(("marks", "levels", "seed"), [(5, 4, 0), (3, 6, 1)])
def test_the_model_of_81_cells_with_a_score(marks, levels, seed):
    score = made_up_score(9, marks, levels, seed)
    fast, present = FastKernel(build(3, score=score)), FastKernel(build(3))
    hard = np.array([int(character) for character in HARD], dtype=np.uint8)
    no_solution = hard.copy()
    no_solution[1] = 2
    clues = random_clues(random_solutions(8, seed=8), seed=9, smallest=20, largest=30)
    puzzles = np.concatenate([clues, [hard, no_solution, np.zeros(81, dtype=np.uint8)]])
    result, other = solve(fast, puzzles, LIMIT), solve(present, puzzles, LIMIT)
    assert (result.rounds > 0).all()
    for number, puzzle in enumerate(puzzles):
        events, full = plain_events(puzzle, 3, score)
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
