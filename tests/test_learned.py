"""Tests of the training of a score of a candidate (`learned.py`).

The tests compare each step of a turn with a slow form of its text, fit nets to made-up
costs, and run the training in turns at 16 cells. A test of a training holds for more than
one seed.
"""

import itertools

import numpy as np
import pytest
from test_choice import model_events

from bdh_sudoku.backtracking import answers, learned, patterns, scored
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.backtracking.fast import FastKernel, solve

LIMIT = 100_000
# Small numbers for a training of the tests.
FEW = {"puzzles": 150, "states": 300, "tried": 3, "least": 10, "turns": 3}
FEW |= {"marks": 12, "steps": 3000, "classes": 6}


def made_up_costs(states, form, value, seed, noise=0.0):
    """Return made-up costs in the form of `patterns.costs_of`: each state has some
    patterns of `form`, and a pattern has 1 to 3 costs near exp(hard + value(name)), where
    `hard` is a random number of the state."""
    rng = np.random.default_rng(seed)
    names = form.names()
    costs = []
    for _ in range(states):
        hard = rng.uniform(1, 4)
        chosen = rng.choice(len(names), size=rng.integers(2, 7), replace=False)
        state = []
        for number in np.sort(chosen):
            mean = hard + value(names[number])
            tried = np.exp(mean + noise * rng.normal(size=rng.integers(1, 4)))
            state.append((form.code(names[number]), tried.tolist()))
        costs.append(sorted(state))
    return costs


def pair_value(name):
    """A made-up cost of a pattern that is no sum over its causes: a cell with 2 candidates
    is cheap, and cheaper with exactly one other cause with 2 candidates."""
    cell, _, others = name.partition(":")
    pairs = others.count("2")
    return (0.0 if cell == "2" else 0.8) + {0: 0.3, 1: 0.0}.get(pairs, 0.5) + 0.05 * int(others[-1])


def test_the_numbers_of_the_causes_of_a_pattern():
    form = patterns.Form(answers.known_causes(3), 9, 9)
    names = ["2:234", "9:999", "3:22", "4:7", "5:"]
    codes = [form.code(name) for name in names]
    assert learned.counts_of(form, codes).tolist() == [
        [2, 2, 3, 4],
        [9, 9, 9, 9],
        [3, 1, 2, 2],
        [4, 1, 1, 7],
        [5, 1, 1, 1],
    ]
    assert learned.counts_of(form, []).shape == (0, 4)


def test_the_targets_and_the_values_of_the_patterns():
    form = patterns.Form(answers.known_causes(2), 4, 4)
    costs = made_up_costs(60, form, pair_value, seed=0, noise=0.4)
    codes, targets = learned.targets_of(costs)
    assert codes == sorted({code for state in costs for code, _ in state}) and len(codes) > 20
    assert targets.shape == (60, len(codes))
    for state, row in zip(costs, targets, strict=True):
        mine = dict(state)
        for code, target in zip(codes, row, strict=True):
            # The logarithm of the mean of the costs, and not the mean of their logarithms.
            if code in mine:
                assert target == pytest.approx(np.log(np.mean(mine[code])))
            else:
                assert np.isnan(target)
    two = learned.targets_of([[(7, [1.0, 9.0]), (9, [4.0])]])
    assert two[0] == [7, 9] and two[1][0] == pytest.approx([np.log(5.0), np.log(4.0)])
    none = learned.targets_of([])
    assert none[0] == [] and none[1].shape == (0, 0)
    # The values: the least squares answer of target = number of the state + value of the
    # pattern, here with a column of 0 and 1 for each state and for each pattern.
    values = learned.values_of(targets)
    there = ~np.isnan(targets)
    lines, right = [], []
    for state, pattern in zip(*np.nonzero(there), strict=True):
        line = np.zeros(len(targets) + len(codes))
        line[state] = line[len(targets) + pattern] = 1
        lines.append(line)
        right.append(targets[state, pattern])
    slow = np.linalg.lstsq(np.array(lines), np.array(right), rcond=None)[0][len(targets) :]
    assert values == pytest.approx(slow - slow.mean()) and abs(values.mean()) < 1e-12
    # With no noise, the values are the made-up ones, but for one number for all of them.
    exact = learned.targets_of(made_up_costs(60, form, pair_value, seed=0))
    truth = np.array([pair_value(form.name(code)) for code in exact[0]])
    assert learned.values_of(exact[1]) == pytest.approx(truth - truth.mean())
    # States with both do not join the first two patterns with the last two: no values.
    apart = np.array([[1.0, 2.0, np.nan, np.nan], [np.nan, np.nan, 3.0, 5.0]])
    assert learned.values_of(apart) is None
    # One more state joins them: the pattern 1 costs 1 more than the pattern 0, the pattern
    # 2 costs 0.5 more than the pattern 1, and the pattern 3 costs 2 more than the pattern 2.
    joined = np.vstack([apart, [[np.nan, 2.0, 2.5, np.nan]]])
    assert learned.values_of(joined) == pytest.approx([-1.5, -0.5, 0.0, 2.0])
    assert learned.values_of(none[1]) is None
    # Many states with the same three patterns, and two other patterns apart from them: no
    # values. The sums of the thirds of these states are not exact, and that changes nothing.
    rng = np.random.default_rng(1)
    many = np.full((3000, 5), np.nan)
    many[:2000, :3] = rng.normal(size=(2000, 3))
    many[2000:, 3:] = rng.normal(size=(1000, 2))
    assert learned.values_of(many) is None
    many[-1, 2] = 0.0
    assert learned.values_of(many) is not None
    # A pattern that no state has is joined with no other one.
    assert learned.values_of(np.array([[1.0, 2.0, np.nan], [0.0, 1.0, np.nan]])) is None


def test_the_weights_and_the_square_form_of_the_loss():
    rng = np.random.default_rng(3)
    targets = rng.normal(size=(40, 9))
    targets[rng.random(size=targets.shape) < 0.5] = np.nan
    targets[:, 0] = np.where(np.isnan(targets).all(axis=1), 0.0, targets[:, 0])
    values = rng.normal(size=9)
    # The weight of a pattern is the number of its states: each state counts the same.
    even = learned.weights_of(targets, values, 0.3, 0.0)
    assert even.tolist() == (~np.isnan(targets)).sum(axis=0).tolist() and even.max() > 10
    # With `near`, a state counts more for a pattern that is near its best one.
    weights = learned.weights_of(targets, values, 0.3, 4.0)
    slow = np.zeros(9)
    for row in targets:
        mine = [number for number in range(9) if not np.isnan(row[number])]
        best = min(values[number] for number in mine)
        for number in mine:
            slow[number] += 1 + 4.0 * (values[number] <= best + 0.3)
    assert weights == pytest.approx(slow) and (weights > even).any()
    # With no width, only the best pattern of a state is near it.
    alone = learned.weights_of(targets, values, 0.0, 1.0) - even
    assert alone.sum() == len(targets) and set(alone.tolist()) <= set(range(41))
    # The loss: the mean, with the weights, of the square of value less cost, after both
    # have lost their mean with the weights.
    shape = learned.square(values, weights)
    for _ in range(5):
        costs = rng.normal(size=9)
        rest = values - costs
        rest = rest - weights @ rest / weights.sum()
        slow = float(weights @ rest**2 / weights.sum())
        assert learned.loss_of(costs, shape) == pytest.approx(slow)
        # One number more for each pattern changes nothing.
        assert learned.loss_of(costs + 3.5, shape) == pytest.approx(slow)
    assert learned.loss_of(values, shape) == pytest.approx(0, abs=1e-12)
    assert learned.loss_of(values - 7, shape) == pytest.approx(0, abs=1e-9)
    assert learned.loss_of(np.zeros(9), shape) > 0.1
    # A pattern with no weight does not count.
    other = values.copy()
    other[2] += 5
    cut = weights.copy()
    cut[2] = 0
    assert learned.loss_of(other, learned.square(values, cut)) == pytest.approx(0, abs=1e-12)
    assert learned.loss_of(other, learned.square(values, np.zeros(9))) == 0


def fitted(form, costs, marks, steps, seeds):
    """Return the parts of the fit of a turn for made-up costs."""
    codes, targets = learned.targets_of(costs)
    values = learned.values_of(targets)
    shape = learned.square(values, learned.weights_of(targets, values, 0.05, 0.0))
    counts = learned.counts_of(form, codes)
    code = scored.inputs(counts[:, 0], counts[:, 1:], form.side).astype(float)
    return codes, shape, counts, code, learned.fit(code, shape, marks, steps, seeds)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_fit_and_its_whole_numbers(seed):
    side = 4
    form = patterns.Form(answers.known_causes(2), side, side)
    costs = made_up_costs(400, form, pair_value, seed, noise=0.2)
    codes, shape, counts, code, weights = fitted(form, costs, 12, 6000, [seed, 7])
    none = learned.loss_of(np.zeros(len(codes)), shape)
    assert [one.shape for one in weights] == [(12, 6), (12,), (12,)]
    cost = np.maximum(code @ weights[0].T + weights[1], 0) @ weights[2]
    loss = learned.loss_of(cost, shape)
    # The made-up cost is no sum over the causes: the marks are needed, and they get most
    # of it.
    assert 0 <= loss < 0.3 * none
    again = learned.fit(code, shape, 12, 6000, [seed, 7])
    assert all(np.array_equal(one, two) for one, two in zip(weights, again, strict=True))
    other = learned.fit(code, shape, 12, 6000, [seed, 8])
    assert not np.array_equal(weights[0], other[0])
    # With no step, the weights are the random numbers of the start.
    start = learned.fit(code, shape, 12, 0, [seed, 7])
    assert learned.loss_of(np.maximum(code @ start[0].T + start[1], 0) @ start[2], shape) > loss
    # The whole numbers: a cost of them is about `fine` times a cost of the fit.
    marks, bias, out = learned.whole(weights, code, shape, 256, 2**20)
    assert marks.dtype == bias.dtype == out.dtype == np.int64
    assert 0 < len(bias) <= 12 and marks.shape == (len(bias), 6) and out.shape == bias.shape
    assert np.abs(marks).max() == 256 and (np.abs(marks).max(axis=1) >= 255).all() and out.all()
    score = scored.Score(side, marks, bias, out, [])
    mine = score.costs(counts[:, 0], counts[:, 1:])
    assert (mine == np.maximum(code @ marks.T + bias, 0) @ out).all()
    rounded = learned.loss_of(mine / 2**20, shape)
    assert rounded < 0.35 * none
    assert (np.maximum(code @ marks.T + bias, 0) > 0).any(axis=0).all()
    # The cheapest patterns of the made-up cost are the cheapest of the score.
    truth = np.array([pair_value(form.name(one)) for one in codes])
    cheap, dear = mine[truth < 0.3], mine[truth > 1.0]
    assert len(cheap) and len(dear) and cheap.max() < dear.min()
    # A rough scale and a rough unit of the cost lose more.
    rough = learned.whole(weights, code, shape, 1, 2)
    lost = scored.Score(side, *rough, []).costs(counts[:, 0], counts[:, 1:]) / 2
    assert learned.loss_of(lost, shape) > rounded


def test_the_slopes_of_the_loss_and_the_steps_of_the_fit():
    rng = np.random.default_rng(5)
    code = rng.integers(0, 4, size=(7, 5)).astype(float)
    shape = learned.square(rng.normal(size=7), rng.integers(1, 6, size=7))

    def loss(tables):
        return learned.loss_of(np.maximum(code @ tables[0].T + tables[1], 0) @ tables[2], shape)

    def moved(tables, number, place, step):
        new = [one.copy() for one in tables]
        new[number][place] += step
        return new

    # Each weight of a net: the slope is the change of the loss for a small change of the
    # weight. No mark of a pattern is near 0, where the loss has a bend.
    weights = [rng.normal(size=(3, 5)), rng.normal(size=3), rng.normal(size=3)]
    hidden = code @ weights[0].T + weights[1]
    assert (np.abs(hidden) > 1e-3).all() and (hidden > 0).any() and (hidden < 0).any()
    slopes = learned.slopes_of(code, shape, weights)
    assert [one.shape for one in slopes] == [(3, 5), (3,), (3,)]
    for number, slope in enumerate(slopes):
        assert np.abs(slope).max() > 1e-3
        for place in np.ndindex(slope.shape):
            up, down = moved(weights, number, place, 1e-6), moved(weights, number, place, -1e-6)
            slow = (loss(up) - loss(down)) / 2e-6
            assert slope[place] == pytest.approx(slow, rel=1e-5, abs=1e-8)
    # Two steps of the fit from its start, with the rule of Adam and the rate of each step:
    # the whole rate in the first of two steps, and half of it in the second one.
    start = learned.fit(code, shape, 3, 0, [1, 2])
    first = learned.slopes_of(code, shape, start)
    one = [table - 0.01 * slope / (np.abs(slope) + 1e-8) for table, slope in zip(start, first)]
    two = learned.fit(code, shape, 3, 2, [1, 2])
    second = learned.slopes_of(code, shape, one)
    for table, before, old, new in zip(two, one, first, second, strict=True):
        mean = (0.9 * 0.1 * old + 0.1 * new) / (1 - 0.9**2)
        wide = (0.999 * 0.001 * old**2 + 0.001 * new**2) / (1 - 0.999**2)
        assert table == pytest.approx(before - 0.005 * mean / (np.sqrt(wide) + 1e-8), abs=1e-12)
        assert np.abs(table - before).max() > 1e-3
    for table, right in zip(learned.fit(code, shape, 3, 1, [1, 2]), one, strict=True):
        assert table == pytest.approx(right, abs=1e-12)


def slow_refit(hidden, values, weights, before, pull):
    """Return the weights of the marks in the cost from the text of `learned.whole`: the
    least squares fit of the values, after the marks and the values have lost their mean
    with the weights, with a pull to the weights `before`."""
    roots = np.sqrt(weights / weights.sum())[:, None]
    marks = (hidden - weights @ hidden / weights.sum()) * roots
    right = (values - weights @ values / weights.sum()) * roots[:, 0]
    size = hidden.shape[1]
    pull = pull * (marks**2).sum() / size
    lines = np.vstack([marks, np.sqrt(pull) * np.eye(size)])
    return np.linalg.lstsq(lines, np.concatenate([right, np.sqrt(pull) * before]), rcond=None)[0]


def test_whole_numbers_fit_the_weights_of_the_cost_again():
    code = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [0.0, 3.0]])
    values, counts = np.array([-0.5, 0.25, 0.5, 1.0, -1.0]), np.array([1.0, 2.0, 1.0, 3.0, 2.0])
    shape = learned.square(values, counts)
    # Two marks, with weights in the cost that are far from the best ones.
    weights = [np.array([[1.0, 0.5], [-0.25, 1.0]]), np.array([0.0, 0.5]), np.array([5.0, -3.0])]
    marks, bias, out = learned.whole(weights, code, shape, 8, 1000)
    assert marks.tolist() == [[8, 4], [-2, 8]] and bias.tolist() == [0, 4]
    hidden = np.maximum(code @ marks.T + bias, 0)
    before = weights[2] / 8
    slow = slow_refit(hidden, values, counts, before, learned.PULL)
    assert out.tolist() == np.rint(1000 * slow).astype(int).tolist()
    assert np.abs(out - 1000 * before).min() > 300
    # The cost of the result is nearer to the values than the cost of the weights before.
    assert learned.loss_of(hidden @ out / 1000, shape) < 0.1 * learned.loss_of(
        hidden @ before, shape
    )
    # Two marks that are the same: the patterns say only their sum. The pull keeps the
    # difference of the two weights of the fit.
    twice = [np.array([[1.0, 0.5], [1.0, 0.5]]), np.zeros(2), np.array([0.7, 0.1])]
    marks, bias, out = learned.whole(twice, code, shape, 8, 10**6)
    assert marks.tolist() == [[8, 4], [8, 4]] and bias.tolist() == [0, 0]
    alone = learned.whole([twice[0][:1], np.zeros(1), np.array([0.8])], code, shape, 8, 10**6)
    assert abs(int(out.sum()) - int(alone[2][0])) <= 2
    assert out[0] - out[1] == pytest.approx(10**6 * (0.7 - 0.1) / 8, abs=2)
    # A number that a score cannot have is an error, and not a wrong whole number.
    for scale, fine in ((2.0**60, 1000), (8, 2.0**70), (8, np.inf)):
        with pytest.raises(ValueError, match="too large for a whole number of a score"):
            learned.whole(weights, code, shape, scale, fine)


def test_whole_numbers_leave_out_marks_that_say_nothing():
    # A mark that is the same for each pattern says nothing about the difference of two
    # costs: the fit of its weight would be a rest of the rounding.
    same = np.ones((3, 1))
    flat = learned.square(np.zeros(3), np.ones(3))
    ones = [np.ones((1, 1)), np.zeros(1), np.ones(1)]
    marks, bias, out = learned.whole(ones, same, flat, 1, 1000)
    assert marks.shape == (0, 1) and bias.shape == out.shape == (0,)
    code = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    shape = learned.square(np.array([-0.5, 0.0, 0.5]), np.ones(3))
    both = [np.array([[0.5, 1.0, 0.0], [0.0, 0.0, 2.0]]), np.array([0.0, 1.0]), np.ones(2)]
    marks, bias, out = learned.whole(both, code, shape, 8, 1000)
    assert marks.tolist() == [[4, 8, 0]] and bias.tolist() == [0] and out.tolist() == [125]
    code = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    shape = learned.square(np.array([-0.5, 0.0, 0.5]), np.ones(3))
    weights = [
        # A mark with a use, one that is 0 for each pattern, and one with no weight at all.
        np.array([[0.5, 1.0], [-1.0, -2.0], [0.0, 0.0]]),
        np.array([0.0, -0.5, 1.0]),
        np.array([1.0, 1.0, 1.0]),
    ]
    marks, bias, out = learned.whole(weights, code, shape, 8, 1000)
    assert marks.tolist() == [[4, 8]] and bias.tolist() == [0] and len(out) == 1 and out[0] > 0
    # A mark whose weight in the cost is rounded to 0 is left out too.
    marks, bias, out = learned.whole(weights, code, shape, 8, 1)
    assert marks.shape == (0, 2) and bias.shape == out.shape == (0,)
    none = [np.zeros((0, 2)), np.zeros(0), np.zeros(0)]
    marks, bias, out = learned.whole(none, code, shape, 8, 1000)
    assert marks.shape == (0, 2) and bias.shape == out.shape == (0,)


def slow_loss(targets, costs, levels):
    """Return what a rule with these levels loses for a state, from the text of
    `learned.levels_of`."""
    classes = (np.asarray(costs)[:, None] > np.asarray(levels, dtype=float)).sum(axis=1)
    total = 0.0
    for row in targets:
        mine = [number for number in range(len(costs)) if not np.isnan(row[number])]
        best = min(mine, key=lambda number: costs[number])
        same = [costs[number] for number in mine if classes[number] == classes[best]]
        total += float(np.mean(same)) - costs[best]
    return total / len(targets)


def test_the_levels_lose_least_against_a_class_for_each_cost():
    rng = np.random.default_rng(5)
    for case in range(6):
        size = int(rng.integers(5, 9))
        costs = rng.integers(-20, 60, size=size)
        if case % 2:
            costs[1] = costs[0]  # two patterns with one cost are in one class
        targets = rng.normal(size=(30, size))
        targets[rng.random(size=targets.shape) < 0.5] = np.nan
        empty = np.isnan(targets).all(axis=1)
        targets[:, case % size] = np.where(empty, 0.0, targets[:, case % size])
        distinct = np.unique(costs)
        for classes in (1, 2, 3, len(distinct), len(distinct) + 3):
            levels, lost = learned.levels_of(targets, costs, classes)
            assert levels.dtype == np.int64 and (np.diff(levels) > 0).all()
            assert len(levels) == min(classes, len(distinct)) - 1 and np.isin(levels, costs).all()
            assert lost == pytest.approx(slow_loss(targets, costs, levels))
            # No other levels of this number lose less.
            others = itertools.combinations(distinct[:-1].tolist(), len(levels))
            assert lost <= min(slow_loss(targets, costs, one) for one in others) + 1e-9
            if classes >= len(distinct):
                # A class for each cost loses nothing.
                assert lost == 0 and levels.tolist() == distinct[:-1].tolist()
            # The same number more for each cost, also a large one: the same cuts, that
            # number more, and the same loss.
            for more in (1000, 2**52 - 100, -(2**52) + 100):
                moved = learned.levels_of(targets, costs + more, classes)
                assert moved[0].tolist() == (levels + more).tolist() and moved[1] == lost
    # Three states with the costs 10, 20, 40, with 10, 30, and with 30, 40. Two classes: with
    # a cut after the cost 10, the first two states guess with the cost 10, and the third
    # one with 30 or 40: it loses 5. A cut after 20 loses 5 in the first state and 5 in the
    # third one, and a cut after 30 loses 5 in the first state and 10 in the second one.
    costs = np.array([10, 20, 30, 40])
    nan = np.nan
    targets = np.array([[0.0, 0.0, nan, 0.0], [0.0, nan, 0.0, nan], [nan, nan, 0.0, 0.0]])
    levels, lost = learned.levels_of(targets, costs, 2)
    assert levels.tolist() == [10] and lost == pytest.approx(5 / 3)
    assert slow_loss(targets, costs, [20]) == pytest.approx(10 / 3)
    assert slow_loss(targets, costs, [30]) == pytest.approx(15 / 3)
    levels, lost = learned.levels_of(targets, costs, 1)
    assert levels.tolist() == [] and lost == pytest.approx(((70 / 3 - 10) + 10 + 5) / 3)
    assert learned.levels_of(targets[:0], costs, 3)[0].tolist() == []
    # A cost that a score cannot have is an error: the sums of the costs would be wrong.
    for wrong in (costs + 2**52, costs - 2**53, costs * 2**60):
        with pytest.raises(ValueError, match="The costs are too large"):
            learned.levels_of(targets, wrong, 2)


def few_clue_check(order, count, seed):
    """Return puzzles with few clues for a check, from answers that no training reads."""
    grids = answers.puzzles_of(order, count, seed, fresh=True)[1]
    rng = np.random.default_rng([seed, 99])
    return answers.few_clues(np.asarray(grids), rng, *answers.CHOICE["clues"])


@pytest.mark.parametrize("seed", [0, 1])
def test_the_training_in_turns_at_16_cells(seed, monkeypatch):
    order, side = 2, 4
    quiz, grids = answers.puzzles_of(order, 300, seed)
    found, _ = answers.causes(grids, order)
    assert sorted(found) == answers.known_causes(order)
    form = patterns.Form(found, side, side)
    real, starts = patterns._mapped, []

    def noted(function, jobs, start, workers):
        starts.append((function.__name__, start[3], len(jobs)))
        return real(function, jobs, start, workers)

    monkeypatch.setattr(patterns, "_mapped", noted)
    score, facts = learned.learned_score(quiz, grids, found, order, seed, **FEW)
    monkeypatch.setattr(patterns, "_mapped", real)
    turns = facts["turns"]
    assert len(turns) == 3 and score.lists() == turns[-1]["score"] and score.side == side
    # A made-up puzzle with one answer needs no guess: the training runs for puzzles with
    # few clues, and the first turn runs its searches two times.
    assert facts["few_clues"] is True
    calls = ["_states"] * 2 + ["_costs"] + ["_states", "_costs"] * 2
    assert [name for name, _, _ in starts] == calls
    # The rule of a turn is the score of the turn before, and the first turn has none.
    rules = [scored.Score.of(side, turn["score"]).classes(form) for turn in turns]
    assert [rule for _, rule, _ in starts] == [None] * 3 + [rules[0]] * 2 + [rules[1]] * 2
    for turn in turns:
        assert turn["puzzles"] == 150 and turn["capped_puzzles"] == 0 and turn["capped"] == 0
        assert turn["states"] == min(turn["kept"], 300) and turn["guesses"] >= turn["kept"]
        assert turn["first_guesses"] > turn["states"] and 5 < turn["patterns"] <= 30
        loss = turn["loss"]
        assert loss["fit"] < 0.3 * loss["none"] and loss["whole"] < 0.35 * loss["none"]
        mine = scored.Score.of(side, turn["score"])
        assert 0 < len(mine.bias) <= 12 and np.abs(mine.marks).max() == 256
        assert len(mine.levels) == 5 and 1 < turn["classes"] <= 6 and turn["lost"] >= 0
    # The rule of the last turn needs fewer guesses than the rule of the present model, on
    # puzzles with few clues from other answers.
    check = few_clue_check(order, 400, seed)
    present = patterns.searches(check, found, order, patterns.present_classes(form), side)
    mine = patterns.searches(check, found, order, rules[-1], side)
    assert mine["solved"] == present["solved"] == 400
    assert mine["guesses"] < 0.85 * present["guesses"]
    # The training is the same with processes, and another seed gives another score.
    again = learned.learned_score(quiz, grids, found, order, seed, workers=2, **FEW)
    assert again[1] == facts and again[0].lists() == score.lists()
    other = learned.learned_score(quiz, grids, found, order, seed + 5, **(FEW | {"turns": 1}))
    assert other[1]["turns"][0]["score"] != turns[0]["score"]
    # One turn is the first turn alone.
    one = learned.learned_score(quiz, grids, found, order, seed, **(FEW | {"turns": 1}))
    assert one[1]["turns"] == turns[:1] and one[0].lists() == turns[0]["score"]


def test_the_puzzles_and_the_first_searches_of_a_training(monkeypatch):
    order, seed = 2, 3
    quiz, grids = answers.puzzles_of(order, 300, seed)
    found, _ = answers.causes(grids, order)
    real, seen = patterns.states_of, []

    def noted(puzzles, start, draws, workers):
        seen.append((np.array(puzzles), start, draws))
        return real(puzzles, start, draws, workers)

    monkeypatch.setattr(patterns, "states_of", noted)
    score, facts = learned.learned_score(quiz, grids, found, order, seed, **(FEW | {"turns": 2}))
    assert score is not None and facts["few_clues"] is True
    # The first turn searches drawn puzzles, and then puzzles with few clues from the
    # answers of the same drawn puzzles. The next turn searches these again.
    rng = np.random.default_rng([seed, 41])
    chosen = rng.permutation(300)[:150]
    few = answers.few_clues(np.asarray(grids)[chosen], rng, *answers.CHOICE["clues"])
    assert [draws for _, _, draws in seen] == [[seed, 41, 0, 1], [seed, 41, 0, 2], [seed, 41, 1, 1]]
    assert np.array_equal(seen[0][0], np.asarray(quiz)[chosen])
    assert np.array_equal(seen[1][0], few) and np.array_equal(seen[2][0], few)
    assert sorted(chosen.tolist()) != list(range(150))
    assert ((few == 0) | (few == np.asarray(grids)[chosen])).all() and (few == 0).mean() > 0.5
    assert not ((few == 0) | (few == np.asarray(grids)[:150])).all()
    # With a limit of 2 guesses, searches end at the limit in both parts of the first turn:
    # the facts have the guesses and the searches at the limit of each part.
    rng = np.random.default_rng(0)
    hard = answers.few_clues(np.asarray(grids), rng, *answers.CHOICE["clues"])
    numbers = FEW | {"limit": 2, "least": 10**6}
    score, facts = learned.learned_score(hard, grids, found, order, seed, **numbers)
    (turn,) = facts["turns"]
    assert score is None and turn["score"] is None and len(seen) == 5
    first, second = (real(puzzles, start, draws, 1)[0] for puzzles, start, draws in seen[3:])
    assert seen[3][1][2] == 2 and seen[3][1][3] is None
    assert turn["guesses_before"] == first["guesses"]
    assert turn["capped_before"] == first["capped_puzzles"]
    assert turn["guesses"] == second["guesses"]
    assert turn["capped_puzzles"] == second["capped_puzzles"]
    assert 0 < turn["capped_before"] < turn["guesses_before"]
    assert 0 < turn["capped_puzzles"] < turn["guesses"]
    assert turn["capped_before"] != turn["capped_puzzles"]


def test_a_training_with_too_few_states_says_nothing(monkeypatch):
    quiz, grids = answers.puzzles_of(2, 40, 0)
    found, _ = answers.causes(grids, 2)
    numbers = FEW | {"puzzles": 3, "least": 500}
    score, facts = learned.learned_score(quiz, grids, found, 2, 0, **numbers)
    assert score is None and facts["few_clues"] is True and len(facts["turns"]) == 1
    assert facts["turns"][0]["score"] is None and "states" not in facts["turns"][0]
    with pytest.raises(ValueError, match="has no number `turn`"):
        learned.learned_score(quiz, grids, found, 2, 0, turn=2)
    # A pattern has one sign for a number: no training for 256 cells.
    with pytest.raises(ValueError, match="is for 16 or for 81 cells"):
        learned.learned_score(quiz, grids, answers.known_causes(4), 4, 0)
    # A number that is not above 0, or no whole number, is an error before each search.
    monkeypatch.setattr(patterns, "_mapped", None)
    for name in ("turns", "marks", "steps", "scale", "fine", "classes"):
        for wrong in (0, -3, 2.5):
            text = f"`{name}` of a training is a whole number above 0"
            with pytest.raises(ValueError, match=text):
                learned.learned_score(quiz, grids, found, 2, 0, **{name: wrong})


def test_a_training_whose_targets_give_no_values_says_nothing(monkeypatch):
    quiz, grids = answers.puzzles_of(2, 300, 0)
    found, _ = answers.causes(grids, 2)
    monkeypatch.setattr(learned, "values_of", lambda targets: None)
    score, facts = learned.learned_score(quiz, grids, found, 2, 0, **FEW)
    assert score is None and len(facts["turns"]) == 1
    turn = facts["turns"][0]
    assert turn["score"] is None and turn["patterns"] > 5 and "loss" not in turn


def test_the_model_with_a_learned_score_makes_the_guesses_of_the_plain_search():
    order, side = 2, 4
    quiz, grids = answers.puzzles_of(order, 300, 3)
    found, _ = answers.causes(grids, order)
    score, _ = learned.learned_score(quiz, grids, found, order, 3, **FEW)
    form = patterns.Form(found, side, side)
    tables, ranks = answers.search_tables(found, order), form.ranks(score.classes(form))
    puzzles = few_clue_check(order, 120, 3)
    fast, present = FastKernel(build(order, score=score)), FastKernel(build(order))
    result, other = solve(fast, puzzles, 1_000_000), solve(present, puzzles, 1_000_000)
    for number, puzzle in enumerate(puzzles):
        events = []
        state = answers.clue_state(puzzle, side)
        full = patterns.rule_search(state, tables, form, ranks, LIMIT, events=events)[2]
        assert model_events(fast, puzzle, int(result.rounds[number])) == events
        assert full and result.done[number]
    # The model with the learned score needs fewer guesses than the present model.
    assert result.pushes.sum() < 0.85 * other.pushes.sum()
