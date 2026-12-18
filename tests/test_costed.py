"""Tests of the training of a score that reads the graph of the causes (`costed.py`).

The tests compare each step of a turn with a slow form of its text, fit nets to made-up
costs, and run the training in turns at 16 cells. A test of a training holds for more than
one seed.
"""

import itertools

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions
from test_choice import HARD, model_events, random_states
from test_learned import few_clue_check
from test_relayed import graph_of, made_up_rule, slow_costs

from bdh_sudoku.backtracking import answers, costed, learned, patterns, relayed, scored
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.backtracking.fast import FastKernel, solve

LIMIT = 100_000
# Small numbers for a training of the tests.
FEW = {"puzzles": 150, "states": 300, "tried": 3, "least": 10, "turns": 3}
FEW |= {"sends": 4, "marks": 12, "steps": 600, "batch": 64, "classes": 6, "bins": 64}


def grids_of(order, count, seed):
    """Return made-up answers (count, cells). No test of this file reads `data/train.csv`:
    the answers of 81 cells are random grids."""
    if order == 3:
        return np.asarray(random_solutions(count, seed)).reshape(count, -1)
    return np.asarray(answers.puzzles_of(order, count, seed)[1])


def search_states(order, count, seed):
    """Return states of searches with random guesses, as lists of flat states."""
    found = answers.known_causes(order)
    tables, side = answers.search_tables(found, order), order * order
    grids = grids_of(order, count, seed)
    rng = np.random.default_rng(seed)
    puzzles = answers.few_clues(np.asarray(grids), rng, *answers.CHOICE["clues"])
    seen = []
    for puzzle in puzzles:
        state = answers.clue_state(puzzle, side)
        answers.random_search(state, tables, side, rng, 50, seen=seen)
    return seen


def test_a_rule_that_reads_only_is_a_score_of_the_four_causes():
    # A net that reads only, with the same weights for the two kinds of causes that are no
    # cell, is a score of `scored.py`: the plain searches of both make the same guesses.
    for order, seed, count in ((2, 0, 60), (3, 1, 6)):
        side = order * order
        rng = np.random.default_rng(seed)
        found = answers.known_causes(order)
        graph = relayed.Graph(found, side**3)
        cell, other = rng.integers(-4, 5, size=(2, 5, side - 1))
        bias, out = rng.integers(-6, 7, size=5), rng.integers(1, 4, size=5)
        form = patterns.Form(found, side, side)
        counts = learned.counts_of(form, [form.code(name) for name in form.names()])
        old = scored.Score(side, np.concatenate([cell, other], axis=1), bias, out, [])
        costs = np.unique(old.costs(counts[:, 0], counts[:, 1:]))
        levels = costs[np.linspace(0, len(costs) - 2, 4).astype(int)]
        old = scored.Score(side, old.marks, bias, out, np.unique(levels))
        marks = np.concatenate([cell, other, other], axis=1)
        none = np.zeros((0, 3 * (side - 1)), dtype=int)
        score = relayed.Score(3, side - 1, none, [], marks, bias, out, old.levels)
        rule = relayed.Rule(graph, score)
        # The same with two kinds that are chosen by hand: the cells, and each other cause.
        kind = relayed.cell_kinds(found, side)
        both = np.concatenate([cell, other], axis=1)
        none = np.zeros((0, 2 * (side - 1)), dtype=int)
        score = relayed.Score(2, side - 1, none, [], both, bias, out, old.levels)
        by_hand = relayed.Rule(relayed.Graph(found, side**3, kind), score)
        tables, ranks = answers.search_tables(found, order), form.ranks(old.classes(form))
        grids = grids_of(order, count, seed)
        puzzles = answers.few_clues(np.asarray(grids), rng, *answers.CHOICE["clues"])
        guesses = 0
        for puzzle in puzzles:
            state = answers.clue_state(puzzle, side)
            mine, right, seen = [], [], []
            facts = costed.rule_search(state, tables, side, rule, LIMIT, seen=seen, events=mine)
            other_facts = patterns.rule_search(state, tables, form, ranks, LIMIT, events=right)
            assert facts == other_facts and mine == right
            kinds = [kind for kind, _, _ in mine]
            assert facts[:2] == (kinds.count("guess"), kinds.count("back")) and facts[2]
            assert len(seen) == facts[0] and all(one.dtype == bool for one in seen)
            for one in seen:
                assert by_hand.costs(one)[0].tolist() == rule.costs(one)[0].tolist()
                assert by_hand.choose(one) == rule.choose(one)
            guesses += facts[0]
            if facts[0] > 1:
                # With a first guess: this candidate, and then the guesses of the rule.
                can = np.flatnonzero(rule.costs(seen[0])[1])
                first, events = int(can[-1]), []
                costed.rule_search(state, tables, side, rule, LIMIT, first=first, events=events)
                assert events[0] == ("guess", *divmod(first, side))
                # A later guess is never this candidate again: it is set, or it was removed.
                assert events[0] not in events[1:]
                # After the first guess, the search is that of the rule from the new state.
                after, rest = seen[0].copy(), []
                after[first // side * side : (first // side + 1) * side] = False
                after[first] = True
                ended = costed.rule_search(after, tables, side, rule, LIMIT, events=rest)
                if ended[2]:
                    assert events[1:] == rest
                else:
                    assert events[1 : len(rest) + 2] == [*rest, ("back", *divmod(first, side))]
                # The limit ends a search after this many guesses.
                assert costed.rule_search(state, tables, side, rule, 1)[0] == 1
                assert costed.rule_search(state, tables, side, rule, 1)[2] is False
        assert guesses > 3 * len(puzzles)


def test_the_facts_of_the_searches_of_puzzles():
    order, side = 3, 9
    found = answers.known_causes(order)
    tables = answers.search_tables(found, order)
    rule, solved = made_up_rule(order, 2, 3, 3, 5), []
    puzzles = random_clues(random_solutions(8, seed=3), seed=4, smallest=20, largest=26)
    # One more puzzle, which needs many guesses.
    hard = np.array([int(character) for character in HARD], dtype=np.uint8)
    puzzles = np.concatenate([puzzles, [hard]])
    for limit in (LIMIT, 3):
        each = []
        for puzzle in puzzles:
            state = answers.clue_state(puzzle, side)
            each.append(costed.rule_search(state, tables, side, rule, limit))
        facts = costed.searches(puzzles, found, order, rule.score, limit)
        assert facts == {
            "puzzles": 9,
            "guesses": sum(one[0] for one in each),
            "backs": sum(one[1] for one in each),
            "solved": sum(one[2] for one in each),
            "capped": sum(one[0] >= limit for one in each),
        }
        assert costed.searches(puzzles, found, order, rule.score, limit, workers=2) == facts
        solved.append(facts["solved"])
        # A search takes guesses back. With a limit of 3 guesses some searches end at the
        # limit, and not with a full grid.
        if limit == 3:
            assert facts["capped"] > 0 and facts["guesses"] == 3 * facts["capped"] + sum(
                one[0] for one in each if one[0] < 3
            )
        else:
            assert facts["guesses"] > facts["backs"] > 20 and facts["capped"] == 0
    assert solved[1] < solved[0] == 9


def test_the_groups_of_the_candidates_of_a_state():
    graph = graph_of(2)
    most = 0
    for flat in search_states(2, 20, seed=0)[:30]:
        can, group = costed.groups_of(graph, flat)
        counts = graph.counts(flat)
        assert can.tolist() == np.flatnonzero(graph.open(flat, counts)).tolist()
        reads = graph.reads(counts)[can]
        # Two candidates are in one group if they read the same, and the groups are in the
        # order of their first candidates.
        for (a, one), (b, two) in itertools.combinations(enumerate(group.tolist()), 2):
            assert (one == two) == bool((reads[a] == reads[b]).all())
        firsts = [group.tolist().index(one) for one in range(int(group.max()) + 1)]
        assert firsts == sorted(firsts) and firsts[0] == 0
        most = max(most, int(group.max()) + 1)
    assert most > 3
    none = np.eye(4, dtype=bool)[np.zeros(16, dtype=int)].ravel()
    can, group = costed.groups_of(graph, none)
    assert len(can) == len(group) == 0


@pytest.mark.parametrize("order", [2, 3])
def test_the_groups_of_the_two_layouts(order):
    # The layout says the groups. With the kinds by hand, the groups of a state are the
    # patterns of `learned.py`: the number of the cell, and those of the three other causes
    # in each order. With the kinds of the graph, the box is a kind of its own: two
    # candidates of one group are in one pattern, and a pattern is one group or more.
    side = order * order
    found = answers.known_causes(order)
    graph = graph_of(order)
    hand = relayed.Graph(found, side**3, relayed.cell_kinds(found, side))
    form = patterns.Form(found, side, side)
    states = search_states(order, 40 if order == 2 else 12, seed=3)
    states = states[:: max(len(states) // 25, 1)]
    assert len(states) >= 20
    split = 0
    for flat in states:
        can, mine = costed.groups_of(hand, flat)
        again, fine = costed.groups_of(graph, flat)
        assert (can == again).all() and len(can)
        codes = form.codes(flat)[can].tolist()
        pairs = set(zip(mine.tolist(), codes, strict=True))
        assert len(pairs) == len(set(codes)) == int(mine.max()) + 1
        both = set(zip(fine.tolist(), mine.tolist(), strict=True))
        assert len(both) == int(fine.max()) + 1 >= int(mine.max()) + 1
        split += int(fine.max()) > int(mine.max())
    # At 81 cells most states of a search have a pattern that is split.
    assert split > (len(states) // 2 if order == 3 else 0)


def slow_loss(scores, cand, target, share=None):
    """Return the loss of `costed.loss_of` from its text."""
    total, states = 0.0, 0
    for row, (mine, tried) in enumerate(zip(scores, cand, strict=True)):
        places = [place for place, one in enumerate(tried) if one >= 0]
        if not places:
            continue
        parts = [1 / len(places) if share is None else share[row][place] for place in places]
        gaps = [mine[place] - target[row][place] for place in places]
        mean = sum(part * gap for part, gap in zip(parts, gaps, strict=True)) / sum(parts)
        total += sum(part * (gap - mean) ** 2 for part, gap in zip(parts, gaps, strict=True))
        states += 1
    return total / states if states else 0.0


def state_loss(scores, cand, cost):
    """Return the loss of the form "state" for the costs of the tried candidates."""
    target, share = costed.targets_of(None, None, cand, cost, "state")
    assert share is None
    return costed.loss_of(scores, cand, target, share)


def logs_of(cost):
    """Return the logarithm of each cost. A cost below 1 counts as 1."""
    return np.log(np.maximum(cost, 1))


def test_the_tables_and_the_loss_of_the_costs():
    costs = [(np.array([3, 7, 9]), np.array([5, 1, 40])), (np.zeros(0, dtype=int),) * 2]
    costs.append((np.array([2]), np.array([8])))
    cand, cost = costed.tables_of(costs)
    assert cand.tolist() == [[3, 7, 9], [-1, -1, -1], [2, -1, -1]]
    assert cost.tolist() == [[5, 1, 40], [1, 1, 1], [8, 1, 1]] and cost.dtype == np.int64
    assert costed.tables_of([])[0].shape == (0, 0)
    rng = np.random.default_rng(0)
    scores = rng.normal(size=cand.shape)
    # The form "state" of the loss: the target is the logarithm of the cost, and each tried
    # candidate of a state has the same share. It needs no graph and no states.
    target, share = costed.targets_of(None, None, cand, cost, "state")
    assert share is None and np.allclose(target, np.where(cand >= 0, np.log(cost), 0))
    assert state_loss(scores, cand, cost) == pytest.approx(slow_loss(scores, cand, target))
    # A table of the same shares gives the same loss.
    there = cand >= 0
    same = there / np.maximum(there.sum(axis=1, keepdims=True), 1)
    assert costed.loss_of(scores, cand, target, same) == pytest.approx(
        state_loss(scores, cand, cost)
    )
    # A state with one tried candidate has the loss 0, and one with none does not count.
    assert state_loss(scores[1:], cand[1:], cost[1:]) == 0.0
    assert state_loss(scores[1:2], cand[1:2], cost[1:2]) == 0.0
    # The same number more for each score of a state changes nothing: only the differences
    # of the candidates of a state count. The logarithms of the costs have the loss 0.
    moved = scores + np.array([[5.0], [1.0], [-3.0]])
    assert state_loss(moved, cand, cost) == pytest.approx(state_loss(scores, cand, cost))
    assert state_loss(np.log(cost) + 2.5, cand, cost) == pytest.approx(0.0)
    # A cost below 1 counts as 1.
    none = np.where(cost == 1, 0, cost)
    assert (none == 0).any() and state_loss(scores, cand, none) == pytest.approx(
        state_loss(scores, cand, cost)
    )
    cand = rng.integers(-1, 20, size=(40, 6))
    cost = rng.integers(0, 300, size=(40, 6))
    scores = rng.normal(size=cand.shape)
    assert state_loss(scores, cand, cost) == pytest.approx(slow_loss(scores, cand, logs_of(cost)))
    with pytest.raises(ValueError, match="The loss of a fit is `state` or `group`"):
        costed.targets_of(None, None, cand, cost, "mean")


def test_the_targets_and_the_shares_of_the_loss_with_groups():
    graph = graph_of(2)
    rng = np.random.default_rng(3)
    states = np.array(search_states(2, 40, seed=3)[:60])
    costs = []
    for flat in states:
        can, group = costed.groups_of(graph, flat)
        chosen = [rng.permutation(can[group == one])[:3] for one in range(int(group.max()) + 1)]
        chosen = np.concatenate(chosen)
        costs.append((chosen, rng.integers(0, 500, size=len(chosen))))
    cand, cost = costed.tables_of(costs)
    target, share = costed.targets_of(graph, states, cand, cost, "group")
    groups, many, above = [], 0, 0
    for row, flat in enumerate(states):
        can, group = costed.groups_of(graph, flat)
        of_group = dict(zip(can.tolist(), group.tolist(), strict=True))
        mine = [of_group[one] for one in cand[row].tolist() if one >= 0]
        for one in sorted(set(mine)):
            places = [place for place, other in enumerate(mine) if other == one]
            logs = logs_of(cost[row][places])
            # Each group counts the same: a tried candidate has 1 by their number.
            assert np.allclose(share[row][places], 1 / len(places))
            # The mean of the targets of a group is the logarithm of the mean of its
            # costs, and their differences are those of the logarithms of the costs.
            mean = np.log(np.maximum(cost[row][places], 1).mean())
            assert target[row][places].mean() == pytest.approx(mean)
            assert np.allclose(target[row][places] - target[row][places[0]], logs - logs[0])
            many += len(places) > 1
            above += mean > logs.mean() + 0.01
        # A state counts by the number of its groups, and a place with no candidate has 0.
        assert share[row].sum() == pytest.approx(len(set(mine)))
        assert not share[row][len(mine) :].any() and not target[row][len(mine) :].any()
        groups.append(len(set(mine)))
    assert many > 100 and above > 50 and len(set(groups)) > 3
    scores = rng.normal(size=cand.shape)
    loss = costed.loss_of(scores, cand, target, share)
    assert loss == pytest.approx(slow_loss(scores, cand, target, share))
    assert loss != pytest.approx(state_loss(scores, cand, cost), rel=0.05)
    # A net that reads only gives each candidate of a group the same cost. Its loss is then
    # that of the targets of `learned.py`, the logarithm of the mean cost of each group,
    # with each group of a state counted once, plus a number that no score changes.
    def of_groups(table):
        total = 0.0
        for row, flat in enumerate(states):
            can, group = costed.groups_of(graph, flat)
            of_group = dict(zip(can.tolist(), group.tolist(), strict=True))
            mine = np.array([of_group[one] for one in cand[row].tolist() if one >= 0])
            gaps = []
            for one in sorted(set(mine.tolist())):
                costs = np.maximum(cost[row][: len(mine)][mine == one], 1)
                gaps.append(table[row][one] - np.log(costs.mean()))
            total += float(((np.array(gaps) - np.mean(gaps)) ** 2).sum())
        return total / len(states)

    def spread(table):
        scores = np.zeros(cand.shape)
        for row, flat in enumerate(states):
            can, group = costed.groups_of(graph, flat)
            of_group = dict(zip(can.tolist(), group.tolist(), strict=True))
            mine = [of_group[one] for one in cand[row].tolist() if one >= 0]
            scores[row, : len(mine)] = table[row][mine]
        return costed.loss_of(scores, cand, target, share)

    one, two = (rng.normal(size=(len(states), max(groups))) for _ in range(2))
    assert spread(one) - spread(two) == pytest.approx(of_groups(one) - of_groups(two))
    assert spread(one) > of_groups(one) + 0.01


@pytest.mark.parametrize(("order", "sends"), [(2, 3), (2, 0), (3, 2)])
def test_the_net_of_a_fit_is_the_rule_with_floats(order, sends):
    graph = graph_of(order)
    model = costed._net(graph, sends, 5, [0, order], "cpu")
    weights = costed._tables_of(graph, model)
    reads = graph.kinds * graph.steps
    assert weights["send"].shape == (sends, reads) and weights["send_bias"].shape == (sends,)
    assert weights["marks"].shape == (5, reads + graph.kinds * sends)
    assert weights["bias"].shape == weights["out"].shape == (5,)
    states = random_states(6, order, seed=order).reshape(6, -1)
    states = np.concatenate([states, np.array(search_states(order, 4, seed=1)[:6])])
    with torch.no_grad():
        net = model(torch.from_numpy(states).float()).numpy()
    opened, closed = 0, 0.0
    for state, mine in zip(states, net, strict=True):
        cost, can = costed.float_costs(graph, weights, state)
        assert np.allclose(cost[can], mine[can], atol=1e-4)
        assert not cost[~can].any()
        opened += int(can.sum())
        # The net has a number for a candidate that is not open too. It is no cost of the
        # rule, which has 0 there: a fit reads the numbers of tried candidates only.
        closed = max(closed, float(np.abs(mine[~can]).max(initial=0.0)))
        # The rule with these weights as whole numbers: the slow form of the text.
        score, unit = costed.whole(graph, weights, 2**10, 2**22, 2**36)
        slow = slow_costs(graph, score, state)
        assert sorted(slow) == np.flatnonzero(can).tolist()
        near = np.array([slow[one] for one in sorted(slow)]) / unit
        assert np.allclose(near, cost[can], atol=0.02)
    assert opened > 100 and closed > 0.01
    # The same seed gives the same net, and another seed another one.
    again = costed._tables_of(graph, costed._net(graph, sends, 5, [0, order], "cpu"))
    other = costed._tables_of(graph, costed._net(graph, sends, 5, [1, order], "cpu"))
    assert all((again[name] == weights[name]).all() for name in weights)
    assert (other["marks"] != weights["marks"]).any()


def heard_costs(graph, states, rng, tried, noise=0.0):
    """Return made-up costs of first guesses in states: the tables of `tables_of`. The cost
    of a candidate depends on what it reads, the number of the candidates of its cell, and
    on what it hears: the numbers of the candidates of the cells of the other candidates of
    its causes of the kind 1."""
    cand = np.full((len(states), tried), -1, dtype=np.int64)
    cost = np.ones((len(states), tried), dtype=np.int64)
    for row, flat in enumerate(states):
        counts = graph.counts(flat)
        can = np.flatnonzero(graph.open(flat, counts))
        reads = graph.reads(counts)
        cells = reads[:, 0] * graph.open(flat, counts)
        heard = graph.by_kind(graph.relays(cells[:, None]))[:, 1]
        value = 0.2 * reads[:, 0] - 0.2 * (heard - 2 * cells)
        chosen = rng.permutation(can)[:tried]
        cand[row, : len(chosen)] = chosen
        hard = rng.uniform(2, 5)
        mine = np.exp(hard + value[chosen] + noise * rng.normal(size=len(chosen)))
        cost[row, : len(chosen)] = np.rint(mine)
    return cand, cost


@pytest.mark.parametrize(("seed", "form"), [(0, "state"), (1, "state"), (2, "group")])
def test_the_fit_and_its_whole_numbers(seed, form):
    graph = graph_of(2)
    rng = np.random.default_rng(seed)
    states = np.array(search_states(2, 150, seed=seed)[:300])
    cand, cost = heard_costs(graph, states, rng, 8, noise=0.03)
    assert len(states) == 300 and (cand >= 0).sum() > 1500
    rows = np.arange(len(states))[:, None]
    target, share = costed.targets_of(graph, states, cand, cost, form)
    none = costed.loss_of(np.zeros(cand.shape), cand, target, share)
    losses = {}
    for sends in (0, 4):
        numbers = costed.NUMBERS | {"sends": sends, "marks": 12, "steps": 2500, "batch": 64}
        weights = costed.fit(graph, states, cand, target, share, numbers, [seed, sends])
        fitted = np.stack([costed.float_costs(graph, weights, state)[0] for state in states])
        losses[sends] = costed.loss_of(fitted[rows, np.maximum(cand, 0)], cand, target, share)
        # The whole numbers give nearly the same loss.
        score, unit = costed.whole(graph, weights, 2**10, 2**22, 2**36)
        rule = relayed.Rule(graph, score)
        ours = np.stack([rule.costs(state)[0] for state in states])
        whole = costed.loss_of(ours[rows, np.maximum(cand, 0)] / unit, cand, target, share)
        assert whole == pytest.approx(losses[sends], rel=0.02, abs=1e-4)
        assert len(score.send_bias) <= sends and 0 < len(score.bias) <= 12
        assert unit == 2**36 and (score.out != 0).all()
        if len(score.send_bias):
            assert (np.abs(score.send).max(axis=1) == 2**10).all()
        assert np.abs(score.marks).max() <= 2**22
    # The net that hears fits the cost, which depends on what a candidate hears. The net
    # that reads only fits a part of it.
    assert losses[4] < 0.1 * none and losses[4] < 0.6 * losses[0] < 0.6 * none


def test_the_shares_of_the_loss_of_a_fit():
    # One state with three tried candidates: a candidate twice, with two targets, and a
    # candidate that reads something else. The net gives one difference of the costs of the
    # two candidates. The loss is least where the second candidate has the mean of the gaps
    # of the first, with the shares as weights: the difference is the mean of the two
    # targets with these weights, less the third target.
    graph = graph_of(2)
    flat = next(
        state for state in search_states(2, 20, seed=0)
        if len(set(costed.groups_of(graph, state)[1])) > 1
    )
    can, group = costed.groups_of(graph, flat)
    one, two = int(can[0]), int(can[group != group[0]][0])
    states = np.array([flat] * 8)
    cand = np.array([[one, one, two, -1]] * 8)
    target = np.array([[0.0, 4.0, 0.0, 0.0]] * 8)
    numbers = costed.NUMBERS | {"sends": 0, "marks": 4, "steps": 1500, "batch": 16}
    for share, wanted in (([1.0, 0.1, 1.0, 0.0], 0.4 / 1.1), (None, 2.0)):
        table = None if share is None else np.array([share] * 8)
        weights = costed.fit(graph, states, cand, target, table, numbers, [0, 7])
        costs = costed.float_costs(graph, weights, flat)[0]
        # With the shares left out of the sum of the loss the difference is 2.50, and with
        # a mean that has no shares it is 0.94.
        assert costs[one] - costs[two] == pytest.approx(wanted, abs=0.03)
        fitted = np.stack([costs[np.maximum(row, 0)] for row in cand])
        least = costed.loss_of(fitted, cand, target, table)
        for move in (-0.2, 0.2):
            moved = fitted + move * (cand == two)
            assert costed.loss_of(moved, cand, target, table) > least


def test_whole_numbers_of_the_weights_of_a_net():
    graph = graph_of(2)
    reads = graph.kinds * graph.steps
    rng = np.random.default_rng(3)
    weights = {"send": rng.normal(size=(3, reads)), "send_bias": rng.normal(size=3)}
    weights |= {"marks": rng.normal(size=(4, reads + 9)), "bias": rng.normal(size=4)}
    weights |= {"out": np.array([0.5, -1.5, 2.0, 1e-9])}
    # The second sent number has no weight, and the third mark none: both are left out, and
    # so is the last mark, whose weight in the cost is rounded to 0. With a bias below 0,
    # both are 0 for each candidate.
    weights["send"][1], weights["send_bias"][1] = 0.0, -1.0
    weights["marks"][2], weights["bias"][2] = 0.0, -1.0
    score, unit = costed.whole(graph, weights, 64, 2**10, 2**12)
    assert unit == 2**12 and score.send.shape == (2, reads) and score.marks.shape == (2, reads + 6)
    first = 64 / np.abs(weights["send"][[0, 2]]).max(axis=1)
    assert (score.send == np.rint(weights["send"][[0, 2]] * first[:, None])).all()
    assert (score.send_bias == np.rint(weights["send_bias"][[0, 2]] * first)).all()
    assert (np.abs(score.send).max(axis=1) == 64).all()
    # A mark: what it reads, and what it hears of the sent numbers that are left, divided
    # by the number that the sent number is multiplied by. Its largest weight is `top`.
    heard = weights["marks"][:2, reads:].reshape(2, 3, 3)[:, :, [0, 2]] / first
    table = np.concatenate([weights["marks"][:2, :reads], heard.reshape(2, 6)], axis=1)
    second = 2**10 / np.abs(table).max(axis=1)
    assert (score.marks == np.rint(table * second[:, None])).all()
    assert (score.bias == np.rint(weights["bias"][:2] * second)).all()
    assert (score.out == np.rint(weights["out"][:2] / second * unit)).all()
    assert (np.abs(score.marks).max(axis=1) == 2**10).all() and not len(score.levels)
    # The costs of the score are near the costs of the net, times the unit.
    fine, unit = costed.whole(graph, weights, 2**10, 2**22, 2**36)
    rule = relayed.Rule(graph, fine)
    assert unit == 2**36
    for state in search_states(2, 10, seed=4)[:10]:
        near, can = costed.float_costs(graph, weights, state)
        assert np.allclose(rule.costs(state)[0][can] / unit, near[can], rtol=3e-3, atol=0.02)
    # A mark with a gate that an edge does not hold is multiplied by a smaller number.
    large = dict(weights)
    large["marks"] = weights["marks"].copy()
    large["marks"][0, reads:] *= 1e4
    score, unit = costed.whole(graph, large, 2**10, 2**22, 2**36)
    rule = relayed.Rule(graph, score)
    assert np.abs(score.marks[0]).max() < 2**22 == np.abs(score.marks[1]).max()
    assert max(rule.mark_gates) + np.abs(score.marks[0]).max() <= relayed.EDGE
    assert max(rule.mark_gates) > 0.8 * relayed.EDGE
    # A cost of 1 stands for a smaller number if a sum of the rule is too large with it.
    heavy = weights | {"out": weights["out"] * 2**20}
    score, unit = costed.whole(graph, heavy, 2**10, 2**22, 2**36)
    assert unit < 2**36 and relayed.Rule(graph, score).largest > relayed.LARGEST // 2
    with pytest.raises(ValueError, match="too large for a whole number of a score"):
        costed.whole(graph, weights | {"bias": np.full(4, 1e30)}, 2**10, 2**22, 2**36)
    # A weight that is no number is an error, in each table: it is not left out as a 0.
    for name in ("send", "send_bias", "marks", "bias", "out"):
        for wrong in (np.inf, -np.inf, np.nan):
            table = weights[name].copy()
            table[(0,) * table.ndim] = wrong
            with pytest.raises(ValueError, match="A weight of the net is no number"):
                costed.whole(graph, weights | {name: table}, 2**10, 2**22, 2**36)
    # The number for a cost of 1 is a power of 2: the largest one that is not above `fine`.
    assert costed.whole(graph, weights, 64, 2**10, 1000)[1] == 512
    assert costed.whole(graph, weights, 64, 2**10, 1)[1] == 1
    with pytest.raises(ValueError, match="for a cost of 1 is 1 or more"):
        costed.whole(graph, weights, 64, 2**10, 0.5)


def test_a_sent_number_that_is_the_same_for_each_open_candidate():
    graph = graph_of(2)
    reads = graph.kinds * graph.steps
    rng = np.random.default_rng(5)
    weights = {"send": rng.normal(size=(2, reads)), "send_bias": rng.normal(size=2)}
    weights |= {"marks": rng.normal(size=(3, reads + 6)), "bias": 3 + rng.random(3)}
    weights |= {"out": np.array([0.5, -1.5, 2.0])}
    # The first sent number has no weight and a bias above 0: each open candidate sends the
    # bias, and a cause relays it times the number of its open candidates. It stays, and
    # its bias becomes `scale`.
    weights["send"][0], weights["send_bias"][0] = 0.0, 0.7
    score, unit = costed.whole(graph, weights, 2**10, 2**22, 2**36)
    assert score.send.shape == (2, reads) and not score.send[0].any()
    assert score.send_bias[0] == 2**10 and score.marks.shape == (3, reads + 6)
    rule = relayed.Rule(graph, score)
    less = weights | {"send_bias": np.array([0.0, weights["send_bias"][1]])}
    near, mine, other = [], [], []
    for state in search_states(2, 10, seed=4)[:10]:
        cost, can = costed.float_costs(graph, weights, state)
        near.append(cost[can])
        mine.append(rule.costs(state)[0][can] / unit)
        other.append(costed.float_costs(graph, less, state)[0][can])
    near, mine, other = (np.concatenate(one) for one in (near, mine, other))
    # The costs of the score are those of the net, but for the rounding. Without this sent
    # number the costs are others, by much more than the rounding.
    error, apart = np.abs(mine - near).max(), np.abs(other - near)
    assert error < 0.01 * np.abs(near).max()
    assert apart.max() > 20 * error and (apart > 0.1).sum() > 20
    # With a bias that is not above 0 it is 0 for each candidate, and is left out.
    for bias in (0.0, -0.7):
        less = weights | {"send_bias": np.array([bias, weights["send_bias"][1]])}
        score, _ = costed.whole(graph, less, 2**10, 2**22, 2**36)
        assert score.send.shape == (1, reads) and score.marks.shape == (3, reads + 3)
        assert score.send.any()


def test_the_whole_numbers_leave_room_for_the_levels():
    # A graph with 4 candidates and causes of 2: a level as large as a cost makes a sum
    # of the rule twice as large. The number for a cost of 1 is one for which the rule
    # takes each level that a cost can be.
    graph = relayed.Graph([[0, 1], [2, 3], [0, 2], [1, 3]], 4)
    assert (graph.kinds, graph.steps, graph.most) == (1, 1, 2)
    weights = {"send": np.zeros((0, 1)), "send_bias": np.zeros(0)}
    weights |= {"marks": np.array([[1.0]]), "bias": np.array([0.5]), "out": np.array([1.0])}
    score, unit = costed.whole(graph, weights, 2**10, 2**22, 2**60)
    cost = int(relayed.Rule(graph, score).bounds[-1])
    assert unit == 2**46 and cost == 5 * 2**45
    for level in (cost, -cost, 0):
        relayed.Rule(graph, costed._with_levels(score, [level]))
    # A number for a cost of 1 with which a weight of the cost is no whole number of a
    # score is too large too: a smaller one is tried.
    large = weights | {"out": np.array([2.0**20])}
    other, small = costed.whole(graph, large, 2**10, 2**22, 2**60)
    assert small == 2**26 and (other.out == score.out).all()
    # With twice this number, the score alone is a rule, and the score with a level is not.
    tables = (score.send, score.send_bias, score.marks, score.bias, 2 * score.out, [])
    twice = relayed.Score(1, 1, *tables)
    relayed.Rule(graph, twice)
    with pytest.raises(ValueError, match="too large: a sum of its rule is"):
        relayed.Rule(graph, costed._with_levels(twice, [2 * cost]))


def slow_lost(costs, levels):
    """Return what a rule with these levels loses for a state: the mean of the costs of the
    state in the class of its cheapest one, each cost one time, less the cheapest cost."""
    total = 0.0
    for mine in costs:
        distinct = sorted(set(mine))
        best = sum(distinct[0] > level for level in levels)
        same = [cost for cost in distinct if sum(cost > level for level in levels) == best]
        total += float(np.mean(same)) - distinct[0]
    return total / len(costs)


def test_the_levels_of_the_costs_of_the_candidates():
    rng = np.random.default_rng(6)
    for case in range(5):
        values = rng.choice(np.arange(-30, 90), size=int(rng.integers(5, 9)), replace=False)
        costs = [rng.choice(values, size=int(rng.integers(1, 6))) for _ in range(40)]
        distinct = np.unique(np.concatenate(costs))
        for classes in (1, 2, 3, len(distinct) + 2):
            # With a bin for each cost, the levels lose least of all levels of this number.
            levels, lost = costed.levels_of(costs, classes, 64)
            assert levels.dtype == np.int64 and (np.diff(levels) > 0).all()
            assert len(levels) == min(classes, len(distinct)) - 1
            assert np.isin(levels, distinct).all()
            assert lost == pytest.approx(slow_lost(costs, levels))
            others = itertools.combinations(distinct[:-1].tolist(), len(levels))
            assert lost <= min(slow_lost(costs, one) for one in others) + 1e-9
            if classes > len(distinct):
                assert lost == 0 and levels.tolist() == distinct[:-1].tolist()
    # With few bins, a level is still a cost of a candidate, and half of the bins are for
    # the cheapest costs of the states.
    costs = [rng.integers(0, 10**6, size=30) for _ in range(200)]
    levels, lost = costed.levels_of(costs, 8, 16)
    every = np.concatenate(costs)
    assert len(levels) == 7 and np.isin(levels, every).all() and lost > 0
    best = np.array([one.min() for one in costs])
    assert (levels < np.quantile(best, 0.99)).sum() >= 3
    # A state with no candidate does not count, and no state gives no level.
    assert costed.levels_of([np.zeros(0, dtype=int)], 4, 16)[0].tolist() == []
    with_none = costed.levels_of([*costs, np.zeros(0, dtype=int)], 8, 16)
    assert with_none[0].tolist() == levels.tolist() and with_none[1] == lost


@pytest.mark.parametrize(("seed", "each"), [(0, "state"), (1, "state"), (1, "group")])
def test_the_training_in_turns_at_16_cells(seed, each, monkeypatch):
    order, side = 2, 4
    quiz, grids = answers.puzzles_of(order, 300, seed)
    found, _ = answers.causes(grids, order)
    assert sorted(found) == answers.known_causes(order)
    graph = relayed.Graph(found, side**3)
    real, starts = costed._mapped, []

    def noted(function, jobs, start, workers):
        starts.append((function.__name__, start[3], len(jobs)))
        return real(function, jobs, start, workers)

    monkeypatch.setattr(costed, "_mapped", noted)
    rule, facts = costed.learned_rule(quiz, grids, found, order, seed, loss=each, **FEW)
    monkeypatch.setattr(costed, "_mapped", real)
    turns = facts["turns"]
    assert len(turns) == 3 and rule.score.lists() == turns[-1]["score"]
    assert facts["kinds"] == [16, 32, 16]
    # A made-up puzzle with one answer needs no guess: the training runs for puzzles with
    # few clues, and the first turn runs its searches two times.
    assert facts["few_clues"] is True
    calls = ["_states"] * 2 + ["_costs"] + ["_states", "_costs"] * 2
    assert [name for name, _, _ in starts] == calls
    # The rule of a turn is the score of the turn before, and the first turn has none.
    scores = [turn["score"] for turn in turns]
    assert [lists for _, lists, _ in starts] == [None] * 3 + [scores[0]] * 2 + [scores[1]] * 2
    for turn in turns:
        assert turn["puzzles"] == 150 and turn["capped_puzzles"] == 0 and turn["capped"] == 0
        assert turn["states"] == min(turn["kept"], 300) and turn["guesses"] == turn["kept"]
        assert turn["first_guesses"] > 3 * turn["states"]
        loss = turn["loss"]
        assert loss["fit"] < 0.9 * loss["none"]
        assert loss["whole"] == pytest.approx(loss["fit"], rel=0.02, abs=1e-4)
        mine = relayed.Score.of(3, 3, turn["score"])
        assert (turn["sends"], turn["marks"]) == (len(mine.send_bias), len(mine.bias))
        assert 0 < turn["marks"] <= 12 and turn["sends"] <= 4 and turn["unit"] == 2**36
        assert len(mine.levels) <= 5 and 1 < turn["classes"] <= 6
        # What the classes lose is in the unit of a cost of the net: a logarithm of a cost.
        assert 0 <= turn["lost"] < 0.5
    assert max(turn["lost"] for turn in turns) > 0
    # The rule of the last turn needs fewer guesses than the rule of the present model, on
    # puzzles with few clues from other answers.
    check = few_clue_check(order, 400, seed)
    form = patterns.Form(found, side, side)
    present = patterns.searches(check, found, order, patterns.present_classes(form), side)
    mine = costed.searches(check, found, order, rule.score)
    assert mine["solved"] == present["solved"] == mine["puzzles"] == 400 and mine["capped"] == 0
    assert mine["guesses"] < 0.9 * present["guesses"]
    # The training is the same with processes, and another seed gives another score.
    again = costed.learned_rule(quiz, grids, found, order, seed, workers=2, loss=each, **FEW)
    assert again[1] == facts and again[0].score.lists() == rule.score.lists()
    assert costed.searches(check, found, order, rule.score, workers=2) == mine
    single = FEW | {"turns": 1}
    other = costed.learned_rule(quiz, grids, found, order, seed + 5, loss=each, **single)
    assert other[1]["turns"][0]["score"] != turns[0]["score"]
    # One turn is the first turn alone.
    one = costed.learned_rule(quiz, grids, found, order, seed, loss=each, **single)
    assert one[1]["turns"] == turns[:1] and one[0].score.lists() == turns[0]["score"]
    assert isinstance(one[0], relayed.Rule) and one[0].graph.kinds == graph.kinds
    # The form of the loss is "state" if none is given, and the other form gives another
    # score from the same searches of the first turn.
    if each == "group":
        first = costed.learned_rule(quiz, grids, found, order, seed, **single)[1]["turns"][0]
        same = ("puzzles", "guesses", "kept", "states", "first_guesses", "capped")
        assert all(first[name] == turns[0][name] for name in same)
        assert first["score"] != turns[0]["score"] and first["loss"] != turns[0]["loss"]


def test_the_puzzles_and_the_first_searches_of_a_training(monkeypatch):
    order, seed = 2, 3
    quiz, grids = answers.puzzles_of(order, 300, seed)
    found, _ = answers.causes(grids, order)
    real, seen = costed.states_of, []

    def noted(puzzles, start, draws, workers):
        seen.append((np.array(puzzles), start, draws))
        return real(puzzles, start, draws, workers)

    monkeypatch.setattr(costed, "states_of", noted)
    rule, facts = costed.learned_rule(quiz, grids, found, order, seed, **(FEW | {"turns": 2}))
    assert rule is not None and facts["few_clues"] is True
    # The first turn searches drawn puzzles, and then puzzles with few clues from the
    # answers of the same drawn puzzles. The next turn searches these again. They are the
    # puzzles of `learned.learned_score` with the same seed.
    rng = np.random.default_rng([seed, 41])
    chosen = rng.permutation(300)[:150]
    few = answers.few_clues(np.asarray(grids)[chosen], rng, *answers.CHOICE["clues"])
    assert [draws for _, _, draws in seen] == [[seed, 41, 0, 1], [seed, 41, 0, 2], [seed, 41, 1, 1]]
    assert np.array_equal(seen[0][0], np.asarray(quiz)[chosen])
    assert np.array_equal(seen[1][0], few) and np.array_equal(seen[2][0], few)
    # With random guesses, the searches of the puzzles are those of `patterns.states_of`.
    form = patterns.Form(found, 4, 4)
    start = (answers.search_tables(found, order), form, 20000, None)
    old = patterns.states_of(few, start, [seed, 41, 0, 2])[0]
    mine = real(few, (found, order, 20000, None), [seed, 41, 0, 2], 1)[0]
    assert mine == old and mine["guesses"] > 150
    # With a limit of 2 guesses, searches end at the limit in both parts of the first turn:
    # the facts have the guesses and the searches at the limit of each part.
    rng = np.random.default_rng(0)
    hard = answers.few_clues(np.asarray(grids), rng, *answers.CHOICE["clues"])
    numbers = FEW | {"limit": 2, "least": 10**6}
    rule, facts = costed.learned_rule(hard, grids, found, order, seed, **numbers)
    (turn,) = facts["turns"]
    assert rule is None and turn["score"] is None and len(seen) == 5
    first, second = (real(puzzles, start, draws, 1)[0] for puzzles, start, draws in seen[3:])
    assert seen[3][1][2] == 2 and seen[3][1][3] is None
    assert turn["guesses_before"] == first["guesses"]
    assert turn["capped_before"] == first["capped_puzzles"]
    assert turn["guesses"] == second["guesses"]
    assert turn["capped_puzzles"] == second["capped_puzzles"]
    assert 0 < turn["capped_before"] < turn["guesses_before"]
    assert 0 < turn["capped_puzzles"] < turn["guesses"]


def test_the_costs_of_first_guesses_in_the_states_of_a_turn():
    order, side = 2, 4
    found = answers.known_causes(order)
    graph = relayed.Graph(found, side**3)
    kept = search_states(order, 40, seed=7)
    assert len(kept) > 60
    rule = made_up_rule(order, 2, 3, 3, 8)
    numbers = costed.NUMBERS | {"states": 25, "tried": 2}
    tables = answers.search_tables(found, order)
    for lists in (None, rule.score.lists()):
        start = (found, order, 50, lists)
        states, costs = costed.costs_of(kept, start, [5, 6], numbers)
        assert states.shape == (25, 64) and states.dtype == bool and len(costs) == 25
        drawn = np.random.default_rng([5, 6, 0]).permutation(len(kept))[:25]
        assert all((states[place] == kept[number]).all() for place, number in enumerate(drawn))
        for place, (state, (tried, mine)) in enumerate(zip(states, costs, strict=True)):
            can, group = costed.groups_of(graph, state)
            # A state has random numbers of its own, from the seeds and its place.
            rng, chosen = np.random.default_rng([5, 6, 1, place]), []
            for one in range(int(group.max()) + 1):
                chosen += rng.permutation(can[group == one])[:2].tolist()
            assert tried.tolist() == chosen
            # 2 candidates of each group at most, and each group has one.
            where = [group[can.tolist().index(one)] for one in tried.tolist()]
            assert sorted(set(where)) == list(range(int(group.max()) + 1))
            assert max(where.count(one) for one in set(where)) <= 2
            assert len(set(tried.tolist())) == len(tried) and (mine >= 1).all()
            for one, cost in zip(tried.tolist(), mine.tolist(), strict=True):
                if lists is None:
                    # The cost: the guesses of the search with this first guess and random
                    # later guesses, with the random numbers of the state after those of
                    # the choice of the candidates.
                    right = answers.random_search(state, tables, side, rng, 50, first=one)
                else:
                    # With a rule: the guesses of the search with this first guess and
                    # the rule.
                    right = costed.rule_search(state, tables, side, rule, 50, first=one)[0]
                assert cost == right
        # The same with processes.
        again = costed.costs_of(kept, start, [5, 6], numbers, workers=2)
        assert (again[0] == states).all()
        for (tried, mine), (other, theirs) in zip(costs, again[1], strict=True):
            assert (tried == other).all() and (mine == theirs).all()


def test_a_training_with_too_few_states_says_nothing(monkeypatch):
    quiz, grids = answers.puzzles_of(2, 40, 0)
    found, _ = answers.causes(grids, 2)
    numbers = FEW | {"puzzles": 3, "least": 500}
    rule, facts = costed.learned_rule(quiz, grids, found, 2, 0, **numbers)
    assert rule is None and facts["few_clues"] is True and len(facts["turns"]) == 1
    assert facts["turns"][0]["score"] is None and "states" not in facts["turns"][0]
    # A number that the training does not have, one that is not above 0, or one that is no
    # whole number, is an error before each search.
    monkeypatch.setattr(costed, "_mapped", None)
    with pytest.raises(ValueError, match="has no number `turn`"):
        costed.learned_rule(quiz, grids, found, 2, 0, turn=2)
    names = {"turns", "marks", "steps", "batch", "scale", "top", "fine", "classes", "bins"}
    # With no state or no tried candidate, a fit would have nothing to read.
    # With `puzzles` below 0, a turn would search each puzzle but the last ones.
    assert set(costed.WHOLE) == names | {"states", "tried", "puzzles", "limit", "least"}
    for name in costed.WHOLE:
        for wrong in (0, -3, 2.5):
            text = f"`{name}` of a training is a whole number above 0"
            with pytest.raises(ValueError, match=text):
                costed.learned_rule(quiz, grids, found, 2, 0, **{name: wrong})
    for wrong in (-1, 1.5):
        with pytest.raises(ValueError, match="`sends` of a training is a whole number, 0 or"):
            costed.learned_rule(quiz, grids, found, 2, 0, sends=wrong)
    with pytest.raises(ValueError, match="The loss of a training is `state` or `group`"):
        costed.learned_rule(quiz, grids, found, 2, 0, loss="mean")


def test_a_training_of_a_net_that_reads_only():
    quiz, grids = answers.puzzles_of(2, 300, 4)
    found, _ = answers.causes(grids, 2)
    numbers = FEW | {"sends": 0, "turns": 1}
    rule, facts = costed.learned_rule(quiz, grids, found, 2, 4, **numbers)
    (turn,) = facts["turns"]
    assert turn["sends"] == 0 and rule.score.send.shape == (0, 9)
    assert rule.score.marks.shape[1] == 9 and turn["loss"]["fit"] < turn["loss"]["none"]
    model = build(2, score=rule)
    assert model.groups["sent"].size == model.groups["relay"].size == 0
    # A control: the same training with two kinds of causes that are chosen by hand. Each
    # process of a pool gets the kinds.
    kind = relayed.cell_kinds(found, 4)
    hand, hand_facts = costed.learned_rule(quiz, grids, found, 2, 4, kind=kind, **numbers)
    assert facts["kinds"] == [16, 32, 16] and hand_facts["kinds"] == [16, 48]
    assert (hand.graph.kinds, hand.score.kinds, hand.score.marks.shape[1]) == (2, 2, 6)
    assert hand_facts["turns"][0]["kept"] == turn["kept"]
    assert hand_facts["turns"][0]["score"] != turn["score"]
    places = (quiz, grids, found, 2, 4)
    again = costed.learned_rule(*places, workers=2, kind=kind, **(numbers | {"turns": 2}))
    assert again[1]["turns"][0] == hand_facts["turns"][0] and len(again[1]["turns"]) == 2
    check = few_clue_check(2, 60, 4)
    tables = answers.search_tables(found, 2)
    each = []
    for puzzle in check:
        each.append(costed.rule_search(answers.clue_state(puzzle, 4), tables, 4, hand, LIMIT))
    mine = costed.searches(check, found, 2, hand.score, kind=kind)
    assert mine["guesses"] == sum(one[0] for one in each) > 60
    assert mine["backs"] == sum(one[1] for one in each) and mine["solved"] == 60
    assert costed.searches(check, found, 2, hand.score, workers=2, kind=kind) == mine
    # A score with two kinds is no score for the kinds of the graph.
    with pytest.raises(ValueError, match="do not have the forms of its marks"):
        costed.searches(check, found, 2, hand.score)


def test_the_model_with_a_learned_rule_makes_the_guesses_of_the_plain_search():
    order, side = 2, 4
    quiz, grids = answers.puzzles_of(order, 300, 3)
    found, _ = answers.causes(grids, order)
    rule, _ = costed.learned_rule(quiz, grids, found, order, 3, **FEW)
    # The numbers of a learned rule are large: its thresholds are more than one edge.
    assert max(abs(one) for one in rule.bounds.tolist()) > relayed.EDGE
    tables = answers.search_tables(found, order)
    puzzles = few_clue_check(order, 120, 3)
    fast, present = FastKernel(build(order, score=rule)), FastKernel(build(order))
    result, other = solve(fast, puzzles, 1_000_000), solve(present, puzzles, 1_000_000)
    for number, puzzle in enumerate(puzzles):
        events = []
        state = answers.clue_state(puzzle, side)
        full = costed.rule_search(state, tables, side, rule, LIMIT, events=events)[2]
        assert model_events(fast, puzzle, int(result.rounds[number])) == events
        assert full and result.done[number]
    # The model with the learned rule needs fewer guesses than the present model.
    assert result.pushes.sum() < 0.9 * other.pushes.sum()
