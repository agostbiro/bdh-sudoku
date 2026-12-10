"""Tests of the SAT model.

The tests compare the model with a normal program that does the same search (`sat.dpll`). They
also check the result with no use of this program: an answer of the model satisfies its formula,
and a formula where the model fails has no solution in a try of all assignments. The model gets
a formula only as a stream of tokens, one token in each round.
"""

import dataclasses
import itertools
import json

import numpy as np
import pytest
import torch

from bdh_sudoku.backtracking import kernel, sat
from bdh_sudoku.backtracking.fast import FastKernel, reference_checksums
from bdh_sudoku.backtracking.sat import BEGIN, CLOSE, END, FIRST

# A limit of rounds for the runs of the tests. With it, an error in the model that makes a run
# endless fails a test and does not block it.
LIMIT = 5_000_000

# Formulas with a known search. The variables of a formula have the numbers from 1.
CHAIN = [[1], [-1, 2], [-2, 3], [-3, -4]]
# The guess "1 is true" makes 2 true and false: the search takes the guess back.
ONE_BACK = [[-1, 2], [-1, -2], [1, 3]]
# Each of the four assignments of the variables 1 and 2 breaks one clause.
NO_SOLUTION = [[1, 2], [1, -2], [-1, 2], [-1, -2]]


@pytest.fixture(scope="module")
def small():
    return FastKernel(sat.build(6, 30))


@pytest.fixture(scope="module")
def large():
    return FastKernel(sat.build(12, 60))


@pytest.fixture
def bounded(monkeypatch):
    """Give each run of `sat.solve` with no limit the limit of the tests.

    The functions of the report and the script call `sat.solve` with no limit. With this, an
    endless run in one of them fails its test.
    """
    solve = sat.solve

    def limited(fast, formulas, max_rounds=None, threads=None, wipe=False):
        limit = LIMIT if max_rounds is None else max_rounds
        result = solve(fast, formulas, limit, threads, wipe)
        assert max_rounds is not None or (result.rounds > 0).all(), "A run does not stop."
        return result

    monkeypatch.setattr(sat, "solve", limited)


def holds(formula, values):
    """Return True if each clause has a true literal. This does not use the code of `sat`."""
    return all(any((k > 0) == bool(values[abs(k) - 1]) for k in clause) for clause in formula)


def has_solution(formula, variables):
    """Return True if one of all assignments satisfies the formula."""
    tries = itertools.product((False, True), repeat=variables)
    return any(holds(formula, values) for values in tries)


def replay(formula, events):
    """Return the open guesses and the false literals of each level after the events of a search.

    The function follows the rule of the model in sweeps. A sweep looks at the state before it:
    each clause with exactly one literal that is not false, and whose variable has no false
    literal, makes the opposite of this literal false. A guess opens a level with the opposite
    of its variable. A step back removes the last level and makes the variable false at the
    level below. The function does not use the code of `sat.dpll`.
    """
    clauses = [[2 * (abs(k) - 1) + (k < 0) for k in clause] for clause in formula]
    levels = [set()]
    guesses = []

    def follow():
        while True:
            dead = set().union(*levels)
            new = set()
            for clause in clauses:
                alive = [number for number in clause if number not in dead]
                if len(alive) == 1 and alive[0] ^ 1 not in dead:
                    new.add(alive[0] ^ 1)
            if not new:
                return
            levels[-1] |= new

    follow()
    for kind, variable in events:
        if kind == "guess":
            guesses.append(variable)
            levels.append({2 * variable + 1})
        else:
            assert kind == "back" and guesses.pop() == variable
            levels.pop()
            levels[-1].add(2 * variable)
        follow()
    return guesses, levels


def synapse_places(model):
    """Return the place in sigma of each synapse (value neuron, key neuron)."""
    pairs = zip(model.gs_value.tolist(), model.gs_key.tolist(), strict=True)
    return {pair: place for place, pair in enumerate(pairs)}


def table(state, place, values, keys):
    """Return the synapses (values, keys) of a state as a table."""
    numbers = [[place[(int(value), int(key))] for key in keys] for value in values]
    return state.sigma[np.array(numbers)]


def final_state(model, tokens):
    """Return the state of the reference kernel at the end of a run, and the number of rounds."""
    state = kernel.sparse_start(model, tokens)
    for rounds in range(1, LIMIT):
        new = kernel.sparse_step(model, state)
        if kernel.stopped(state, new):
            return state, rounds
        state = new
    raise AssertionError("The run does not stop.")


def some_formulas(variables, clauses, count, seed):
    """Return formulas of the two generators for a model of this size: 2 * count formulas.

    With 5 clauses for each variable as the largest number, about a half of the formulas has a
    solution.
    """
    width = min(3, variables)
    formulas = sat.random_formulas(count, variables, clauses // 2, clauses, seed, width)
    return formulas + sat.mixed_formulas(count, variables, 0, clauses, seed + 1)


def test_the_token_stream_of_a_formula():
    tokens = sat.tokens_of([[1, -2], [], [2]], 2)
    assert tokens.dtype == np.uint8
    assert tokens.tolist() == [BEGIN, FIRST, FIRST + 3, CLOSE, CLOSE, FIRST + 2, CLOSE, END]
    assert sat.tokens_of([], 5).tolist() == [BEGIN, END]
    assert sat.literals_of([[3, -3, 1]], 3) == [(4, 5, 0)]
    # The streams of some formulas have different lengths. The table has a line for each.
    model = sat.build(3, 4)
    streams, lengths = sat.streams(model, [[], [[1, 2, 3]], [[-1], [2]]])
    assert streams.shape == (3, 6) and lengths.tolist() == [2, 6, 6]
    assert streams[0].tolist() == [BEGIN, END, 0, 0, 0, 0]
    assert sat.sizes(model) == (3, 4)


def test_the_model_makes_the_guesses_of_the_program():
    solvable = unsolvable = lengths = 0
    most_backs = 0
    sizes = ((1, 3, 30), (2, 8, 150), (4, 20, 300), (8, 40, 300), (12, 60, 100))
    for variables, clauses, count in sizes:
        fast = FastKernel(sat.build(variables, clauses))
        formulas = some_formulas(variables, clauses, count, seed=variables)
        result = sat.solve(fast, formulas, LIMIT)
        assert (result.rounds > 0).all()
        lengths += len({len(sat.tokens_of(formula, variables)) for formula in formulas})
        for number, formula in enumerate(formulas):
            events = []
            expected = sat.dpll(formula, variables, events)
            rounds = int(result.rounds[number])
            # The same guesses, and the same guesses taken back, in the same order.
            assert sat.model_events(fast, formula, rounds) == events
            assert result.guesses[number] == sum(kind == "guess" for kind, _ in events)
            assert result.backs[number] == sum(kind == "back" for kind, _ in events)
            # The same answer.
            if expected is None:
                assert result.failed[number] and not result.done[number]
                assert not result.values[number].any()
            else:
                assert result.done[number] and not result.failed[number]
                assert result.complete[number]
                assert result.values[number].tolist() == expected
            solvable += expected is not None
            unsolvable += expected is None
            most_backs = max(most_backs, int(result.backs[number]))
    # The test is not empty: formulas with and with no solution, streams of many lengths, and
    # searches that take many guesses back.
    assert solvable > 300 and unsolvable > 300 and lengths > 100 and most_backs > 10


def test_the_answer_is_right_with_no_use_of_the_program():
    # An answer must satisfy its formula, and a formula with no answer must have no solution.
    # The check tries all assignments. It does not use `sat.dpll` or `sat.satisfied`.
    answers = failures = 0
    for variables, clauses, count in ((3, 15, 300), (6, 30, 300), (9, 45, 150)):
        fast = FastKernel(sat.build(variables, clauses))
        formulas = some_formulas(variables, clauses, count, seed=10 + variables)
        result = sat.solve(fast, formulas, LIMIT)
        for number, formula in enumerate(formulas):
            assert result.rounds[number] > 0
            assert result.done[number] != result.failed[number]
            if result.done[number]:
                assert result.complete[number] and holds(formula, result.values[number])
                assert sat.satisfied(formula, result.values[number])
            else:
                assert not has_solution(formula, variables)
            answers += bool(result.done[number])
            failures += bool(result.failed[number])
    assert answers > 300 and failures > 300
    # `satisfied` itself, on a formula with one solution.
    assert sat.satisfied(CHAIN, [True, True, True, False])
    assert not sat.satisfied(CHAIN, [True, True, True, True])
    assert sat.satisfied([], []) and not sat.satisfied([[]], [True])


def test_the_search_of_some_written_formulas(small):
    def run(formula):
        result = sat.solve(small, [formula], LIMIT)
        rounds = int(result.rounds[0])
        assert rounds > 0
        values = result.values[0].tolist() if result.done[0] else None
        return values, sat.model_events(small, formula, rounds)

    # No clause: each guess is right. The first variable with no value is the next guess, and
    # a guess makes the variable true.
    assert run([]) == ([True] * 6, [("guess", v) for v in range(6)])
    # A chain of the rule gives the first four variables with no guess.
    values, events = run(CHAIN)
    assert values == [True, True, True, False, True, True]
    assert events == [("guess", 4), ("guess", 5)]
    # A wrong guess: the model takes it back, and the variable is false after that.
    values, events = run(ONE_BACK)
    assert values == [False, True, True, True, True, True]
    assert events[:3] == [("guess", 0), ("back", 0), ("guess", 1)]
    # No solution: the search tries the two values of the variable 1 and fails.
    assert run(NO_SOLUTION) == (None, [("guess", 0), ("back", 0)])
    # A conflict with no guess.
    assert run([[1], [-1]]) == (None, [])
    assert run([[2], [], [3]]) == (None, [])
    # A clause with a variable and its opposite is true for each assignment.
    assert run([[1, -1], [-2]])[0] == [True, False, True, True, True, True]
    # A literal that is two times in a clause counts two times. The rule does not see that it
    # is the last literal of the clause, and the search finds its value with a guess. The
    # program counts in the same way.
    values, events = run([[-1], [2, 2], [-2, -2, 1]])
    assert values is None and events == [("guess", 1), ("back", 1)]
    values, events = run([[-2, -2]])
    assert values == [True, False, True, True, True, True]
    assert events[:3] == [("guess", 0), ("guess", 1), ("back", 1)]
    for formula in (CHAIN, ONE_BACK, NO_SOLUTION, [[-1], [2, 2], [-2, -2, 1]], [[-2, -2]]):
        expected = []
        assert sat.dpll(formula, 6, expected) == run(formula)[0]
        assert expected == run(formula)[1]


def test_the_model_reads_one_token_in_each_round(small):
    model = small.model
    groups = model.groups
    bias, start, wake = (int(groups[name]) for name in ("bias", "start", "wake"))
    awake, close = int(groups["awake"]), int(groups["close"])
    place = synapse_places(model)
    # The encoder gives each token one neuron of its own.
    owners = [wake, close, start, *groups["literal"].tolist()]
    assert model.vocab == 15 and model.places == 1
    for token, owner in enumerate(owners):
        expected = np.zeros(model.count)
        expected[owner] = 1
        assert np.array_equal(kernel.encode(model, token, 0), expected)
    for formula in (
        [[1, -2, 3], [-1], [], [4, 4, -5], [6, -6]],
        [[], [2]],
        [[-3, 5]],
        [],
    ):
        clauses = sat.literals_of(formula, 6)
        tokens = sat.tokens_of(formula, 6)
        state = kernel.sparse_start(model, tokens)
        # The round 1 has the token BEGIN. No neuron has an output, and one synapse is written.
        state = kernel.sparse_step(model, state)
        assert not state.y.any() and np.flatnonzero(state.x).tolist() == [bias]
        assert state.sigma.sum() == 1 and state.sigma[place[(wake, bias)]] == 1
        number = 0
        for token in tokens[1:]:
            state = kernel.sparse_step(model, state)
            # The outputs of the round: the model counts the clauses by itself.
            expected = {awake}
            if token == CLOSE:
                expected |= {int(groups["clause"][number]), int(groups["shut"][number])}
                number += 1
            elif token != END:
                expected |= {int(groups["clause"][number]), int(groups["seen"][token - FIRST])}
            assert set(np.flatnonzero(state.y).tolist()) == expected
            assert (state.y[sorted(expected)] == 1).all()
        # After the token END, the synapses have the formula two times: for each clause its
        # literals, and for each literal its clauses. An entry is the number of times that the
        # literal is in the clause.
        count = np.zeros((30, 12))
        for line, clause in zip(count, clauses, strict=False):
            np.add.at(line, list(clause), 1)
        by_clause = table(state, place, groups["clause"], groups["literal_key"])
        by_literal = table(state, place, groups["seen"], groups["clause_key"])
        assert np.array_equal(by_clause, count) and np.array_equal(by_literal, count.T)
        # A fact for each clause of the stream, also for a clause with no literal.
        closed = np.zeros(30)
        closed[: len(clauses)] = 1
        assert np.array_equal(table(state, place, groups["shut"], [bias])[:, 0], closed)
        assert state.sigma[place[(start, bias)]] == 1
        # There is no other synapse.
        assert state.sigma.sum() == 2 + len(clauses) + 2 * count.sum()
        # The search starts by itself: the bias has an output in the next round.
        state = kernel.sparse_step(model, state)
        assert np.flatnonzero(state.y).tolist() == [bias]
        y, _ = small.record(tokens, len(tokens) + 1, np.arange(model.count))
        assert np.array_equal(y[-1], state.y) and not y[0].any()


def test_the_three_forms_of_the_round_agree(small):
    model = small.model
    matrices = kernel.dense_matrices(model)
    for formula in (ONE_BACK, NO_SOLUTION, [[1, -2, 3], [], [4]], [[-2, -2], [2, 5, -6]]):
        tokens = sat.tokens_of(formula, 6)
        rounds = int(sat.solve(small, [formula], LIMIT).rounds[0])
        assert rounds > 20
        sums = small.checksums(tokens, rounds)
        assert np.array_equal(sums, reference_checksums(small, tokens, rounds))
        outputs, _ = small.record(tokens, rounds, np.arange(model.count))
        state = kernel.sparse_start(model, tokens)
        y = torch.zeros(model.count, dtype=torch.float64)
        sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
        for number in range(rounds):
            new = kernel.sparse_step(model, state)
            token = (tokens[number], 0) if number < len(tokens) else None
            x, y, sigma = kernel.dense_step(matrices, y, sigma, token)
            assert np.array_equal(x.numpy(), new.x) and np.array_equal(y.numpy(), new.y)
            assert np.array_equal(sigma.numpy()[model.gs_value, model.gs_key], new.sigma)
            assert np.array_equal(outputs[number], new.y)
            # The run stops in its last round and not before.
            assert kernel.stopped(state, new) == (number == rounds - 1)
            state = new


def test_the_synapses_alone_hold_the_state_of_the_search(small, large):
    # The run sets the output of each neuron to 0 at each rest of the search. The model must
    # read its state again from the synapses and go on.
    for fast, variables, clauses in ((small, 6, 30), (large, 12, 60)):
        formulas = some_formulas(variables, clauses, 100, seed=20 + variables)
        plain = sat.solve(fast, formulas, LIMIT)
        wiped = sat.solve(fast, formulas, LIMIT, wipe=True)
        assert (wiped.rounds > 0).all() and (plain.wipes == 0).all()
        for name in ("values", "complete", "done", "failed", "guesses", "backs"):
            assert np.array_equal(getattr(plain, name), getattr(wiped, name))
        # One wipe at each rest: before each guess, before each step back and at the end.
        assert np.array_equal(wiped.wipes, plain.guesses + plain.backs + 1)
        assert plain.backs.sum() > 100 and (wiped.rounds > plain.rounds).all()
        # The guesses are the same ones in the same order, not only the same number of them.
        for number, formula in enumerate(formulas):
            events = []
            sat.dpll(formula, variables, events)
            rounds = int(wiped.rounds[number])
            assert sat.model_events(fast, formula, rounds, wipe=True) == events


def test_the_stack_in_the_synapses_is_the_search(small):
    model = small.model
    groups = model.groups
    place = synapse_places(model)
    bias = [groups["bias"]]
    solved = failed = with_backs = 0
    for formula in [CHAIN, ONE_BACK, NO_SOLUTION, *some_formulas(6, 30, 30, seed=31)]:
        events = []
        expected = sat.dpll(formula, 6, events)
        guesses, levels = replay(formula, events)
        state, _ = final_state(model, sat.tokens_of(formula, 6))
        # The false literals: an entry of `false` that `unfalse` did not cancel.
        false = table(state, place, groups["false"], bias)[:, 0]
        unfalse = table(state, place, groups["unfalse"], bias)[:, 0]
        dead = np.zeros(12)
        dead[sorted(set().union(*levels))] = 1
        assert (false >= unfalse).all() and np.array_equal(false > unfalse, dead > 0)
        # The trail: the same entries, on the key of the level that made them.
        trail = table(state, place, groups["trail"], groups["depth"])
        untrail = table(state, place, groups["untrail"], groups["depth"])
        by_level = np.zeros((12, 7))
        for level, numbers in enumerate(levels):
            by_level[sorted(numbers), level] = 1
        assert np.array_equal(trail - untrail > 0, by_level > 0)
        assert np.array_equal((trail - untrail).sum(axis=1), false - unfalse)
        # The guesses: the guess k is on the key of the level k. The level 0 has no guess.
        decide = table(state, place, groups["decide"], groups["depth"])
        undecide = table(state, place, groups["undecide"], groups["depth"])
        open_guesses = np.zeros((6, 7))
        open_guesses[guesses, 1 + np.arange(len(guesses))] = 1
        assert np.array_equal(decide - undecide, open_guesses)
        # The current level.
        level = sum(table(state, place, groups[name], bias)[:, 0] for name in ("rise", "fall"))
        level -= table(state, place, groups["leave"], bias)[:, 0]
        assert np.flatnonzero(level).tolist() == [len(guesses)] and level.sum() == 1
        if expected is None:
            assert not guesses
        else:
            # A literal is false if the answer makes it false.
            values = np.array(expected)
            assert np.array_equal(dead.reshape(6, 2), np.stack([~values, values], axis=1))
        solved += expected is not None
        failed += expected is None
        with_backs += any(kind == "back" for kind, _ in events) and expected is not None
    assert solved > 15 and failed > 15 and with_backs > 3


def test_the_end_neurons_are_silent_before_the_end(small):
    # `done`, `failed` and the answer have an output only at the end of a run: not in a round
    # before, also not for one round.
    model = small.model
    groups = model.groups
    watched = np.concatenate([[groups["done"], groups["failed"]], groups["answer"]])
    formulas = [[], CHAIN, ONE_BACK, NO_SOLUTION, [[]], *some_formulas(6, 30, 40, seed=41)]
    failures = 0
    for formula in formulas:
        rounds = int(sat.solve(small, [formula], LIMIT).rounds[0])
        y, _ = small.record(sat.tokens_of(formula, 6), rounds, watched)
        end = 0 if sat.dpll(formula, 6) is not None else 1
        failures += end
        assert not y[:, 1 - end].any()
        # `done` fires 2 rounds before the round that changes nothing: the round between is
        # for the answer neurons. `failed` fires 1 round before it.
        assert np.flatnonzero(y[:, end]).tolist() == list(range(rounds - 3 + end, rounds))
        if end:
            assert not y[:, 2:].any()
        else:
            assert not y[: rounds - 2, 2:].any() and y[rounds - 2, 2:].sum() == 6
        # A run that the limit ends one round before has no stop.
        early = sat.solve(small, [formula], rounds - 1)
        assert early.rounds[0] == -1
    assert 15 < failures < 70


def test_a_conflict_signal_is_a_real_conflict(small):
    # `empty[j]` fires in a round exactly if the clause j is in the formula and none of its
    # literals was alive two rounds before: one round to `tight` and one round to `empty`. The
    # test counts the alive literals of each clause by itself, from the outputs of `alive`.
    # After a test set each y to 0, the signal is silent until `alive` has its outputs again.
    # In a search that takes no guess back, the signal never fires.
    model = small.model
    names = ("empty", "alive", "running", "quiet")
    neurons = np.concatenate([np.ravel(model.groups[name]) for name in names])
    silent = loud = 0
    for formula in [[], CHAIN, [[1, 2], [3]], [[1], []], *some_formulas(6, 30, 60, seed=45)]:
        events = []
        solved = sat.dpll(formula, 6, events) is not None
        clauses = [[2 * (abs(k) - 1) + (k < 0) for k in clause] for clause in formula]
        tokens = sat.tokens_of(formula, 6)
        for wipe in (None, model.groups["quiet"]):
            rounds = int(sat.solve(small, [formula], LIMIT, wipe=wipe is not None).rounds[0])
            y, _ = small.record(tokens, rounds, neurons, wipe=wipe)
            empty, alive, running = y[:, :30], y[:, 30:42].copy(), y[:, 42].copy()
            quiet = y[:, 43] > 0
            # The rounds after which the run set each y to 0: each second start of `quiet`. The
            # record of such a round is from before the wipe. The next round sees no output.
            wiped = np.zeros(rounds, dtype=bool)
            if wipe is not None:
                starts = np.flatnonzero(quiet & ~np.r_[False, quiet[:-1]])
                wiped[starts[0::2]] = True
                assert wiped.sum() == len(events) + 1
            alive[wiped] = 0
            running[wiped] = 0
            expected = np.zeros_like(empty)
            for number in range(2, rounds):
                if running[number - 2] and not wiped[number - 1]:
                    for j, clause in enumerate(clauses):
                        expected[number, j] = not alive[number - 2, clause].any()
            assert np.array_equal(empty, expected)
            if solved and not any(kind == "back" for kind, _ in events):
                assert not empty.any()
                silent += 1
            else:
                assert empty.any()
                loud += 1
    assert silent > 30 and loud > 60


def test_the_search_writes_only_its_own_synapses(small):
    # The synapses that can change, as pairs of a group of value neurons and a group of key
    # neurons. The list is written here by hand: the model must have these pairs and no other.
    reading = {("wake", "bias"), ("start", "bias"), ("shut", "bias")}
    reading |= {("clause", "literal_key"), ("seen", "clause_key")}
    search = {("false", "bias"), ("unfalse", "bias"), ("trail", "depth"), ("untrail", "depth")}
    search |= {("decide", "depth"), ("undecide", "depth")}
    search |= {("rise", "bias"), ("fall", "bias"), ("leave", "bias")}
    model = small.model
    owner = {}
    for name, numbers in model.groups.items():
        owner.update(dict.fromkeys(np.ravel(numbers).tolist(), name))
    values, keys = model.gs_value.tolist(), model.gs_key.tolist()
    pairs = [(owner[value], owner[key]) for value, key in zip(values, keys, strict=True)]
    assert set(pairs) == reading | search
    is_reading = np.array([pair in reading for pair in pairs])
    backs = 0
    formulas = [ONE_BACK, NO_SOLUTION, [[1, 1], [-1, -1]], *some_formulas(6, 30, 25, seed=71)]
    for formula in formulas:
        tokens = sat.tokens_of(formula, 6)
        state = kernel.sparse_start(model, tokens)
        for _ in tokens:
            state = kernel.sparse_step(model, state)
        # While the model reads, no synapse of the search gets a number.
        read = state.sigma.copy()
        assert not read[~is_reading].any()
        # After the token END, no synapse of the reading changes: not the formula, not the
        # facts of the clauses and not the two openers of the gates. A synapse cannot get
        # smaller. Thus the same numbers at the end say that there was no write at all.
        end, _ = final_state(model, tokens)
        assert (end.sigma >= read).all()
        assert np.array_equal(end.sigma[is_reading], read[is_reading])
        changed = {pair for pair, is_new in zip(pairs, end.sigma != read, strict=True) if is_new}
        assert changed <= search
        backs += ("undecide", "depth") in changed
    assert backs > 15


def test_a_model_for_large_formulas_solves_smaller_ones(large):
    # The formulas use 5 of the 12 variables and 25 of the 60 clauses at most. The model has
    # no input that tells it so. A variable that is in no clause gets a guess.
    formulas = some_formulas(5, 25, 150, seed=51)
    result = sat.solve(large, formulas, LIMIT)
    own = FastKernel(sat.build(5, 25))
    alone = sat.solve(own, formulas, LIMIT)
    solvable = 0
    for number, formula in enumerate(formulas):
        events = []
        expected = sat.dpll(formula, 12, events)
        rounds = int(result.rounds[number])
        assert rounds > 0 and sat.model_events(large, formula, rounds) == events
        assert result.done[number] == (expected is not None) == has_solution(formula, 5)
        assert result.failed[number] == (expected is None)
        if expected is not None:
            assert result.values[number].tolist() == expected
            assert holds(formula, result.values[number][:5])
            # The values of the 5 variables are the values of the model for 5 variables.
            assert np.array_equal(result.values[number][:5], alone.values[number])
        solvable += expected is not None
    assert 30 < solvable < 270
    assert np.array_equal(result.done, alone.done)


def test_the_window_of_the_rest_is_needed(monkeypatch):
    # With a window that is one round shorter, the search guesses before the rule has
    # finished. The comparison with the program sees this.
    formulas = some_formulas(6, 30, 200, seed=61)

    def same_guesses(window):
        monkeypatch.setattr(sat, "WINDOW", window)
        fast = FastKernel(sat.build(6, 30))
        counts = sat.compare(fast, formulas, 20_000)
        return counts["same_guesses"], counts["same_answer"]

    assert same_guesses(5) == (400, 400) and same_guesses(6) == (400, 400)
    assert same_guesses(4)[0] < 350


def test_the_model_has_the_properties_of_the_family(large):
    model = large.model
    groups = model.groups
    # The weights of the round are whole numbers on edges between two neurons.
    for weights in (model.gx_weight, model.gy_weight):
        assert weights.dtype == np.int64 and (weights != 0).all()
    assert len(np.unique(model.gs_value * model.count + model.gs_key)) == len(model.gs_value)
    assert model.drive.sum() == 1
    # The weights that read the stream: a token is one of 27 numbers, and it has no place.
    assert model.token_emb.shape == (27, 27) and model.place_emb.shape == (1, 27)
    assert np.array_equal(model.token_emb, np.eye(27)) and not model.place_emb.any()
    # The encoder writes only to the neuron of each token.
    targets = np.flatnonzero(model.encoder.any(axis=0))
    singles = [groups["wake"], groups["close"], groups["start"]]
    readers = np.concatenate([singles, groups["literal"]])
    assert np.array_equal(targets, np.sort(readers)) and (model.encoder.sum(axis=1) == 1).all()
    # The weights know no formula: no edge prefers a pair of a literal and a clause.
    by_literal = ("literal", "seen", "literal_key", "false", "unfalse", "trail", "untrail")
    by_literal += ("alive", "force", "answer")
    by_clause = ("clause", "shut", "clause_key", "tight", "empty")
    literals = np.concatenate([groups[name] for name in by_literal])
    clauses = np.concatenate([groups[name] for name in by_clause])
    gx = np.zeros((model.count, model.count), dtype=np.int64)
    gx[model.gx_target, model.gx_source] = model.gx_weight
    gy = np.zeros((model.count, model.count), dtype=np.int64)
    gy[model.gy_target, model.gy_value] = model.gy_weight
    # - gx: an edge between the two kinds starts at a token neuron of a literal, and a clause
    #   neuron has the same weight from each of them.
    tokens = groups["literal"]
    others = np.setdiff1d(literals, tokens)
    assert not gx[np.ix_(clauses, others)].any() and not gx[np.ix_(literals, clauses)].any()
    from_tokens = gx[np.ix_(clauses, tokens)]
    assert (from_tokens == from_tokens[:, :1]).all() and from_tokens.any()
    # - gy: no edge between the two kinds.
    assert not gy[np.ix_(clauses, literals)].any() and not gy[np.ix_(literals, clauses)].any()
    # - gs: a synapse for each pair of a clause and a literal, in the two directions.
    pairs = set(zip(model.gs_value.tolist(), model.gs_key.tolist(), strict=True))
    for values, keys in (("clause", "literal_key"), ("seen", "clause_key")):
        assert all((int(v), int(k)) in pairs for v in groups[values] for k in groups[keys])
    both = [(v, k) for v, k in pairs if {v, k} <= set(literals) | set(clauses)]
    assert len([1 for v, k in both if (v in clauses) != (k in clauses)]) == 2 * 60 * 24
    # The activations are sparse. The numbers are the means of the rounds of a run.
    result = sat.solve(large, sat.random_formulas(100, 12, 45, 60, seed=71), LIMIT)
    assert (result.rounds > 0).all() and 20 < result.done.sum() < 80
    assert result.y_active.max() < 0.08 and result.x_active.max() < 0.25
    assert result.y_peak.max() < 0.25 and result.x_peak.max() < 0.45


def test_an_event_is_one_neuron_in_one_round(small):
    # The list of the guesses of the model has an error if two neurons fire in one round or
    # if an output is not 1. Without this check, two guesses in one round would look like two
    # guesses in their order.
    model = small.model
    rounds = int(sat.solve(small, [ONE_BACK], LIMIT).rounds[0])
    expected = [("guess", 0), ("back", 0), *(("guess", v) for v in (1, 3, 4, 5))]
    assert sat.model_events(small, ONE_BACK, rounds) == expected
    watched = np.concatenate([model.groups["decide"], model.groups["undecide"]])
    y, _ = small.record(sat.tokens_of(ONE_BACK, 6), rounds, watched)
    assert sat.read_events(model, y) == expected
    first, second = np.flatnonzero(y.any(axis=1))[:2]
    merged = y.copy()
    merged[first] += merged[second]
    merged[second] = 0
    assert sat.read_events(model, merged) == [("error", int(first) + 1), *expected[2:]]
    doubled = y.copy()
    doubled[second] *= 2
    events = sat.read_events(model, doubled)
    assert events == [("guess", 0), ("error", int(second) + 1), *expected[2:]]
    assert sat.read_events(model, np.zeros_like(y)) == []
    # The outputs must be the ones of the `decide` and the `undecide` neurons.
    for bad in (y[:, :-1], y[0], np.zeros((3, 13))):
        with pytest.raises(ValueError, match="12 neurons in each round"):
            sat.read_events(model, bad)


def test_wrong_inputs_are_refused(small):
    for variables, clauses in ((0, 3), (3, 0), (127, 3)):
        with pytest.raises(ValueError, match="from 1 to 126 variables"):
            sat.build(variables, clauses)
    assert sat.build(126, 1).vocab == 255
    for bad, message in (
        ([[0]], "from 1 to 6"),
        ([[1, 7]], "from 1 to 6"),
        ([[-7]], "from 1 to 6"),
        ([[1.0]], "whole number"),
        ([[True]], "whole number"),
        ([["1"]], "whole number"),
        ([[1]] * 31, "30 clauses at most"),
    ):
        with pytest.raises(ValueError, match=message):
            sat.solve(small, [bad], LIMIT)
        with pytest.raises(ValueError, match=message):
            sat.model_events(small, bad, 10)
    # The largest formula of the model, and whole numbers of numpy.
    full = [[k] for k in (1, 2, 3, 4, 5, 6)] * 5
    assert sat.solve(small, [full], LIMIT).done[0]
    assert sat.solve(small, [[[np.int64(-1), np.int8(2)]]], LIMIT).done[0]
    # The least number of a small type of numpy has no opposite in this type.
    for variables in (6, 126):
        for least in (np.int8(-128), np.int16(-32768), np.iinfo(np.int64).min):
            with pytest.raises(ValueError, match=f"from 1 to {variables}"):
                sat.literals_of([[least]], variables)
            with pytest.raises(ValueError, match=f"from 1 to {variables}"):
                sat.dpll([[least]], variables)
    assert sat.literals_of([[np.int8(-126), np.int8(126)]], 126) == [(251, 250)]
    # No formula.
    empty = sat.solve(small, [], LIMIT)
    assert empty.values.shape == (0, 6) and empty.rounds.shape == (0,)
    for bad in ((-1, 3), (4, 2)):
        with pytest.raises(ValueError, match="not possible"):
            sat.random_formulas(1, 3, *bad, seed=0)
        with pytest.raises(ValueError, match="not possible"):
            sat.mixed_formulas(1, 3, *bad, seed=0)
    # A clause cannot have 3 different variables of 2.
    with pytest.raises(ValueError, match="not possible"):
        sat.random_formulas(1, 2, 1, 2, seed=0)
    assert sat.random_formulas(2, 3, 0, 0, seed=0) == [[], []]


def test_the_runs_are_in_groups_of_streams_of_similar_lengths(small, monkeypatch):
    # One long stream must not make the table of all streams wide. `solve` runs the streams in
    # groups and gives the results in the order of the formulas.
    lengths = np.array([5, 2, 400, 3, 2, 7, 5])
    groups = sat._groups(lengths, 12)
    assert [group.tolist() for group in groups] == [[1, 4, 3], [0, 6], [5], [2]]
    assert [group.tolist() for group in sat._groups(lengths, 10**6)] == [[1, 4, 3, 0, 6, 5, 2]]
    assert [group.tolist() for group in sat._groups(np.zeros(0, dtype=int), 12)] == [[]]
    formulas = some_formulas(6, 30, 40, seed=61)
    formulas.insert(17, [[1] * 500, [-1, 2]])
    whole = sat.solve(small, formulas, LIMIT)
    tables = []
    run = small.run

    def watched(table, *arguments, **options):
        tables.append(table.shape)
        return run(table, *arguments, **options)

    monkeypatch.setattr(small, "run", watched)
    monkeypatch.setattr(sat, "TABLE_TOKENS", 600)
    parts = sat.solve(small, formulas, LIMIT)
    # Each table has 600 tokens at most, if it has more than one stream.
    assert len(tables) > 10 and tables[-1] == (1, 506)
    assert all(lines * width <= 600 for lines, width in tables[:-1])
    for field in ("values", "complete", "silent", "rounds", "done", "failed", "guesses"):
        assert np.array_equal(getattr(parts, field), getattr(whole, field))
    for field in ("backs", "x_active", "y_active", "max_sigma", "x_peak", "y_peak", "wipes"):
        assert np.array_equal(getattr(parts, field), getattr(whole, field))
    assert whole.done[17] and whole.values[17, :2].tolist() == [True, True]
    for number, formula in enumerate(formulas):
        events = []
        sat.dpll(formula, 6, events)
        assert sat.model_events(small, formula, int(parts.rounds[number])) == events
        assert parts.guesses[number] == sum(kind == "guess" for kind, _ in events)


def test_the_list_of_the_outputs_is_the_record(small):
    # `firings` gives the outputs that are not 0 as a list. It must say what the table of
    # `record` says, also for neurons with many outputs (the list is then too short for the
    # first run) and with the wipe of the test of the memory.
    model = small.model
    watched = np.concatenate([model.groups["decide"], model.groups["undecide"]])
    for formula in (ONE_BACK, NO_SOLUTION, [], [[1, 2, 3], [-1, -2], [4, -5, 6], [-4, 5]]):
        tokens = sat.tokens_of(formula, 6)
        for wipe in (None, model.groups["quiet"]):
            rounds = int(sat.solve(small, [formula], LIMIT, wipe=wipe is not None).rounds[0])
            for neurons in (watched, np.arange(model.count), watched[:0]):
                y, _ = small.record(tokens, rounds, neurons, wipe=wipe)
                lines = small.firings(tokens, rounds, neurons, wipe=wipe)
                where = np.nonzero(y)
                assert lines.dtype == np.int64 and lines.shape == (len(where[0]), 3)
                assert np.array_equal(lines[:, 0], where[0])
                assert np.array_equal(lines[:, 1], where[1])
                assert np.array_equal(lines[:, 2], y[where])
            # All neurons have more outputs than the first list has room for.
            assert len(small.firings(tokens, rounds, np.arange(model.count))) > rounds // 4 + 16
            assert len(small.firings(tokens, 1, watched)) == 0


def test_the_end_of_a_run_must_be_a_valid_answer(small, monkeypatch):
    formulas = [ONE_BACK, NO_SOLUTION, [[]], CHAIN]
    result = sat.solve(small, formulas, LIMIT)
    ends = ["solution", "no solution", "no solution", "solution"]
    assert [sat.end_of(result, number) for number in range(4)] == ends
    assert result.silent.tolist() == [False, True, True, False]
    assert sat.end_of(sat.solve(small, [ONE_BACK], 30), 0) == "no stop"

    def changed(**fields):
        return dataclasses.replace(result, **{k: np.array(v) for k, v in fields.items()})

    # Each wrong state of the end neurons is an error: an answer neuron with `failed`, the
    # two end neurons together, no end neuron, and an answer with no value for a variable.
    wrong = (
        changed(silent=[False, False, True, False]),
        changed(done=[True, True, False, True]),
        changed(failed=[False, False, True, False]),
        changed(failed=[True, True, True, False]),
        changed(complete=[False, True, True, True]),
        changed(done=[False, False, False, True]),
    )
    places = (1, 1, 1, 0, 0, 0)
    for other, place in zip(wrong, places, strict=True):
        assert sat.end_of(other, place) == "error"
        # The comparison does not count such a run as the answer of the program.
        monkeypatch.setattr(sat, "solve", lambda *arguments, other=other, **options: other)
        counts = sat.compare(small, formulas, LIMIT)
        assert counts["same_answer"] == 3 and counts["same_guesses"] == 4
        assert counts["satisfied"] == (1 if place == 0 else 2)
        monkeypatch.undo()
    assert sat.compare(small, formulas, LIMIT)["same_answer"] == 4


def test_the_formulas_of_the_generators():
    formulas = sat.random_formulas(300, 9, 4, 30, seed=5)
    assert formulas == sat.random_formulas(300, 9, 4, 30, seed=5)
    assert formulas != sat.random_formulas(300, 9, 4, 30, seed=6)
    assert {len(formula) for formula in formulas} == set(range(4, 31))
    for formula in formulas:
        for clause in formula:
            assert len(clause) == 3 and len({abs(k) for k in clause}) == 3
            assert all(1 <= abs(k) <= 9 for k in clause)
    signs = [k > 0 for formula in formulas for clause in formula for k in clause]
    assert 0.45 < np.mean(signs) < 0.55
    assert all(len(c) == 2 for f in sat.random_formulas(5, 4, 1, 3, 0, width=2) for c in f)
    # The mixed formulas have clauses of each length from 0 to 4, clauses with a literal two
    # times and clauses with a variable and its opposite.
    mixed = sat.mixed_formulas(400, 5, 0, 12, seed=7)
    assert mixed == sat.mixed_formulas(400, 5, 0, 12, seed=7)
    clauses = [clause for formula in mixed for clause in formula]
    assert {len(clause) for clause in clauses} == {0, 1, 2, 3, 4}
    assert {len(formula) for formula in mixed} == set(range(13))
    assert any(len(set(clause)) < len(clause) for clause in clauses)
    assert any(-k in clause for clause in clauses for k in clause)
    assert all(1 <= abs(k) <= 5 for clause in clauses for k in clause)
    with_empty = sum(any(not clause for clause in formula) for formula in mixed)
    assert 5 < with_empty < 45


def test_the_comparison_with_the_program_counts_the_formulas(
    small, tmp_path, monkeypatch, bounded
):
    formulas = some_formulas(6, 30, 60, seed=81)
    counts = sat.compare(small, formulas, LIMIT)
    solvable = sum(has_solution(formula, 6) for formula in formulas)
    assert counts["formulas"] == counts["stopped"] == 120 and counts["solvable"] == solvable
    assert counts["same_answer"] == counts["same_guesses"] == 120
    assert counts["satisfied"] == solvable and 20 < solvable < 100
    assert counts["rounds_max"] > counts["rounds_mean"] > 20
    assert 0 < counts["y_active"] < counts["x_active"] < 0.5 and counts["max_sigma"] >= 1
    # A limit that ends some runs: only the runs that stop can agree with the program. A run
    # that the limit ended counts with the rounds of the limit.
    short = sat.compare(small, formulas, 60)
    assert 0 < short["stopped"] < 120
    assert short["same_answer"] == short["same_guesses"] == short["stopped"]
    assert short["rounds_max"] == 60 and 5 < short["rounds_mean"] < 60
    assert sat.compare(small, formulas, 1)["rounds_mean"] == 1
    none = sat.compare(small, [], LIMIT)
    assert none["formulas"] == 0 and none["rounds_mean"] == 0 and none["rounds_max"] == 0
    # The script writes the counts of each set.
    monkeypatch.setattr(sat, "REPO_DIR", tmp_path)
    monkeypatch.setattr(sat, "SETS", (("3 literals", 4, 6, 14, 50), ("mixed", 3, 0, 8, 50)))
    monkeypatch.setattr("sys.argv", ["sat", "--formulas", "30"])
    sat.main()
    summary = json.loads((tmp_path / sat.SUMMARY_FILE).read_text())
    assert summary["seed"] == sat.SEED and len(summary["sets"]) == 2
    for part, kind in zip(summary["sets"], ("3 literals", "mixed"), strict=True):
        assert part["kind"] == kind and part["formulas"] == 30
        assert part["same_guesses"] == part["same_answer"] == part["stopped"] == 30
        assert part["neurons"] == sat.build(part["variables"], part["most"]).count
    monkeypatch.setattr("sys.argv", ["sat", "--formulas", "0"])
    with pytest.raises(SystemExit):
        sat.main()


def test_the_texts_of_the_notebook(tmp_path, monkeypatch, bounded):
    from bdh_sudoku.backtracking import maze
    from bdh_sudoku.backtracking import sat_report as report
    from bdh_sudoku.backtracking.circuit import build as build_sudoku

    example = report.EXAMPLE
    fast = FastKernel(sat.build(report.EXAMPLE_VARIABLES, len(example)))
    model = fast.model
    assert report.formula_text(example).splitlines()[2] == "c3: not x2 or not x3 or x4"
    assert report.formula_text([]) == "(no clause)" and report.clause_text([]) == "(no literal)"
    names = [report.token_name(token) for token in (0, 1, 2, 3, 4, 12)]
    assert names == ["BEGIN", "CLOSE", "END", "x1", "not x1", "not x5"]
    size = report.size_text(model)
    assert "**204 neurons**" in size and "5 variables and 6 clauses at most" in size
    assert "gx are whole numbers from -1000 to 1" in size
    assert "gy are whole numbers from -1 to 2" in size
    # Each group of the model has a role. A group of the parts has the name of a part.
    table = report.groups_table(model)
    assert table.count("\n") == len(model.groups) + 1
    assert "| `depth` | 6 | the parts |" in table and "| `tight` | 6 | SAT |" in table
    models = {"SAT": model, "Sudoku": build_sudoku(2), "maze": maze.build(4, 5)}
    shared = report.shared_text(models)
    assert "The SAT model has 39 groups of neurons. 15 groups with 49 neurons" in shared
    assert "`bias`, `start`, `running`, `begin`, `activity`, `quiet`, `push`, `pop`" in shared
    weights = report.weights_text(model)
    assert weights.count("yes") == 2 and "NO" not in weights
    assert "No weight says that one literal is in one clause." in weights
    assert "gy has 0 edges" in weights and "gs has 120 synapses" in weights
    reading = report.reading_table(model, example)
    assert "| 2 | 4 | not x1 | `literal[1]` | `awake` `seen[1]` `clause[0]` | 0 | 0 |" in reading
    assert "| 4 | 1 | CLOSE | `close` | `awake` `clause[0]` `shut[0]` | 2 | 0 |" in reading
    assert "| 22 | 2 | END | `start` | `awake` | 14 | 6 |" in reading
    assert "| 23 | - | - | - | `bias` | 14 | 6 |" in reading
    formula = report.formula_table(model, example)
    assert "| c6 | not x5 or x2 or x4 | x2, x4, not x5 | x2, x4, not x5 |" in formula
    assert "the same numbers: yes" in formula and "of a table is 14" in formula
    # The table shows how many times a literal is in a clause.
    doubled = report.formula_table(model, [[1, 1], [2, -2, 2], []])
    assert "| c1 | x1 or x1 | 2 × x1 | 2 × x1 |" in doubled
    assert "| c2 | x2 or not x2 or x2 | 2 × x2, not x2 | 2 × x2, not x2 |" in doubled
    assert "| c3 | (no literal) | - | - |" in doubled and "of a table is 5" in doubled
    # One search.
    run = report.trace(fast, example)
    assert run["rounds"] == 100 and run["alive"].shape == (100, 10)
    assert set(report.trace(fast, example, names=("quiet",))) == {"rounds", "quiet", "at", "level"}
    text = report.solve_text(fast, example)
    assert "stops after 100 rounds. It makes 3 guesses and takes 1 of them back" in text
    assert "x1 is false, x2 is true, x3 is true, x4 is true, x5 is true" in text
    assert text.endswith("with these values: yes.")
    events = report.events_text(fast, example)
    assert "guess that x1 is true, take the guess for x1 back, guess that x2 is true" in events
    assert "the same list" in events
    words = report.event_words([("error", 7), ("guess", 0)])
    assert words == "AN ERROR IN THE ROUND 7, guess that x1 is true"
    assert report.event_words([]) == "none"
    # The rule: the writes of a step are 5 rounds after the write before.
    writes = np.flatnonzero(run["false"].any(axis=1)) + 1
    assert writes[:3].tolist() == [36, 41, 42]
    push, pop = report.push_table(run), report.pop_table(run)
    assert push.count("\n") == 22 and pop.count("\n") == 22
    rule = "| not x2, not x3, x4 | not x1 | c1:1 c2:1 c4:1 | x2, x3, not x4 | - |"
    assert "| 41 | 0 | 1 | 1 | 0 | 0 | 0 | 1 | 1 | - " + rule in push
    assert "| - | not x1, not x2, not x3, x4 | c1:1 c2:1 c3:2 c4:1 | - | c3 |" in push
    cancel = "| - | - | not x1, not x2, not x3, x4 | not x1, not x2, not x3, x4 |"
    assert "| 51 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 1 " + cancel in pop
    assert "| 54 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | - | x1 | - | - | - | - | c3 |" in pop
    stop = report.stop_text(fast, run, example)
    assert "first output in the round 98" in stop and "in the round 99" in stop
    assert "The round 100 changes nothing" in stop and "the round -1" in stop
    # The texts of a run with no solution, and of a run with no guess.
    text = report.solve_text(fast, NO_SOLUTION)
    assert "It makes 1 guess and takes 1 of them back" in text and "has no solution" in text
    assert "no answer neuron is active" in text
    # A run with an end that is not a valid answer has a text that says so.
    wrong = dataclasses.replace(sat.solve(fast, [NO_SOLUTION]), silent=np.array([False]))
    with monkeypatch.context() as patch:
        patch.setattr(sat, "solve", lambda *arguments, **options: wrong)
        assert report.solve_text(fast, NO_SOLUTION).endswith("IS NOT A VALID ANSWER.")
    run = report.trace(fast, NO_SOLUTION)
    stop = report.stop_text(fast, run, NO_SOLUTION)
    assert f"`failed` has its first output in the round {run['rounds'] - 1}" in stop
    assert "have no output in the run" in stop and f"The round {run['rounds']} changes" in stop
    run = report.trace(fast, [[1], [-1]])
    assert report.push_table(run) == "The run has no guess."
    assert report.pop_table(run) == "The run takes no guess back."
    # The figure.
    figure, caption = report.level_figure(report.trace(fast, example, names=()))
    assert figure.get_label() == "sat_level" and "The level" in caption
    # The memory.
    stack = report.stack_table(fast, example)
    # A number before a literal is the number in its synapse: the rule writes an entry in two
    # rounds, and a guess writes it in one.
    line = "| 1 | x2 | not x1, 3 × not x2, 2 × not x3, 2 × x4 | "
    line += "not x1, 2 × not x2, 2 × not x3, 2 × x4 | not x2 |"
    assert line in stack and "| 0 | - | x1, 2 × not x5 | - | x1, 2 × not x5 |" in stack
    assert "The current level in the synapses is 2" in stack
    assert "did not cancel are: x1, not x2, not x3, not x4, not x5." in stack
    memory = report.memory_text(fast, some_formulas(5, 6, 40, seed=91))
    assert memory.count("yes") == 3 and "NO" not in memory and "80 formulas" in memory
    checks = report.checks_text(fast, [example, NO_SOLUTION])
    assert checks.count("yes") == 2 and "NO" not in checks
    larger = FastKernel(sat.build(8, 40))
    smaller = report.smaller_text(larger, ((3, 12), (8, 40)), count=30, seed=16)
    rows = [[cell.strip() for cell in line.split("|")[1:-1]] for line in smaller.splitlines()[2:]]
    assert [row[:2] for row in rows] == [["3", "6 to 12"], ["8", "20 to 40"]]
    assert all(row[3] == row[5] == "30" for row in rows)
    # The results of the script.
    monkeypatch.setattr(sat, "SETS", (("3 literals", 4, 6, 14, 30), ("mixed", 3, 0, 8, 30)))
    file = tmp_path / "summary.json"
    monkeypatch.setattr("sys.argv", ["sat", "--summary-file", str(file)])
    sat.main()
    summary = json.loads(file.read_text())
    text = report.results_text(summary)
    assert "**60 random formulas**" in text and text.count("**60**") == 2
    assert "stops by itself on 60 formulas" in text
    solvable = sum(part["solvable"] for part in summary["sets"])
    assert f"For the {solvable} formulas with a solution, {solvable} answers" in text
    assert report.results_table(summary).count("\n") == 3
    activity = report.activity_text(summary)
    assert activity.count("\n") == 2 and "the mean of the formulas of a set" in activity
