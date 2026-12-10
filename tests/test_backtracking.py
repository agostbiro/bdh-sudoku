"""Tests of the backtracking model.

The tests compare three forms of the round: with matrices, on lists of edges and in C. They also
compare the model with a normal program that does the same search. The model gets a puzzle only
as tokens: the digit of each cell, one token in each round.
"""

import dataclasses
import json

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku.backtracking import kernel
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.backtracking.fast import FastKernel, reference_checksums, solve
from bdh_sudoku.backtracking.graph import Builder
from bdh_sudoku.backtracking.search import search
from bdh_sudoku.grid import clues_agree, is_valid_solution

# A limit of rounds for the runs of the tests. With it, an error in the model that makes a run
# endless fails a test and does not block it.
LIMIT = 1_000_000

# Puzzles with boxes of 2 by 2 cells. The digits are 1 to 4.
SMALL_EMPTY = "0000000000000000"
SMALL_EASY = "1000003004000002"
SMALL_NO_SOLUTION = "1200000000300040"  # The cell 2 has no candidate.
SMALL_TWO_EQUAL = "1100000000000000"

# A puzzle that needs many guesses (Arto Inkala, 2012).
HARD = "800000000003600000070090200050007000000045700000100030001000068008500010090000400"


def grid(text):
    return np.array([int(character) for character in text], dtype=np.uint8)


@pytest.fixture(scope="module")
def small():
    return FastKernel(build(2))


@pytest.fixture(scope="module")
def normal():
    return FastKernel(build(3))


def small_puzzles(count, seed):
    """Return random puzzles (count, 16) with boxes of 2 by 2 cells. Some have no solution."""
    rng = np.random.default_rng(seed)
    puzzles = np.zeros((count, 16), dtype=np.uint8)
    for puzzle in puzzles:
        cells = rng.choice(16, size=rng.integers(0, 7), replace=False)
        puzzle[cells] = rng.integers(1, 5, size=len(cells))
    return puzzles


def model_events(fast, clues, rounds):
    """Return the guesses of the model and the guesses that it takes back, in their order.

    The form is the form of the list `events` of `search`. A guess is a round in which a
    `decide` neuron fires. The model takes a guess back when an `undecide` neuron fires.
    """
    model = fast.model
    numbers = [model.groups[name].ravel() for name in ("decide", "undecide")]
    y, _ = fast.record(clues, rounds, np.concatenate(numbers))
    events = []
    for _, neuron in zip(*np.nonzero(y), strict=True):
        kind = "guess" if neuron < len(numbers[0]) else "back"
        events.append((kind, *divmod(int(neuron) % len(numbers[0]), (model.vocab - 1))))
    return events


def reference_wiped(model, clues):
    """Run the reference round and set each y to 0 at each rest. Return the rounds and the y.

    This is the rule of the argument `wipe` of `FastKernel.run`: each time `quiet` starts to
    have an output, each y becomes 0, but not two times in a row.
    """
    state = kernel.sparse_start(model, clues)
    quiet = model.groups["quiet"]
    was_active, starts = False, 0
    for rounds in range(1, 20000):
        new = kernel.sparse_step(model, state)
        if kernel.stopped(state, new):
            return rounds, new.y
        is_active = bool(new.y[quiet] > 0)
        if is_active and not was_active:
            starts += 1
            if starts % 2:
                new.y[:] = 0
                is_active = False
        was_active, state = is_active, new
    raise AssertionError("The run did not stop.")


def test_the_encoder_gives_the_clue_neuron_of_a_token(small, normal):
    for fast in (small, normal):
        model = fast.model
        start, clue = model.groups["start"], model.groups["clue"]
        for cell in range(model.places):
            for digit in range(model.vocab):
                # A token with a digit gives the clue neuron of its cell and its digit. The
                # token of the last cell also gives the start neuron. Nothing else is active.
                expected = np.zeros(model.count)
                if digit:
                    expected[clue[cell, digit - 1]] = 1
                if cell == model.places - 1:
                    expected[start] = 1
                assert np.array_equal(kernel.encode(model, digit, cell), expected)


def synapse_places(model):
    """Return the place in sigma of each synapse (value neuron, key neuron)."""
    pairs = zip(model.gs_value.tolist(), model.gs_key.tolist(), strict=True)
    return {pair: place for place, pair in enumerate(pairs)}


def test_the_model_reads_one_token_in_each_round(small, normal):
    for fast, puzzle in ((small, grid(SMALL_EASY)), (normal, grid(HARD))):
        model = fast.model
        bias, start = int(model.groups["bias"]), int(model.groups["start"])
        place = synapse_places(model)
        clue_synapses = [place[(neuron, bias)] for neuron in model.groups["clue"].ravel().tolist()]
        state = kernel.sparse_start(model, puzzle)
        assert not state.y.any() and not state.sigma.any()
        for cell in range(model.places):
            state = kernel.sparse_step(model, state)
            # The gates are closed: no neuron has an output, and only the bias has an input.
            assert not state.y.any()
            assert np.flatnonzero(state.x).tolist() == [bias]
            # The synapses hold the clues of the cells so far, and nothing more. The token of
            # the last cell also writes the synapse of the start neuron.
            expected = np.zeros((model.places, (model.vocab - 1)))
            given = np.flatnonzero(puzzle[: cell + 1])
            expected[given, puzzle[given] - 1] = 1
            assert np.array_equal(state.sigma[clue_synapses], expected.ravel())
            assert state.sigma.sum() == len(given) + (cell == model.places - 1)
        assert state.sigma[place[(start, bias)]] == 1
        # The search starts by itself: the bias has an output in the next round.
        state = kernel.sparse_step(model, state)
        assert np.flatnonzero(state.y).tolist() == [bias]
        # The C kernel: no output during the reading, then the bias.
        y, _ = fast.record(puzzle, model.places + 1, np.arange(model.count))
        assert not y[: model.places].any() and np.flatnonzero(y[-1]).tolist() == [bias]
    # The tokens of the empty grid change nothing before the last one. The run does not end
    # there: a round with a token never ends a run.
    empty = np.zeros((1, 16), dtype=np.uint8)
    assert small.run(empty, LIMIT).rounds[0] > 17
    assert small.run(empty, 17).rounds[0] == -1


def test_the_reading_gives_the_state_of_all_clues_at_once(small):
    # An earlier form of the model got the puzzle as a first y: the start neuron and all clue
    # neurons at the same time. One round wrote them to the synapses. The reading of the tokens
    # gives the same state, `cells` - 1 rounds later. Thus the search is the same.
    model = small.model
    for puzzle in small_puzzles(6, seed=14):
        first = np.zeros(model.count)
        first[model.groups["start"]] = 1
        given = np.flatnonzero(puzzle)
        first[model.groups["clue"][given, puzzle[given] - 1]] = 1
        old = kernel.SparseState(first, np.zeros(len(model.gs_value)))
        old = kernel.sparse_step(model, old)
        new = kernel.sparse_start(model, puzzle)
        for _ in range(model.places):
            new = kernel.sparse_step(model, new)
        assert np.array_equal(old.y, new.y) and np.array_equal(old.sigma, new.sigma)
        assert np.array_equal(old.x, new.x)


def random_model(rng, places=16):
    """Return a small random model that reads `places` tokens. It is not a model for Sudoku.

    With 1 place, the model reads a sequence of any length.
    """
    builder = Builder(5, places)
    count = int(rng.integers(4, 12))
    neurons = builder.neurons("all", count)

    def pairs(share):
        return np.nonzero(rng.random((count, count)) < share)

    targets, sources = pairs(0.3)
    builder.excite(neurons[targets], neurons[sources], rng.integers(-2, 3, len(targets)))
    targets, values = pairs(0.3)
    builder.gate(neurons[targets], neurons[values], rng.integers(-1, 3, len(targets)))
    values, keys = pairs(0.4)
    builder.synapses(neurons[values], neurons[keys])
    builder.embed(rng.integers(0, 3, (5, 3)), rng.integers(-1, 2, (places, 3)))
    positions, targets = np.nonzero(rng.random((3, count)) < 0.3)
    builder.encode(neurons[targets], positions, rng.integers(-1, 3, len(targets)))
    return builder.model(neurons[0])


def test_the_c_kernel_gives_the_numbers_of_the_reference_on_random_graphs():
    # In the model for Sudoku, a token gives an activity only to neurons that are silent at
    # that time. A random model has no such order: a token can go to a neuron with an output,
    # with an activity larger than 1, and each neuron can be a key and a value.
    rng = np.random.default_rng(15)
    with_output = added_to_output = stops = 0
    for _ in range(400):
        model = random_model(rng)
        fast = FastKernel(model)
        tokens = rng.integers(0, 5, 16).astype(np.uint8)
        # The test uses the rounds before a number becomes large: the reference is exact only
        # for small numbers, and the C kernel refuses numbers that do not fit into 64 bits.
        state = kernel.sparse_start(model, tokens)
        outputs, inputs, stop = [], 0, -1
        for number in range(1, 31):
            new = kernel.sparse_step(model, state)
            largest = max(np.abs(part).max(initial=0) for part in (new.x, new.a, new.y, new.sigma))
            if largest > 2**20:
                break
            if kernel.stopped(state, new):
                stop = number
            if number <= 16:
                activity = kernel.encode(model, tokens[number - 1], number - 1)
                added_to_output += bool((activity * state.y).any())
            outputs.append(new.y)
            inputs += int((new.x > 0).sum())
            state = new
            if stop > 0:
                break
        rounds = len(outputs)
        outputs = np.array(outputs)
        sums = fast.checksums(tokens, rounds)
        assert np.array_equal(sums, reference_checksums(fast, tokens, rounds))
        y, _ = fast.record(tokens, rounds, np.arange(model.count))
        assert np.array_equal(y, outputs)
        runs = fast.run(tokens[None], rounds, watch=np.arange(model.count))
        assert runs.rounds[0] == stop
        assert np.array_equal(runs.watched[0], (outputs > 0).sum(axis=0))
        assert runs.y_active[0] == (outputs > 0).sum() and runs.x_active[0] == inputs
        with_output += bool(outputs.any())
        stops += stop > 0
    # The test is not empty: many models have outputs, many runs stop by themselves, and some
    # tokens go to a neuron that has an output.
    assert with_output > 200 and stops > 150 and added_to_output > 200


def test_a_model_with_one_place_reads_sequences_of_any_length():
    # The table `place_emb` of such a model has one line. Each token gets this line, and the
    # runs of one call can have different numbers of tokens.
    rng = np.random.default_rng(18)
    with_output = stops = batches = mixed = 0
    seen = set()
    for number in range(300):
        model = random_model(rng, places=1)
        assert model.places == 1 and model.place(0) == 0 and model.place(7) == 0
        fast = FastKernel(model)
        table = rng.integers(0, 5, (4, 24)).astype(np.uint8)
        lengths = rng.integers(0, 25, 4)
        ends = []
        for line, length in zip(table, lengths, strict=True):
            tokens = line[:length]
            state = kernel.sparse_start(model, tokens)
            outputs, stop = [], -1
            for count in range(1, 41):
                new = kernel.sparse_step(model, state)
                if max(np.abs(part).max(initial=0) for part in (new.x, new.y, new.sigma)) > 2**20:
                    break
                stop = count if kernel.stopped(state, new) else -1
                outputs.append(new.y)
                state = new
                if stop > 0:
                    break
            ends.append(stop)
            rounds = len(outputs)
            if not rounds:
                continue
            outputs = np.array(outputs)
            assert np.array_equal(
                fast.checksums(tokens, rounds), reference_checksums(fast, tokens, rounds)
            )
            y, _ = fast.record(tokens, rounds, np.arange(model.count))
            assert np.array_equal(y, outputs)
            # The line has more tokens than the run reads. The run must not read them.
            runs = fast.run(line[None], rounds, watch=np.arange(model.count), lengths=[length])
            assert runs.rounds[0] == stop
            assert np.array_equal(runs.watched[0], (outputs > 0).sum(axis=0))
            # A run with tokens does not stop before the round after its last token.
            assert stop < 0 or stop > length
            with_output += bool(outputs.any())
            stops += stop > 0
            seen.add(int(length))
            if number < 20:
                matrices = kernel.dense_matrices(model)
                dense_y = torch.zeros(model.count, dtype=torch.float64)
                sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
                for count in range(rounds):
                    token = (tokens[count], 0) if count < length else None
                    _, dense_y, sigma = kernel.dense_step(matrices, dense_y, sigma, token)
                    assert np.array_equal(dense_y.numpy(), outputs[count])
        if min(ends) > 0:
            # All four runs stop by themselves: one call runs them with their lengths. The
            # call gives the runs to its workers in parts of `batch` runs. Each part must get
            # its own lengths, also a part that is not the first one.
            for batch in (64, 3, 1):
                runs = fast.run(table, 100, lengths=lengths, batch=batch)
                assert runs.rounds.tolist() == ends
            batches += 1
            mixed += len(set(ends)) > 1 and len(set(lengths.tolist())) == 4
    # The test is not empty: it has runs of each length from 0 to 24, with outputs and stops,
    # and calls whose runs have different lengths and different ends.
    assert seen == set(range(25)) and with_output > 300 and stops > 300 and batches > 20
    assert mixed > 10


def test_the_lengths_of_the_runs_are_checked():
    rng = np.random.default_rng(19)
    stream = FastKernel(random_model(rng, places=1))
    fixed = FastKernel(random_model(rng))
    table = np.zeros((2, 16), dtype=np.uint8)
    for bad in ([16], [16, 17], [16, -1], [16.0, 16.0], [[16, 16]]):
        with pytest.raises(ValueError, match="length"):
            stream.run(table, 5, lengths=bad)
    assert stream.run(table, 5, lengths=[0, 16]).rounds.shape == (2,)
    # A model with a place for each token needs all tokens.
    with pytest.raises(ValueError, match="16 tokens"):
        fixed.run(table, 5, lengths=[16, 15])
    with pytest.raises(ValueError, match="16 tokens"):
        kernel.sparse_start(fixed.model, np.zeros(15, dtype=np.uint8))
    assert fixed.run(table, 5, lengths=[16, 16]).rounds.shape == (2,)
    # A sequence with no token is a run of a model with one place.
    assert stream.checksums(np.zeros(0, dtype=np.uint8), 3).shape == (3, 3)
    assert len(kernel.sparse_start(stream.model, []).tokens) == 0


def test_a_wipe_before_a_token_gives_the_numbers_of_the_reference():
    # A run with `wipe` sets each y to 0 after some rounds. The token of the next round can go
    # to a neuron that the round changed and that the wipe set to 0. Then the list of changes of
    # the C kernel has three entries for this neuron: of the round, of the wipe and of the token.
    rng = np.random.default_rng(16)
    wipes = wipes_in_reading = three_changes = 0
    for _ in range(400):
        model = random_model(rng)
        fast = FastKernel(model)
        tokens = rng.integers(0, 5, 16).astype(np.uint8)
        # The neuron of the wipe is one with an output in the first rounds of the run with no
        # wipe, if there is one.
        state = kernel.sparse_start(model, tokens)
        early = np.zeros(model.count, dtype=bool)
        for _ in range(12):
            state = kernel.sparse_step(model, state)
            early |= state.y > 0
            if max(state.y.max(), state.sigma.max(initial=0)) > 2**20:
                break
        candidates = np.flatnonzero(early) if early.any() else np.arange(model.count)
        wipe = int(rng.choice(candidates))
        state = kernel.sparse_start(model, tokens)
        counts = np.zeros(model.count, dtype=np.int64)
        rounds = inputs = stop = wiped = starts = 0
        was_active = False
        for number in range(1, 31):
            new = kernel.sparse_step(model, state)
            largest = max(np.abs(part).max(initial=0) for part in (new.x, new.a, new.y, new.sigma))
            if largest > 2**20:
                break
            rounds = number
            counts += new.y > 0
            inputs += int((new.x > 0).sum())
            if kernel.stopped(state, new):
                stop, state = number, new
                break
            # The rule of `wipe`: each time the neuron starts to have an output, each y becomes
            # 0 after the round, but not two times in a row.
            is_active = bool(new.y[wipe] > 0)
            if is_active and not was_active:
                starts += 1
                if starts % 2:
                    if number < 16:
                        wipes_in_reading += 1
                        activity = kernel.encode(model, tokens[number], number)
                        three_changes += bool(((activity > 0) & (new.y != state.y)).any())
                    new.y[:] = 0
                    wiped += 1
                    is_active = False
            was_active, state = is_active, new
        everything = np.arange(model.count)
        runs = fast.run(tokens[None], rounds, watch=everything, read=everything, wipe=wipe)
        assert runs.rounds[0] == (stop or -1) and runs.wipes[0] == wiped
        assert np.array_equal(runs.watched[0], counts)
        assert runs.y_active[0] == counts.sum() and runs.x_active[0] == inputs
        assert np.array_equal(runs.active[0], state.y > 0)
        assert runs.max_sigma[0] == state.sigma.max(initial=0)
        wipes += wiped
    # The test is not empty.
    assert wipes > 200 and wipes_in_reading > 200 and three_changes > 80


def test_the_three_rounds_agree_on_tables_of_narrow_numbers():
    # The tables of this model have 8-bit numbers. The sum of the two embeddings of the token is
    # 100 + 100. With 8 bits it would wrap to -56, and the encoder would give no activity.
    model = tiny_model()
    narrow = dataclasses.replace(
        model,
        token_emb=np.array([[0], [100]], dtype=np.int8),
        place_emb=np.array([[100]], dtype=np.int8),
        encoder=model.encoder.astype(np.int8),
    )
    start = int(model.groups["start"])
    assert kernel.encode(narrow, 1, 0)[start] == 200 and kernel.encode(narrow, 0, 0)[start] == 100
    fast = FastKernel(narrow)
    tokens = TINY_TOKENS[0]
    assert np.array_equal(fast.checksums(tokens, 4), reference_checksums(fast, tokens, 4))
    y, _ = fast.record(tokens, 4, np.arange(model.count))
    matrices = kernel.dense_matrices(narrow)
    state = kernel.sparse_start(narrow, tokens)
    dense_y = torch.as_tensor(state.y)
    sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
    for number in range(4):
        state = kernel.sparse_step(narrow, state)
        token = None if number else (1, 0)
        _, dense_y, sigma = kernel.dense_step(matrices, dense_y, sigma, token)
        assert np.array_equal(y[number], state.y) and np.array_equal(dense_y.numpy(), state.y)
    assert state.sigma.max() == 200 and state.y.max() > 200


def test_builder_adds_the_weights_of_equal_edges():
    builder = Builder(5, 16)
    a = builder.neurons("a", 2)
    b = builder.neurons("b")
    builder.excite(a, b, 2)
    builder.excite(a[0], b, 3)
    builder.excite(a[1], b, -2)
    builder.gate(b, a)
    builder.synapses(a, b)
    builder.synapses(a[0], b)
    model = builder.model(b)
    assert model.count == 3
    assert list(zip(model.gx_target, model.gx_source, model.gx_weight, strict=True)) == [(0, 2, 5)]
    assert list(zip(model.gy_target, model.gy_value, strict=True)) == [(2, 0), (2, 1)]
    assert list(zip(model.gs_value, model.gs_key, strict=True)) == [(0, 2), (1, 2)]
    assert model.drive.tolist() == [0, 0, 1]
    assert model.names().tolist() == ["a[0]", "a[1]", "b"]
    with pytest.raises(ValueError, match="already"):
        builder.neurons("a")
    # A matrix gives edges only for its entries that are not 0.
    builder = Builder(5, 16)
    a, b = builder.neurons("a", 2), builder.neurons("b", 3)
    builder.excite_matrix(a, b, [[0, 2, 0], [-1, 0, 0]])
    assert [len(part) for part in builder._gx[0]] == [2]
    model = builder.model(a[0])
    assert list(zip(model.gx_target, model.gx_source, model.gx_weight, strict=True)) == [
        (0, 3, 2),
        (1, 2, -1),
    ]
    with pytest.raises(ValueError, match="matrix"):
        builder.excite_matrix(a, b, np.ones((3, 2)))
    # Without `embed`, each token has the vector 0 and the encoder has no weight.
    assert model.token_emb.shape == (5, 1) and model.place_emb.shape == (16, 1)
    assert model.encoder.shape == (1, 5) and not model.encoder.any()
    # The encoder adds the weights of equal entries too.
    builder.embed(np.eye(5, 2, dtype=int), np.ones((16, 2), dtype=int))
    builder.encode(a, [[0], [1]])
    builder.encode(a[0], 0, 2)
    assert builder.model(a[0]).encoder.tolist() == [[3, 1, 0, 0, 0], [1, 1, 0, 0, 0]]
    for token_emb, place_emb in (
        (np.zeros((4, 2), dtype=int), np.zeros((16, 2), dtype=int)),
        (np.zeros((5, 2), dtype=int), np.zeros((15, 2), dtype=int)),
        (np.zeros((5, 2), dtype=int), np.zeros((16, 3), dtype=int)),
        (np.zeros((5, 2)), np.zeros((16, 2))),
        (np.zeros((5, 0), dtype=int), np.zeros((16, 0), dtype=int)),
    ):
        with pytest.raises(ValueError, match="embedding|tables"):
            builder.embed(token_emb, place_emb)
    for position in (2, -1):
        wrong = Builder(5, 16)
        wrong.encode(wrong.neurons("a"), position)
        with pytest.raises(ValueError, match="position"):
            wrong.model(0)
    # A neuron that the model has not is an error, for the encoder and for the three graphs. It
    # does not become an other entry.
    wrong = Builder(5, 16)
    wrong.neurons("a", 2)
    wrong.embed(np.zeros((5, 2), dtype=int), np.zeros((16, 2), dtype=int))
    wrong.encode(2, 0)
    with pytest.raises(ValueError, match="position or a neuron"):
        wrong.model(0)
    for add in (Builder.excite, Builder.gate, Builder.synapses):
        for pair in ((2, 0), (0, 2), (-1, 0), (0, -1)):
            wrong = Builder(5, 16)
            wrong.neurons("a", 2)
            add(wrong, *pair)
            with pytest.raises(ValueError, match="neuron that the model has not"):
                wrong.model(0)
    # A weight with a fraction and a number that does not fit into 64 bits are errors. They do
    # not become other numbers.
    wrong = Builder(5, 16)
    wrong.neurons("a", 2)
    for add in (wrong.encode, wrong.excite, wrong.gate):
        with pytest.raises(ValueError, match="whole number"):
            add(0, 0, 0.5)
        with pytest.raises(ValueError, match="64 bits"):
            add(0, 0, np.uint64(2**63))
    large = np.zeros((5, 2), dtype=np.uint64)
    large[1, 0] = 2**64 - 1
    with pytest.raises(ValueError, match="64 bits"):
        wrong.embed(large, np.zeros((16, 2), dtype=int))
    # The sum of the weights of equal entries must fit into 64 bits too.
    for add in (Builder.encode, Builder.excite):
        wrong = Builder(5, 16)
        wrong.neurons("a", 2)
        add(wrong, 0, 0, 2**63 - 1)
        add(wrong, 0, 0, 2**63 - 1)
        with pytest.raises(ValueError, match="sum of the weights"):
            wrong.model(0)
    fine = Builder(5, 16)
    fine.neurons("a", 2)
    for weight in (2**63 - 1, 5, -(2**63) + 1):
        fine.excite(0, 1, weight)
    assert fine.model(0).gx_weight.tolist() == [5]


@pytest.mark.parametrize("puzzle", [SMALL_EMPTY, SMALL_EASY, SMALL_NO_SOLUTION])
def test_the_round_with_matrices_and_the_round_on_edges_agree(small, puzzle):
    model = small.model
    tokens = grid(puzzle)
    matrices = kernel.dense_matrices(model)
    state = kernel.sparse_start(model, tokens)
    y = torch.as_tensor(state.y)
    sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
    # The token of the round with matrices is a pair of tensors here: a digit of 8 bits and a
    # cell. Other tests give it whole numbers of Python.
    digits = torch.as_tensor(tokens)
    assert digits.dtype == torch.uint8
    for rounds in range(1, 2001):
        new = kernel.sparse_step(model, state)
        # The round k reads the token of the cell k - 1.
        token = None
        if rounds <= model.places:
            token = (digits[rounds - 1], torch.tensor(rounds - 1))
        x, y, sigma = kernel.dense_step(matrices, y, sigma, token)
        assert np.array_equal(x.numpy(), new.x)
        assert np.array_equal(y.numpy(), new.y)
        assert np.array_equal(sigma[model.gs_value, model.gs_key].numpy(), new.sigma)
        # The Hebbian rule changes only the synapses of the graph gs.
        assert sigma.sum() == new.sigma.sum()
        if kernel.stopped(state, new):
            break
        state = new
    else:
        raise AssertionError("The run did not stop.")
    assert rounds == small.run(tokens[None], LIMIT).rounds[0]


def test_the_c_kernel_gives_the_numbers_of_the_reference(small, normal):
    puzzles = np.concatenate([small_puzzles(6, seed=1), [grid(SMALL_EMPTY)]])
    for line, rounds in zip(puzzles, small.run(puzzles, LIMIT).rounds, strict=True):
        # The 5 more rounds test that the state does not change after the stop.
        sums = small.checksums(line, rounds + 5)
        assert np.array_equal(sums, reference_checksums(small, line, rounds + 5))
        assert (sums[rounds - 1 :] == sums[rounds - 1]).all()
        # The columns 1 and 2 are y and sigma. The round `rounds` is the first with no change.
        assert (sums[rounds - 2, 1:] == sums[rounds - 1, 1:]).all()
        assert (sums[rounds - 3, 1:] != sums[rounds - 2, 1:]).any()
    line = grid(HARD)
    assert np.array_equal(normal.checksums(line, 500), reference_checksums(normal, line, 500))
    # A checksum can miss a difference. Thus one small run compares each y of each round.
    model = small.model
    state = kernel.sparse_start(model, grid(SMALL_EASY))
    rounds = int(small.run(grid(SMALL_EASY)[None], LIMIT).rounds[0])
    y, counts = small.record(state.tokens, rounds, np.arange(model.count), [model.groups["cand"]])
    for number in range(rounds):
        state = kernel.sparse_step(model, state)
        assert np.array_equal(y[number], state.y)
        assert counts[number, 0] == (state.y[model.groups["cand"]] > 0).sum()


def test_the_checksum_sees_two_outputs_that_change_places(small):
    # With the multipliers 1, 2, 3 and so on, a checksum would not change if two digits change
    # places between two cells: the sum of the numbers of the active neurons stays the same. The
    # multipliers of the checksum are mixed numbers, thus such a change gives a different sum.
    from bdh_sudoku.backtracking.fast import _mix

    mix = _mix(small.model.count)
    assert len(np.unique(mix)) == len(mix)
    cand = small.model.groups["cand"]
    with np.errstate(over="ignore"):
        assert mix[cand[0, 0]] + mix[cand[1, 1]] != mix[cand[0, 1]] + mix[cand[1, 0]]


def test_the_numbers_of_a_run_count_each_round(small):
    # The run of this puzzle stops in the round `rounds`. This round counts too.
    model = small.model
    first = grid(SMALL_EASY)[None]
    done = model.groups["done"]
    runs = small.run(first, LIMIT, watch=[done])
    rounds = int(runs.rounds[0])
    y, counts = small.record(first[0], rounds, [done], [np.arange(model.count)])
    assert runs.watched[0, 0] == (y[:, 0] > 0).sum() > 0
    assert runs.y_active[0] == counts[:, 0].sum()
    assert runs.y_peak[0] == counts[:, 0].max()
    assert runs.x_peak[0] >= runs.y_peak[0] and runs.wipes[0] == 0


def test_the_c_kernel_checks_the_tokens_against_its_own_sizes():
    # The kernel makes the lists of the reading one time, from the tables of the model at that
    # time. C reads a token as an index of these lists. Thus the check of a token uses the
    # sizes of these lists, also if a table of the model is a different one later.
    rng = np.random.default_rng(23)
    model = random_model(rng, places=1)
    fast = FastKernel(model)
    width = model.token_emb.shape[1]
    object.__setattr__(model, "token_emb", np.zeros((300, width), dtype=np.int64))
    object.__setattr__(model, "place_emb", np.zeros((7, width), dtype=np.int64))
    assert (model.vocab, model.places) == (300, 7)
    for bad in (5, 299):
        with pytest.raises(ValueError, match="from 0 to 4"):
            fast.run(np.full((1, 3), bad), 5)
        with pytest.raises(ValueError, match="from 0 to 4"):
            fast.checksums(np.full(3, bad), 2)
        with pytest.raises(ValueError, match="from 0 to 4"):
            fast.record(np.full(3, bad), 2)
    # The kernel still reads a sequence of any length: it was made with one place.
    assert fast.run(np.zeros((2, 3), dtype=np.uint8), 5, lengths=[3, 1]).rounds.shape == (2,)


def test_an_and_with_no_positive_input_gets_its_1_from_the_bias():
    from bdh_sudoku.backtracking.parts import Circuit

    # `all_of` with an empty list `yes`: the target is 1 if no neuron of `no` is 1.
    circuit = Circuit(3, 1)
    block = circuit.g.neurons("block")
    target = circuit.plain("target")
    circuit.all_of(target, [], [block])
    circuit.g.embed(np.eye(3, dtype=np.int64), np.zeros((1, 3), dtype=np.int64))
    circuit.g.encode(circuit.start, 1)
    circuit.g.encode(block, 2)
    model = circuit.model()
    # The token 1 opens the gates in the round 1. The bias has its first output in the round
    # 2, thus the target has its first input in the round 3. The token 2 blocks it there.
    state = kernel.sparse_start(model, [1, 0, 2, 0, 0, 2])
    outputs = []
    for _ in range(8):
        state = kernel.sparse_step(model, state)
        outputs.append(int(state.y[target]))
    assert outputs == [0, 0, 0, 1, 1, 0, 1, 1]


def test_the_c_kernel_gets_its_own_copy_of_the_tokens(small):
    # C uses a token as an index. The caller must not be able to change a token after the check.
    for tokens in (grid(SMALL_EASY)[None], grid(SMALL_EASY)[None].astype(np.int64)):
        checked = small._tokens(tokens, 2)
        assert checked.dtype == np.uint8 and checked.flags.c_contiguous
        assert np.array_equal(checked, tokens) and not np.shares_memory(checked, tokens)


def test_the_c_kernel_refuses_wrong_inputs(small, normal):
    first = grid(SMALL_EASY)[None]
    # A run needs one token for each cell, and a token is a digit of the grid.
    with pytest.raises(ValueError, match="16 tokens"):
        small.run(grid(HARD)[None], LIMIT)
    with pytest.raises(ValueError, match="16 tokens"):
        small.checksums(first, 5)
    with pytest.raises(ValueError, match="16 tokens"):
        small.run(first[0], LIMIT)
    for bad in (np.full(16, 5), np.full(16, -1), np.full(16, 300)):
        with pytest.raises(ValueError, match="number from 0 to 4"):
            small.run(bad[None], LIMIT)
        with pytest.raises(ValueError, match="number from 0 to 4"):
            small.record(bad, 5)
    with pytest.raises(ValueError, match="whole number"):
        small.checksums(np.zeros(16), 5)
    for bad in ([small.model.count], [-1]):
        with pytest.raises(ValueError, match="neuron number"):
            small.run(first, LIMIT, watch=bad)
        with pytest.raises(ValueError, match="neuron number"):
            small.record(first[0], 5, bad)
    with pytest.raises(ValueError, match="limit"):
        small.run(first, 0)
    for bad in (np.full(16, 5), np.full(16, -1), np.zeros(15, dtype=int), np.zeros(16)):
        with pytest.raises(ValueError, match="clue|cells"):
            solve(small, bad, LIMIT)
    with pytest.raises(ValueError, match="number from 0 to 4"):
        kernel.sparse_start(small.model, np.full(16, -1))
    with pytest.raises(ValueError, match="clue"):
        search(np.full(16, -1), 2)
    # A run with no puzzle gives arrays with no line.
    result = solve(small, np.zeros((0, 16), dtype=np.uint8), LIMIT)
    assert result.digits.shape == (0, 16) and result.rounds.shape == (0,)


# The tokens of a run of `tiny_model`: one cell with the digit 1.
TINY_TOKENS = np.ones((1, 1), dtype=np.uint8)


def tiny_model(weight=1, drive=None):
    """Return a model with a bias, a start neuron and one neuron that excites itself.

    The model reads one token. The digit 1 makes the start neuron active.
    """
    builder = Builder(2, 1)
    bias, start, loop = (builder.neurons(name) for name in ("bias", "start", "loop"))
    builder.synapses(start, bias)
    builder.gate([bias, loop], start)
    builder.excite(loop, bias)
    builder.excite(loop, loop, weight)
    builder.embed([[0], [1]], [[0]])
    builder.encode(start, 0)
    model = builder.model(bias)
    if drive is not None:
        model.drive[:] = drive
    return model


def test_the_c_kernel_refuses_a_model_that_it_cannot_run():
    with pytest.raises(ValueError, match="32 bits"):
        FastKernel(tiny_model(weight=2**31))
    for drive in ([-1, 0, 1], [1, 1, 0], [2, 0, 0], [0, 0, 0]):
        with pytest.raises(ValueError, match="constant input"):
            FastKernel(tiny_model(drive=drive))
    # A constant input with a wrong size could give C a bias neuron that is not in the model.
    model = tiny_model()
    for drive in ([0, 0, 0, 1], [1, 0], [[1, 0, 0]]):
        wrong = dataclasses.replace(model, drive=np.array(drive))
        with pytest.raises(ValueError, match="one number for each neuron"):
            FastKernel(wrong)
    # The weights must be whole numbers that fit into 32 bits. A weight with a fraction would
    # lose it in C, and the most negative 64-bit number would become 0.
    edges = len(model.gx_weight)
    for weight in (2.5, -(2**63), -(2**31) - 1, 2**31):
        wrong = dataclasses.replace(model, gx_weight=np.full(edges, weight))
        with pytest.raises(ValueError, match="whole numbers|32 bits"):
            FastKernel(wrong)
    for weight in (-(2**31), 2**31 - 1):
        FastKernel(dataclasses.replace(model, gx_weight=np.full(edges, weight)))
    with pytest.raises(ValueError, match="whole numbers"):
        FastKernel(dataclasses.replace(model, gx_source=model.gx_source.astype(float)))
    # The lists of the C kernel have counters with 32 bits.
    with pytest.raises(ValueError, match="neurons"):
        FastKernel(dataclasses.replace(model, count=2**29))
    # The weights that read the tokens: tables of whole numbers with lines of the same size, for
    # one or more tokens and one or more places.
    for name, table in (
        ("token_emb", np.array([[0.0], [1.0]])),
        ("token_emb", np.array([[0, 0], [1, 0]])),
        ("token_emb", np.zeros((0, 1), dtype=np.int64)),
        ("place_emb", np.zeros((0, 1), dtype=np.int64)),
        ("place_emb", np.array([[0, 0]])),
        ("encoder", np.array([[0, 1]])),
        ("encoder", np.array([[0, 1, 0]]) * 0.5),
        ("encoder", np.array([0, 1, 0])),
    ):
        with pytest.raises(ValueError, match="embeddings|encoder"):
            FastKernel(dataclasses.replace(model, **{name: table}))
    # The activity of a token must fit into 32 bits, and the numbers of the tables must be so
    # small that their sums and products fit into 64 bits.
    for name, table in (
        ("encoder", np.array([[0, 2**31, 0]])),
        ("encoder", np.array([[0, -(2**63), 0]])),
        ("token_emb", np.array([[0], [2**31]])),
    ):
        with pytest.raises(ValueError, match="32 bits|smaller numbers"):
            FastKernel(dataclasses.replace(model, **{name: table}))
    FastKernel(dataclasses.replace(model, encoder=np.array([[0, 2**31 - 1, 0]])))
    # The limit is for the real activities, not for a bound of them: here the largest activity
    # is 2**30, and the product of the largest numbers and of the size of the vector is 2**31.
    wide = dataclasses.replace(
        model,
        token_emb=np.array([[0, 0], [1, 0]]),
        place_emb=np.array([[0, 0]]),
        encoder=np.array([[0, 2**30, 0], [0, 0, 0]]),
    )
    y, _ = FastKernel(wide).record(TINY_TOKENS[0], 2, model.groups["bias"].ravel())
    assert y[:, 0].tolist() == [0, 2**30]


def test_the_c_kernel_reports_an_overflow():
    # The output of the neuron `loop` is 1 and two times its last output. After 63 rounds, it
    # does not fit into 64 bits.
    model = tiny_model(weight=2)
    fast = FastKernel(model)
    loop = model.groups["loop"]
    y, _ = fast.record(TINY_TOKENS[0], 20, [loop])
    assert y[-1, 0] == 2**18 - 1
    with pytest.raises(OverflowError):
        fast.run(TINY_TOKENS, 200)
    with pytest.raises(OverflowError):
        fast.checksums(TINY_TOKENS[0], 200)
    # With the digit 0, the start neuron stays silent. Each gate stays closed and the run ends
    # in the first round after the token.
    runs = fast.run(np.zeros((1, 1), dtype=np.uint8))
    assert runs.rounds[0] == 2 and runs.y_active[0] == 0 and runs.max_sigma[0] == 0


def test_the_model_does_the_search_of_the_program(small, normal):
    for fast, order, puzzles in (
        (small, 2, small_puzzles(200, seed=2)),
        (normal, 3, random_clues(random_solutions(12, seed=3), seed=4, smallest=20, largest=28)),
        (normal, 3, np.stack([grid(HARD), np.zeros(81, dtype=np.uint8)])),
    ):
        result = solve(fast, puzzles, LIMIT)
        assert (result.rounds > 0).all()
        for number, puzzle in enumerate(puzzles):
            events = []
            solution, pushes, pops = search(puzzle, order, events)
            assert (result.pushes[number], result.pops[number]) == (pushes, pops)
            # The model guesses the same digits in the same cells, in the same order.
            assert model_events(fast, puzzle, int(result.rounds[number])) == events
            assert result.done[number] == (solution is not None)
            assert result.failed[number] == (solution is None)
            expected = np.zeros_like(puzzle) if solution is None else solution
            assert np.array_equal(result.digits[number], expected)
    # The last group has a puzzle with many guesses.
    assert result.pops[0] > 50


def test_the_synapses_alone_hold_the_state_of_the_search(small, normal):
    # With `wipe`, the run sets the y of all neurons to 0 at each rest of the search. Then only
    # the synapses are left. The model goes on and gives the same result.
    hard = grid(HARD)
    no_solution = hard.copy()
    no_solution[1] = 2
    for fast, puzzles in (
        (small, small_puzzles(200, seed=12)),
        (normal, np.stack([hard, no_solution, np.zeros(81, dtype=np.uint8)])),
    ):
        plain = solve(fast, puzzles, LIMIT)
        wiped = solve(fast, puzzles, LIMIT, wipe=True)
        assert (wiped.rounds > 0).all() and (plain.wipes == 0).all()
        for name in ("digits", "done", "failed", "pushes", "pops"):
            assert np.array_equal(getattr(plain, name), getattr(wiped, name))
        # There is one rest before each guess, before each guess taken back and at the end.
        assert np.array_equal(wiped.wipes, plain.pushes + plain.pops + 1)
        assert (wiped.rounds > plain.rounds).all()
    assert plain.pops[0] > 50 and plain.failed[1]
    # The C kernel sets the y to 0 in the same way as the reference round.
    for puzzle in small_puzzles(5, seed=13):
        rounds, y = reference_wiped(small.model, puzzle)
        result = solve(small, puzzle, LIMIT, wipe=True)
        assert result.rounds[0] == rounds
        assert np.array_equal(result.digits[0], kernel.decode(small.model, y))


def test_each_answer_is_a_valid_solution_with_the_clues(normal):
    clues = random_clues(random_solutions(40, seed=5), seed=6, smallest=17, largest=40)
    result = solve(normal, clues, LIMIT)
    assert result.done.all() and not result.failed.any()
    assert is_valid_solution(result.digits).all()
    assert clues_agree(clues, result.digits).all()


def test_a_puzzle_with_no_solution_gives_no_answer(small, normal):
    result = solve(small, np.stack([grid(SMALL_NO_SOLUTION), grid(SMALL_TWO_EQUAL)]), LIMIT)
    assert result.failed.all() and not result.done.any()
    assert (result.digits == 0).all()
    assert (result.rounds > 0).all()
    # This puzzle has one solution, with the digit 1 in the cell 1. The digit 2 has no direct
    # conflict there. Thus the conflict shows only after some guesses.
    clues = grid(HARD)
    assert search(clues)[0][1] == 1
    clues[1] = 2
    solution, pushes, pops = search(clues)
    assert solution is None and pushes == pops > 0
    result = solve(normal, clues, LIMIT)
    assert result.failed.all() and (result.digits == 0).all()
    assert (result.pushes[0], result.pops[0]) == (pushes, pops)


def test_the_answer_neurons_are_silent_until_the_model_stops(small):
    model = small.model
    state = kernel.sparse_start(model, grid(SMALL_EMPTY))
    answers = []
    for _ in range(2000):
        new = kernel.sparse_step(model, state)
        same = kernel.stopped(state, new)
        state = new
        if same:
            break
        answers.append(int((state.y[model.groups["answer"]] > 0).sum()))
    else:
        raise AssertionError("The run did not stop.")
    # The answer shows only in the last rounds, when the search is at rest with a full grid.
    assert answers[-1] == 16
    silent = sum(answer == 0 for answer in answers)
    assert silent > 50 and answers[silent:] == [16] * (len(answers) - silent)
    assert is_small_solution(kernel.decode(model, state.y))


def is_small_solution(digits):
    from bdh_sudoku.backtracking.circuit import units

    return all(sorted(digits[unit]) == [1, 2, 3, 4] for unit in units(2))


def test_a_run_that_the_limit_ends_is_not_solved(normal):
    from bdh_sudoku.backtracking.evaluate import evaluate

    result = solve(normal, grid(HARD), 2000)
    assert result.rounds[0] == -1
    assert not result.done[0] and not result.failed[0]
    assert (result.digits == 0).all()
    # With no limit, the run goes on until a round changes nothing.
    full = solve(normal, grid(HARD))
    stop = int(full.rounds[0])
    assert stop > 2000 and full.done[0]
    # One round before the stop, the answer is there already. But the run did not stop, thus
    # the puzzle does not count as solved.
    early = solve(normal, grid(HARD), stop - 1)
    assert early.rounds[0] == -1 and np.array_equal(early.digits, full.digits)
    for limit, correct in ((stop - 1, False), (stop, True)):
        arrays = evaluate(normal, grid(HARD)[None], full.digits, limit, report=lambda _: None)
        assert arrays["correct"].tolist() == [correct]


def test_the_model_has_the_properties_of_the_family(normal):
    model = normal.model
    # The weights of the round are whole numbers on edges between two neurons.
    for weights in (model.gx_weight, model.gy_weight):
        assert weights.dtype == np.int64 and (weights != 0).all()
    assert len(np.unique(model.gs_value * model.count + model.gs_key)) == len(model.gs_value)
    assert model.drive.sum() == 1
    # The weights that read the puzzle are whole numbers too.
    for table in (model.token_emb, model.place_emb, model.encoder):
        assert table.dtype == np.int64
    assert model.token_emb.shape == (10, 28) and model.place_emb.shape == (81, 28)
    assert model.encoder.shape == (28, model.count)
    # The encoder writes only to the clue neurons and to the start neuron.
    targets = np.flatnonzero(model.encoder.any(axis=0))
    readers = np.concatenate([[model.groups["start"]], model.groups["clue"].ravel()])
    assert np.array_equal(targets, np.sort(readers))
    # No edge of gx starts at one of them. Thus a token gives no input x to a neuron: while the
    # model reads, only the bias neuron has an input.
    assert not np.isin(model.gx_source, readers).any()
    # The activations are sparse.
    clues = random_clues(random_solutions(8, seed=8), seed=9, smallest=20, largest=30)
    result = solve(normal, clues, LIMIT)
    assert result.x_active.max() < 0.15
    assert result.y_active.max() < 0.08
    # The largest shares in one round.
    assert result.x_active.max() < result.x_peak.max() < 0.3
    assert result.y_active.max() < result.y_peak.max() < 0.15


def test_the_summary_and_the_report_of_a_run(small, normal, tmp_path):
    from bdh_sudoku.backtracking import report
    from bdh_sudoku.backtracking.evaluate import evaluate, load_run, save_run, summarize

    clues = random_clues(random_solutions(6, seed=10), seed=11, smallest=30, largest=40)
    clues[0] = grid(HARD)
    # A made-up puzzle can have more than one solution. The file has the one of the search.
    solutions = np.stack([search(puzzle)[0] for puzzle in clues])
    solutions[1, 0] = solutions[1, 0] % 9 + 1  # A wrong solution in the file.
    messages = []
    arrays = evaluate(normal, clues, solutions, rounds=4000, part=4, report=messages.append)
    assert len(messages) == 2 and messages[-1].startswith("6 puzzles, 2 not solved")
    assert set(arrays) >= {"correct", "rounds", "pushes", "pops", "done", "failed"}
    # The hard puzzle does not stop in 4,000 rounds. The puzzle 1 has a different solution.
    assert arrays["correct"].tolist() == [False, False, True, True, True, True]
    assert arrays["rounds"][0] == -1 and (arrays["rounds"][1:] > 0).all()
    sources = np.array([0, 0, 1, 1, 1, 1])
    summary = summarize(normal.model, arrays, sources, ["a", "b"], 4000)
    assert summary == json.loads(json.dumps(summary))
    assert summary["all"]["puzzles"] == 6 and summary["all"]["solved"] == 4
    assert summary["all"]["no_stop"] == 1
    assert summary["sources"]["a"]["solved"] == 0 and summary["sources"]["b"]["solved"] == 4
    assert summary["model"]["neurons"] == normal.model.count
    assert sum(summary["rounds_histogram"]["counts"]) == 5
    summary["seconds"] = 60
    assert "solves 4 of 6 puzzles (66.6667%)" in report.results_text(summary)
    assert report.results_table(summary).count("\n") == 4
    assert "`cand`" in report.groups_table(normal.model)
    assert report.rounds_figure(summary)[0].get_label() == "backtracking_rounds"
    assert "% of the neurons have x > 0" in report.activity_text(summary)
    # The shares of the rounds after the reading are larger than the shares of all rounds: in
    # the 81 rounds of the reading, only the bias neuron has an input.
    assert "In the rounds after the reading" in report.activity_text(summary)
    assert summary["reading_rounds"] == 81
    assert "have the 81 rounds of the reading" in report.activity_text(summary)
    # The run file has the arrays and three facts about the run. The name of the file stays as
    # it is, also with no ".npz" at its end. The summary of the loaded run is the same.
    facts = {"rounds_limit": 4000, "seconds": 60, "reading_rounds": 81}
    for name in ("run.npz", "folder/run"):
        save_run(tmp_path / name, arrays, facts)
        loaded, loaded_facts = load_run(tmp_path / name)
        assert loaded_facts == facts and set(loaded) == set(arrays)
        again = summarize(normal.model, loaded, sources, ["a", "b"], loaded_facts["rounds_limit"])
        assert again | {"seconds": 60} == summary
    assert sorted(path.name for path in tmp_path.iterdir()) == ["folder", "run.npz"]
    # A run file with no facts is from before the token input: its runs have no rounds of
    # reading. The summary of such a file would be wrong, thus it is an error.
    np.savez_compressed(tmp_path / "old.npz", **arrays)
    with pytest.raises(ValueError, match="Run the model again"):
        load_run(tmp_path / "old.npz")
    # The summary of the small model names its own number of rounds of reading.
    puzzles = small_puzzles(4, seed=12)
    answers = solve(small, puzzles).digits
    small_arrays = evaluate(small, puzzles, answers, rounds=LIMIT, report=messages.append)
    small_summary = summarize(small.model, small_arrays, np.zeros(4, dtype=int), ["a"], LIMIT)
    assert small_summary["reading_rounds"] == 16 and small_summary["all"]["no_stop"] == 0
    assert "have the 16 rounds of the reading" in report.activity_text(small_summary)
    for name in ("x_active", "y_active"):
        assert summary[name + "_search"]["mean"] > summary[name]["mean"]
    stopped = arrays["rounds"] > 0
    y_sum = arrays["y_active"][stopped] * arrays["rounds"][stopped]
    expected = (y_sum / (arrays["rounds"][stopped] - 81)).max()
    assert summary["y_active_search"]["quantiles"]["1.0"] >= expected > 0
    # A source with no puzzle is not in the summary.
    summary = summarize(normal.model, arrays, sources, ["a", "b", "c"], 4000)
    assert list(summary["sources"]) == ["a", "b"]
    # If no run of a set stops before the limit, the set has no numbers of rounds.
    arrays = evaluate(normal, clues[:1], solutions[:1], rounds=4000, report=messages.append)
    summary = summarize(normal.model, arrays, sources[:1], ["a", "b"], 4000)
    assert summary["all"]["no_stop"] == 1 and summary["all"]["rounds"] is None
    assert summary["all"]["no_guess"] == 0 and sum(summary["rounds_histogram"]["counts"]) == 0
    summary["seconds"] = 60
    assert "1 runs did not stop" in report.results_text(summary)
    assert report.results_table(summary).splitlines()[-1].endswith("| - | - | - | - | - |")
    # A long run is in the histogram too.
    arrays = {name: values.copy() for name, values in arrays.items()}
    arrays["rounds"][0] = 30_000_000
    histogram = summarize(normal.model, arrays, sources[:1], ["a"], 10**8)["rounds_histogram"]
    assert sum(histogram["counts"]) == 1 and histogram["edges"][-1] >= 30_000_000
    # A run with no puzzle has a summary too.
    arrays = evaluate(normal, clues[:0], solutions[:0], rounds=4000, report=messages.append)
    summary = summarize(normal.model, arrays, sources[:0], ["a"], 4000)
    assert summary["all"]["puzzles"] == 0 and summary["sources"] == {}


def test_the_texts_of_the_notebook(small, normal):
    from bdh_sudoku.backtracking import report

    # The example of the memory: `write` fires in round 5 and `read` is active in rounds 7 to 11.
    lines = report.memory_demo().splitlines()[2:]
    table = np.array([[int(cell) for cell in line.strip("| ").split(" | ")] for line in lines])
    assert np.flatnonzero(table[:, 1]).tolist() == [4]
    assert np.flatnonzero(table[:, 2]).tolist() == [9]
    assert np.flatnonzero(table[:, 3]).tolist() == [6, 7, 8, 9, 10]
    assert table[-1, 4:].tolist() == [1, 1]
    easy = report.grid(report.EASY)
    run = report.trace(normal, easy)
    assert run["rounds"] == len(run["level"]) and (run["push"] == 0).all()
    assert run["answer"][-1] == 81 and run["cand"][-1] == 81
    assert "It makes 0 guesses" in report.search_text(normal, easy)
    assert "The vector of a token has 28 numbers" in report.size_text(normal.model)
    # The table of the reading: the first token of the hard puzzle is the digit 8 in the cell
    # (1, 1). The start neuron comes with the token of the last cell, and the bias follows.
    lines = report.reading_table(normal.model, grid(HARD)).splitlines()[2:]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    assert rows[0] == ["1", "1, 1", "8", "`clue[0,7]`", "1", "0", "0", "0"]
    assert rows[1][2:5] == ["0", "-", "1"] and rows[14][0] == "..."
    by_round = {row[0]: row for row in rows}
    assert by_round["81"] == ["81", "9, 9", "0", "`start`", "21", "1", "0", "0"]
    assert by_round["82"] == ["82", "-", "-", "-", "21", "1", "1", "1"]
    assert report.stop_text(normal, run, easy).endswith("**yes**.")
    # A puzzle can be a line of 81 digits, a grid of 9 by 9 digits or a batch with one line.
    for form in (easy.reshape(9, 9), easy[None]):
        assert report.trace(normal, form)["rounds"] == run["rounds"]
        assert report.stop_text(normal, run, form) == report.stop_text(normal, run, easy)
    hard = report.trace(normal, grid(HARD))
    assert "`push[2]`" in report.push_table(hard) and "`pop[3]`" in report.pop_table(hard)
    assert report.search_figure(hard)[0].get_label() == "backtracking_search"
    no_solution = grid(HARD)
    no_solution[1] = 2
    text = report.checks_text(small, normal, np.stack([easy, no_solution]), rounds=50)
    assert text.count("**yes**") == 3 and "**no**" not in text
    # The texts for a puzzle with no solution.
    assert "`failed` is active" in report.search_text(normal, no_solution)
    text = report.stop_text(normal, report.trace(normal, no_solution), no_solution)
    assert "`failed`" in text and "silent in each round" in text and text.endswith("**yes**.")
    text = report.resume_text(normal, easy)
    assert "to 0 at each rest: 1 times" in text and text.endswith("**yes**.")
    # A trace is not for a very long run.
    with pytest.raises(ValueError, match="trace"):
        report.trace(normal, report.grid(report.LONG))
