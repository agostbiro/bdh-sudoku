"""Tests of the model for three tasks.

The tests compare the model with the three normal programs of the folder (`search.search`,
`maze.escape` and `sat.dpll`) and with the models for one task. The model gets a problem only as
a text, one character in each round.
"""

import dataclasses
import hashlib
import itertools
import json
import types

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions
from test_choice import small_puzzles
from test_relayed import made_up_rule, plain_events

from bdh_sudoku.backtracking import circuit, kernel, maze, relayed, sat, shared
from bdh_sudoku.backtracking.fast import FastKernel, reference_checksums
from bdh_sudoku.backtracking.fast import solve as solve_alone
from bdh_sudoku.backtracking.search import search

# A limit of rounds for the runs of the tests. With it, an error in the model that makes a run
# endless fails a test and does not block it.
LIMIT = 5_000_000

# One problem of each task, and its text.
SUDOKU = "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
SUDOKU_TEXT = (
    "5 3 . . 7 . . . . 6 . . 1 9 5 . . . . 9 8 . . . . 6 . 8 . . . 6 . . . 3 4 . . 8 . 3 . . 1 "
    "7 . . . 2 . . . 6 . 6 . . . . 2 8 . . . . 4 1 9 . . 5 . . . . 8 . . 7 9"
)
HARD = "800000000003600000070090200050007000000045700000100030001000068008500010090000400"
MAZE = """
.#...
.#.#.
S..#G
.#.#.
"""
MAZE_TEXT = ". # . . . . # . # . S . . # G . # . # ."
FORMULA = [[-1, 2], [-1, 3], [-2, -3, 4], [-4, -1], [1, 5], [-5, 2, 4]]
FORMULA_TEXT = (
    "BEGIN not-x1 x2 CLOSE not-x1 x3 CLOSE not-x2 not-x3 x4 CLOSE not-x4 not-x1 CLOSE x1 x5 "
    "CLOSE not-x5 x2 x4 CLOSE END"
)
# Each of the four assignments of the variables 1 and 2 breaks one clause.
NO_SOLUTION = [[1, 2], [1, -2], [-1, 2], [-1, -2]]

# The fingerprints of the weights of the models for one task, from before these models gave
# their rules to the model for three tasks (see `fingerprint`).
WEIGHTS = {
    "sudoku 2": "5945d74ce144f6520dfbfce21f2a198eff4a70804abf1df8a2bb6fc0505a2223",
    "sudoku 3": "cbfc02c7fd78e71aa3938684da490fe6f9912efccab5e75e6d4e6a9fc2fc33b3",
    "maze 4 5": "cdb67ca827e877afa2fb06347816ece489eb3b2c19519fd1f81117b458349ee0",
    "maze 8 8": "9229dc3e56e23b7e289dde26c72706a2bccc9540e4a595e5dc1300c1f04d2026",
    "sat 5 6": "07a09a06c9e58051ae6f444303c20bc2783f2f0a560d1f3d3cdb26b29d44b721",
    "sat 20 110": "fdbbb55d8eefe6329ac53e5a7f114e39d9991cb182a4d5f349353033971d2379",
}


@pytest.fixture(autouse=True)
def bounded(monkeypatch):
    """Give each run of the kernel with no limit the limit of the tests.

    The functions of the report and the script run the model with no limit, also on texts with
    an error. With this, an endless run in one of them fails its test and does not block it.
    """
    run = FastKernel.run

    def limited(self, tokens, max_rounds=None, *arguments, **keywords):
        limit = LIMIT if max_rounds is None else max_rounds
        result = run(self, tokens, limit, *arguments, **keywords)
        assert max_rounds is not None or (result.rounds > 0).all(), "A run does not stop."
        return result

    monkeypatch.setattr(FastKernel, "run", limited)


@pytest.fixture(scope="module")
def small():
    """A model for a Sudoku, the mazes of 4 rows and 5 columns, and small formulas."""
    return FastKernel(shared.build(4, 5, 5, 6))


@pytest.fixture(scope="module")
def tiny():
    """A model with few neurons: a Sudoku of 16 cells, a maze of 4 cells and 3 variables."""
    return FastKernel(shared.build(2, 2, 3, 4, order=2))


# Formulas for the test of the reading, for a model with 12 and with 50 variables. Those for 50
# variables have numbers of two digits with each first digit from 1 to 5, and the number 50.
WORDS = {
    12: (
        [[1, -2, 3], [-1], [], [4, 4, -5], [6, -6]],
        [[10, -11, 12], [-10, 1, 11], [-12], [2, -1, 10, 9]],
        [[], [2]],
        [],
    ),
    50: (
        [[20, -35, 50], [-20, 10, 49, -50], [31, -42, 7], [-9, 19, -29, 39]],
        [[50], [-50, 5], [], [45, -44, 43, -1], [11, -22, 33], [2, -3, 30, -40]],
    ),
}


@pytest.fixture(scope="module")
def alone():
    """The model for Sudoku alone."""
    return FastKernel(circuit.build())


def grid(text):
    return np.array([int(letter) for letter in text], dtype=np.uint8)


def fingerprint(model):
    """Return a checksum of the neurons, the groups and all weights of a model."""
    sha = hashlib.sha256()
    sha.update(str(model.count).encode())
    for name, numbers in model.groups.items():
        sha.update(name.encode())
        sha.update(np.asarray(numbers.shape, dtype=np.int64).tobytes())
        sha.update(np.ascontiguousarray(numbers, dtype=np.int64).tobytes())
    for field in dataclasses.fields(model):
        if field.name in ("count", "groups"):
            continue
        array = np.ascontiguousarray(getattr(model, field.name), dtype=np.int64)
        sha.update(field.name.encode())
        sha.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        sha.update(array.tobytes())
    return sha.hexdigest()


def synapse_places(model):
    """Return the place in sigma of each synapse (value neuron, key neuron)."""
    pairs = zip(model.gs_value.tolist(), model.gs_key.tolist(), strict=True)
    return {pair: place for place, pair in enumerate(pairs)}


def facts(state, place, values, key):
    """Return the synapses of some value neurons on one key."""
    numbers = [place[(int(value), int(key))] for value in np.ravel(values)]
    return state.sigma[np.array(numbers)].reshape(np.shape(values))


def states(model, text, rounds):
    """Return the state of the reference kernel after each of the first rounds of a text."""
    state = kernel.sparse_start(model, shared.tokens_of(text))
    result = []
    for _ in range(rounds):
        state = kernel.sparse_step(model, state)
        result.append(state)
    return result


def active(state):
    return set(np.flatnonzero(state.y).tolist())


def some_puzzles(count, seed):
    """Return puzzles with random clues, and for each one the solution of the program."""
    clues = random_clues(random_solutions(count, seed), seed + 1, smallest=24, largest=40)
    return clues, np.stack([search(line)[0] for line in clues])


def task_neurons(model):
    """Return the neurons of each task, and the neurons that read each kind of text."""
    sets = {name: [] for name in shared.TASKS}
    for name, numbers in model.groups.items():
        if "." in name:
            sets[name.split(".")[0]].append(numbers.ravel())
    sets = {name: np.concatenate(parts) for name, parts in sets.items()}
    names = ("cell", "step", "end", "early")
    sets["grid"] = np.concatenate([model.groups[name].ravel() for name in names])
    return sets


def test_the_models_for_one_task_keep_their_weights():
    models = {
        "sudoku 2": circuit.build(2),
        "sudoku 3": circuit.build(3),
        "maze 4 5": maze.build(4, 5),
        "maze 8 8": maze.build(8, 8),
        "sat 5 6": sat.build(5, 6),
        "sat 20 110": sat.build(20, 110),
    }
    assert {name: fingerprint(model) for name, model in models.items()} == WEIGHTS


def test_a_text_has_one_token_for_each_character(small):
    assert shared.sudoku_text(grid(SUDOKU)) == SUDOKU_TEXT
    assert shared.maze_text(maze.parse(MAZE)) == MAZE_TEXT
    assert shared.formula_text(FORMULA) == FORMULA_TEXT
    assert shared.formula_text([]) == "BEGIN END"
    assert shared.formula_text([[], [-12]]) == "BEGIN CLOSE not-x12 CLOSE END"
    tokens = shared.tokens_of("5 . #SG x")
    assert tokens.dtype == np.uint8 and tokens.tolist() == [53, 32, 46, 32, 35, 83, 71, 32, 120]
    with pytest.raises(UnicodeEncodeError):
        shared.tokens_of("é")
    # A token is the code of a character, and it has no place.
    model = small.model
    groups = model.groups
    assert model.vocab == 128 and model.places == 1
    assert np.array_equal(model.token_emb, np.eye(128)) and not model.place_emb.any()
    # The encoder gives each character its neurons. A letter that is in no word of a text
    # has only `tick`.
    char = dict(zip(shared.CHARS, groups["char"].tolist(), strict=True))
    assert len(char) == len(shared.CHARS) == 27
    for code in range(128):
        expected = {int(groups["tick"])}
        if chr(code) in char:
            expected.add(char[chr(code)])
        if chr(code) in shared.SYMBOLS:
            expected.add(int(groups["symbol"]))
        if chr(code) == "S":
            expected.add(int(groups["mark"]))
        activity = kernel.encode(model, code, 0)
        assert set(np.flatnonzero(activity).tolist()) == expected and activity.max() == 1
    assert len(kernel.encode(model, ord("G"), 0).nonzero()[0]) == 3
    assert len(kernel.encode(model, ord("I"), 0).nonzero()[0]) == 1


@pytest.mark.parametrize("task", ["sudoku", "maze"])
def test_the_model_counts_the_cells_of_a_grid(small, task):
    model = small.model
    groups = model.groups
    place = synapse_places(model)
    bias, awake, gone = (int(groups[name]) for name in ("bias", "awake", "gone"))
    cell, step = groups["cell"], groups["step"]
    if task == "sudoku":
        text, clues = SUDOKU_TEXT, grid(SUDOKU)
        clue = groups["sudoku.clue"]
        kinds = [{int(clue[c, d - 1])} if d else set() for c, d in enumerate(clues)]
    else:
        text, tokens = MAZE_TEXT, maze.parse(MAZE).ravel()
        names = (None, "maze.wall", "maze.origin", "maze.goal")
        kinds = [{int(groups[names[t]][c])} if t else set() for c, t in enumerate(tokens)]
    count = len(kinds)
    length = 2 * count - 1
    assert len(text) == length
    run = states(model, text, length + 6)
    # No neuron has an output in the round 0. The symbol of the cell 0 is in a synapse.
    assert not run[0].y.any() and run[0].sigma.sum() == 1 + (text[0] == "S")
    # The rounds 1 and 2 read the cells 0 and 1 with the synapses of the first two characters.
    assert active(run[1]) == {int(step[0]), int(cell[1])} | kinds[0]
    assert active(run[2]) == {int(step[1])} | kinds[1]
    # From the round 3 on: a symbol in each second round, and a space between two symbols.
    for number in range(2, count):
        assert active(run[2 * number - 1]) == {awake, int(cell[number])}
        assert active(run[2 * number]) == {awake, int(step[number])} | kinds[number]
    for state in run[1 : length + 1]:
        assert set(np.unique(state.y)) <= {0, 1}
    # The first round after the text: the count is at the end of the grid of this task.
    ends = dict(zip(("sudoku", "maze"), groups["end"].tolist(), strict=True))
    after = {int(cell[count])} if count < len(cell) else set()
    assert active(run[length]) == {gone, ends[task]} | after
    # Then the start neuron of the task fires, one time. Its synapse opens the gate of the bias
    # neuron two rounds later, and `on` copies the bias.
    start = int(groups[f"{task}.start"])
    assert active(run[length + 1]) == {start} and not run[length + 2].y.any()
    assert active(run[length + 3]) == {bias}
    assert active(run[length + 4]) >= {bias, int(groups["on"]), int(groups[f"{task}.on"])}
    others = [int(groups[f"{name}.start"]) for name in shared.TASKS if name != task]
    last = run[length + 4]
    assert last.sigma[place[(start, bias)]] == 1
    assert not any(last.sigma[place[(other, bias)]] for other in others)
    # The facts of the grid are in the synapses, as in the model for one task.
    if task == "sudoku":
        expected = np.zeros((81, 9))
        expected[np.flatnonzero(clues), clues[clues > 0] - 1] = 1
        assert np.array_equal(facts(last, place, groups["sudoku.clue"], bias), expected)
        assert not facts(last, place, groups["maze.wall"], bias).any()
    else:
        for kind, name in enumerate(names[1:], 1):
            assert np.array_equal(facts(last, place, groups[name], bias), tokens == kind)
        assert not facts(last, place, groups["sudoku.clue"], bias).any()
    assert last.sigma[place[(int(groups["mark"]), bias)]] == (task == "maze")


@pytest.mark.parametrize("variables", [12, 50])
def test_the_model_reads_the_words_of_a_formula(variables):
    wide = FastKernel(shared.build(1, 3, variables, 8, order=2))
    model = wide.model
    groups = model.groups
    place = synapse_places(model)
    bias = int(groups["bias"])
    seen, shut = groups["sat.seen"], groups["sat.shut"]
    for formula in WORDS[variables]:
        text = shared.formula_text(formula)
        clauses = sat.literals_of(formula, variables)
        # `seen` fires in the round of the space after a literal, and `shut` in the round of
        # the space after the word CLOSE.
        expected, number, round_ = [], 0, 0
        for word in text.split(" "):
            round_ += len(word)
            if word == "CLOSE":
                expected.append((round_, 2 * variables + number, 1))
                number += 1
            elif word not in ("BEGIN", "END"):
                literal = 2 * (int(word.split("x")[1]) - 1) + word.startswith("not-")
                expected.append((round_, literal, 1))
            round_ += 1
        watched = np.concatenate([seen, shut])
        lines = wide.firings(shared.tokens_of(text), len(text) + 4, watched)
        assert lines.tolist() == [list(line) for line in expected]
        # After the text, the synapses have the formula two times, as in the model for SAT:
        # for each clause its literals, and for each literal its clauses.
        last = states(model, text, len(text) + 4)[-1]
        count = np.zeros((8, 2 * variables))
        for line, clause in zip(count, clauses, strict=False):
            np.add.at(line, list(clause), 1)
        clause, keys = groups["sat.clause"], groups["sat.literal_key"]
        by_clause = [facts(last, place, clause, key) for key in keys]
        by_literal = [facts(last, place, seen, key) for key in groups["sat.clause_key"]]
        assert np.array_equal(np.stack(by_clause, axis=1), count)
        assert np.array_equal(np.stack(by_literal, axis=1), count.T)
        closed = np.zeros(8)
        closed[: len(clauses)] = 1
        assert np.array_equal(facts(last, place, shut, bias), closed)
        # The start neuron fires in the first round after the text, and then the bias.
        start = int(groups["sat.start"])
        fired = wide.firings(shared.tokens_of(text), len(text) + 4, [start, bias])
        assert fired.tolist() == [[len(text), 0, 1], [len(text) + 2, 1, 1], [len(text) + 3, 1, 1]]


def test_the_model_solves_a_problem_of_each_task(small):
    model = small.model
    # The texts are those of the top of this file: the model gets nothing else.
    for text, clues in ((SUDOKU_TEXT, grid(SUDOKU)), (shared.sudoku_text(grid(HARD)), grid(HARD))):
        runs = shared.run(small, [text], model.groups["sudoku.answer"], LIMIT)
        answer = runs.active[0, :-2].reshape(81, 9)
        events = []
        solution, pushes, pops = search(clues, events=events)
        assert np.array_equal(answer.argmax(axis=1) + 1, solution)
        assert (answer.sum(axis=1) == 1).all()
        assert runs.active[0, -2:].tolist() == [True, False]
        assert runs.watched[0].tolist() == [pushes, pops]
        assert shared.sudoku_events(small, clues, int(runs.rounds[0])) == events
    assert pushes == 89 and pops == 83

    runs = shared.run(small, [MAZE_TEXT], model.groups["maze.path"], LIMIT)
    events = []
    way = maze.escape(maze.parse(MAZE), events)
    assert np.flatnonzero(runs.active[0, :-2]).tolist() == sorted(way)
    assert runs.active[0, -2:].tolist() == [True, False] and runs.watched[0].tolist() == [10, 2]
    assert shared.maze_events(small, maze.parse(MAZE), int(runs.rounds[0])) == events
    assert maze.draw(maze.parse(MAZE), runs.active[0, :-2]).split() == [
        ".#ooo",
        ".#o#o",
        "Soo#G",
        ".#.#.",
    ]

    runs = shared.run(small, [FORMULA_TEXT], model.groups["sat.answer"], LIMIT)
    events = []
    values = sat.dpll(FORMULA, 5, events)
    assert runs.active[0, :-2].reshape(5, 2)[:, 0].tolist() == values
    assert values == [False, True, True, True, True]
    assert runs.active[0, -2:].tolist() == [True, False] and runs.watched[0].tolist() == [3, 1]
    assert shared.sat_events(small, FORMULA, int(runs.rounds[0])) == events

    # A problem with no answer ends with `failed`.
    result = shared.answer(small, [NO_SOLUTION], LIMIT)
    assert sat.end_of(result, 0) == "no solution" and sat.dpll(NO_SOLUTION, 5) is None
    closed = maze.parse("S#.\n##.\n..G")
    result = shared.walk(FastKernel(shared.build(3, 3, 1, 1, order=2)), closed[None], LIMIT)
    assert result.failed[0] and not result.done[0] and not result.path.any()
    twice = grid(SUDOKU).copy()
    twice[1] = 5
    result = shared.solve(small, twice[None], LIMIT)
    assert result.failed[0] and not result.done[0] and search(twice)[0] is None


def test_the_model_agrees_with_the_three_programs(small, alone):
    clues, answers = some_puzzles(40, seed=11)
    counts = shared.compare_puzzles(small, alone, clues, answers, 40, LIMIT)
    assert counts["puzzles"] == counts["stopped"] == counts["solved"] == 40
    assert counts["same_as_alone"] == counts["compared_guesses"] == counts["same_guesses"] == 40
    assert counts["guesses_max"] > 0 and counts["rounds_max"] > counts["rounds_mean"] > 200
    assert 0 < counts["y_active"] < counts["x_active"] < 0.2
    # A limit that ends some runs: only the runs that stop can agree.
    short = shared.compare_puzzles(small, alone, clues, answers, 40, 400)
    assert 0 < short["stopped"] < 40 and short["solved"] == short["stopped"]
    assert short["same_guesses"] == short["stopped"] and short["rounds_max"] == 400
    assert short["same_as_alone"] == short["compared_guesses"] == short["stopped"]
    # With a limit of one round, no run stops. The two models end in the same way, with no
    # answer, but this is no agreement, and no guess gets a comparison.
    one = shared.compare_puzzles(small, alone, clues, answers, 40, 1)
    for name in ("stopped", "solved", "same_as_alone", "compared_guesses", "same_guesses"):
        assert one[name] == 0, name
    none = shared.compare_puzzles(small, alone, clues[:0], answers[:0], 5, LIMIT)
    assert none["puzzles"] == 0 and none["rounds_mean"] == 0 and none["compared_guesses"] == 0

    mazes = maze.random_mazes(300, 4, 5, seed=12)
    counts = shared.compare_mazes(small, mazes, LIMIT)
    assert counts["mazes"] == counts["stopped"] == 300
    assert counts["same_answer"] == counts["same_moves"] == 300 and 50 < counts["way_out"] < 280

    formulas = sat.mixed_formulas(150, 5, 0, 6, seed=13)
    formulas += sat.random_formulas(150, 5, 4, 6, seed=14)
    counts = shared.compare_formulas(small, formulas, LIMIT)
    assert counts["formulas"] == counts["stopped"] == 300
    assert counts["same_answer"] == counts["same_guesses"] == 300
    assert counts["satisfied"] == counts["solvable"] and 100 < counts["solvable"] < 300
    # A formula and a clause can be iterators, which give their parts one time only.
    once = ((iter(clause) for clause in formula) for formula in formulas[:40])
    assert shared.compare_formulas(small, once, LIMIT) == shared.compare_formulas(
        small, formulas[:40], LIMIT
    )
    # With a lost clause, the formula has no clause, and the first variable is true.
    result = shared.answer(small, iter([iter([iter([-1])])]), LIMIT)
    assert result.done.tolist() == [True] and not result.values[0, 0]
    assert result.values[0, 1:].all()
    # A formula with too many clauses ends at the first clause that is too much.
    with pytest.raises(ValueError, match="6 clauses at most"):
        shared.answer(small, [itertools.repeat([1])], LIMIT)


def test_the_readers_of_the_events(small, monkeypatch):
    # A comparison reads the sizes from the graph one time, not for each problem.
    calls = []
    sizes = shared.sizes
    monkeypatch.setattr(shared, "sizes", lambda model: calls.append(1) or sizes(model))
    mazes = maze.random_mazes(30, 4, 5, seed=15)
    assert shared.compare_mazes(small, mazes, LIMIT)["same_moves"] == 30
    assert len(calls) == 1
    formulas = sat.mixed_formulas(30, 5, 0, 6, seed=16)
    assert shared.compare_formulas(small, formulas, LIMIT)["same_guesses"] == 30
    assert len(calls) == 2
    rounds = int(shared.answer(small, [FORMULA], LIMIT).rounds[0])
    calls.clear()
    events = []
    sat.dpll(FORMULA, 5, events)
    assert shared.sat_events(small, FORMULA, rounds) == events and not calls

    # The moves of a maze come from the list of the outputs, with the checks of
    # `maze.firing_events`. The start of the maze of the tests is the cell 10.
    cells = maze.parse(MAZE)
    rounds = int(shared.walk(small, cells[None], LIMIT).rounds[0])
    events = []
    maze.escape(cells, events)
    assert shared.maze_events(small, cells, rounds) == events
    step, unstep = small.model.groups["maze.step"], small.model.groups["maze.unstep"]
    tokens = shared.tokens_of(shared.maze_text(cells))
    y, _ = small.record(tokens, rounds, np.concatenate([step, unstep]))
    assert maze.firing_events(20, 10, y) == events
    lines = {
        # Two neurons in one round, and an output that is not 1.
        "two": [[50, 10, 1], [60, 5, 1], [60, 6, 1], [70, 20 + 5, 2], [80, 20 + 5, 1]],
        # The first output is not the `step` of the start cell.
        "other": [[50, 11, 1], [60, 12, 1]],
        "none": np.zeros((0, 3), dtype=np.int64),
    }
    expected = {
        "two": [("error", 61), ("error", 71), ("back", 5)],
        "other": [("error", 0), ("move", 11), ("move", 12)],
        "none": [("error", 0)],
    }
    for name, fired in lines.items():
        monkeypatch.setattr(shared, "_firings", lambda *arguments, fired=fired: np.array(fired))
        assert shared.maze_events(small, cells, rounds) == expected[name], name
        dense = np.zeros((100, 40), dtype=np.int64)
        for round_, neuron, value in fired:
            dense[round_, neuron] = value
        assert maze.firing_events(20, 10, dense) == expected[name], name


def test_a_task_runs_as_in_its_own_model(small, alone, monkeypatch):
    # Sudoku: the same search, some rounds later.
    clues, _ = some_puzzles(20, seed=21)
    result = shared.solve(small, clues, LIMIT)
    other = solve_alone(alone, clues, LIMIT)
    assert shared.reading_rounds(81) == 84
    assert np.array_equal(result.rounds, other.rounds + 84)
    for name in ("digits", "done", "failed", "pushes", "pops"):
        assert np.array_equal(getattr(result, name), getattr(other, name))
    # SAT: the text is longer than the stream of tokens of the model for SAT. After the text,
    # the search starts 3 rounds later.
    formulas = sat.mixed_formulas(40, 5, 0, 6, seed=22)
    result = shared.answer(small, formulas, LIMIT)
    other = sat.solve(FastKernel(sat.build(5, 6)), formulas, LIMIT)
    texts = np.array([len(shared.formula_text(formula)) for formula in formulas])
    streams = np.array([len(sat.tokens_of(formula, 5)) for formula in formulas])
    assert np.array_equal(result.rounds - texts, other.rounds - streams + 3)
    for name in ("values", "done", "failed", "guesses", "backs"):
        assert np.array_equal(getattr(result, name), getattr(other, name))
    # The maze: the search of this model looks back 5 rounds for a write, as the two other
    # tasks need. With this number, the model for mazes does the same search.
    assert (shared.WINDOW, maze.WINDOW) == (5, 3)
    mazes = maze.random_mazes(40, 4, 5, seed=23)
    result = shared.walk(small, mazes, LIMIT)
    other = maze.walk(FastKernel(maze.build(4, 5)), mazes, LIMIT)
    assert np.array_equal(result.path, other.path) and np.array_equal(result.moves, other.moves)
    assert not np.array_equal(result.rounds, other.rounds + shared.reading_rounds(20))
    monkeypatch.setattr(maze, "WINDOW", 5)
    other = maze.walk(FastKernel(maze.build(4, 5)), mazes, LIMIT)
    assert np.array_equal(result.rounds, other.rounds + shared.reading_rounds(20))
    for name in ("path", "done", "failed", "moves", "backs"):
        assert np.array_equal(getattr(result, name), getattr(other, name))


def test_the_neurons_of_the_other_tasks_are_silent(small):
    model = small.model
    sets = task_neurons(model)
    texts = {
        "sudoku": [SUDOKU_TEXT, shared.sudoku_text(grid(HARD))],
        "maze": [MAZE_TEXT, shared.maze_text(maze.parse("S....\n.###.\n.#G#.\n.....\n"))],
        "sat": [FORMULA_TEXT, shared.formula_text(NO_SOLUTION), "BEGIN END"],
    }
    for task, lines in texts.items():
        for text in lines:
            rounds = int(shared.run(small, [text], [], LIMIT).rounds[0])
            assert rounds > len(text) + 5
            _, counts = small.record(shared.tokens_of(text), rounds, [], list(sets.values()))
            most = dict(zip(sets, counts.max(axis=0).tolist(), strict=True))
            # A neuron of another task never has an output, and a text of words makes no
            # neuron of the count of a grid active.
            for name in shared.TASKS:
                assert (most[name] > 0) == (name == task), (task, name)
            assert (most["grid"] > 0) == (task != "sat")
    # The search itself is the same neurons for each task.
    names = ("activity", "quiet", "push", "pop", "done", "rise", "fall", "leave", "at", "depth")
    numbers = [model.groups[name].ravel() for name in names]
    for text in (shared.sudoku_text(grid(HARD)), MAZE_TEXT, FORMULA_TEXT):
        rounds = int(shared.run(small, [text], [], LIMIT).rounds[0])
        _, counts = small.record(shared.tokens_of(text), rounds, [], numbers)
        assert (counts.max(axis=0) > 0).all()


def test_the_synapses_alone_hold_the_state_of_the_search(small):
    # The run sets the output of each neuron to 0 at each rest of the search. The model must
    # read its state again from the synapses and go on.
    clues = np.stack([grid(SUDOKU), grid(HARD)])
    plain, wiped = (shared.solve(small, clues, LIMIT, wipe=wipe) for wipe in (False, True))
    assert wiped.wipes.tolist() == [1, 173] and not plain.wipes.any()
    for name in ("digits", "done", "failed", "pushes", "pops"):
        assert np.array_equal(getattr(plain, name), getattr(wiped, name))
    events = []
    search(clues[1], events=events)
    assert shared.sudoku_events(small, clues[1], int(wiped.rounds[1]), wipe=True) == events

    mazes = maze.random_mazes(60, 4, 5, seed=31)
    plain, wiped = (shared.walk(small, mazes, LIMIT, wipe=wipe) for wipe in (False, True))
    assert (wiped.wipes > 0).all() and wiped.wipes.max() > 5
    for name in ("path", "done", "failed", "moves", "backs"):
        assert np.array_equal(getattr(plain, name), getattr(wiped, name))
    for number in (0, 7):
        events = []
        maze.escape(mazes[number], events)
        rounds = int(wiped.rounds[number])
        assert shared.maze_events(small, mazes[number], rounds, wipe=True) == events

    formulas = sat.mixed_formulas(60, 5, 0, 6, seed=32)
    plain, wiped = (shared.answer(small, formulas, LIMIT, wipe=wipe) for wipe in (False, True))
    assert (wiped.wipes > 0).all() and wiped.wipes.max() > 5
    for name in ("values", "done", "failed", "guesses", "backs"):
        assert np.array_equal(getattr(plain, name), getattr(wiped, name))
    for number in (0, 7):
        events = []
        sat.dpll(formulas[number], 5, events)
        rounds = int(wiped.rounds[number])
        assert shared.sat_events(small, formulas[number], rounds, wipe=True) == events


@pytest.mark.parametrize(("rows", "columns"), [(4, 4), (3, 5), (5, 5)])
def test_the_letter_s_tells_a_maze_from_a_sudoku(rows, columns):
    # The Sudoku has 16 cells. The maze has as many cells, or one less, or more. With as many
    # cells, the two kinds of text have the same length, and only the letter S is different.
    fast = FastKernel(shared.build(rows, columns, 1, 1, order=2))
    model = fast.model
    starts = [int(model.groups[f"{task}.start"]) for task in shared.TASKS]
    puzzle = np.array([1, 0, 0, 0, 0, 0, 3, 0, 0, 4, 0, 0, 0, 0, 0, 2])
    solution, _, _ = search(puzzle, 2)
    runs = shared.run(fast, [shared.sudoku_text(puzzle)], model.groups["sudoku.answer"], LIMIT)
    assert np.array_equal(runs.active[0, :-2].reshape(16, 4).argmax(axis=1) + 1, solution)
    assert runs.active[0, -2:].tolist() == [True, False]
    fired = fast.firings(shared.tokens_of(shared.sudoku_text(puzzle)), 60, starts)
    assert fired[:, 1].tolist() == [0]

    rng = np.random.default_rng(5)
    count = rows * columns
    origins, goals = set(), set()
    for number in range(2 * count):
        # The start is in each cell two times, also in the first and the last one. The goal is
        # the next cell in the first half of the mazes and a cell far away in the second half.
        # Thus it is in each cell two times too, and it is never the cell of the start.
        walls = rng.random(count) < 0.3
        origin = number % count
        goal = (origin + (1 if number < count else count // 2 + 1)) % count
        origins.add(origin)
        goals.add(goal)
        cells = np.where(walls, maze.WALL, maze.FREE)
        cells[origin], cells[goal] = maze.START, maze.GOAL
        cells = cells.reshape(rows, columns)
        text = shared.maze_text(cells)
        assert len(text) == 2 * rows * columns - 1
        runs = shared.run(fast, [text], model.groups["maze.path"], LIMIT)
        way = maze.escape(cells)
        assert runs.active[0, -2:].tolist() == [way is not None, way is None]
        assert np.flatnonzero(runs.active[0, :-2]).tolist() == sorted(way or [])
        fired = fast.firings(shared.tokens_of(text), len(text) + 10, starts)
        assert fired[:, 1].tolist() == [1]
        # The same grid with no start cell is no maze. With 16 cells it is a Sudoku text with
        # symbols that a Sudoku does not have: no task starts for the two other sizes.
        if rows * columns != 16:
            other = text.replace("S", ".")
            assert not shared.run(fast, [other], [], LIMIT).active[0].any()
            assert len(fast.firings(shared.tokens_of(other), len(other) + 10, starts)) == 0
    assert origins == goals == set(range(count))


def test_the_three_forms_of_the_round_agree(tiny):
    model = tiny.model
    assert model.count < 2_000
    matrices = kernel.dense_matrices(model)
    puzzle = np.array([1, 0, 0, 0, 0, 0, 3, 0, 0, 4, 0, 0, 0, 0, 0, 2])
    texts = (
        shared.sudoku_text(puzzle),
        shared.maze_text(maze.parse("S.\n#G")),
        shared.formula_text([[1, -2], [2, 3], [-1, -3], [-2]]),
    )
    for text, end in zip(texts, ("sudoku.answer", "maze.path", "sat.answer"), strict=True):
        tokens = shared.tokens_of(text)
        runs = shared.run(tiny, [text], model.groups[end], LIMIT)
        rounds = int(runs.rounds[0])
        assert rounds > len(text) + 20 and runs.active[0, -2:].tolist() == [True, False]
        sums = tiny.checksums(tokens, rounds)
        assert np.array_equal(sums, reference_checksums(tiny, tokens, rounds))
        outputs, _ = tiny.record(tokens, rounds, np.arange(model.count))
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


def test_a_text_that_ends_in_a_wrong_place_starts_no_task(small):
    model = small.model
    groups = model.groups
    watched = [int(groups["bias"]), *(int(groups[f"{name}.start"]) for name in shared.TASKS)]
    texts = [
        "",
        "5",
        "5 ",
        "5 3",
        "5 3 ",
        "S . G",
        "B",
        "BD",
        SUDOKU_TEXT[:-2],
        SUDOKU_TEXT[:-1],
        SUDOKU_TEXT + " ",
        SUDOKU_TEXT + " 5",
        SUDOKU_TEXT[:-1] + "S",
        MAZE_TEXT[:-2],
        MAZE_TEXT + " ",
        MAZE_TEXT + " .",
        MAZE_TEXT.replace("S", "."),
        FORMULA_TEXT[:-1],
        FORMULA_TEXT[:-2],
        FORMULA_TEXT[:-4],
        FORMULA_TEXT + " ",
        FORMULA_TEXT[2:],
    ]
    for text in texts:
        runs = shared.run(small, [text], watched, LIMIT)
        # The run stops soon after the text, and it has no answer.
        assert 0 < runs.rounds[0] <= len(text) + 4, text
        assert not runs.active.any() and not runs.watched.any()
        y, _ = small.record(shared.tokens_of(text), int(runs.rounds[0]), watched)
        assert not y.any(), text
    # The same texts with their right ends start a task.
    for text in (SUDOKU_TEXT, MAZE_TEXT, FORMULA_TEXT):
        runs = shared.run(small, [text], watched, LIMIT)
        assert runs.rounds[0] > len(text) + 20 and runs.active[0].tolist()[-2:] == [True, False]


def test_the_model_has_the_properties_of_the_family(small):
    model = small.model
    groups = model.groups
    # The weights of the round are whole numbers on edges between two neurons, and one neuron
    # has a constant input.
    for weights in (model.gx_weight, model.gy_weight):
        assert weights.dtype == np.int64 and (weights != 0).all()
    assert len(np.unique(model.gs_value * model.count + model.gs_key)) == len(model.gs_value)
    assert model.drive.sum() == 1 and model.drive[groups["bias"]] == 1
    # The encoder writes only to the neurons of the characters.
    targets = np.flatnonzero(model.encoder.any(axis=0))
    readers = [groups["char"], [groups["tick"], groups["symbol"], groups["mark"]]]
    assert np.array_equal(targets, np.sort(np.concatenate(readers)))
    assert set(np.unique(model.encoder)) == {0, 1}
    # Each group has a role, and the groups of a task have the name of the task.
    sizes = {name: 0 for name in (*shared.TASKS, "all")}
    for name, numbers in groups.items():
        sizes[name.split(".")[0] if "." in name else "all"] += numbers.size
        assert name in shared.ROLES, name
    assert sum(sizes.values()) == model.count == 12_955
    assert sizes == {"sudoku": 11_753, "maze": 408, "sat": 170, "all": 624}
    for task, module in zip(shared.TASKS, (circuit, maze, sat), strict=True):
        for name in groups:
            if name.startswith(task + ".") and name not in shared.READING:
                assert name.split(".", 1)[1] in module.ROLES, name
    # The stack has a level for the deepest search of the three tasks.
    assert len(groups["depth"]) == 82 and shared.sizes(model) == shared.Sizes(3, 4, 5, 5, 6)
    assert len(FastKernel(shared.build(16, 16, 5, 6)).model.groups["depth"]) == 256
    # A task makes entries only on the keys of the levels that it can reach: 82 levels for
    # Sudoku, one for each of the 20 cells of the maze, and one more than the 5 variables.
    level = {int(neuron): number for number, neuron in enumerate(groups["depth"])}
    owner = {int(n): name for name, numbers in groups.items() for n in np.ravel(numbers)}
    levels = {task: set() for task in shared.TASKS}
    for value, key in zip(model.gs_value.tolist(), model.gs_key.tolist(), strict=True):
        if key in level:
            levels[owner[value].split(".")[0]].add(level[key])
    tops = zip(shared.TASKS, (82, 20, 6), strict=True)
    assert levels == {task: set(range(top)) for task, top in tops}
    # The activations are sparse. The numbers are the means of the rounds of a run.
    clues, _ = some_puzzles(20, seed=41)
    result = shared.solve(small, clues, LIMIT)
    assert result.done.all() and result.y_active.max() < 0.05 and result.x_active.max() < 0.12
    result = shared.walk(small, maze.random_mazes(50, 4, 5, seed=42), LIMIT)
    assert result.y_active.max() < 0.01 and result.x_active.max() < 0.02
    result = shared.answer(small, sat.mixed_formulas(50, 5, 0, 6, seed=43), LIMIT)
    assert result.y_active.max() < 0.01 and result.x_active.max() < 0.02


def test_the_sizes_of_a_model_and_wrong_inputs(small):
    good = ((4, 5, 5, 6, 3), (9, 9, 3, 2, 3), (1, 3, 12, 8, 2), (5, 1, 1, 1, 2), (2, 2, 3, 4, 2))
    for sizes in good:
        model = shared.build(*sizes)
        rows, columns, variables, clauses, order = sizes
        assert shared.sizes(model) == shared.Sizes(order, rows, columns, variables, clauses)
    bad = ((4, 5, 5, 6, 4), (4, 5, 5, 6, 1), (1, 2, 5, 6), (0, 5, 5, 6), (4, 5, 0, 6), (4, 5, 5, 0))
    for sizes in bad:
        with pytest.raises(ValueError):
            shared.build(*sizes)
    # A puzzle must have the cells and the digits of the model.
    for clues in (np.zeros(80, dtype=int), np.full(81, 10), np.full(81, -1), np.zeros(81)):
        with pytest.raises(ValueError):
            shared.solve(small, clues, LIMIT)
    assert shared.solve(small, np.zeros((0, 81), dtype=int), LIMIT).digits.shape == (0, 81)
    # A maze must have the rows and the columns of the model, one start and one goal.
    good = maze.parse(MAZE)
    for mazes in (good.T[None], good[None, :3], np.where(good == maze.GOAL, 0, good)[None]):
        with pytest.raises(ValueError):
            shared.walk(small, mazes, LIMIT)
    with pytest.raises(ValueError):
        shared.maze_events(small, good.T, 10)
    # A formula must fit into the variables and the clauses of the model.
    for formula in ([[6]], [[0]], [[1]] * 7, [[1.5]]):
        with pytest.raises(ValueError):
            shared.answer(small, [formula], LIMIT)
    assert shared.answer(small, [], LIMIT).values.shape == (0, 5)


def test_the_script_writes_the_summary(tmp_path, monkeypatch):
    clues, answers = some_puzzles(30, seed=51)
    puzzles = types.SimpleNamespace(clues=clues, solutions=answers)
    monkeypatch.setattr(shared, "load_train", lambda path: puzzles)
    monkeypatch.setattr(shared, "REPO_DIR", tmp_path)
    monkeypatch.setattr(shared, "BASE", {"rows": 4, "columns": 5, "variables": 6, "clauses": 14})
    monkeypatch.setattr(shared, "ROUNDS", LIMIT)
    monkeypatch.setattr(maze, "SETS", (("random walls", 3, 4, 50), ("corridors", 5, 7, 50)))
    monkeypatch.setattr(sat, "SETS", (("3 literals", 4, 6, 14, 50), ("mixed", 3, 0, 8, 50)))
    arguments = ["--puzzles", "20", "--mazes", "30", "--formulas", "30", "--events", "5"]
    monkeypatch.setattr("sys.argv", ["shared", *arguments])
    shared.main()
    summary = json.loads((tmp_path / shared.SUMMARY_FILE).read_text())
    base = summary["base"]
    assert base["neurons"] == shared.build(4, 5, 6, 14).count
    assert (base["rows"], base["columns"], base["variables"], base["clauses"]) == (4, 5, 6, 14)
    part = summary["sudoku"]
    assert part["puzzles"] == part["stopped"] == part["solved"] == part["same_as_alone"] == 20
    assert part["compared_guesses"] == part["same_guesses"] == 5
    assert part["rounds_max"] > part["rounds_mean"] > 200 and part["rounds_limit"] == LIMIT
    # A maze that fits into the grid of the model runs on this model. A larger maze has its
    # own model.
    small_set, large_set = summary["mazes"]["sets"]
    assert summary["mazes"]["seed"] == maze.SEED
    assert (small_set["maze_rows"], small_set["rows"], small_set["columns"]) == (3, 4, 5)
    assert (large_set["maze_rows"], large_set["rows"], large_set["columns"]) == (5, 5, 7)
    assert small_set["neurons"] == base["neurons"] < large_set["neurons"]
    for part in (small_set, large_set):
        assert part["mazes"] == part["stopped"] == part["same_answer"] == part["same_moves"] == 30
    assert summary["formulas"]["seed"] == sat.SEED
    for part, kind in zip(summary["formulas"]["sets"], ("3 literals", "mixed"), strict=True):
        assert part["kind"] == kind and part["formulas"] == part["stopped"] == 30
        assert part["same_guesses"] == part["same_answer"] == 30
        assert part["neurons"] == base["neurons"] and part["variables"] == 6
    for wrong in (["--puzzles", "0"], ["--puzzles", "31"], ["--mazes", "0"], ["--events", "-1"]):
        monkeypatch.setattr("sys.argv", ["shared", *wrong])
        with pytest.raises(SystemExit):
            shared.main()
    assert "sample" not in summary

    # With `--sample`, the comparison runs a random part of the problems of each set.
    seen = {}
    for name in ("compare_puzzles", "compare_mazes", "compare_formulas"):
        real = getattr(shared, name)

        def record(*given, name=name, real=real):
            # The problems come after the kernels: `compare_puzzles` has two kernels.
            seen.setdefault(name, []).append(given[2 if name == "compare_puzzles" else 1])
            return real(*given)

        monkeypatch.setattr(shared, name, record)
    more = ["--sample", "0.4", "--summary-file", "sample.json"]
    monkeypatch.setattr("sys.argv", ["shared", *arguments, *more])
    shared.main()
    part = json.loads((tmp_path / "sample.json").read_text())
    assert part["sample"] == {
        "share": 0.4,
        "seed": shared.SAMPLE_SEED,
        "puzzles": 20,
        "mazes": [30, 30],
        "formulas": [30, 30],
    }
    sudoku = part["sudoku"]
    assert sudoku["puzzles"] == sudoku["solved"] == sudoku["same_as_alone"] == 8
    assert sudoku["compared_guesses"] == sudoku["same_guesses"] == 5
    for some in part["mazes"]["sets"]:
        assert some["mazes"] == some["stopped"] == some["same_moves"] == 12
    for some in part["formulas"]["sets"]:
        assert some["formulas"] == some["stopped"] == some["same_guesses"] == 12
    # The problems are those of the draw of `sample`, and each set has its own draw.
    chosen = shared.sample(20, 0.4, 0)
    assert len(seen["compare_puzzles"]) == 1 and len(chosen) == 8
    assert np.array_equal(seen["compare_puzzles"][0], np.asarray(clues)[chosen])
    grids = maze.random_mazes(30, 3, 4, maze.SEED)[shared.sample(30, 0.4, 1)]
    assert np.array_equal(seen["compare_mazes"][0], np.stack([maze.fit(g, 4, 5) for g in grids]))
    formulas = sat.random_formulas(30, 4, 6, 14, sat.SEED)
    assert seen["compare_formulas"][0] == [formulas[one] for one in shared.sample(30, 0.4, 3)]
    assert shared.sample(30, 0.4, 1).tolist() != shared.sample(30, 0.4, 2).tolist()
    for wrong in (["--sample", "0"], ["--sample", "1.5"], ["--sample", "-0.1"]):
        monkeypatch.setattr("sys.argv", ["shared", *wrong])
        with pytest.raises(SystemExit):
            shared.main()


def test_a_random_sample_of_a_set():
    assert shared.sample(7, None, 0).tolist() == list(range(7))
    some = shared.sample(1000, 0.05, 3)
    assert len(some) == len(set(some.tolist())) == 50
    assert (np.diff(some) > 0).all() and 0 <= some[0] and some[-1] < 1000
    # A draw is the same in each run, and each set has its own draw.
    assert some.tolist() == shared.sample(1000, 0.05, 3).tolist()
    assert some.tolist() != shared.sample(1000, 0.05, 4).tolist()
    # A sample has one problem or more, and the share 1 gives each problem.
    assert len(shared.sample(3, 0.05, 0)) == 1
    assert shared.sample(9, 1, 0).tolist() == list(range(9))
    # The sample is spread over the set: it is not the first problems.
    assert some[-1] > 900 and some[0] < 100


def test_the_texts_of_the_notebook(small, monkeypatch):
    from bdh_sudoku.backtracking import shared_report as report

    model = small.model
    lines = report.texts()
    assert list(lines.values()) == [SUDOKU_TEXT, MAZE_TEXT, FORMULA_TEXT]
    text = report.texts_text()
    assert "**Sudoku**, 161 characters" in text and "**SAT**, 115 characters" in text
    assert "```\n. # . . . . # . # . S . . # G . # . # .\n```" in text
    size = report.size_text(model)
    assert "a maze of 4 by 5" in size and "**12,955 neurons**" in size
    assert "128 lines" in size and "Each of them is 1." in size
    # Each group is in one part, and the parts have all neurons.
    assert [report.part_of(name) for name in ("cell", "sat.seen", "depth", "sat.alive")] == [
        "the reading",
        "the reading",
        "the search",
        "SAT",
    ]
    models = {"Small": model, "Tiny": shared.build(2, 2, 3, 4, order=2)}
    parts = report.parts_table(models)
    assert "| Sudoku | 11,753 | 1,128 |" in parts
    assert "| **All** | **12,955** | **1,497** |" in parts
    alone = report.alone_table(models)
    assert "| The model for the maze alone | 521 |" in alone
    assert "| **Sum of the three models** | **12,903** |" in alone
    assert "| **The model for three tasks** | **12,955** | **1,497** |" in alone
    groups = report.groups_table(model)
    assert "| `depth` | 82 | the search |" in groups
    assert "| `sat.shut` | 6 | the reading |" in groups
    assert "sudoku.cand" not in groups
    assert "| `maze.wall` | 20 | the maze |" in report.groups_table(model, ("the maze",))
    # The reading of the two kinds of text.
    reading = report.reading_table(model, lines["maze"], 8, 3)
    assert "| 0 | `.` | `tick` `char .` `symbol` | - |" in reading
    assert "| 1 | space | `tick` `char space` | `cell[1]` `step[0]` |" in reading
    assert "| 2 | `#` | `tick` `char #` `symbol` | `step[1]` `maze.wall[1]` |" in reading
    assert "| ... | ... | ... | ... |" in reading and "| 8 |" not in reading
    assert "| 39 | - | - | `cell[20]` `gone` `end[1]` |" in reading
    assert "| 40 | - | - | `maze.start` |" in reading and "| 42 | - | - | `bias` |" in reading
    reading = report.reading_table(model, lines["SAT"], 16, 8)
    assert "| 12 | space | `tick` `char space` | `awake` `sat.seen[1]` `sat.clause[0]` |" in reading
    assert "| 115 | - | - | `sat.start` `gone` |" in reading
    starts = report.start_table(small, lines)
    assert "| Sudoku | 161 | `sudoku.start` in the round 162 | 164 | 202 | an answer |" in starts
    assert "| maze | 39 | `maze.start` in the round 40 | 42 | 191 | an answer |" in starts
    assert "| SAT | 115 | `sat.start` in the round 115 | 117 | 196 | an answer |" in starts
    wrong = report.start_table(small, report.wrong_texts())
    assert wrong.count("| none | - |") == wrong.count("no task starts") == 11
    # The model does not find each error of a text.
    unchecked = report.start_table(small, report.unchecked_texts())
    assert unchecked.count("`sat.start` in the round") == 4 and "`maze.start`" in unchecked
    assert "| The word BEND | 4 | `sat.start` in the round 4 | 6 | 79 | an answer |" in unchecked
    ends = report.start_table(small, {"No solution": shared.formula_text(NO_SOLUTION)})
    assert "no answer: `failed`" in ends
    # One search for the three tasks.
    both = lines | {"The second Sudoku": shared.sudoku_text(report.HARD)}
    silence = report.silence_table(small, both)
    assert "| Sudoku | 202 | 2 | 7 | 1,457 | 0 | 0 |" in silence
    assert "| maze | 191 | 3 | 8 | 0 | 23 | 0 |" in silence
    assert "| SAT | 196 | 4 | 8 | 0 | 0 | 30 |" in silence
    search_groups = report.search_table(small, both)
    assert "| `push` | 3 | 0 | 30 | 9 | 267 |" in search_groups
    assert "| `failed` | 1 | 0 | 0 | 0 | 0 |" in search_groups
    figure, caption = report.level_figure(small, lines)
    assert len(figure.axes) == 3 and "The dotted line is the end of the text" in caption
    assert figure.axes[0].get_ylim() == (-0.4, 1.4) and figure.axes[1].get_ylim() == (-0.4, 8.4)
    assert [axis.get_title(loc="left") for axis in figure.axes] == ["Sudoku", "maze", "SAT"]
    events = report.events_text(small)
    assert events.count("**yes**") == 6 and "NO" not in events
    assert "makes 89 guesses or moves and takes 83 of them back" in events
    assert "The first ones: guess 3 in the cell (8, 7)," in events
    assert "move to (2, 1), move to (1, 1), step back from (1, 1)" in events
    assert "guess that x1 is true, take the guess for x1 back, guess that x2 is true" in events
    alone = report.alone_text(small, count=20)
    assert alone.count("**yes**") == 5 and "NO" not in alone
    assert "need 202 and 5,750 rounds" in alone and "needs 118 and 5,666" in alone
    assert "115 characters" in alone and "as 22 tokens" in alone
    memory = report.memory_text(small, count=20)
    assert memory.count("**yes**") == 6 and "NO" not in memory
    assert memory.count("takes the same ones back, in the same order: **yes**") == 3
    assert "2 runs. The outputs become 0 for 174 times" in memory
    checks = report.checks_text(small)
    assert checks.count("**yes**") == 3 and "Sudoku: 202 rounds" in checks
    # The results. The numbers are made up.
    lines = {"x_active": 0.05, "y_active": 0.01, "max_sigma": 7}
    lines |= {"rounds_mean": 900.4, "rounds_max": 5000}
    sizes = {"order": 3, "rows": 16, "columns": 16, "variables": 50, "clauses": 240}
    sizes |= {"neurons": 21_145}
    stops = {"stopped": 30, "same_answer": 30}
    summary = {
        "base": sizes,
        "sudoku": lines
        | {"puzzles": 40, "stopped": 40, "solved": 40, "same_as_alone": 39, "compared_guesses": 10}
        | {"same_guesses": 10, "guesses_mean": 3.25, "guesses_max": 12},
        "mazes": {
            "sets": [
                lines | sizes | stops
                | {"kind": "corridors", "maze_rows": 15, "maze_columns": 15, "mazes": 30}
                | {"way_out": 30, "same_moves": 30},
                lines | sizes | stops
                | {"kind": "random walls", "maze_rows": 31, "maze_columns": 31, "mazes": 30}
                | {"way_out": 21, "same_moves": 29, "rows": 31, "columns": 31, "neurons": 40_180},
            ]
        },
        "formulas": {
            "sets": [
                lines | sizes | stops
                | {"kind": "mixed", "formula_variables": 12, "least": 0, "most": 40}
                | {"formulas": 30, "solvable": 18, "same_guesses": 30},
            ]
        },
    }
    text = report.results_text(summary)
    assert "**21,145 neurons**" in text and "a maze of 16 by 16" in text
    assert "correct solution on **40**" in text and "On **39** puzzles" in text
    assert "alone, 84 rounds later" in text and "the 80 spaces of the text and 4 rounds" in text
    assert "For 10 puzzles, each guess was compared" in text
    assert "60 mazes" in text and "on **59** of them. 30 of the mazes do not fit" in text
    assert "30 formulas" in text and "on **30** of them. 30 of the formulas are from sets" in text
    single = summary | {"mazes": {"sets": summary["mazes"]["sets"][:1]}}
    assert "do not fit" not in report.results_text(single)
    # A maze of 8 by 32 has as many cells as the grid of 16 by 16, but it does not fit into
    # it. Its model has as many neurons, and it is a second model.
    flat = summary["mazes"]["sets"][0] | {"maze_rows": 8, "maze_columns": 32}
    flat |= {"rows": 8, "columns": 32}
    assert "30 of the mazes do not fit" in report.results_text(single | {"mazes": {"sets": [flat]}})
    full = summary["formulas"]["sets"][0] | {"formula_variables": 50}
    assert "from sets" not in report.results_text(summary | {"formulas": {"sets": [full]}})
    table = report.sudoku_table(summary)
    assert "| The run is the run of the model for Sudoku alone | 39 |" in table
    assert "| Mean guesses / most guesses | 3.2 / 12 |" in table
    table = report.mazes_table(summary)
    line = "| corridors | 15 by 15 | 16 by 16 | 21,145 | 30 | 0 | 30 | 30 | 30 | 900 / 5,000 |"
    assert line in table
    assert "| random walls | 31 by 31 | 31 by 31 | 40,180 | 30 | 9 | 30 | 30 | 29 |" in table
    table = report.formulas_table(summary)
    assert "| Variables of the set | Variables of the model |" in table
    assert "| mixed | 12 | 50 | 0 to 40 | 21,145 | 30 | 12 | 30 | 30 | 30 | 900 / 5,000 |" in table
    # A round with an output that is not one guess or one move has its own words, and the
    # comparison shows it: it does not stop with an error.
    wrong = [("error", 7)]
    for name in ("sudoku_events", "maze_events", "sat_events"):
        monkeypatch.setattr(shared, name, lambda *arguments, **keywords: wrong)
    events = report.events_text(small)
    assert events.count("in the same order: **NO**") == 3
    assert events.count("an output that is not one guess or one move (round 6)") == 3
    assert events.count("The model makes 0 guesses or moves and takes 0 of them back") == 3
    monkeypatch.setattr(shared, "maze_events", lambda *arguments, **keywords: [("error", 0)])
    assert "The first ones: no first step on the start cell." in report.events_text(small)
    activity = report.activity_text(summary)
    assert "- Sudoku: x > 0 for 5.0% of the neurons and y > 0 for 1.0%." in activity
    assert "- Mazes of 15 by 15, corridors:" in activity and activity.count("\n") == 4


def test_a_model_whose_sudoku_has_the_net_of_a_guess():
    # The Sudoku of such a model chooses its guess with the neurons of `relayed.py`, and
    # the search of the three tasks waits 3 rounds longer for a rest.
    sizes = (3, 4, 5, 8)
    form = relayed.Form(3, 6, 7)
    rule = made_up_rule(2, 2, 4, 5, 3)
    plain = FastKernel(shared.build(*sizes, order=2))
    empty = FastKernel(shared.build(*sizes, order=2, form=form))
    scored = FastKernel(shared.build(*sizes, order=2, form=form, score=rule))
    assert shared.sizes(empty.model) == shared.sizes(plain.model) == shared.Sizes(2, *sizes)
    assert empty.model.count == scored.model.count > plain.model.count
    assert relayed.form_of(empty.model.groups) is None
    groups = empty.model.groups
    groups = {name[7:]: numbers for name, numbers in groups.items() if name[:7] == "sudoku."}
    assert relayed.form_of(groups) == form
    assert "two_up" not in groups and "pick_pair" not in groups
    # Each group of the Sudoku has a role: that of `relayed.py` for a group of the net.
    assert all(name in relayed.ROLES for name in groups if name not in ("start", "on"))
    others = [name for name in empty.model.groups if name[:7] != "sudoku."]
    assert all(name in shared.ROLES for name in others)
    for name in empty.model.groups:
        role = shared.role_of(empty.model, name)
        net = name[:7] == "sudoku." and name[7:] in relayed.ROLES
        assert role == (relayed.ROLES[name[7:]] if net else shared.ROLES[name])
    assert shared.role_of(plain.model, "sudoku.branch") == shared.ROLES["sudoku.branch"]
    assert shared.role_of(empty.model, "sudoku.branch") != shared.ROLES["sudoku.branch"]
    # The table of the groups of a report has the groups of the net, with their roles.
    from bdh_sudoku.backtracking import shared_report as report

    table = report.groups_table(empty.model, ("Sudoku",))
    count, role = groups["count_cause"].size, relayed.ROLES["count_cause"]
    assert f"| `sudoku.count_cause` | {count:,} | Sudoku | {role} |" in table
    assert f"| Sudoku | {relayed.ROLES['branch']} |" in table
    assert "`sudoku.two_up`" in report.groups_table(plain.model, ("Sudoku",))
    waits = [fast.model.groups["activity"].size for fast in (plain, empty, scored)]
    assert waits == [shared.WINDOW, shared.WINDOW + relayed.MORE, shared.WINDOW + relayed.MORE]
    assert circuit.WINDOW == shared.WINDOW
    # With a score and no form, the model has the neurons that the score needs.
    tight = shared.build(*sizes, order=2, score=rule)
    assert tight.count < scored.model.count and tight.groups["activity"].size == waits[1]
    with pytest.raises(ValueError, match="is a rule of `relayed.py`"):
        shared.build(*sizes, order=2, score=object())
    # The maze and SAT: the same answers and the same moves and guesses as in the model
    # with the other rule of a guess, and 3 rounds more for each rest of the search.
    mazes = maze.random_mazes(80, 3, 4, seed=31)
    formulas = sat.mixed_formulas(40, 5, 0, 8, seed=32)
    formulas += sat.random_formulas(40, 5, 4, 8, seed=33)
    walked, answered = shared.walk(plain, mazes, LIMIT), shared.answer(plain, formulas, LIMIT)
    for fast in (empty, scored):
        counts = shared.compare_mazes(fast, mazes, LIMIT)
        assert counts["stopped"] == counts["same_answer"] == counts["same_moves"] == 80
        mine = shared.walk(fast, mazes, LIMIT)
        for name in ("path", "done", "failed", "moves", "backs"):
            assert np.array_equal(getattr(mine, name), getattr(walked, name)), name
        more = mine.rounds - walked.rounds
        assert (more > 0).all() and (more % relayed.MORE == 0).all()
        counts = shared.compare_formulas(fast, formulas, LIMIT)
        assert counts["stopped"] == counts["same_answer"] == counts["same_guesses"] == 80
        mine = shared.answer(fast, formulas, LIMIT)
        for name in ("values", "done", "failed", "guesses", "backs"):
            assert np.array_equal(getattr(mine, name), getattr(answered, name)), name
        more = mine.rounds - answered.rounds
        assert (more > 0).all() and (more % relayed.MORE == 0).all()
    assert walked.moves.sum() > 80 and answered.guesses.sum() > 20
    # Sudoku: the guesses of the plain search with the rule, guess by guess. With no score,
    # the rule is the one with no weight: the first open candidate.
    puzzles = small_puzzles(60, seed=34)
    for fast, which in ((empty, relayed.flat(rule.graph)), (scored, rule)):
        result = shared.solve(fast, puzzles, LIMIT)
        assert (result.rounds > 0).all() and result.pushes.sum() > 60
        for number, puzzle in enumerate(puzzles):
            events, full = plain_events(puzzle, 2, which)
            assert shared.sudoku_events(fast, puzzle, int(result.rounds[number])) == events
            assert result.done[number] == full and result.failed[number] == (not full)
    # The neurons of the net are silent in a run of another task.
    names = ("count_cause", "mark", "pick", "relay")
    net = np.concatenate([np.ravel(groups[name]) for name in names])
    for text in (shared.maze_text(mazes[0]), shared.formula_text(formulas[0])):
        outputs, _ = scored.record(shared.tokens_of(text), 300, net)
        assert not outputs.any()
