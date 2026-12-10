"""Tests of the maze model.

The tests compare the model with a normal program that does the same depth-first search. They
also check the result with no use of this program: the way of the model is a walk from the start
to the goal, and a maze where the model fails has no such walk. The model gets a maze only as
tokens: one token for each cell, one token in each round.
"""

import json
from collections import deque

import numpy as np
import pytest
import torch

from bdh_sudoku.backtracking import kernel, maze
from bdh_sudoku.backtracking.fast import FastKernel, reference_checksums
from bdh_sudoku.backtracking.maze import FREE, GOAL, START, WALL

# A limit of rounds for the runs of the tests. With it, an error in the model that makes a run
# endless fails a test and does not block it.
LIMIT = 1_000_000

OPEN_ROOM = """
    S...
    ....
    ...G
"""
# The search goes up first, then right. It finds two dead ends before the goal.
DEAD_ENDS = """
    .#...
    .#.#.
    S..#G
    .#.#.
"""
CLOSED_GOAL = """
    S..#.
    ...#G
    ...#.
"""
CLOSED_START = """
    S#..
    #..G
"""
# The goal is 2 moves below the start. The search goes right first and comes to the goal the
# long way around the walls.
DETOUR = """
    S...
    .##.
    G...
"""


@pytest.fixture(scope="module")
def small():
    return FastKernel(maze.build(4, 5))


@pytest.fixture(scope="module")
def large():
    return FastKernel(maze.build(9, 9))


def distances(grid):
    """Return the number of moves of the shortest walk from the start to each cell, -1 for none.

    This is a search in the order of the distance from the start. It does not use the code of
    the model or of `maze.escape`.
    """
    rows, columns = grid.shape
    moves = np.full(grid.shape, -1)
    moves[grid == START] = 0
    queue = deque(zip(*np.nonzero(grid == START), strict=True))
    while queue:
        row, column = queue.popleft()
        for other_row, other_column in (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        ):
            if not (0 <= other_row < rows and 0 <= other_column < columns):
                continue
            if grid[other_row, other_column] != WALL and moves[other_row, other_column] < 0:
                moves[other_row, other_column] = moves[row, column] + 1
                queue.append((other_row, other_column))
    return moves


def has_way(grid):
    """Return True if the goal is a free cell that a walk from the start can come to."""
    return bool(distances(grid)[grid == GOAL][0] >= 0)


def way_of(grid, events):
    """Return the cells of the way after the moves of `events`, from the start. Check each move.

    A move must go to a cell beside the last cell of the way, and not to a wall or to a cell
    that the search entered before. A step back must leave the last cell of the way.
    """
    rows, columns = grid.shape
    way = [int(np.flatnonzero(grid.ravel() == START)[0])]
    entered = {way[0]}
    for kind, cell in events:
        if kind == "move":
            row, column = divmod(cell, columns)
            last_row, last_column = divmod(way[-1], columns)
            assert abs(row - last_row) + abs(column - last_column) == 1
            assert grid[row, column] != WALL and cell not in entered
            entered.add(cell)
            way.append(cell)
        else:
            assert kind == "back" and len(way) > 1 and way.pop() == cell
    return way


def synapse_places(model):
    """Return the place in sigma of each synapse (value neuron, key neuron)."""
    pairs = zip(model.gs_value.tolist(), model.gs_key.tolist(), strict=True)
    return {pair: place for place, pair in enumerate(pairs)}


def test_the_model_makes_the_moves_of_the_program():
    ways = no_ways = 0
    most_backs = 0
    sizes = ((1, 2, 4), (2, 2, 40), (6, 1, 60), (1, 7, 60), (3, 3, 300), (4, 5, 300), (7, 7, 200))
    for rows, columns, count in sizes:
        fast = FastKernel(maze.build(rows, columns))
        grids = maze.random_mazes(count, rows, columns, seed=rows * columns)
        result = maze.walk(fast, grids, LIMIT)
        assert (result.rounds > 0).all()
        for number, grid in enumerate(grids):
            events = []
            way = maze.escape(grid, events)
            # The model moves to the same cells in the same order, and it steps back from the
            # same cells.
            assert maze.model_events(fast, grid, int(result.rounds[number])) == events
            moves = sum(kind == "move" for kind, _ in events)
            assert (result.moves[number], result.backs[number]) == (moves, len(events) - moves)
            assert result.done[number] == (way is not None)
            assert result.failed[number] == (way is None)
            expected = np.zeros(rows * columns, dtype=bool)
            if way is not None:
                expected[way] = True
            assert np.array_equal(result.path[number], expected)
            ways += way is not None
            no_ways += way is None
        most_backs = max(most_backs, int(result.backs.max()))
    # The test is not empty: it has mazes with a way out and with none, and long searches.
    assert ways > 500 and no_ways > 100 and most_backs > 25


def test_the_way_of_the_model_is_a_walk_from_the_start_to_the_goal(large):
    # This test does not use the program `maze.escape`.
    random = maze.random_mazes(300, 9, 9, seed=5)
    corridors = maze.corridor_mazes(100, 9, 9, seed=6)
    # A wall in a corridor can close the only way to the goal.
    closed = maze.corridor_mazes(100, 9, 9, seed=7)
    rng = np.random.default_rng(8)
    for grid in closed:
        free = np.flatnonzero(grid.ravel() == FREE)
        grid.ravel()[rng.choice(free)] = WALL
    # Mazes of one column and of one row, in the corner of the grid.
    narrow = [maze.fit(grid, 9, 9) for grid in maze.random_mazes(50, 9, 1, seed=18)]
    narrow += [maze.fit(grid, 9, 9) for grid in maze.random_mazes(50, 1, 9, seed=19)]
    grids = np.concatenate([random, corridors, closed, narrow])
    result = maze.walk(large, grids, LIMIT)
    assert (result.rounds > 0).all()
    assert (result.done != result.failed).all()
    for number, grid in enumerate(grids):
        events = maze.model_events(large, grid, int(result.rounds[number]))
        way = way_of(grid, events)
        assert result.done[number] == has_way(grid)
        if result.done[number]:
            assert grid.ravel()[way[-1]] == GOAL
            assert np.flatnonzero(result.path[number]).tolist() == sorted(way)
        else:
            # The search came back to the start cell, and the model gives no way.
            assert len(way) == 1 and not result.path[number].any()
    assert result.done[300:400].all()
    assert 20 < result.failed[400:500].sum() < 100 and 30 < result.failed[:300].sum() < 270
    assert 10 < result.failed[500:].sum() < 90


def test_the_search_of_some_drawn_mazes(small):
    # An open room: the search goes right first, then down.
    grid = maze.fit(maze.parse(OPEN_ROOM), 4, 5)
    result = maze.walk(small, grid, LIMIT)
    assert result.done[0] and result.backs[0] == 0
    assert np.flatnonzero(result.path[0]).tolist() == [0, 1, 2, 3, 8, 13]
    assert maze.draw(grid, np.flatnonzero(result.path[0])).splitlines()[:3] == [
        "Sooo#",
        "...o#",
        "...G#",
    ]
    # The drawing takes the way as a list of cells or as one True or False for each cell.
    assert maze.draw(grid, result.path[0]) == maze.draw(grid, np.flatnonzero(result.path[0]))
    # A detour: the way of the search is not the shortest way. The shortest way has 2 moves,
    # and the search makes 8 moves and takes none back.
    drawn = maze.parse(DETOUR)
    result = maze.walk(small, maze.fit(drawn, 4, 5), LIMIT)
    assert result.done[0] and (result.moves[0], result.backs[0]) == (8, 0)
    assert distances(drawn)[drawn == GOAL][0] == 2 and len(maze.escape(drawn)) == 9
    # Two dead ends: the search steps back from each cell of them.
    grid = maze.parse(DEAD_ENDS)
    events = maze.model_events(small, grid, int(maze.walk(small, grid, LIMIT).rounds[0]))
    assert events[:4] == [("move", 5), ("move", 0), ("back", 0), ("back", 5)]
    assert events[4:8] == [("move", 11), ("move", 12), ("move", 7), ("move", 2)]
    assert [cell for kind, cell in events if kind == "back"] == [0, 5]
    result = maze.walk(small, grid, LIMIT)
    assert result.done[0] and (result.moves[0], result.backs[0]) == (10, 2)
    assert np.flatnonzero(result.path[0]).tolist() == [2, 3, 4, 7, 9, 10, 11, 12, 14]
    # A goal behind a wall: the search enters each cell that it can come to and steps back
    # from each of them. Then it is in the start cell again and fails.
    grid = maze.fit(maze.parse(CLOSED_GOAL), 4, 5)
    result = maze.walk(small, grid, LIMIT)
    assert result.failed[0] and not result.done[0] and not result.path[0].any()
    assert (result.moves[0], result.backs[0]) == (8, 8)
    # A start with walls around it: the model fails with no move.
    grid = maze.fit(maze.parse(CLOSED_START), 4, 5)
    result = maze.walk(small, grid, LIMIT)
    assert result.failed[0] and (result.moves[0], result.backs[0]) == (0, 0)
    # A goal beside the start.
    grid = maze.fit(maze.parse("SG"), 4, 5)
    result = maze.walk(small, grid, LIMIT)
    assert result.done[0] and (result.moves[0], result.backs[0]) == (1, 0)
    assert np.flatnonzero(result.path[0]).tolist() == [0, 1]


def test_a_model_for_a_large_grid_walks_a_smaller_maze(large):
    # The smaller maze is in the corner of the large grid, with walls around it. The model
    # makes the moves of the program on the smaller maze.
    ways = 0
    for rows, columns in ((3, 3), (4, 7), (9, 2), (8, 8)):
        grids = maze.random_mazes(40, rows, columns, seed=rows + columns)
        fitted = np.stack([maze.fit(grid, 9, 9) for grid in grids])
        result = maze.walk(large, fitted, LIMIT)
        for number, grid in enumerate(grids):
            events = []
            way = maze.escape(grid, events)
            # The number of a cell in the large grid.
            in_large = [(kind, cell // columns * 9 + cell % columns) for kind, cell in events]
            rounds = int(result.rounds[number])
            assert maze.model_events(large, fitted[number], rounds) == in_large
            assert result.done[number] == (way is not None)
            assert result.failed[number] == (way is None)
            ways += way is not None
    assert 80 < ways < 150


def test_the_synapses_alone_hold_the_state_of_the_search(small, large):
    # With `wipe`, the run sets the y of all neurons to 0 at each rest of the search. Then only
    # the synapses are left. The model goes on and gives the same result.
    for fast, grids in (
        (small, maze.random_mazes(200, 4, 5, seed=9)),
        (large, maze.corridor_mazes(20, 9, 9, seed=10)),
    ):
        plain = maze.walk(fast, grids, LIMIT)
        wiped = maze.walk(fast, grids, LIMIT, wipe=True)
        assert (wiped.rounds > 0).all() and (plain.wipes == 0).all()
        for name in ("path", "done", "failed", "moves", "backs"):
            assert np.array_equal(getattr(plain, name), getattr(wiped, name))
        # The moves are the same ones in the same order, not only the same number of them.
        for number, grid in enumerate(grids):
            events = []
            maze.escape(grid, events)
            rounds = int(wiped.rounds[number])
            assert maze.model_events(fast, grid, rounds, wipe=True) == events
        # The record of a run sets the outputs to 0 as the run does: `quiet` starts to have
        # an output two times for each rest, one time before the wipe and one time after it.
        quiet = fast.model.groups["quiet"]

        def starts(wipe):
            y, _ = fast.record(tokens, rounds, [quiet], wipe=wipe)
            active = y[:, 0] > 0
            return int((active[1:] & ~active[:-1]).sum())

        for number in range(5):
            tokens, rounds = grids[number].ravel(), int(wiped.rounds[number])
            assert starts(quiet) == 2 * wiped.wipes[number]
            assert starts(None) == wiped.wipes[number]
        # There is one rest before each move, before each step back and at the end.
        assert np.array_equal(wiped.wipes, plain.moves + plain.backs + 1)
        assert (wiped.rounds > plain.rounds).all()
    assert plain.backs.max() > 5


def test_the_stack_in_the_synapses_is_the_way(small):
    # At the end of a run, the entry of the level k is the cell k of the way. The cells that
    # the search left have no entry.
    model = small.model
    groups = model.groups
    place = synapse_places(model)
    bias = int(groups["bias"])

    def on_bias(name):
        return [place[(int(neuron), bias)] for neuron in groups[name]]

    def on_levels(name):
        return np.array(
            [[place[(int(neuron), int(key))] for key in groups["depth"]] for neuron in groups[name]]
        )

    checked = 0
    for grid in maze.random_mazes(12, 4, 5, seed=11):
        events = []
        way = maze.escape(grid, events)
        state = kernel.sparse_start(model, grid)
        for _ in range(5000):
            new = kernel.sparse_step(model, state)
            if kernel.stopped(state, new):
                break
            state = new
        else:
            raise AssertionError("The run did not stop.")
        start = int(np.flatnonzero(grid.ravel() == START)[0])
        entered = {start} | {cell for kind, cell in events if kind == "move"}
        backs = [cell for kind, cell in events if kind == "back"]
        visited = np.zeros(20)
        visited[sorted(entered)] = 1
        assert np.array_equal(state.sigma[on_bias("visit")], visited)
        assert np.array_equal(state.sigma[on_bias("left")], np.bincount(backs, minlength=20))
        # The entries of each level, from the moves of the program. `step` writes the cell
        # that a move enters on the new level, and the start cell on the level 0. `unstep`
        # writes the cell that a step back leaves on the level of this cell. The two tables are
        # compared one by one: a write on a wrong level that is cancelled later is an error too.
        written = np.zeros((20, 20))
        cancelled = np.zeros((20, 20))
        written[start, 0] = 1
        cells = [start]
        for kind, cell in events:
            if kind == "move":
                cells.append(cell)
                written[cell, len(cells) - 1] += 1
            else:
                cancelled[cell, len(cells) - 1] += 1
                assert cells.pop() == cell
        assert np.array_equal(state.sigma[on_levels("step")], written)
        assert np.array_equal(state.sigma[on_levels("unstep")], cancelled)
        # The difference of the two is the way: stack[c, k] is 1 if the cell c is the entry
        # of the level k.
        expected = np.zeros((20, 20))
        expected[cells, np.arange(len(cells))] = 1
        assert np.array_equal(written - cancelled, expected)
        assert cells == (way if way is not None else [start])
        checked += len(backs) > 0
    assert checked > 3


def test_the_model_reads_one_token_in_each_round(small):
    model = small.model
    groups = model.groups
    bias, start = int(groups["bias"]), int(groups["start"])
    place = synapse_places(model)
    grid = maze.parse(DEAD_ENDS)
    tokens = grid.ravel()
    facts = {WALL: "wall", START: "origin", GOAL: "goal"}
    # The encoder gives one neuron for a token: the neuron of its kind and its cell. A free
    # cell gives none. The token of the last cell also gives the start neuron.
    for cell in range(20):
        for token in range(4):
            expected = np.zeros(model.count)
            if token:
                expected[groups[facts[token]][cell]] = 1
            if cell == 19:
                expected[start] = 1
            assert np.array_equal(kernel.encode(model, token, cell), expected)
    state = kernel.sparse_start(model, tokens)
    for cell in range(20):
        state = kernel.sparse_step(model, state)
        # The gates are closed: no neuron has an output, and only the bias has an input.
        assert not state.y.any()
        assert np.flatnonzero(state.x).tolist() == [bias]
        # The synapses hold the walls, the start and the goal of the cells so far.
        for token, name in facts.items():
            synapses = [place[(int(neuron), bias)] for neuron in groups[name]]
            expected = np.zeros(20)
            expected[: cell + 1] = tokens[: cell + 1] == token
            assert np.array_equal(state.sigma[synapses], expected)
        assert state.sigma.sum() == (tokens[: cell + 1] != FREE).sum() + (cell == 19)
    assert state.sigma[place[(start, bias)]] == 1
    # The search starts by itself: the bias has an output in the next round.
    state = kernel.sparse_step(model, state)
    assert np.flatnonzero(state.y).tolist() == [bias]
    y, _ = small.record(tokens, 21, np.arange(model.count))
    assert not y[:20].any() and np.flatnonzero(y[-1]).tolist() == [bias]


def test_the_three_forms_of_the_round_agree(small):
    model = small.model
    matrices = kernel.dense_matrices(model)
    for grid in (maze.parse(DEAD_ENDS), maze.fit(maze.parse(CLOSED_GOAL), 4, 5)):
        tokens = grid.ravel()
        rounds = int(maze.walk(small, grid, LIMIT).rounds[0])
        assert rounds > 100
        sums = small.checksums(tokens, rounds)
        assert np.array_equal(sums, reference_checksums(small, tokens, rounds))
        outputs, _ = small.record(tokens, rounds, np.arange(model.count))
        state = kernel.sparse_start(model, tokens)
        y = torch.zeros(model.count, dtype=torch.float64)
        sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
        for number in range(rounds):
            new = kernel.sparse_step(model, state)
            token = (tokens[number], number) if number < 20 else None
            x, y, sigma = kernel.dense_step(matrices, y, sigma, token)
            assert np.array_equal(x.numpy(), new.x) and np.array_equal(y.numpy(), new.y)
            assert np.array_equal(sigma.numpy()[model.gs_value, model.gs_key], new.sigma)
            assert np.array_equal(outputs[number], new.y)
            # The run stops in its last round and not before.
            assert kernel.stopped(state, new) == (number == rounds - 1)
            state = new


def test_the_path_neurons_are_silent_until_the_model_stops(small):
    grid = maze.parse(DEAD_ENDS)
    model = small.model
    rounds = int(maze.walk(small, grid, LIMIT).rounds[0])
    watched = np.concatenate([model.groups["path"], [model.groups["done"]]])
    y, _ = small.record(grid.ravel(), rounds, watched)
    first = int(np.flatnonzero(y[:, -1])[0])
    assert not y[:first].any()
    # `done` fires at a rest in the goal, the path neurons one round later. Then the run stops.
    assert not y[first, :-1].any() and y[first + 1, :-1].sum() == 9 and first + 3 == rounds
    # A run that the limit ends before this has no way and did not stop.
    early = maze.walk(small, grid, first)
    assert early.rounds[0] == -1 and not early.done[0] and not early.path.any()


def test_the_model_has_the_properties_of_the_family(large):
    model = large.model
    groups = model.groups
    # The weights of the round are whole numbers on edges between two neurons.
    for weights in (model.gx_weight, model.gy_weight):
        assert weights.dtype == np.int64 and (weights != 0).all()
    assert len(np.unique(model.gs_value * model.count + model.gs_key)) == len(model.gs_value)
    assert model.drive.sum() == 1
    # The weights that read the maze: a token is one of 4 numbers, and a place is a cell.
    assert model.token_emb.shape == (4, 22) and model.place_emb.shape == (81, 22)
    assert model.encoder.shape == (22, model.count)
    # The encoder writes only to the neurons of the walls, the start and the goal, and to the
    # start neuron. No edge of gx starts at one of them: while the model reads, only the bias
    # neuron has an input.
    targets = np.flatnonzero(model.encoder.any(axis=0))
    readers = np.concatenate(
        [[groups["start"]], groups["wall"], groups["origin"], groups["goal"]]
    )
    assert np.array_equal(targets, np.sort(readers))
    assert not np.isin(model.gx_source, readers).any()
    # A neighbor relation is an edge of gx from a cell to an option of the cell beside it. No
    # option reads a cell that is not beside its own cell.
    near = maze.neighbors(9, 9)
    owner = {int(neuron): cell for cell, line in enumerate(groups["option"]) for neuron in line}
    cell_of = {int(neuron): cell for cell, neuron in enumerate(groups["free"])}
    pairs = [
        (owner[int(target)], cell_of[int(source)])
        for target, source in zip(model.gx_target, model.gx_source, strict=True)
        if int(target) in owner and int(source) in cell_of
    ]
    expected = [(cell, int(other)) for cell in range(81) for other in near[cell] if other >= 0]
    assert sorted(pairs) == sorted(expected) and len(pairs) == 2 * (8 * 9 + 9 * 8)
    # The memory is in the synapses and it only adds: each synapse of the graph gs has the
    # weight 1 in the Hebbian rule. The activations are sparse.
    result = maze.walk(large, maze.corridor_mazes(50, 9, 9, seed=12), LIMIT)
    assert result.done.all()
    assert result.y_active.max() < 0.03 and result.x_active.max() < 0.15
    assert result.y_peak.max() < 0.05 and result.x_peak.max() < 0.25


def test_the_table_of_neighbors():
    # The table of the model, against the row and the column of each cell. The grids have
    # also one row or one column.
    for rows, columns in ((1, 2), (2, 1), (1, 5), (5, 1), (3, 4), (4, 3)):
        near = maze.neighbors(rows, columns)
        assert near.shape == (rows * columns, 4)
        for cell in range(rows * columns):
            row, column = divmod(cell, columns)
            up = cell - columns if row > 0 else -1
            right = cell + 1 if column < columns - 1 else -1
            down = cell + columns if row < rows - 1 else -1
            left = cell - 1 if column > 0 else -1
            assert near[cell].tolist() == [up, right, down, left]


def test_the_end_neurons_are_silent_before_the_end(small):
    # `done` and `failed` have an output only at the end of a run: not in a round before, also
    # not for one round, and never the two of them in one run.
    model = small.model
    ends = np.array([model.groups["done"], model.groups["failed"]])
    drawings = ("SG", "S.G", OPEN_ROOM, DETOUR, DEAD_ENDS, CLOSED_GOAL, CLOSED_START)
    grids = [maze.fit(maze.parse(drawing), 4, 5) for drawing in drawings]
    grids += list(maze.random_mazes(80, 4, 5, seed=17))
    failures = 0
    for grid in grids:
        rounds = int(maze.walk(small, grid, LIMIT).rounds[0])
        y, _ = small.record(grid.ravel(), rounds, ends)
        end = 0 if maze.escape(grid) is not None else 1
        failures += end
        assert not y[:, 1 - end].any()
        # `done` fires 2 rounds before the round that changes nothing: the round between is
        # for the `path` neurons. `failed` fires 1 round before it.
        assert np.flatnonzero(y[:, end]).tolist() == list(range(rounds - 3 + end, rounds))
    assert 10 < failures < 60


def test_an_event_is_one_neuron_in_one_round():
    # The list of the moves of the model has an error if two neurons fire in one round, if an
    # output is not 1, or if the first entry is not the start cell. Without this check, two
    # moves in one round would look like two moves in their order.
    fast = FastKernel(maze.build(1, 3))
    model = fast.model
    grid = maze.parse("S.G")
    rounds = int(maze.walk(fast, grid, LIMIT).rounds[0])
    expected = [("move", 1), ("move", 2)]
    assert maze.model_events(fast, grid, rounds) == expected
    watched = np.concatenate([model.groups["step"], model.groups["unstep"]])
    y, _ = fast.record(grid.ravel(), rounds, watched)
    assert maze.read_events(model, grid.ravel(), y) == expected
    first, second, third = np.flatnonzero(y.any(axis=1))
    # The two moves in one round.
    merged = y.copy()
    merged[second] += merged[third]
    merged[third] = 0
    assert maze.read_events(model, grid.ravel(), merged) == [("error", int(second) + 1)]
    # An output of 2.
    doubled = y.copy()
    doubled[third] *= 2
    events = maze.read_events(model, grid.ravel(), doubled)
    assert events == [("move", 1), ("error", int(third) + 1)]
    # A run that does not put the start cell on the level 0 first.
    late = y.copy()
    late[first] = 0
    assert maze.read_events(model, grid.ravel(), late) == [("error", 0), *expected]
    assert maze.read_events(model, grid.ravel(), np.zeros_like(y)) == [("error", 0)]


def test_wrong_mazes_are_refused(small):
    grid = maze.parse(DEAD_ENDS)
    for bad, message in (
        (np.zeros((4, 5), dtype=np.uint8), "one start and one goal"),
        (np.where(grid == FREE, START, grid), "one start and one goal"),
        (np.where(grid == GOAL, FREE, grid), "one start and one goal"),
        (np.where(grid == WALL, 4, grid), "from 0 to 3"),
        (grid.astype(np.int64) - 1, "from 0 to 3"),
        (grid.astype(np.float64), "whole number"),
        (grid[:3], "4 rows and 5 columns"),
        (grid.ravel()[:19], "4 rows and 5 columns"),
        # A grid of 5 by 4 cells has the number of cells of the model, but other neighbors.
        (grid.T, "4 rows and 5 columns"),
        (grid.reshape(2, 2, 5), "4 rows and 5 columns"),
    ):
        with pytest.raises(ValueError, match=message):
            maze.walk(small, bad, LIMIT)
    # The cells of a maze can also be a sequence, line by line.
    assert np.array_equal(maze.walk(small, grid.ravel(), LIMIT).path, maze.walk(small, grid).path)
    for rows, columns in ((1, 2), (2, 1), (1, 5), (5, 1), (3, 4), (4, 3)):
        assert maze.shape(maze.build(rows, columns)) == (rows, columns)
    # A cell that is no token is an error before the maze goes into a larger grid. The number
    # 256 would be a free cell as an 8-bit number.
    wide = grid.astype(np.uint16)
    wide[0, 0] = 256
    with pytest.raises(ValueError, match="from 0 to 3"):
        maze.fit(wide, 9, 9)
    # A maze of corridors with one room would have its goal in its start.
    with pytest.raises(ValueError, match="2 or more rooms"):
        maze.corridor_mazes(1, 3, 3, seed=0)
    for rows, columns in ((3, 5), (5, 3)):
        two_rooms = maze.corridor_mazes(3, rows, columns, seed=0)
        assert maze.walk(FastKernel(maze.build(rows, columns)), two_rooms, LIMIT).done.all()
    with pytest.raises(ValueError, match="one start and one goal"):
        maze.escape(np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="rows and columns"):
        maze.escape(grid.ravel())
    with pytest.raises(ValueError, match="2 or more cells"):
        maze.build(1, 1)
    with pytest.raises(ValueError, match="not larger"):
        maze.fit(grid, 3, 5)
    with pytest.raises(ValueError, match="odd numbers"):
        maze.corridor_mazes(1, 4, 5, seed=0)
    for bad in ("S.\n.G.", "S.x\n..G"):
        with pytest.raises(ValueError, match="drawing"):
            maze.parse(bad)
    # A run with no maze gives arrays with no line.
    empty = maze.walk(small, np.zeros((0, 20), dtype=np.uint8))
    assert empty.path.shape == (0, 20) and empty.rounds.shape == (0,)
    # A drawing gives its maze again.
    assert maze.draw(grid).split() == DEAD_ENDS.split()
    assert np.array_equal(maze.parse(maze.draw(grid)), grid)


def test_a_maze_of_corridors_has_one_way_between_two_rooms():
    for grid in maze.corridor_mazes(20, 9, 13, seed=13):
        free = grid != WALL
        assert grid[1, 1] == START and grid[7, 11] == GOAL
        assert not free[0].any() and not free[-1].any()
        assert not free[:, 0].any() and not free[:, -1].any()
        # A tree with all rooms: one cell less than two times the number of rooms.
        assert free[1::2, 1::2].all() and free.sum() == 2 * 4 * 6 - 1
        # The free cells make a tree: a walk from the start comes to each of them, and there
        # is one pair of free cells side by side less than free cells.
        assert (distances(grid)[free] >= 0).all()
        pairs = (free[1:] & free[:-1]).sum() + (free[:, 1:] & free[:, :-1]).sum()
        assert pairs == free.sum() - 1


def test_the_comparison_with_the_program_counts_the_mazes(small, tmp_path, monkeypatch):
    grids = maze.random_mazes(60, 4, 5, seed=14)
    counts = maze.compare(small, grids, LIMIT)
    assert counts["mazes"] == 60 and 0 < counts["way_out"] < 60
    assert counts["stopped"] == counts["same_answer"] == counts["same_moves"] == 60
    # With a small limit of rounds, some runs do not stop. They do not count as the same.
    short = maze.compare(small, grids, 60)
    assert 0 < short["stopped"] < 60
    assert short["same_answer"] == short["same_moves"] == short["stopped"]
    # A run that the limit ended counts with the rounds of the limit.
    assert short["rounds_max"] == 60 and 21 < short["rounds_mean"] < 60
    assert maze.compare(small, grids, 1)["rounds_mean"] == 1
    # The script writes the counts of its sets of mazes.
    monkeypatch.setattr(maze, "SETS", (("random walls", 3, 4, 50), ("corridors", 5, 7, 50)))
    file = tmp_path / "folder" / "summary.json"
    monkeypatch.setattr("sys.argv", ["maze", "--mazes", "20", "--summary-file", str(file)])
    maze.main()
    summary = json.loads(file.read_text())
    assert summary["seed"] == maze.SEED and len(summary["sets"]) == 2
    first, second = summary["sets"]
    assert (first["kind"], first["rows"], first["columns"]) == ("random walls", 3, 4)
    assert first["mazes"] == 20
    assert first["neurons"] == maze.build(3, 4).count
    assert second["kind"] == "corridors" and second["way_out"] == 20
    for part in summary["sets"]:
        assert part["stopped"] == part["same_answer"] == part["same_moves"] == 20
    for bad in ("0", "-3"):
        monkeypatch.setattr("sys.argv", ["maze", "--mazes", bad])
        with pytest.raises(SystemExit):
            maze.main()


def test_the_texts_of_the_notebook(small, large, tmp_path, monkeypatch):
    from bdh_sudoku.backtracking import maze_report as report
    from bdh_sudoku.backtracking.circuit import build as build_sudoku

    example = maze.parse(report.EXAMPLE)
    model = small.model
    assert f"**{model.count} neurons**" in report.size_text(model)
    # Each group of the model has a role. A group of the parts has the name of a part.
    table = report.groups_table(model)
    assert table.count("\n") == len(model.groups) + 1
    assert "| `depth` | 20 | the parts |" in table and "| `here` | 20 | the maze |" in table
    shared = report.shared_text(model, build_sudoku(2))
    assert "The maze model has 31 groups of neurons. 15 groups with 119 neurons" in shared
    assert "`bias`, `start`, `running`, `begin`, `activity`, `quiet`, `push`, `pop`" in shared
    reading = report.reading_table(model, example)
    assert "| 2 | (1, 2) | 1 (#) | `wall[1]` | 1 | 0 | 0 | 0 | 0 | 0 |" in reading
    assert "| 20 | (4, 5) | 0 (.) | `start` | 6 | 1 | 1 | 1 | 0 | 0 |" in reading
    assert "| 21 | - | - | - | 6 | 1 | 1 | 1 | 1 | 1 |" in reading
    # One search.
    run = report.trace(small, example)
    assert run["rounds"] == 142 and run["here"].shape == (142, 20)
    assert set(report.trace(small, example, names=("quiet",))) == {
        "rounds", "columns", "quiet", "at", "level",
    }
    text = report.walk_text(small, example)
    assert "stops after 142 rounds. It makes 10 moves and takes 2 of them back" in text
    assert ".#ooo\n.#o#o\nSoo#G\n.#.#." in text
    events = report.events_text(small, example)
    assert "to (2, 1), to (1, 1), back from (1, 1), back from (2, 1), to (3, 2)" in events
    assert "the same list" in events
    # A move and a step back take 9 rounds each.
    pulses = np.sort(np.concatenate([np.flatnonzero(run[name][:, 0]) for name in ("push", "pop")]))
    assert (np.diff(pulses) == 9).all() and len(pulses) == 12
    push, pop = report.push_table(run), report.pop_table(run)
    assert push.count("\n") == pop.count("\n") == 12
    assert "| 35 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | (2, 1) | (2, 1) | (3, 1) | 13 | 3 |" in push
    assert "| 53 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 2 | (1, 1) | (1, 1) | (1, 1) | 11 | 0 |" in pop
    stop = report.stop_text(small, run, example)
    assert "first output in the round 140" in stop and "in the round 141" in stop
    assert "The round 142 changes nothing" in stop and "the round -1" in stop
    closed = maze.fit(maze.parse(CLOSED_GOAL), 4, 5)
    assert "the maze has no way out" in report.walk_text(small, closed)
    # The texts of a run with no way out, and of a run with no move.
    run = report.trace(small, closed)
    stop = report.stop_text(small, run, closed)
    assert f"`failed` has its first output in the round {run['rounds'] - 1}" in stop
    assert "have no output in the run" in stop and f"The round {run['rounds']} changes" in stop
    blocked = maze.fit(maze.parse(CLOSED_START), 4, 5)
    run = report.trace(small, blocked)
    assert report.push_table(run) == "The run has no move."
    assert report.pop_table(run) == "The run takes no move back."
    assert "`failed` has its first output" in report.stop_text(small, run, blocked)
    # The figures.
    corridors = maze.corridor_mazes(1, 9, 9, seed=3)[0]
    figure, caption = report.maze_figure(large, corridors)
    assert figure.get_label() == "maze_search" and "a maze of 9 by 9 cells" in caption
    figure, caption = report.level_figure(report.trace(large, corridors, names=()))
    assert figure.get_label() == "maze_level" and "The level" in caption
    # The memory.
    stack = report.stack_table(model, example)
    assert "| 1 | (2, 1) (3, 2) | (2, 1) | (3, 2) |" in stack
    assert "`visit` has an entry for 11 cells and `left` has an entry for 2 of them" in stack
    memory = report.memory_text(small, maze.random_mazes(50, 4, 5, seed=15))
    assert memory.count("yes") == 3 and "NO" not in memory
    assert "the same moves and takes the same moves back, in the same order: yes" in memory
    checks = report.checks_text(small, [example, closed])
    assert checks.count("yes") == 2 and "NO" not in checks
    smaller = report.smaller_text(large, 9, 9, ((3, 3), (4, 7)), count=30, seed=16)
    assert smaller.count("| 30 |") == 4 and "| 3 by 3 |" in smaller
    # The results of the script.
    monkeypatch.setattr(maze, "SETS", (("random walls", 3, 4, 30), ("corridors", 5, 7, 30)))
    file = tmp_path / "summary.json"
    monkeypatch.setattr("sys.argv", ["maze", "--summary-file", str(file)])
    maze.main()
    summary = json.loads(file.read_text())
    text = report.results_text(summary)
    assert "**60 random mazes**" in text and text.count("**60**") == 2
    assert "stops by itself on 60 mazes" in text
    assert report.results_table(summary).count("\n") == 3
    activity = report.activity_text(summary)
    assert activity.count("\n") == 2 and "the mean of the mazes of a set" in activity
