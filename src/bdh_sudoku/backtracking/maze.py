"""A model that finds the way out of a maze with a depth-first search.

The maze is a grid of cells. A cell is free or a wall. One free cell is the start and one is the
goal. The search walks from the start. In each cell it takes the first direction, in the order
up, right, down, left, whose cell is free and new. If there is none, it steps back to the cell
before. It stops in the goal, or at the start with no direction left: then the maze has no way
out.

The model is made of the parts of `parts.py`, the same parts as the model for Sudoku:

- A move is a guess: it opens a level of the stack. The level 0 is the start cell.
- A cell with no free and new neighbor is a dead end. The search then takes the move back.
- The facts are in the synapses. The walls come from the tokens. `visit` holds the cells that
  the search entered, on the key `bias`. `step` holds the cell of each level, on the key of
  the level. `unstep` cancels this entry when the search steps back, and `left` writes on the
  key `bias` that the search left the cell.

The parts that are new here are the four neighbor relations of the grid, which are edges of
the graph, and the walls, which close them.

The model reads the maze as a sequence of tokens, one token in each round: one token for each
cell, line by line. `escape` is a normal program with the same search. The tests compare the
two: the model makes the same moves in the same order.

As a script, the module compares the model with the program on many random mazes and writes the
counts to `results/maze/summary.json`.
"""

import argparse
import dataclasses
import json
import time

import numpy as np

from bdh_sudoku.backtracking import parts
from bdh_sudoku.backtracking.fast import FastKernel
from bdh_sudoku.backtracking.parts import Circuit
from bdh_sudoku.paths import REPO_DIR

SUMMARY_FILE = "results/maze/summary.json"

# The seed of the random mazes of the script, and its sets of mazes: the kind, the rows, the
# columns and the number of mazes.
SEED = 20261209
SETS = (
    ("random walls", 8, 8, 100_000),
    ("random walls", 16, 16, 100_000),
    ("corridors", 15, 15, 20_000),
    ("corridors", 31, 31, 2_000),
)

# The tokens.
FREE, WALL, START, GOAL = 0, 1, 2, 3

# The directions of a move, in the order of the search: up, right, down, left.
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
# The directions in the order of the cells that they enter: up, left, right, down. A search
# with this order enters the free neighbor with the smallest number first. A model that
# learned its moves from mazes and their ways has this order (`maze_answers.py`), and
# `escape` with this order is the program of its comparison.
CELL_ORDER = tuple(sorted(DIRECTIONS))

# The number of rounds for which the model looks back for a write. See `parts.Search`. If the
# last write of a move or of a step back is at the round s, `here` has the new place of the search
# at s + 2, `option` at s + 3, `move` at s + 4 and `can_move` at s + 5. `quiet` is 1 again from
# the round s + WINDOW + 2. Thus the window is 3: a shorter one lets the search go on with an old
# place.
WINDOW = 3

# The role of each group of neurons.
ROLES = parts.ROLES | {
    "start": "The token of the last cell makes it active. Its synapse opens the plain gates.",
    "wall": "The token of a wall makes the neuron of its cell active.",
    "origin": "The token of the start makes the neuron of its cell active.",
    "goal": "The token of the goal makes the neuron of its cell active.",
    "depart": "Reads the start cell from the synapses, one time.",
    "visit": "Writes that the search entered a cell (key: bias).",
    "step": "Writes the cell of a level (key: the level).",
    "unstep": "Reads and cancels the cell of a level when the search steps back.",
    "left": "Writes that the search stepped back from a cell (key: bias).",
    "free": "1 if the cell is no wall and the search did not enter it.",
    "here": "1 for the cell of the current level: the place of the search.",
    "option": "1 for a direction from the place of the search to a free cell.",
    "move": "1 for the first option of the four directions: the next move.",
    "can_move": "1 if there is a next move.",
    "arrive": "1 for the place of the search if it is the goal.",
    "arrived": "1 if the search is in the goal.",
    "push": "Pulses that make a move and go down one level.",
    "pop": "Pulses that take the last move back and go up one level.",
    "rise": "Writes that a move opened a level (key: bias).",
    "done": "1 if the search is at rest in the goal.",
    "failed": "1 if the search is at rest in the start cell with no move: no way out.",
    "path": "1 for each cell of the way from the start to the goal, only when `done` is 1.",
}


def neighbors(rows, columns):
    """Return the neighbor of each cell in each direction (cells, 4), or -1 at the border."""
    row, column = np.divmod(np.arange(rows * columns), columns)
    near = np.full((rows * columns, 4), -1, dtype=np.int64)
    for direction, (down, right) in enumerate(DIRECTIONS):
        other_row, other_column = row + down, column + right
        inside = (0 <= other_row) & (other_row < rows)
        inside &= (0 <= other_column) & (other_column < columns)
        near[inside, direction] = (other_row * columns + other_column)[inside]
    return near


def build(rows, columns):
    """Return the model for the mazes of a grid with this number of rows and columns."""
    cells = rows * columns
    if rows < 1 or columns < 1 or cells < 2:
        raise ValueError("A maze needs 2 or more cells.")
    c = Circuit(4, cells)
    # The start neuron is active only in the round that reads the token of the last cell. Then
    # the bias neuron has an output, and `begin` gives three pulses, one after the other.
    begin = parts.begin(c, 3)
    kinds = rules(c, begin, rows, columns)
    # A neuron of these groups is active only in the round that reads the token of its cell, if
    # the token is of its kind.
    parts.read_grid(c, np.stack(kinds, axis=1), rows, columns)
    return c.model()


def rules(c, begin, rows, columns, search=None):
    """Give a circuit the walk in a maze and the search. Return the neurons `wall`, `origin`
    and `goal`.

    `c` is a `parts.Circuit` or a `parts.Task`, and `begin` has its three pulses of
    `parts.begin`. The caller must make the neuron of each wall, of the start and of the goal
    active for one round, before the start neuron of `c` is active. With `search`, the task
    uses this search of a circuit with more than one task, and makes no search of its own.
    """
    cells = rows * columns
    if rows < 1 or columns < 1 or cells < 2:
        raise ValueError("A maze needs 2 or more cells.")
    # The way from the start has one cell for each level. Thus it has no more levels than cells.
    levels = cells
    near = neighbors(rows, columns)
    cell, direction = np.nonzero(near >= 0)
    target = near[cell, direction]
    g, one, plain = c.g, c.one, c.plain

    # --- The maze ---------------------------------------------------------------------------
    # Each wall, the start and the goal become a synapse on the bias key.
    wall = g.neurons("wall", cells)
    origin = g.neurons("origin", cells)
    goal = g.neurons("goal", cells)
    for fact in (wall, origin, goal):
        c.remember(fact)

    # --- The walk in memory -----------------------------------------------------------------
    depart = g.neurons("depart", cells)
    visit = plain("visit", cells)
    step = plain("step", cells)
    unstep = g.neurons("unstep", cells)
    left = g.neurons("left", cells)
    c.remember(visit)
    c.remember(left)

    # A cell is free if it is no wall and the search did not enter it. The search does not
    # enter a cell two times: the entry of `visit` stays when the search steps back.
    free = g.neurons("free", cells)
    g.excite(free, one)
    c.open_unless(free, wall)
    g.gate(free, visit, -1)

    # `here` reads the cell of the current level. It asks this question in each round.
    here = g.neurons("here", cells)
    g.excite(here, one)
    c.open_if(here, step, unstep)

    # --- The choice of the next move --------------------------------------------------------
    # An option is a direction from the place of the search to a free cell. The neighbor
    # relations of the grid are these edges. A direction that leaves the grid has no edge.
    option = plain("option", cells, 4)
    g.excite(option[cell, direction], here[cell])
    g.excite(option[cell, direction], free[target])
    g.excite(option[cell, direction], one, -1)
    # The first option of the four directions wins: `parts.first_of` gives the weights, the
    # same ones for each cell. A direction inhibits each later one.
    move = plain("move", cells, 4)
    first = parts.first_of(4)
    winner, source = np.nonzero(first)
    g.excite(move[:, winner], option[:, source], first[winner, source])
    can_move = plain("can_move")
    g.excite(can_move, move)

    # --- The goal ---------------------------------------------------------------------------
    arrive = g.neurons("arrive", cells)
    g.excite(arrive, here)
    c.open_if(arrive, goal)
    arrived = plain("arrived")
    g.excite(arrived, arrive)

    # --- The control ------------------------------------------------------------------------
    # `parts.Search` has the stack of levels and the detector of a rest. The search is at rest
    # when the place of the search and its options are final. A rest has three ends:
    # - a move, if the search is not in the goal and there is an option,
    # - a step back, if the search is not in the goal and there is no option,
    # - a stop, if the search is in the goal.
    search = parts.search_for(c, levels, begin, WINDOW, search)
    search.writes(visit)
    search.writes(unstep)
    # `depart` fires 3 rounds after the first pulse of `begin`, and the start cell is in the
    # memory one round later. `depart` counts as activity: without it, the window would end in
    # between, and the search would be at rest before it has a place.
    search.writes(depart)
    search.guess_if(yes=[can_move], no=[arrived])
    search.back_if(no=[can_move, arrived])
    search.done_if(yes=[arrived])
    push, pop = search.push, search.pop
    for entry in (step, unstep):
        search.keep(entry)

    # --- The moves in memory ----------------------------------------------------------------
    # `depart` reads the start cell when the level 0 is ready. It does not fire if the search
    # entered the start cell already: `begin` fires again if all y become 0 during a run.
    g.excite(depart, begin[2])
    c.open_if(depart, origin, visit)
    # `visit` and `step` have the same inputs. Thus they write the same cell, one on the bias
    # key and one on the level key.
    # Push at t: they fire at t + 3 for the cell that the move enters. The entry of `step` goes
    # to the new level, which is the key from t + 4.
    for writer in (visit, step):
        g.excite(writer[target], move[cell, direction])
        g.excite(writer, push[2])
        g.excite(writer, one, -1)
        # The start cell is the cell of the level 0. No move enters it.
        g.excite(writer, depart, 2)
    # Pop at t: `unstep` and `left` fire at t + 3 for the cell of the level. `unstep` cancels
    # the entry of `step`. The level is the key until t + 4.
    for eraser in (unstep, left):
        g.excite(eraser, pop[2])
        c.open_if(eraser, step, unstep)

    # --- The answer -------------------------------------------------------------------------
    # The way from the start to the goal has the cells that the search entered and did not
    # leave.
    path = g.neurons("path", cells)
    g.excite(path, search.done)
    c.open_if(path, visit, left)

    return wall, origin, goal


def shape(model):
    """Return the rows and the columns of the grid of a model of `build`.

    The table `place_emb` has them: its first number after the kinds of tokens is 1 for each
    cell of the first row (see `parts.read_grid`).
    """
    columns = int(model.place_emb[:, model.vocab - 1].sum())
    return model.places // columns, columns


def checked_mazes(mazes, rows, columns):
    """Return some mazes as token sequences (mazes, cells) after a check.

    `mazes` is one grid (rows, columns) or some grids (mazes, rows, columns). A maze can also
    be the sequence of its cells, line by line: (cells,) or (mazes, cells). A grid with other
    numbers of rows and columns is an error, also if it has the same number of cells.
    """
    mazes = np.asarray(mazes)
    cells = rows * columns
    if not mazes.size:
        return np.zeros((0, cells), dtype=np.uint8)
    grids = mazes.ndim in (2, 3) and mazes.shape[-2:] == (rows, columns)
    sequences = mazes.ndim in (1, 2) and mazes.shape[-1] == cells
    if not grids and not sequences:
        raise ValueError(f"A maze must be a grid of {rows} rows and {columns} columns.")
    mazes = mazes.reshape(-1, cells)
    if not np.issubdtype(mazes.dtype, np.integer):
        raise ValueError("A cell of a maze must be a whole number.")
    if not 0 <= mazes.min() <= mazes.max() <= GOAL:
        raise ValueError(f"A cell of a maze must be a number from 0 to {GOAL}.")
    if ((mazes == START).sum(axis=1) != 1).any() or ((mazes == GOAL).sum(axis=1) != 1).any():
        raise ValueError("A maze must have one start and one goal.")
    return mazes


def fit(maze, rows, columns):
    """Return a maze (rows, columns) with the smaller `maze` in its corner and walls around it.

    A model for a large grid can then walk a small maze: the walls close the rest of the grid.
    """
    maze = np.asarray(maze)
    if maze.ndim != 2 or maze.shape[0] > rows or maze.shape[1] > columns:
        raise ValueError("The maze must be a grid that is not larger than the rows and columns.")
    # The check is here, before the cells become 8-bit numbers: a number such as 256 must not
    # become a free cell on the way.
    checked_mazes(maze, *maze.shape)
    large = np.full((rows, columns), WALL, dtype=np.uint8)
    large[: maze.shape[0], : maze.shape[1]] = maze
    return large


def random_mazes(count, rows, columns, seed):
    """Return random mazes (count, rows, columns). Many of them have no way out.

    Each maze has its own share of walls, from none to a half of the cells.
    """
    rng = np.random.default_rng(seed)
    mazes = np.zeros((count, rows * columns), dtype=np.uint8)
    for maze in mazes:
        maze[rng.random(len(maze)) < rng.uniform(0, 0.5)] = WALL
        maze[rng.choice(len(maze), size=2, replace=False)] = (START, GOAL)
    return mazes.reshape(count, rows, columns)


def corridor_mazes(count, rows, columns, seed):
    """Return random mazes of corridors (count, rows, columns). The sizes must be odd numbers.

    A maze has a wall around it and rooms at the odd rows and columns. The corridors make a
    tree: there is one way between each two rooms. The start is the first room and the goal is
    the last room.
    """
    if rows < 3 or columns < 3 or rows % 2 == 0 or columns % 2 == 0:
        raise ValueError("A maze of corridors needs odd numbers of rows and columns, 3 or more.")
    if rows == 3 and columns == 3:
        raise ValueError("A maze of corridors needs 2 or more rooms: 3 by 5 cells or more.")
    rng = np.random.default_rng(seed)
    mazes = np.full((count, rows, columns), WALL, dtype=np.uint8)
    for maze in mazes:
        maze[1, 1] = FREE
        rooms = [(1, 1)]
        while rooms:
            row, column = rooms[-1]
            ways = [
                (down, right)
                for down, right in DIRECTIONS
                if 0 < row + 2 * down < rows
                and 0 < column + 2 * right < columns
                and maze[row + 2 * down, column + 2 * right] == WALL
            ]
            if not ways:
                rooms.pop()
                continue
            down, right = ways[rng.integers(len(ways))]
            maze[row + down, column + right] = FREE
            maze[row + 2 * down, column + 2 * right] = FREE
            rooms.append((row + 2 * down, column + 2 * right))
        maze[1, 1] = START
        maze[rows - 2, columns - 2] = GOAL
    return mazes


# The symbols of a drawing of a maze, in the order of the tokens.
SYMBOLS = ".#SG"


def parse(drawing):
    """Return the maze (rows, columns) of a drawing: one line of symbols for each row.

    The symbols are `.` for a free cell, `#` for a wall, `S` for the start and `G` for the goal.
    """
    lines = [line.strip() for line in drawing.strip().splitlines()]
    if len({len(line) for line in lines}) != 1 or any(set(line) - set(SYMBOLS) for line in lines):
        raise ValueError("A drawing has lines of the same length with the symbols . # S G only.")
    return np.array([[SYMBOLS.index(symbol) for symbol in line] for line in lines], dtype=np.uint8)


def draw(maze, path=None):
    """Return the drawing of a maze. With `path`, each free cell of the path is an `o`.

    `path` is a list of cell numbers, as `escape` gives it, or one True or False for each
    cell, as `walk` gives it.
    """
    maze = np.asarray(maze)
    symbols = np.array(list(SYMBOLS))[maze]
    if path is not None:
        path = np.asarray(path)
        if path.dtype == bool:
            on_path = path.reshape(maze.size)
        else:
            on_path = np.zeros(maze.size, dtype=bool)
            on_path[path.astype(np.int64)] = True
        symbols[on_path.reshape(maze.shape) & (maze == FREE)] = "o"
    return "\n".join("".join(line) for line in symbols)


def escape(maze, events=None, directions=DIRECTIONS):
    """Return the way from the start to the goal as a list of cells, or None if there is none.

    This is the search of the model as a normal program. `maze` is a grid (rows, columns) of
    tokens. If `events` is a list, the search adds each move to it as ("move", cell) and each
    step back as ("back", cell), in their order. The cell of a step back is the cell that the
    search leaves. `directions` has the four directions in the order of the search: that
    of the hand-written model, or another one (`CELL_ORDER`).

    The program finds the neighbors of a cell from its row and its column. It does not use the
    table `neighbors` of the model. The order can be any iterable: the search reads it once
    and keeps it, as it tries the directions again in each cell.
    """
    directions = tuple(directions)
    maze = np.asarray(maze)
    if maze.ndim != 2:
        raise ValueError("The maze must be a grid of rows and columns.")
    rows, columns = maze.shape
    tokens = checked_mazes(maze, rows, columns)[0]
    if events is None:
        events = []
    way = [int(np.flatnonzero(tokens == START)[0])]
    entered = {way[0]}
    while tokens[way[-1]] != GOAL:
        row, column = divmod(way[-1], columns)
        for down, right in directions:
            if not (0 <= row + down < rows and 0 <= column + right < columns):
                continue
            other = (row + down) * columns + column + right
            if tokens[other] != WALL and other not in entered:
                entered.add(other)
                way.append(other)
                events.append(("move", other))
                break
        else:
            if len(way) == 1:
                return None
            events.append(("back", way.pop()))
    return way


@dataclasses.dataclass(frozen=True)
class Walks:
    """The result of the model for some mazes. The arrays have one line for each maze."""

    path: np.ndarray  # (n, cells), True for each cell of the way from the start to the goal.
    rounds: np.ndarray  # The round in which the model stopped changing, or -1 for none.
    done: np.ndarray  # True if the neuron `done` is active at the end.
    failed: np.ndarray  # True if the neuron `failed` is active at the end.
    moves: np.ndarray  # The number of moves.
    backs: np.ndarray  # The number of moves that the model took back.
    x_active: np.ndarray  # The mean part of the neurons with x > 0 in a round.
    y_active: np.ndarray  # The same for y.
    max_sigma: np.ndarray  # The largest synapse.
    x_peak: np.ndarray  # The largest part of the neurons with x > 0 in one round.
    y_peak: np.ndarray  # The same for y.
    wipes: np.ndarray  # The number of times that the run set each y to 0 (see `walk`).


def walk(fast, mazes, max_rounds=None, threads=None, wipe=False):
    """Run the model on each maze and return its `Walks`.

    `fast` is the `FastKernel` of a model of `build`. The model gets only the tokens of a
    maze: one token for each cell. `max_rounds` is a limit of rounds for each maze. With None,
    there is no limit: each run goes on until a round with no token changes nothing. With
    `wipe`, the run sets the y of all neurons to 0 at each rest of the search. The model must
    then go on from the synapses alone.
    """
    model = fast.model
    groups = model.groups
    mazes = checked_mazes(mazes, *shape(model))
    watch = [groups["push"][0], groups["pop"][0]]
    read = np.concatenate([groups["path"], [groups["done"], groups["failed"]]])
    wipe = groups["quiet"] if wipe else None
    runs = fast.run(mazes, max_rounds, watch, read, threads, wipe=wipe)
    return walks(runs, model.count, max_rounds)


def walks(runs, count, max_rounds=None):
    """Return the `Walks` of some runs of a model with `count` neurons.

    The runs watch the first `push` neuron and the first `pop` neuron. They read the `path`
    neurons, then `done` and `failed`.
    """
    # A run that the limit ended has no round without a change. It did `max_rounds` rounds.
    rounds = np.where(runs.rounds < 0, max_rounds or 0, runs.rounds)
    return Walks(
        runs.active[:, :-2],
        runs.rounds,
        runs.active[:, -2],
        runs.active[:, -1],
        runs.watched[:, 0],
        runs.watched[:, 1],
        runs.x_active / rounds / count,
        runs.y_active / rounds / count,
        runs.max_sigma,
        runs.x_peak / count,
        runs.y_peak / count,
        runs.wipes,
    )


def model_events(fast, maze, rounds, wipe=False):
    """Return the moves of the model and the moves that it takes back, in their order.

    The form is the form of the list `events` of `escape`. A move is a round in which a `step`
    neuron fires. The model takes a move back when an `unstep` neuron fires. The first `step` of
    a run is not a move: it puts the start cell on the level 0.

    An event is one neuron with the output 1 in a round. A round with two of these neurons, or
    with another output, gives the event ("error", round). So does a run whose first `step` is
    not the start cell. Such a list is not equal to a list of `escape`.

    With `wipe`, the run sets the y of all neurons to 0 at each rest of the search, as in
    `walk`.
    """
    model = fast.model
    tokens = checked_mazes(maze, *shape(model))[0]
    numbers = [model.groups[name] for name in ("step", "unstep")]
    wipe = model.groups["quiet"] if wipe else None
    y, _ = fast.record(tokens, rounds, np.concatenate(numbers), wipe=wipe)
    return read_events(model, tokens, y)


def read_events(model, tokens, y):
    """Return the events of `model_events` from the outputs y (rounds, 2 * cells) of the
    `step` neurons and the `unstep` neurons in each round of a run."""
    return firing_events(model.places, int(np.flatnonzero(tokens == START)[0]), y)


def firing_events(cells, origin, y):
    """Return the events of `model_events` for a maze with this number of cells and this start
    cell, from the outputs y (rounds, 2 * cells) of the `step` and the `unstep` neurons."""
    events = []
    for number in np.flatnonzero(y.any(axis=1)):
        neurons = np.flatnonzero(y[number])
        if len(neurons) != 1 or y[number, neurons[0]] != 1:
            events.append(("error", int(number) + 1))
            continue
        kind = "move" if neurons[0] < cells else "back"
        events.append((kind, int(neurons[0]) % cells))
    if events[:1] != [("move", origin)]:
        return [("error", 0), *events]
    return events[1:]


def compare(fast, mazes, max_rounds=None, threads=None, directions=DIRECTIONS):
    """Run the model and the program `escape` on each maze. Return counts of their agreement
    (see `agreement`). `mazes` has the form (mazes, rows, columns)."""
    mazes = np.asarray(mazes)
    result = walk(fast, mazes, max_rounds, threads)

    def events_of(number):
        return model_events(fast, mazes[number], int(result.rounds[number]))

    return agreement(mazes, result, events_of, max_rounds, directions)


def agreement(mazes, result, events_of, max_rounds=None, directions=DIRECTIONS):
    """Return counts of the agreement of some runs of a model with the program `escape`.

    `mazes` has the form (mazes, rows, columns). `result` has the `Walks` of the model for the
    mazes, and `max_rounds` is the limit of rounds of its runs. `events_of(number)` gives the
    moves of the run of the maze `number`, in the form of the events of `escape`.
    `directions` is the order of the directions of the program. The result is a dictionary:

    - `mazes`: the number of mazes, and `way_out`: how many have a way out for the program.
    - `stopped`: the runs of the model that stopped by themselves.
    - `same_answer`: the mazes where the model gives the answer of the program: the same cells
      of the way, or no way with `failed`. The order of the cells of a way is no part of
      this count: `same_moves` has it.
    - `same_moves`: the mazes where the model makes the moves of the program and takes back
      the same moves, in the same order.
    - numbers of the runs of the model: the rounds, the moves, the steps back, the largest
      synapse and the parts of the neurons with x > 0 and with y > 0. A run that the limit
      ended counts with the rounds of the limit. A part is the mean of the mazes, and the part
      of a maze is the mean of its rounds.
    """
    mazes, directions = np.asarray(mazes), tuple(directions)
    rounds = np.where(result.rounds < 0, max_rounds or 0, result.rounds)
    way_out = same_answer = same_moves = 0
    for number, maze in enumerate(mazes):
        events = []
        way = escape(maze, events, directions)
        expected = np.zeros(maze.size, dtype=bool)
        if way is not None:
            expected[way] = True
        stopped = result.rounds[number] > 0
        way_out += way is not None
        same_answer += bool(
            stopped
            and np.array_equal(result.path[number], expected)
            and result.done[number] == (way is not None)
            and result.failed[number] == (way is None)
        )
        if stopped:
            same_moves += events_of(number) == events
    return {
        "mazes": len(mazes),
        "way_out": int(way_out),
        "stopped": int((result.rounds > 0).sum()),
        "same_answer": int(same_answer),
        "same_moves": int(same_moves),
        "rounds_mean": float(rounds.mean()),
        "rounds_max": int(rounds.max()),
        "moves_max": int(result.moves.max()),
        "backs_max": int(result.backs.max()),
        "max_sigma": int(result.max_sigma.max()),
        "x_active": float(result.x_active.mean()),
        "y_active": float(result.y_active.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mazes", type=int, help="Use at most this number of mazes in a set.")
    parser.add_argument("--summary-file", default=SUMMARY_FILE)
    arguments = parser.parse_args()
    if arguments.mazes is not None and arguments.mazes < 1:
        parser.error("--mazes must be 1 or more.")
    sets = []
    for kind, rows, columns, count in SETS:
        count = count if arguments.mazes is None else min(count, arguments.mazes)
        start_time = time.monotonic()
        model = build(rows, columns)
        make = corridor_mazes if kind == "corridors" else random_mazes
        counts = compare(FastKernel(model), make(count, rows, columns, SEED))
        sizes = {"kind": kind, "rows": rows, "columns": columns, "neurons": model.count}
        sizes |= {"gx_edges": len(model.gx_weight), "gy_edges": len(model.gy_weight)}
        sizes |= {"gs_synapses": len(model.gs_value)}
        sets.append(sizes | counts | {"seconds": round(time.monotonic() - start_time)})
        print(
            f"{rows} by {columns}, {kind}: the same moves on {counts['same_moves']} of "
            f"{counts['mazes']} mazes.",
            flush=True,
        )
    summary_file = REPO_DIR / arguments.summary_file
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps({"seed": SEED, "sets": sets}, indent=2) + "\n")


if __name__ == "__main__":
    main()
