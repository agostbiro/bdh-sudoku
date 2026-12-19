"""Mazes and their ways out as the source of a training, with no teacher.

A **maze** is a grid of cells. A cell is free or a wall, one free cell is the start and one
is the goal (`maze.py`). An **answer** of a maze is a **way**: cells from the start to the
goal, each one a neighbor of the cell before it, none a wall and none two times. In
`trained.py` and in the training of `inner.SHARED_CHAINS`, the teacher gives the target of
each example: the rule function of a normal search program (`trained.maze_roles`), which
finds the neighbors of a cell from its row and its column. The functions here make
examples from mazes and their ways, and no function here calls that rule function.

- `planted` makes mazes with a way each. The way comes first: a random walk in the grid.
  Then each cell that is not on the way is a wall or free, at random. No program solves a
  maze.
- `steps` makes the states of the **steps** of the ways: the search is in a cell of a
  way, it entered the cells of the way before this cell, and the step enters the next
  cell of the way.
- `common` reads the states of the steps and returns what the steps into a cell have in
  common: the neurons of the state that were on in each of them, and those that were on
  in none. It is not told what a row, a column or a free cell is. With ways enough, the
  steps into a cell have two things in common: the search was in one of some cells, which
  are the neighbors of the cell in the grid, and the cell was free. The first of the two
  is the **links**: the pairs of two cells of which the second follows the first in a way
  (`links`). `misfits` counts the steps of other ways that are no links: it reads the
  pairs of cells only. `misfit_steps` counts the steps of other ways that do not have
  each common thing: it reads the mazes too, so it sees a cell that was not free.
- `possible` says for a state which cells a step can enter: those whose common things the
  state has.
- `states` makes states of a search from the mazes and their ways: the search is in a cell
  of the way, and it entered the cells of the way before this cell. In a part of the
  states some more cells count as entered, at random. They are made up: a search need
  not reach each of them.
- `move_roles` gives the roles of the rule neurons in a state: the search enters the first
  cell that it can enter (`possible`). `link_roles` is the same rule as sums that a person
  wrote, with the links and with the free cells: no lesson calls it, and it is a check.
  The role `arrived` does not come from the ways: it says that the search is in the goal.

A way gives no order of the neighbors of a cell. A depth-first search may try each free
neighbor that it did not enter: such a cell can be a dead end, and then it is no step of a
way. A way does not say which of them a search tries first. The rule that the search
enters the first free neighbor is the rule of the search of a program, and `move_roles`
takes the order of the cells for it, which the order of the neurons of the model gives.
The hand-written model and the teacher have another order: up, right, down, left. In the
order of the cells the directions are up, left, right, down (`maze.CELL_ORDER`). So a
model with these targets makes another search than the hand-written model: it finds a way
out of the same mazes, and for some of them another way.

`inner.py` uses these functions for a chain of the maze whose `Chain.source` is "answers".
"""

import numpy as np

from bdh_sudoku.backtracking import maze

# The most states of `states` for one maze: as many as the teacher keeps of one search
# (`trained.search_states`).
KEEP = 48
# The chance that a state of `states` gets a random mask of more entered cells. The mask
# can be empty: fewer states than this share get such a cell.
STRAYED = 0.5


def planted(count, size, seed):
    """Return `count` made-up mazes with a way each: the mazes (count, rows, columns) as
    tokens of `maze.py`, and the ways, a list with the cells of each way in their order.

    The way of a maze comes first. It starts in a random cell and goes to a random neighbor
    that it did not enter, until it has a random number of cells or no such neighbor. Its
    first cell is the start and its last cell is the goal. Each other cell of the grid is
    then a wall with a chance that is random for each maze, from 0 to 1. So no program
    solves a maze. A maze can have more ways than this one.

    The mazes have the sizes of those of the teacher (`trained.problems`): one of three
    has the grid of the model. Each other one has a random number of rows, from 1 to the
    rows of the model, and a random number of columns, from 1 to its columns: a smaller
    grid is in the corner of the grid with walls around it, and the draw can give the
    whole grid too. A grid of one cell has no way: such a maze has the grid of the model.
    So more than one of three mazes have the whole grid. A way has 2 cells or more.

    The function knows the rows and the columns: it makes the mazes. What reads the ways
    (`links`) does not.
    """
    rng = np.random.default_rng(seed)
    mazes = np.full((count, size.rows, size.columns), maze.WALL, dtype=np.uint8)
    ways = []
    for number in range(count):
        rows, columns = size.rows, size.columns
        if number % 3:
            rows, columns = int(rng.integers(1, rows + 1)), int(rng.integers(1, columns + 1))
        if rows * columns < 2:
            rows, columns = size.rows, size.columns
        length = int(rng.integers(2, rows * columns + 1))
        place = int(rng.integers(rows)), int(rng.integers(columns))
        way = [place]
        while len(way) < length:
            near = [
                (place[0] + down, place[1] + right)
                for down, right in maze.DIRECTIONS
                if 0 <= place[0] + down < rows and 0 <= place[1] + right < columns
            ]
            near = [cell for cell in near if cell not in way]
            if not near:
                break
            place = near[int(rng.integers(len(near)))]
            way.append(place)
        grid = mazes[number, :rows, :columns]
        grid[rng.random((rows, columns)) >= rng.random()] = maze.FREE
        for row, column in way:
            grid[row, column] = maze.FREE
        grid[way[0]], grid[way[-1]] = maze.START, maze.GOAL
        ways.append(np.array([row * size.columns + column for row, column in way]))
    return mazes, ways


def links(ways, cells):
    """Return the links of some ways as a table (cells, cells): True at (a, b) if the cell
    b follows the cell a in a way. The function reads the numbers of the cells only: it is
    not told which cells are neighbors in the grid."""
    found = np.zeros((cells, cells), dtype=bool)
    for way in ways:
        way = np.asarray(way, dtype=np.int64)
        found[way[:-1], way[1:]] = True
    return found


def known_links(rows, columns):
    """Return the links that the grid gives: the pairs of two neighbors, in the form of
    `links`. This is a check: no training reads it."""
    near = maze.neighbors(rows, columns)
    cell, direction = np.nonzero(near >= 0)
    found = np.zeros((rows * columns, rows * columns), dtype=bool)
    found[cell, near[cell, direction]] = True
    return found


class NoGrid(ValueError):
    """The links are not those of a grid of rows and columns (`grid_of`)."""


def _far(found, start):
    """Return the number of links of the shortest way from the cell `start` to each cell
    along the links, and -1 for a cell with no such way."""
    far = np.full(len(found), -1, dtype=np.int64)
    far[start] = 0
    edge = [start]
    while edge:
        after = []
        for cell in edge:
            for other in np.flatnonzero(found[cell]):
                if far[other] < 0:
                    far[other] = far[cell] + 1
                    after.append(int(other))
        edge = after
    return far


def grid_of(found):
    """Return a row and a column for each cell (cells, 2), from the links alone: two cells
    with a link are then one step apart in a row or in a column, and no other two cells
    are. The function is not told the rows and the columns of the grid: it reads which
    cells have a link, and the numbers of the cells for the choice of a corner.

    A corner of a grid is a cell with two links. The first corner is the one with the
    smallest number, and the second one is another corner: the one with the smallest
    number for which the check below holds. The column of a cell is how far it is from
    the first corner towards the second one, and its row is how far it is from the line
    of these two: both follow from the numbers of links of the shortest ways from the two
    corners to the cell. For the cells of a model, which are numbered row by row, these
    are the row and the column of the model.

    A grid of one row or of one column is a line: its end with the smallest number is the
    column 0, and each cell is in the row 0. One cell alone is in the row 0 and the
    column 0.

    The check: the positions fill a grid, and the links are its pairs of two neighbors.
    Links that are not those of such a grid are a `NoGrid`: a link in one direction only,
    a missing link, or a link between two cells that are not one step apart.
    """
    found = np.asarray(found, dtype=bool)
    cells = len(found)
    if found.shape != (cells, cells) or not cells:
        raise ValueError("The links have a line and a column for each cell.")
    if (found != found.T).any() or found.diagonal().any():
        text = "The links are no grid: a link has no link back, or a cell has one"
        raise NoGrid(f"{text} to itself.")
    if cells == 1:
        return np.zeros((1, 2), dtype=np.int64)
    count = found.sum(axis=1)
    least = int(count.min())
    if least not in (1, 2):
        raise NoGrid("The links are no grid: no cell is a corner or an end.")
    corners = np.flatnonzero(count == least)
    first = _far(found, int(corners[0]))
    for other in corners[1:] if least == 2 else corners[:1]:
        if least == 1:
            spots = np.stack([np.zeros(cells, dtype=np.int64), first], axis=1)
        else:
            second = _far(found, int(other))
            width = int(first[other])
            spots = np.stack([first + second - width, first - second + width], axis=1)
            if (first < 0).any() or (second < 0).any() or (spots % 2).any():
                continue
            spots //= 2
        rows, columns = (int(spots[:, axis].max()) + 1 for axis in (0, 1))
        apart = np.abs(spots[:, None, :] - spots[None, :, :]).sum(axis=2)
        whole = len({tuple(spot) for spot in spots.tolist()}) == cells == rows * columns
        if spots.min() >= 0 and whole and (found == (apart == 1)).all():
            return spots
    raise NoGrid("The links are no grid: they are not the pairs of two neighbors of one.")


def misfits(ways, found):
    """Return the number of the steps of some ways that are no links of `found`: a step is
    two cells of a way, one after the other."""
    count = 0
    for way in ways:
        way = np.asarray(way, dtype=np.int64)
        count += int((~found[way[:-1], way[1:]]).sum())
    return count


def misfit_steps(mazes, ways, found):
    """Return the number of the steps of some ways that `found` does not allow (`moves`,
    `possible`): the step enters a cell from a place that no step of `found` had, or in a
    state without a thing that each of them had."""
    given, chosen = steps(mazes, ways)
    if not len(chosen):
        return 0
    allowed = possible(given, found)
    return int((~allowed[np.arange(len(chosen)), chosen]).sum())


def steps(mazes, ways):
    """Return the states of the steps of some ways, and the cell that each step enters:
    `here` and `free` (steps, cells), as `states` has them, and a list (steps,) of cells.
    `mazes` has the form (mazes, rows, columns).

    A way with n cells has n - 1 steps. In the state of a step, the search is in a cell of
    the way and it entered each cell of the way up to this cell. `free` has the cells that
    are no wall and that the search did not enter. The step enters the next cell of the
    way. These are the states of a search that goes along the way with no step back.
    """
    mazes = np.asarray(mazes)
    tokens = mazes.reshape(len(mazes), mazes.shape[1] * mazes.shape[2])
    here, free, chosen = [], [], []
    for grid, way in zip(tokens, ways, strict=True):
        way = np.asarray(way, dtype=np.int64)
        open_cells = grid != maze.WALL
        for place in range(len(way) - 1):
            open_cells = open_cells.copy()
            open_cells[way[place]] = False
            spot = np.zeros(len(grid), dtype=bool)
            spot[way[place]] = True
            here.append(spot)
            free.append(open_cells)
            chosen.append(int(way[place + 1]))
    shape = (len(here), tokens.shape[1])
    given = {
        name: np.array(value, dtype=bool).reshape(shape)
        for name, value in (("here", here), ("free", free))
    }
    return given, np.array(chosen, dtype=np.int64)


def common(given, chosen, choices):
    """Return what the states of each choice have in common. `given` has the groups of
    neurons of a state: a dictionary from a name to a table (states, neurons), above 0 for
    a neuron that is on. `chosen` (states,) has the choice of each state, a number below
    `choices`: for a step of a way, the cell that it enters.

    The result has `always` and `never`, a dictionary each from the name of a group to a
    table (choices, neurons) of True and False, and `seen` (choices,). `always[b, n]`: the
    neuron n was on in each state of the choice b. `never[b, n]`: it was on in none.
    `seen[b]`: the choice b has a state. A choice with no state has False in each table.

    The function knows no task: it counts. It reads no state in which a choice was not
    made, so what it returns is the narrowest rule of this form that each state allows: a
    neuron that was on each time must be on, and a neuron that was on no time must be off.
    """
    chosen = np.asarray(chosen, dtype=np.int64)
    if len(chosen) and not (0 <= chosen.min() and chosen.max() < choices):
        raise ValueError(f"A choice is a number from 0 to {choices - 1}.")
    if any(len(table) != len(chosen) for table in given.values()):
        raise ValueError("Each group of neurons has a line for each state.")
    counts = np.bincount(chosen, minlength=choices)
    seen = counts > 0
    always, never = {}, {}
    for name, table in given.items():
        table = np.asarray(table) > 0
        on = np.zeros((choices, table.shape[1]), dtype=np.int64)
        np.add.at(on, chosen, table)
        always[name] = (on == counts[:, None]) & seen[:, None]
        never[name] = (on == 0) & seen[:, None]
    return {"always": always, "never": never, "seen": seen}


def possible(given, found):
    """Return which choices a state allows (states, choices), for what the states of each
    choice have in common (`found` of `common`): each neuron that was on each time is on,
    and each neuron that was on no time is off. A choice with no state is never possible.
    `given` has the groups of `found`, in the form of `common`."""
    result = None
    for name, table in given.items():
        table = (np.asarray(table) > 0).astype(np.float32)
        on_wrongly = table @ found["never"][name].T.astype(np.float32)
        off_wrongly = (1 - table) @ found["always"][name].T.astype(np.float32)
        fine = (on_wrongly == 0) & (off_wrongly == 0)
        result = fine if result is None else result & fine
    if result is None:
        raise ValueError("A state has one group of neurons or more.")
    return result & found["seen"]


def moves(mazes, ways):
    """Return what the steps of some ways into each cell have in common: `common` of the
    states of `steps`, with the cells as the choices."""
    given, chosen = steps(mazes, ways)
    return common(given, chosen, given["here"].shape[1])


def links_of(found):
    """Return the links in what the steps have in common (`moves`), as `links` returns
    them from the ways: True at (a, b) if the search was in the cell a in a step into the
    cell b."""
    return (~found["never"]["here"] & found["seen"][:, None]).T


def known_moves(rows, columns):
    """Return what the steps into each cell have in common by the rule of the grid, in the
    form of `moves`: the search is in a neighbor of the cell, and the cell is free. This
    is a check: no training reads it.

    A cell with one neighbor only, as the end of a grid of one row, has two things more:
    the search is in this neighbor in each step into the cell, and the neighbor is never
    free, since the search is there. A grid with two rows and two columns or more has no
    such cell."""
    cells = rows * columns
    near = known_links(rows, columns)
    only = near.T & (near.sum(axis=0) == 1)[:, None]
    return {
        "always": {"here": only, "free": np.eye(cells, dtype=bool)},
        "never": {"here": ~near.T, "free": only.copy()},
        "seen": near.any(axis=0),
    }


def same_moves(found, other):
    """Return if two results of `moves` are the same."""
    return bool(
        np.array_equal(found["seen"], other["seen"])
        and all(
            np.array_equal(found[kind][name], other[kind][name])
            for kind in ("always", "never")
            for name in ("here", "free")
        )
    )


def states(mazes, ways, seed, keep=KEEP):
    """Return states of a search made from mazes and their ways: `here`, `free` and `arrive`
    (states, cells), as the teacher has them (`trained.maze_roles`). `mazes` has the form
    (mazes, rows, columns).

    In a state, the search is in a cell of the way of its maze, and it entered each cell
    of the way before this cell. `free` has the cells that are no wall and that the search
    did not enter. With the chance `STRAYED`, a state gets a random mask of more entered
    cells: each cell of the grid is in the mask with a chance that is random for the
    state, so a mask can be empty, and fewer than this share of the states get a cell.
    A search enters cells off its way and comes back from them, and the masks stand for
    that. They are made up, and not the states of a search: a mask can have a later cell
    of the way, or the goal, which no search enters before it is there. `arrive` has the
    place of the search if it is the last cell of the way: the goal. A maze gives a state
    for each cell of its way, and for `keep` random cells of it if the way has more.
    """
    rng = np.random.default_rng(seed)
    mazes = np.asarray(mazes)
    tokens = mazes.reshape(len(mazes), mazes.shape[1] * mazes.shape[2])
    here, free, arrive = [], [], []
    for grid, way in zip(tokens, ways, strict=True):
        way = np.asarray(way, dtype=np.int64)
        chosen = np.arange(len(way))
        if len(way) > keep:
            chosen = np.sort(rng.choice(len(way), size=keep, replace=False))
        for place in chosen:
            entered = np.zeros(len(grid), dtype=bool)
            entered[way[: place + 1]] = True
            if rng.random() < STRAYED:
                entered |= rng.random(len(grid)) < rng.random()
            spot = np.zeros(len(grid), dtype=bool)
            spot[way[place]] = True
            here.append(spot)
            free.append((grid != maze.WALL) & ~entered)
            arrive.append(spot & (grid == maze.GOAL))
    shape = (len(here), tokens.shape[1])
    return {
        name: np.array(value, dtype=bool).reshape(shape)
        for name, value in (("here", here), ("free", free), ("arrive", arrive))
    }


def move_roles(here, free, arrive, found):
    """Return roles of the rule neurons of the maze in some states, from what the steps of
    the ways have in common (`found` of `moves`). The function does not call the teacher,
    and it has no row, no column and no rule for a free cell: `possible` says which cells
    a step can enter. Two things are written by hand here: the search takes the first of
    these cells, in the order of the cells, and it has arrived if it is in the goal.

    With what the steps of ways enough have in common in a grid of two rows and two
    columns or more (`known_moves`), these are the roles of `link_roles` in each state. In
    a grid of one row or one column they are not: a step into the cell at an end needs
    that its one neighbor is not free, which each state of a search has, and a random
    state does not.

    `here`, `free` and `arrive` are tables (states, cells).

    - `enters`: the first cell, in the order of the cells, that a step can enter.
    - `can_move`: there is such a cell. `arrived`: the search is in the goal.
    """
    option = possible({"here": here, "free": free}, found)
    enters = option & (np.cumsum(option, axis=1) == 1)
    return {
        "enters": enters.astype(np.int64),
        "can_move": enters.any(axis=1, keepdims=True).astype(np.int64),
        "arrived": (np.asarray(arrive) > 0).any(axis=1, keepdims=True).astype(np.int64),
    }


def link_roles(here, free, arrive, found):
    """Return the roles of `move_roles` with sums that a person wrote, from the links of
    the ways (`links`): the hand-written rule of `trained.maze_roles`, with the links in
    the place of the neighbors of the grid, and with the order of the cells in the place
    of the order of the four directions. No lesson calls this function: it is a check of
    `move_roles`, which gets the same from what the steps have in common.

    `here`, `free` and `arrive` are tables (states, cells), and `found` is the table of
    `links`.

    - `enters`: the first free cell, in the order of the cells, that a link from the place
      of the search enters.
    - `can_move`: there is such a cell.
    - `arrived`: the search is in the goal. This role reads `arrive` only, and no link:
      what made the state says where the goal is (`states`: the last cell of the way;
      `trained.maze_random`: a random draw).
    """
    here, free = np.asarray(here, dtype=np.float32), np.asarray(free)
    found = np.asarray(found, dtype=np.float32)
    if found.shape != (here.shape[1], here.shape[1]):
        raise ValueError("The links are a table with a line and a column for each cell.")
    option = ((here @ found) > 0) & (free > 0)
    enters = option & (np.cumsum(option, axis=1) == 1)
    return {
        "enters": enters.astype(np.int64),
        "can_move": enters.any(axis=1, keepdims=True).astype(np.int64),
        "arrived": (np.asarray(arrive) > 0).any(axis=1, keepdims=True).astype(np.int64),
    }
