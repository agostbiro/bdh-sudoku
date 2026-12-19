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
- `links` reads the ways and returns the **links**: the pairs of two cells of which the
  second follows the first in a way. These are the pairs of two neighbors of the grid.
  The function is not told what a row or a column is. `misfits` counts the steps of other
  ways that are no links.
- `states` makes states of a search from the mazes and their ways: the search is in a cell
  of the way, and it entered the cells of the way before this cell. In a part of the
  states some more cells count as entered, at random. They are made up: a search need
  not reach each of them.
- `link_roles` gives the roles of the rule neurons in a state from the links. The ways
  give which cells are neighbors. The sums of `link_roles` are written by hand. The role
  `arrived` does not come from the links: it says that the search is in the goal.

A way gives no order of the neighbors of a cell. A depth-first search may try each free
neighbor that it did not enter: such a cell can be a dead end, and then it is no step of a
way. A way does not say which of them a search tries first. The rule that the search
enters the first free neighbor is the rule of the search of a program, and `link_roles`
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


def misfits(ways, found):
    """Return the number of the steps of some ways that are no links of `found`: a step is
    two cells of a way, one after the other."""
    count = 0
    for way in ways:
        way = np.asarray(way, dtype=np.int64)
        count += int((~found[way[:-1], way[1:]]).sum())
    return count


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


def link_roles(here, free, arrive, found):
    """Return roles of the rule neurons of the maze in some states, from the links of the
    ways. The function does not call the teacher, and it has no row and no column: the
    links say which cells are neighbors. It is not free of the rules of the search: the
    sums below are the hand-written rule of `trained.maze_roles`, with the links of the
    ways in the place of the neighbors of the grid, and with the order of the cells in
    the place of the order of the four directions.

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
