"""Tests of `maze_answers.py`: mazes and their ways as the source of a training."""

import types

import numpy as np
import pytest

from bdh_sudoku.backtracking import inner, maze, maze_answers, shared, trained

SIZE = inner.SMALL_SIZES
FULL = shared.Sizes(3, **shared.BASE)


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def beside(first, second, columns):
    """Two cells are neighbors in a grid with this number of columns."""
    rows = divmod(first, columns), divmod(second, columns)
    return abs(rows[0][0] - rows[1][0]) + abs(rows[0][1] - rows[1][1]) == 1


@pytest.mark.parametrize("size", [SIZE, FULL])
def test_a_planted_maze_has_its_way(size):
    mazes, ways = maze_answers.planted(300, size, 4)
    assert mazes.shape == (300, size.rows, size.columns) and mazes.dtype == np.uint8
    assert len(ways) == 300
    cells = size.rows * size.columns
    reach, spans = [], []
    for grid, way in zip(mazes, ways, strict=True):
        tokens = maze.checked_mazes(grid, size.rows, size.columns)[0]
        # The way is an answer: from the start to the goal, each cell a neighbor of the
        # cell before it, none a wall and none two times.
        way = way.tolist()
        assert len(way) >= 2 and len(set(way)) == len(way)
        assert tokens[way[0]] == maze.START and tokens[way[-1]] == maze.GOAL
        assert all(tokens[cell] == maze.FREE for cell in way[1:-1])
        assert all(beside(a, b, size.columns) for a, b in zip(way, way[1:], strict=False))
        assert 0 <= min(way) <= max(way) < cells
        # The part of the grid up to the last row and the last column with a cell that is
        # no wall.
        open_rows = np.flatnonzero((grid != maze.WALL).any(axis=1))
        open_columns = np.flatnonzero((grid != maze.WALL).any(axis=0))
        reach.append((open_rows.max() + 1) * (open_columns.max() + 1))
        spans.append((open_rows.max() + 1, open_columns.max() + 1))
    # One of three mazes has the grid of the model, and each other one a grid with a random
    # number of rows and of columns in the corner, with walls around it.
    reach = np.array(reach)
    assert reach.max() == cells and reach.min() == 2
    assert reach[0::3].mean() > 1.4 * max(reach[1::3].mean(), reach[2::3].mean())
    # The random numbers go up to the rows and the columns of the model, and a draw of one
    # cell gives the whole grid: some of the other mazes have the whole grid too. Of the 12
    # draws of a grid of 3 by 4 cells, 2 give it.
    others = np.concatenate([reach[1::3], reach[2::3]])
    assert len(others) == 200 and (others < cells).sum() > 100
    if size == SIZE:
        assert 10 < (others == cells).sum() < 60
        # A draw can give each row of the model with fewer columns, and each column with
        # fewer rows: the largest number of a draw is the one of the model.
        rest = [span for number, span in enumerate(spans) if number % 3]
        tall = sum(rows == size.rows and columns < size.columns for rows, columns in rest)
        wide = sum(columns == size.columns and rows < size.rows for rows, columns in rest)
        assert tall > 15 and wide > 15
    lengths = np.array([len(way) for way in ways])
    walls = (mazes == maze.WALL).mean(axis=(1, 2))
    # Ways of 2 cells and long ways, and mazes with few walls and with many.
    assert lengths.min() == 2 and lengths.max() > cells // 3
    assert walls.min() < 0.2 and walls.max() > 0.7
    # Some mazes have no free cell but the way, and some have many.
    pairs = zip(mazes, ways, strict=True)
    off_way = [(grid != maze.WALL).sum() - len(way) for grid, way in pairs]
    assert min(off_way) == 0 and max(off_way) > cells // 3
    # The mazes are random: another seed gives others, and the same seed the same ones.
    again, same = maze_answers.planted(300, size, 4)
    assert (again == mazes).all() and all((a == b).all() for a, b in zip(same, ways, strict=True))
    other, _ = maze_answers.planted(300, size, 5)
    assert (other != mazes).any()
    # No maze and no way.
    none, empty = maze_answers.planted(0, size, 4)
    assert none.shape == (0, size.rows, size.columns) and empty == []


def test_a_planted_maze_is_made_with_no_search(monkeypatch):
    """No program solves a maze: the way comes first."""
    monkeypatch.setattr(maze, "escape", no_teacher)
    monkeypatch.setattr(trained, "maze_steps", no_teacher)
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    mazes, ways = maze_answers.planted(200, SIZE, 0)
    monkeypatch.undo()
    # A maze can have more ways than its own one: the program finds one for each maze,
    # and another one for some.
    other = 0
    for grid, way in zip(mazes, ways, strict=True):
        found = maze.escape(grid)
        assert found is not None and (found[0], found[-1]) == (way[0], way[-1])
        other += found != way.tolist()
    assert 10 < other < 190
    # A grid of one cell has no way: a model with 2 cells has its grid in each maze.
    two = shared.Sizes(2, 1, 2, 5, 8)
    mazes, ways = maze_answers.planted(20, two, 0)
    assert all(sorted(way.tolist()) == [0, 1] for way in ways)
    assert (np.sort(mazes.reshape(20, 2), axis=1) == [maze.START, maze.GOAL]).all()
    line = shared.Sizes(2, 5, 1, 5, 8)
    mazes, ways = maze_answers.planted(50, line, 1)
    assert all(abs(a - b) == 1 for way in ways for a, b in zip(way, way[1:], strict=False))


def test_the_links_come_from_the_ways():
    """`links` reads the numbers of the cells of the ways, and nothing of a grid."""
    found = maze_answers.links([[5, 2, 9], [9, 5], [2, 9]], 10)
    assert found.shape == (10, 10) and found.dtype == bool
    assert sorted(zip(*np.nonzero(found), strict=True)) == [(2, 9), (5, 2), (9, 5)]
    assert not maze_answers.links([], 4).any() and not maze_answers.links([[3]], 4).any()
    # A step of another way that is no link is a misfit: the ways above have no step
    # from 2 to 5, and none from 9 to 2.
    assert maze_answers.misfits([[5, 2, 9, 5]], found) == 0
    assert maze_answers.misfits([[2, 5, 2], [9, 2, 9], [7]], found) == 2
    assert maze_answers.misfits([], found) == 0
    # The count is of steps, and not of ways: one way with two steps that are no links,
    # from 2 to 5 and from 9 to 2, and one that is a link between them.
    assert maze_answers.misfits([[2, 5, 2, 9, 2]], found) == 2
    assert maze_answers.misfits([[2, 5, 2, 9, 2], [9, 2], [5, 2]], found) == 3


LINE, COLUMN = shared.Sizes(2, 1, 6, 5, 8), shared.Sizes(2, 4, 1, 5, 8)


@pytest.mark.parametrize("size", [SIZE, FULL, LINE, COLUMN])
def test_the_links_of_many_ways_are_the_neighbors_of_the_grid(size, monkeypatch):
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(trained, "maze_steps", no_teacher)
    monkeypatch.setattr(maze, "neighbors", no_teacher)
    cells = size.rows * size.columns
    mazes, ways = maze_answers.planted(3000, size, 2)
    found = maze_answers.links(ways, cells)
    monkeypatch.undo()
    # The pairs of two neighbors, with no table of the model.
    expected = np.array([[beside(a, b, size.columns) for b in range(cells)] for a in range(cells)])
    assert (found == expected).all()
    known = maze_answers.known_links(size.rows, size.columns)
    assert (known == expected).all() and known.dtype == bool
    assert known.sum() == 2 * (size.rows * (size.columns - 1) + size.columns * (size.rows - 1))
    # Each step of other ways is a link.
    _, others = maze_answers.planted(600, size, 7)
    assert maze_answers.misfits(others, found) == 0
    if size != FULL:
        return
    # Too few ways give too few links, and the steps of other ways say so.
    few = maze_answers.links(ways[:100], cells)
    assert few.sum() < expected.sum() and not (few & ~expected).any()
    assert maze_answers.misfits(others, few) > 0


def test_what_the_states_of_a_choice_have_in_common():
    """`common` counts, and knows no task: two made-up groups of neurons, four choices."""
    first = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 1], [1, 0, 0]])
    second = np.array([[0, 2.5], [0, 1], [1, 1], [0, 0]])
    found = maze_answers.common({"first": first, "second": second}, [0, 0, 2, 0], 4)
    assert set(found) == {"always", "never", "seen"}
    assert found["seen"].tolist() == [True, False, True, False]
    off = [False] * 3
    # The choice 0 has the states 0, 1 and 3, and the choice 2 has the state 2. A neuron
    # is on if its value is above 0.
    always = found["always"]
    assert always["first"].tolist() == [[True, False, False], off, [False, False, True], off]
    assert found["never"]["first"].tolist() == [off, off, [True, True, False], off]
    assert always["second"].tolist() == [[False] * 2, [False] * 2, [True] * 2, [False] * 2]
    never = found["never"]["second"].tolist()
    assert never == [[True, False], [False] * 2, [False] * 2, [False] * 2]
    for kind in ("always", "never"):
        assert set(found[kind]) == {"first", "second"}
        assert all(table.dtype == bool for table in found[kind].values())
    # The choices that a state allows: each neuron that was on each time is on, and each
    # neuron that was on no time is off. A choice with no state is never possible.
    states = {
        "first": np.array([[1, 1, 1], [0, 0, 1], [1, 0, 0], [0, 0, 1]]),
        "second": np.array([[0, 0], [1, 1], [1, 0], [1, 0]]),
    }
    allowed = maze_answers.possible(states, found)
    assert allowed.dtype == bool and allowed.tolist() == [
        [True, False, False, False],
        [False, False, True, False],
        [False] * 4,
        [False] * 4,
    ]
    # Each state of the count allows its own choice.
    own = maze_answers.possible({"first": first, "second": second}, found)
    assert own[np.arange(4), [0, 0, 2, 0]].all()
    # No state: no choice is possible.
    none = maze_answers.common({"first": first[:0]}, [], 2)
    assert not none["seen"].any() and none["always"]["first"].shape == (2, 3)
    assert not none["always"]["first"].any() and not none["never"]["first"].any()
    assert not maze_answers.possible({"first": first}, none).any()
    with pytest.raises(ValueError, match="one group of neurons or more"):
        maze_answers.possible({}, found)
    with pytest.raises(ValueError, match="A choice is a number from 0 to 1"):
        maze_answers.common({"first": first}, [0, 0, 2, 0], 2)
    with pytest.raises(ValueError, match="A choice is a number from 0 to 3"):
        maze_answers.common({"first": first}, [0, 0, -1, 0], 4)
    with pytest.raises(ValueError, match="a line for each state"):
        maze_answers.common({"first": first, "second": second[:1]}, [0, 0, 2, 0], 4)


def test_the_steps_of_a_way():
    """A step: the place of the search, the cells that are free, and the cell that the
    step enters. A wall is 1, the start is 2 and the goal is 3."""
    grid = np.array([[[3, 1, 0, 1], [0, 0, 2, 0], [0, 0, 1, 0]]])
    given, chosen = maze_answers.steps(grid, [[6, 5, 4, 0]])
    assert set(given) == {"here", "free"} and chosen.tolist() == [5, 4, 0]
    assert chosen.dtype == np.int64 and all(table.dtype == bool for table in given.values())
    assert [np.flatnonzero(line).tolist() for line in given["here"]] == [[6], [5], [4]]
    # The cells 1, 3 and 10 are walls, and the search entered the cells of the way up to
    # its place.
    assert [np.flatnonzero(line).tolist() for line in given["free"]] == [
        [0, 2, 4, 5, 7, 8, 9, 11],
        [0, 2, 4, 7, 8, 9, 11],
        [0, 2, 7, 8, 9, 11],
    ]
    # The cell of a step is free in its state, and the place is not.
    assert given["free"][np.arange(3), chosen].all() and not (given["free"] & given["here"]).any()
    # A way of one cell has no step, and no maze has none.
    for mazes, ways in ((grid, [[6]]), (grid[:0], [])):
        given, chosen = maze_answers.steps(mazes, ways)
        assert given["here"].shape == given["free"].shape == (0, 12) and chosen.shape == (0,)
    with pytest.raises(ValueError):
        maze_answers.steps(grid, [])


@pytest.mark.parametrize("size", [SIZE, FULL, LINE, COLUMN])
def test_what_the_steps_of_many_ways_have_in_common_is_the_rule_of_the_grid(size, monkeypatch):
    """The count is not told what a neighbor or a free cell is. It finds that the search
    was in a neighbor of the cell that a step enters, and that this cell was free."""
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(trained, "maze_steps", no_teacher)
    monkeypatch.setattr(maze, "neighbors", no_teacher)
    monkeypatch.setattr(maze_answers, "known_links", no_teacher)
    monkeypatch.setattr(maze_answers, "known_moves", no_teacher)
    cells = size.rows * size.columns
    mazes, ways = maze_answers.planted(3000, size, 2)
    found = maze_answers.moves(mazes, ways)
    monkeypatch.undo()
    # The pairs of two neighbors, with no table of the model: line a, column b.
    near = np.array([[beside(a, b, size.columns) for b in range(cells)] for a in range(cells)])
    assert found["seen"].all()
    assert (found["never"]["here"] == ~near.T).all()
    assert (maze_answers.links_of(found) == near).all()
    assert (maze_answers.links_of(found) == maze_answers.links(ways, cells)).all()
    assert found["always"]["free"][np.arange(cells), np.arange(cells)].all()
    # A cell with one neighbor: the search was in this neighbor in each step, which was
    # thus never free. A grid with two rows and two columns or more has no such cell.
    only = near.T & (near.sum(axis=0) == 1)[:, None]
    assert only.sum() == (2 if 1 in (size.rows, size.columns) else 0)
    assert (found["always"]["here"] == only).all() and (found["never"]["free"] == only).all()
    assert found["always"]["free"].sum() == cells
    known = maze_answers.known_moves(size.rows, size.columns)
    assert maze_answers.same_moves(found, known) and maze_answers.same_moves(known, found)
    # Another table in one place is another result.
    for kind in ("always", "never"):
        for name in ("here", "free"):
            other = {key: dict(value) for key, value in known.items() if key != "seen"}
            other["seen"] = known["seen"]
            other[kind][name] = known[kind][name].copy()
            other[kind][name][0, cells - 1] ^= True
            assert not maze_answers.same_moves(found, other), (kind, name)
    unseen = known | {"seen": ~known["seen"]}
    assert not maze_answers.same_moves(found, unseen)
    # Each step of other ways has these things.
    others = maze_answers.planted(600, size, 7)
    assert maze_answers.misfit_steps(*others, found) == 0
    assert maze_answers.misfit_steps(others[0][:0], [], found) == 0
    if size != FULL:
        return
    # Too few ways: steps of other ways are no links, and more steps do not have a thing
    # that the few steps have in common by chance.
    few = maze_answers.moves(mazes[:100], ways[:100])
    assert few["always"]["free"].sum() > cells
    no_links = maze_answers.misfits(others[1], maze_answers.links_of(few))
    assert maze_answers.misfit_steps(*others, few) > no_links > 0


def slow_moves(here, free, arrive, found):
    """The roles of `move_roles`, with a loop for each state and each cell."""
    state = {"here": here > 0, "free": free > 0}
    enters = np.zeros(here.shape, dtype=np.int64)
    for number in range(len(here)):
        for cell in range(here.shape[1]):
            fine = found["seen"][cell]
            for name, table in state.items():
                fine = fine and not (found["always"][name][cell] & ~table[number]).any()
                fine = fine and not (found["never"][name][cell] & table[number]).any()
            if fine:
                enters[number, cell] = 1
                break
    can_move = enters.sum(axis=1, keepdims=True)
    return {"enters": enters, "can_move": can_move, "arrived": arrive.any(axis=1, keepdims=True)}


def test_what_the_steps_have_in_common_gives_the_roles_of_a_state(monkeypatch):
    """`move_roles` has no row, no column and no rule for a free cell: the tables of the
    common things are any tables."""
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(maze, "neighbors", no_teacher)
    monkeypatch.setattr(maze_answers, "link_roles", no_teacher)
    monkeypatch.setattr(maze_answers, "known_links", no_teacher)
    rng = np.random.default_rng(0)
    found = {
        "always": {"here": np.zeros((9, 9), dtype=bool), "free": rng.random((9, 9)) < 0.1},
        "never": {"here": rng.random((9, 9)) < 0.6, "free": rng.random((9, 9)) < 0.1},
        "seen": rng.random(9) < 0.8,
    }
    here = np.eye(9, dtype=bool)[rng.integers(9, size=500)]
    free = rng.random((500, 9)) < rng.random((500, 1))
    arrive = here & (rng.random((500, 1)) < 0.3)
    roles = maze_answers.move_roles(here, free, arrive, found)
    expected = slow_moves(here, free, arrive, found)
    assert set(roles) == set(expected) == {"enters", "can_move", "arrived"}
    for name, table in roles.items():
        assert table.dtype == np.int64 and (table == expected[name]).all(), name
    assert roles["enters"].shape == (500, 9)
    assert roles["can_move"].shape == roles["arrived"].shape == (500, 1)
    assert 0.2 < roles["can_move"].mean() < 0.8 and 0.2 < roles["arrived"].mean() < 0.4
    assert (roles["enters"].sum(axis=1) == roles["can_move"][:, 0]).all()
    # A cell that no step entered is never the target.
    assert not roles["enters"][:, ~found["seen"]].any() and (~found["seen"]).any()
    none = maze_answers.move_roles(here[:0], free[:0], arrive[:0], found)
    assert none["enters"].shape == (0, 9) and none["can_move"].shape == (0, 1)
    monkeypatch.undo()
    # With the rule of the grid, the roles are those of the sums over the links that a
    # person wrote, in each random state: the steps give the same targets.
    for size in (SIZE, FULL):
        known = maze_answers.known_moves(size.rows, size.columns)
        states = trained.maze_random(3000, size.rows, size.columns, 8)
        place = states["here"], states["free"], states["arrive"]
        mine = maze_answers.move_roles(*place, known)
        theirs = maze_answers.link_roles(*place, maze_answers.known_links(size.rows, size.columns))
        for name, table in mine.items():
            assert table.dtype == theirs[name].dtype and (table == theirs[name]).all(), name
    # A grid of one row: a step into the cell at an end needs that its one neighbor is not
    # free. The place of a search is never free, and that of a random state can be: the
    # roles are the same for the first kind only.
    known = maze_answers.known_moves(1, 6)
    states = trained.maze_random(3000, 1, 6, 8)
    place = states["here"], states["free"], states["arrive"]
    mine = maze_answers.move_roles(*place, known)
    theirs = maze_answers.link_roles(*place, maze_answers.known_links(1, 6))
    entered = ~(states["here"] & states["free"]).any(axis=1)
    assert 0.2 < entered.mean() < 0.8
    assert (mine["enters"][entered] == theirs["enters"][entered]).all()
    assert (mine["enters"][~entered] != theirs["enters"][~entered]).any()


def test_mazes_that_are_all_alike_pass_the_checks_with_a_wrong_rule():
    """The checks of a lesson are no proof of its rule, with any number of mazes. Mazes
    of 2 rows and 2 columns with one step each, of which each cell off the way is a wall:
    the ways have each link of the grid, and the steps of the same mazes fit. But in each
    step into a cell no other cell was free, so the rule forbids a move if one is."""
    mazes, ways = [], []
    near = maze_answers.known_links(2, 2)
    for first, second in zip(*np.nonzero(near), strict=True):
        grid = np.full(4, maze.WALL, dtype=np.uint8)
        grid[first], grid[second] = maze.START, maze.GOAL
        mazes.append(grid.reshape(2, 2))
        ways.append([int(first), int(second)])
    assert len(ways) == 8
    for times in (1, 50):
        quiz, answers = np.array(mazes * times), ways * times
        links = maze_answers.links(answers, 4)
        found = maze_answers.moves(quiz, answers)
        # Both checks of a lesson pass, with the same mazes as the mazes of the test.
        assert np.array_equal(links, near) and maze_answers.misfits(answers, links) == 0
        assert maze_answers.misfit_steps(quiz, answers, found) == 0
        assert np.array_equal(maze_answers.links_of(found), near)
        # The rule is too narrow: a cell must be free, and each other cell must not be.
        grid = maze_answers.known_moves(2, 2)
        assert not maze_answers.same_moves(found, grid)
        assert np.array_equal(found["always"]["free"], np.eye(4, dtype=bool))
        assert np.array_equal(found["never"]["free"], ~np.eye(4, dtype=bool))
        assert int(sum(table.sum() for table in found["always"].values())) == 4
        # The search is in the cell 0, and the cells 1 and 2 are free: the rule of the
        # grid enters the cell 1, and this rule enters no cell.
        here, free = np.array([[1, 0, 0, 0]]), np.array([[0, 1, 1, 0]])
        arrive = np.zeros((1, 4), dtype=np.int64)
        wrong = maze_answers.move_roles(here, free, arrive, found)
        right = maze_answers.move_roles(here, free, arrive, grid)
        assert wrong["can_move"].tolist() == [[0]] and not wrong["enters"].any()
        assert right["can_move"].tolist() == [[1]] and right["enters"].tolist() == [[0, 1, 0, 0]]
        by_hand = maze_answers.link_roles(here, free, arrive, links)
        assert all(np.array_equal(right[name], by_hand[name]) for name in right)
        # With one cell free, the two rules are the same.
        free = np.array([[0, 0, 1, 0]])
        wrong = maze_answers.move_roles(here, free, arrive, found)
        assert wrong["enters"].tolist() == [[0, 0, 1, 0]]


def test_a_grid_of_one_row_has_a_rule_that_is_too_narrow():
    """In a grid of one row, a step into the cell at an end has one neighbor as the place
    of the search, which is thus never free. A state with a free place, which no search
    has and a random state can have, then gets other targets than the sum that a person
    wrote: a lesson refuses such a grid (`inner._maze_lesson`)."""
    grid, near = maze_answers.known_moves(1, 3), maze_answers.known_links(1, 3)
    assert grid["always"]["here"].tolist() == [[0, 1, 0], [0, 0, 0], [0, 1, 0]]
    assert grid["never"]["free"].tolist() == [[0, 1, 0], [0, 0, 0], [0, 1, 0]]
    here, free = np.array([[0, 1, 0]]), np.array([[1, 1, 0]])
    arrive = np.zeros((1, 3), dtype=np.int64)
    assert not maze_answers.move_roles(here, free, arrive, grid)["enters"].any()
    assert maze_answers.link_roles(here, free, arrive, near)["enters"].tolist() == [[1, 0, 0]]
    # The place of a search is not free: the two are then the same.
    free = np.array([[1, 0, 0]])
    assert maze_answers.move_roles(here, free, arrive, grid)["enters"].tolist() == [[1, 0, 0]]
    # A grid of two rows and two columns has no cell with one neighbor.
    for rows, columns in ((2, 2), (3, 4)):
        wide = maze_answers.known_moves(rows, columns)
        assert not wide["always"]["here"].any() and not wide["never"]["free"].any()
    random = trained.maze_random(2000, 1, 3, 0)
    assert (random["here"] & random["free"]).any()


@pytest.mark.parametrize(
    "rows, columns", [(3, 4), (16, 16), (4, 5), (5, 4), (2, 2), (2, 7), (1, 6), (1, 2), (1, 1)]
)
def test_the_links_give_the_rows_and_the_columns(rows, columns, monkeypatch):
    """`grid_of` reads the links only. For cells that are numbered row by row, it gives
    the row and the column of each cell."""
    cells = rows * columns
    found = maze_answers.known_links(rows, columns)
    monkeypatch.setattr(maze, "neighbors", no_teacher)
    spots = maze_answers.grid_of(found)
    assert spots.dtype == np.int64 and spots.shape == (cells, 2)
    assert spots.tolist() == [[cell // columns, cell % columns] for cell in range(cells)]
    # The cells with other numbers: the positions are still those of a grid. Two cells
    # with a link are one step apart, and no other two cells are.
    rng = np.random.default_rng(rows * 100 + columns)
    for _ in range(5):
        order = rng.permutation(cells)
        mixed = found[np.ix_(order, order)]
        spots = maze_answers.grid_of(mixed)
        apart = np.abs(spots[:, None, :] - spots[None, :, :]).sum(axis=2)
        assert ((apart == 1) == mixed).all() and spots.min() == 0
        assert sorted(spots.max(axis=0) + 1) == sorted([rows, columns]) or 1 in (rows, columns)
        assert len({tuple(spot) for spot in spots.tolist()}) == cells


def test_a_grid_of_one_column_gets_the_positions_of_one_row():
    """The links of a line do not say if the line is a row or a column."""
    spots = maze_answers.grid_of(maze_answers.known_links(4, 1))
    assert spots.tolist() == [[0, 0], [0, 1], [0, 2], [0, 3]]


def test_links_that_are_no_grid():
    grid = maze_answers.known_links(3, 4)
    text = "The links are no grid: they are not the pairs of two neighbors of one"
    # A missing link, one link more, two grids with no link between them, and a ring.
    for cell, other, there in ((0, 1, False), (5, 6, False), (0, 5, True), (0, 11, True)):
        links = grid.copy()
        links[cell, other] = links[other, cell] = there
        with pytest.raises(maze_answers.NoGrid, match=text):
            maze_answers.grid_of(links)
    apart = np.zeros((8, 8), dtype=bool)
    apart[:4, :4] = apart[4:, 4:] = maze_answers.known_links(2, 2)
    with pytest.raises(maze_answers.NoGrid, match="The links are no grid"):
        maze_answers.grid_of(apart)
    ring = np.zeros((6, 6), dtype=bool)
    for cell in range(6):
        ring[cell, (cell + 1) % 6] = ring[(cell + 1) % 6, cell] = True
    with pytest.raises(maze_answers.NoGrid, match=text):
        maze_answers.grid_of(ring)
    # A grid of 3 rows and 3 columns with no cell in the middle: 8 cells. With the corners
    # of the grid as the two corners, each cell gets its place, and two cells have a link
    # exactly if they are one step apart. Only the hole says that this is no grid: 8 cells
    # do not fill 3 rows and 3 columns.
    cells = [cell for cell in range(9) if cell != 4]
    hole = maze_answers.known_links(3, 3)[np.ix_(cells, cells)]
    assert hole.sum(axis=1).tolist() == [2] * 8
    with pytest.raises(maze_answers.NoGrid, match=text):
        maze_answers.grid_of(hole)
    # A link in one direction only, and a link of a cell to itself.
    for cell, other, there in ((0, 1, False), (3, 3, True)):
        links = grid.copy()
        links[cell, other] = there
        with pytest.raises(maze_answers.NoGrid, match="a link has no link back, or a cell has"):
            maze_answers.grid_of(links)
    # No link at all, for more than one cell: no cell is a corner or an end.
    with pytest.raises(maze_answers.NoGrid, match="no cell is a corner or an end"):
        maze_answers.grid_of(np.zeros((3, 3), dtype=bool))
    # A table of another form is no table of links.
    for links in (grid[:5], np.zeros((0, 0), dtype=bool)):
        with pytest.raises(ValueError, match="a line and a column for each cell") as error:
            maze_answers.grid_of(links)
        assert not isinstance(error.value, maze_answers.NoGrid)
    assert issubclass(maze_answers.NoGrid, ValueError)
    # Too few ways give too few links, which are no grid.
    _, ways = maze_answers.planted(100, FULL, 2)
    with pytest.raises(maze_answers.NoGrid):
        maze_answers.grid_of(maze_answers.links(ways, 256))


def test_the_states_of_the_ways():
    mazes, ways = maze_answers.planted(400, FULL, 3)
    states = maze_answers.states(mazes, ways, 5)
    assert set(states) == {"here", "free", "arrive"}
    cells = FULL.rows * FULL.columns
    count = sum(min(len(way), maze_answers.KEEP) for way in ways)
    assert maze_answers.KEEP == 48 and max(map(len, ways)) > 48
    assert all(table.shape == (count, cells) and table.dtype == bool for table in states.values())
    owner = np.repeat(np.arange(400), [min(len(way), 48) for way in ways])
    tokens = mazes.reshape(400, cells)
    strayed = at_goal = early = later = 0
    seen = [set() for _ in ways]
    for number, maze_number in enumerate(owner):
        way, grid = ways[maze_number].tolist(), tokens[maze_number]
        # The search is in one cell of the way.
        (place,) = np.flatnonzero(states["here"][number])
        assert place in way and place not in seen[maze_number]
        seen[maze_number].add(place)
        before = way[: way.index(place) + 1]
        free = states["free"][number]
        # No wall is free, and no cell of the way up to the place of the search.
        assert not free[grid == maze.WALL].any() and not free[before].any()
        rest = grid != maze.WALL
        rest[before] = False
        # In a part of the states the search entered other cells too.
        assert (free <= rest).all()
        strayed += bool((free != rest).any())
        goal = place == way[-1]
        at_goal += goal
        # The random part is made up: it can have the goal, or a later cell of the way,
        # while the search is in an earlier cell. No search enters the goal and goes on.
        early += bool(not goal and not free[way[-1]])
        later += bool(not free[way[way.index(place) + 1 :]].all())
        arrive = states["arrive"][number]
        assert arrive.sum() == goal and (not goal or arrive[place])
    # A way with 48 cells or fewer has a state for each of its cells.
    assert all(len(seen[n]) == len(ways[n]) for n in range(400) if len(ways[n]) <= 48)
    # A random part can be empty: fewer than half of the states get a cell.
    assert maze_answers.STRAYED == 0.5 and 0.3 * count < strayed < 0.5 * count
    assert at_goal > 300
    assert 0.1 * count < early <= later < strayed
    # The same seed gives the same states, and another seed others.
    again = maze_answers.states(mazes, ways, 5)
    assert all((again[name] == states[name]).all() for name in states)
    other = maze_answers.states(mazes, ways, 6)
    assert (other["free"] != states["free"]).any()
    # Fewer states of a maze, and no maze.
    short = maze_answers.states(mazes, ways, 5, keep=2)
    assert len(short["here"]) == 800
    none = maze_answers.states(mazes[:0], [], 5)
    assert all(table.shape == (0, cells) for table in none.values())
    with pytest.raises(ValueError):
        maze_answers.states(mazes, ways[:3], 5)


def slow_roles(here, free, arrive, found):
    """The roles of `link_roles`, with a loop for each state."""
    enters = np.zeros(here.shape, dtype=np.int64)
    for number in range(len(here)):
        for place in np.flatnonzero(here[number]):
            for cell in range(here.shape[1]):
                if found[place, cell] and free[number, cell]:
                    enters[number, cell] = 1
        first = np.flatnonzero(enters[number])
        enters[number] = 0
        enters[number, first[:1]] = 1
    can_move = enters.sum(axis=1, keepdims=True)
    return {"enters": enters, "can_move": can_move, "arrived": arrive.any(axis=1, keepdims=True)}


def test_the_links_give_the_roles_of_a_state(monkeypatch):
    """`link_roles` has no row and no column: the links are any pairs of cells."""
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(maze, "neighbors", no_teacher)
    rng = np.random.default_rng(0)
    found = rng.random((9, 9)) < 0.3
    here = np.eye(9, dtype=bool)[rng.integers(9, size=500)]
    free = rng.random((500, 9)) < rng.random((500, 1))
    arrive = here & (rng.random((500, 1)) < 0.3)
    roles = maze_answers.link_roles(here, free, arrive, found)
    expected = slow_roles(here, free, arrive, found)
    assert set(roles) == set(expected)
    for name, table in roles.items():
        assert table.dtype == np.int64 and (table == expected[name]).all(), name
    assert roles["can_move"].shape == roles["arrived"].shape == (500, 1)
    assert 0.2 < roles["can_move"].mean() < 0.8 and 0.2 < roles["arrived"].mean() < 0.4
    # The search enters one cell at most, and a free cell that a link from its place enters.
    assert (roles["enters"].sum(axis=1) == roles["can_move"][:, 0]).all()
    place = here.argmax(axis=1)
    cell = roles["enters"].argmax(axis=1)
    moved = roles["can_move"][:, 0] == 1
    assert found[place[moved], cell[moved]].all() and free[moved, cell[moved]].all()
    # The first one in the order of the cells: a link is no option only if its cell is
    # not free.
    for number in np.flatnonzero(moved)[:100]:
        assert not (found[place[number], : cell[number]] & free[number, : cell[number]]).any()
    # A link is a pair in its order: the table is not read the other way.
    one = np.zeros((9, 9), dtype=bool)
    one[2, 6] = True
    spot = np.eye(9, dtype=bool)
    full = np.ones((2, 9), dtype=bool)
    roles = maze_answers.link_roles(spot[[2, 6]], full, np.zeros((2, 9)), one)
    assert roles["enters"].tolist() == [spot[6].astype(int).tolist(), [0] * 9]
    assert roles["can_move"].tolist() == [[1], [0]] and roles["arrived"].tolist() == [[0], [0]]
    # No state, and a table of another size.
    none = maze_answers.link_roles(here[:0], free[:0], arrive[:0], found)
    assert none["enters"].shape == (0, 9) and none["can_move"].shape == (0, 1)
    with pytest.raises(ValueError, match="a line and a column for each cell"):
        maze_answers.link_roles(here, free, arrive, found[:8])


@pytest.mark.parametrize("size", [SIZE, FULL])
def test_the_roles_of_the_links_are_those_of_the_teacher_in_the_order_of_the_cells(size):
    """The teacher finds the neighbors from rows and columns, and the lesson from ways. In
    the order of the cells both give the same targets. The order of the hand-written model
    gives other ones."""
    assert maze.DIRECTIONS == ((-1, 0), (0, 1), (1, 0), (0, -1))
    assert maze.CELL_ORDER == ((-1, 0), (0, -1), (0, 1), (1, 0))
    _, ways = maze_answers.planted(3000, size, 1)
    found = maze_answers.links(ways, size.rows * size.columns)
    states = trained.maze_random(3000, size.rows, size.columns, 8)
    mine = maze_answers.link_roles(states["here"], states["free"], states["arrive"], found)
    sizes = {"rows": size.rows, "columns": size.columns}
    theirs = trained.roles_of("maze", states, sizes | {"directions": maze.CELL_ORDER})
    for name, table in mine.items():
        assert (table == theirs[name]).all(), name
    hand = trained.roles_of("maze", states, sizes)
    same = (mine["enters"] == hand["enters"]).all(axis=1)
    assert 0.5 < same.mean() < 0.98
    assert (mine["can_move"] == hand["can_move"]).all()
    # The default of the teacher is the order of the hand-written model.
    again = trained.roles_of("maze", states, sizes | {"directions": maze.DIRECTIONS})
    assert all((again[name] == hand[name]).all() for name in hand)
    # `option` and `move` of the teacher have the directions in their order: a line of
    # `move` has its neighbor of the first direction with an option.
    option = theirs["option"].reshape(len(same), -1, 4)
    move = theirs["move"].reshape(len(same), -1, 4)
    assert (move.sum(axis=2) == option.any(axis=2)).all()
    assert (move.argmax(axis=2) == option.argmax(axis=2)).all()


def slow_escape(grid, found):
    """A depth-first search that enters the free cell with the smallest number that a link
    from its place enters: the events of `maze.escape`, with no row and no column."""
    tokens = np.asarray(grid).ravel()
    way, events = [int(np.flatnonzero(tokens == maze.START)[0])], []
    entered = {way[0]}
    while tokens[way[-1]] != maze.GOAL:
        near = [
            int(cell)
            for cell in np.flatnonzero(found[way[-1]])
            if tokens[cell] != maze.WALL and cell not in entered
        ]
        if near:
            entered.add(near[0])
            way.append(near[0])
            events.append(("move", near[0]))
        elif len(way) == 1:
            return None, events
        else:
            events.append(("back", way.pop()))
    return way, events


def test_the_program_with_the_order_of_the_cells():
    """`maze.escape` and the search of the teacher take the order of the directions as an
    argument. In the order of the cells, the search enters the free neighbor with the
    smallest number first."""
    found = maze_answers.known_links(6, 7)
    grids = list(maze.random_mazes(300, 6, 7, 5))
    grids += [maze.fit(grid, 6, 7) for grid in maze.corridor_mazes(50, 5, 7, 6)]
    other = none = 0
    for grid in grids:
        events, taught, hand = [], [], []
        way = maze.escape(grid, events, maze.CELL_ORDER)
        expected, slow = slow_escape(grid, found)
        assert way == expected and events == slow
        mine, states = trained.maze_steps(grid, taught, maze.CELL_ORDER)
        assert mine == way and taught == events
        assert len(states["here"]) == len(events) + 1
        # The order of the hand-written model is the default: it finds a way out of the
        # same mazes, and for some of them another way.
        default = maze.escape(grid, hand)
        assert default == maze.escape(grid, None, maze.DIRECTIONS)
        assert default == trained.maze_steps(grid)[0]
        assert (default is None) == (way is None)
        none += way is None
        other += default != way
    assert 20 < other < 250 and 50 < none < 250
    # The states of the searches of the teacher have the order too.
    cell = trained.search_states("maze", SIZE, 40, 3, directions=maze.CELL_ORDER)
    hand = trained.search_states("maze", SIZE, 40, 3)
    again = trained.search_states("maze", SIZE, 40, 3, directions=maze.DIRECTIONS)
    assert all((again[name] == hand[name]).all() for name in hand)
    assert len(cell["here"]) != len(hand["here"]) or (cell["here"] != hand["here"]).any()
    mine = inner.states_of("maze", SIZE, 40, 500, 0, 3, maze.CELL_ORDER)
    theirs = inner.states_of("maze", SIZE, 40, 500, 0, 3)
    assert len(mine["here"]) == len(cell["here"]) + 500
    assert len(theirs["here"]) == len(hand["here"]) + 500
    links = maze_answers.known_links(SIZE.rows, SIZE.columns)
    roles = maze_answers.link_roles(mine["here"], mine["free"], mine["arrive"], links)
    assert all((roles[name] == mine[name]).all() for name in roles)
    roles = maze_answers.link_roles(theirs["here"], theirs["free"], theirs["arrive"], links)
    assert (roles["enters"] != theirs["enters"]).any()


def once(order):
    """An order of the four directions that can be read one time only."""
    return iter(order)


def test_an_order_of_the_directions_that_can_be_read_once():
    """The search reads the order again in each cell, a batch in each maze and the teacher
    in each state: each function that takes an order keeps it. An order that can be read
    one time gives what a tuple gives."""
    # A search of two steps: the second step needs the order again.
    line = maze.parse("S.G")
    assert maze.escape(line) == [0, 1, 2]
    for order in (maze.DIRECTIONS, maze.CELL_ORDER, maze.DIRECTIONS[::-1]):
        events, wanted = [], []
        assert maze.escape(line, events, once(order)) == [0, 1, 2]
        assert maze.escape(line, wanted, order) == [0, 1, 2] and events == wanted
        assert maze.escape(line, None, reversed(order)) == [0, 1, 2]
        assert maze.escape(line, None, [list(pair) for pair in order]) == [0, 1, 2]
    grids = list(maze.random_mazes(60, 6, 7, 9))
    for order in (maze.DIRECTIONS, maze.CELL_ORDER):
        ways, moves = [], []
        for grid in grids:
            events, wanted = [], []
            way = maze.escape(grid, events, once(order))
            assert way == maze.escape(grid, wanted, order) and events == wanted
            ways.append(way)
            moves.append(events)
            # The search of the teacher: the rule function runs for each state.
            taught = []
            mine, states = trained.maze_steps(grid, taught, once(order))
            assert mine == way and taught == events and len(states["here"]) == len(events) + 1
        assert 5 < sum(way is None for way in ways) < 55
        assert max(len(events) for events in moves) > 10
        # A batch: the runs of a made-up model that gives the answers and the moves of the
        # program with this order. The comparison reads the order for each maze.
        mazes = np.stack(grids)
        path = np.zeros((60, 42), dtype=bool)
        for number, way in enumerate(ways):
            path[number, way or []] = True
        found = np.array([way is not None for way in ways])
        numbers = np.ones(60, dtype=np.int64)
        result = types.SimpleNamespace(path=path, rounds=numbers, done=found, failed=~found)
        result.moves = result.backs = result.max_sigma = numbers
        result.x_active = result.y_active = numbers / 2
        for given in (order, once(order)):
            counts = maze.agreement(mazes, result, lambda number: moves[number], None, given)
            assert counts["mazes"] == counts["stopped"] == 60
            assert counts["same_answer"] == counts["same_moves"] == 60
            assert counts["way_out"] == int(found.sum())
        other = maze.DIRECTIONS if order == maze.CELL_ORDER else maze.CELL_ORDER
        counts = maze.agreement(mazes, result, lambda number: moves[number], None, once(other))
        assert counts["same_moves"] < counts["same_answer"] < 60
        # The rule function of the teacher counts the directions.
        states = trained.maze_random(300, 6, 7, 4)
        wanted = trained.maze_roles(**states, rows=6, columns=7, directions=order)
        try:
            roles = trained.maze_roles(**states, rows=6, columns=7, directions=once(order))
        except TypeError:
            roles = {}
        assert set(roles) == set(wanted)
        assert all((roles[name] == wanted[name]).all() for name in wanted)
        assert wanted["option"].shape == (300, 4 * 42) and wanted["enters"].any()
        # The states of the searches of some mazes, and those of a training with their roles.
        searched = trained.search_states("maze", SIZE, 40, 3, directions=order)
        again = trained.search_states("maze", SIZE, 40, 3, directions=once(order))
        assert set(again) == set(searched)
        assert all(np.array_equal(again[name], searched[name]) for name in searched)
        whole = inner.states_of("maze", SIZE, 40, 500, 0, 3, order)
        mine = inner.states_of("maze", SIZE, 40, 500, 0, 3, once(order))
        assert set(mine) == set(whole) and whole["enters"].any()
        assert all(np.array_equal(mine[name], whole[name]) for name in whole)
