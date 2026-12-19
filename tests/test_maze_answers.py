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
