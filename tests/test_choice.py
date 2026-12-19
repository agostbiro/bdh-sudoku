"""Tests of the guess from the four causes of a candidate (`choice.py`).

The tests compare the rule as a normal program with a slow form of its text, and the model
with this rule with the normal search program, guess by guess.
"""

import numpy as np
import pytest
from made_up import random_clues, random_solutions

from bdh_sudoku.backtracking import answers, choice, circuit
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.backtracking.fast import FastKernel, solve
from bdh_sudoku.backtracking.search import search

# A limit of rounds for the runs of the tests.
LIMIT = 1_000_000

# A puzzle that needs many guesses (Arto Inkala, 2012).
HARD = "800000000003600000070090200050007000000045700000100030001000068008500010090000400"

# The groups of neurons of `choice.wire`.
NEW = ("two_up", "three_up", "four_up", "two_places", "three_places", "four_places")
NEW += ("in_open", "no_pair", "cell_pair", "cell_only", "absent", "pick", "pick_over")
NEW += ("cell_pick", "first_cell", "branch", "can_branch")


def small_puzzles(count, seed):
    """Return random puzzles (count, 16) with boxes of 2 by 2 cells. Some have no solution."""
    rng = np.random.default_rng(seed)
    puzzles = np.zeros((count, 16), dtype=np.uint8)
    for puzzle in puzzles:
        cells = rng.choice(16, size=rng.integers(0, 7), replace=False)
        puzzle[cells] = rng.integers(1, 5, size=len(cells))
    return puzzles


def random_states(count, order, seed):
    """Return random states (count, cells, side): each candidate is alive with a chance that
    is random for a state."""
    rng = np.random.default_rng(seed)
    side = order * order
    return rng.random((count, side * side, side)) < rng.uniform(0.15, 0.95, size=(count, 1, 1))


def causes_of(cell, digit, order):
    """Return the four causes of a candidate as lists of (cell, digit): its cell, and its
    digit in its row, its column and its box."""
    side = order * order
    row, column = divmod(cell, side)
    top, left = order * (row // order), order * (column // order)
    box = [(top + i) * side + left + j for i in range(order) for j in range(order)]
    units = [row * side + np.arange(side), np.arange(side) * side + column, box]
    return [[(cell, other) for other in range(side)]] + [
        [(int(other), digit) for other in unit] for unit in units
    ]


def slow_classes(alive, order):
    """Return the class of each candidate of a state, from the text of `choice.py`."""
    result = np.full(alive.shape, -1)
    for cell, digit in zip(*np.nonzero(alive), strict=True):
        mine, *others = [
            sum(alive[place] for place in cause) for cause in causes_of(cell, digit, order)
        ]
        pairs = sum(count == 2 for count in others)
        if mine < 2:
            continue
        if mine == 2 and pairs == 1:
            name = "both"
        elif mine == 2 and pairs == 0:
            name = "cell"
        elif mine == 2 or pairs:
            name = "place"
        else:
            name = "open"
        result[cell, digit] = choice.CLASSES.index(name)
    return result


def slow_choice(alive, order, classes):
    """Return the guess of a state: the first candidate of the best class that is there."""
    mine = slow_classes(alive, order)
    for name in classes:
        found = np.argwhere(mine == choice.CLASSES.index(name))
        if len(found):
            return tuple(int(number) for number in found[0])
    return None


def model_events(fast, clues, rounds):
    """Return the guesses of the model and the guesses that it takes back, in their order,
    in the form of the events of `search`."""
    groups = fast.model.groups
    cells, side = groups["decide"].shape
    numbers = np.concatenate([groups[name].ravel() for name in ("decide", "undecide")])
    y, _ = fast.record(clues, rounds, numbers)
    events = []
    for _, neuron in zip(*np.nonzero(y), strict=True):
        kind = "guess" if neuron < cells * side else "back"
        events.append((kind, *divmod(int(neuron) % (cells * side), side)))
    return events


def test_the_classes_of_a_candidate():
    assert choice.CLASSES == ("both", "cell", "place", "open")
    assert len(choice.orders()) == 24 and len(set(choice.orders())) == 24
    assert choice.orders()[0] == choice.CLASSES
    assert choice.checked(["open", "place", "cell", "both"]) == choice.CLASSES[::-1]
    for wrong in (("both", "cell", "place"), ("both", "cell", "place", "place"), "pair"):
        with pytest.raises(ValueError, match="each of these names one time"):
            choice.checked(wrong)
    # A state of 16 cells, by hand. With each candidate, no cause has exactly 2 candidates.
    alive = np.ones((16, 4), dtype=bool)
    assert (choice.classes_of(alive, 2) == choice.CLASSES.index("open")).all()
    # The cell 0 keeps the digits 1 and 2. No row, column or box has a digit in 2 places:
    # the two candidates have the class "cell", and each other candidate has "open".
    alive[0, 2:] = False
    mine = choice.classes_of(alive, 2)
    assert mine[0].tolist() == [1, 1, -1, -1] and (mine[1:] == 3).all()
    # The digit 1 leaves the cells 2 and 3: the row 0 has it in the cells 0 and 1 only. Its
    # candidate of the cell 0 has the class "both", and that of the cell 1, a cell with 4
    # candidates, has "place". The box of the cells 2, 3, 6 and 7 has the digit in the cells
    # 6 and 7 only: these two candidates have "place" too.
    alive[2:4, 0] = False
    mine = choice.classes_of(alive, 2)
    assert mine[0].tolist() == [0, 1, -1, -1] and mine[1].tolist() == [2, 3, 3, 3]
    assert mine[2].tolist() == [-1, 3, 3, 3]
    assert mine[:, 0].tolist() == [0, 2, -1, -1, 3, 3, 2, 2] + [3] * 8
    assert (mine[1:, 1:] == 3).all()
    # The digit 1 leaves the cells 8 and 12 too: the column 0 has it in 2 places. Its
    # candidate of the cell 0 now has two other causes with 2 candidates: "place". So has
    # that of the cell 4, and the box of the cells 8, 9, 12 and 13 has the digit in 2 places.
    alive[[8, 12], 0] = False
    mine = choice.classes_of(alive, 2)
    assert mine[0].tolist() == [2, 1, -1, -1] and mine[4].tolist() == [2, 3, 3, 3]
    assert mine[:, 0].tolist() == [2, 2, -1, -1, 2, 3, 2, 2, -1, 2, 3, 3, -1, 2, 3, 3]
    # A cell with one candidate has no class, and a state with such cells only has no guess.
    alive[1, 1:] = False
    assert choice.classes_of(alive, 2)[1].tolist() == [-1, -1, -1, -1]
    full = np.eye(4, dtype=bool)[np.arange(16) % 4]
    assert (choice.classes_of(full, 2) == -1).all() and choice.choose(full, 2) is None
    # Random states of both sizes, against the text of the module. Each class is there.
    seen = set()
    for order in (2, 3):
        states = random_states(60, order, seed=order)
        for state in states:
            mine = choice.classes_of(state, order)
            assert (mine == slow_classes(state, order)).all()
            seen |= set(mine.ravel().tolist())
        # More states at a time.
        assert (choice.classes_of(states, order) == [slow_classes(s, order) for s in states]).all()
    assert seen == {-1, 0, 1, 2, 3}


def test_the_guess_is_the_first_candidate_of_the_best_class():
    for order in (2, 3):
        states = random_states(40, order, seed=10 + order)
        firsts = set()
        for state in states:
            for classes in choice.orders():
                guess = choice.choose(state, order, classes)
                assert guess == slow_choice(state, order, classes)
                if guess is not None:
                    firsts.add(choice.CLASSES[slow_classes(state, order)[guess]])
        # Each class is the class of a guess in one state or more.
        assert firsts == set(choice.CLASSES)
    with pytest.raises(ValueError, match="each of these names one time"):
        choice.choose(states[0], 3, ("cell", "both"))


def test_the_roles_of_the_neurons_of_the_choice():
    for order in (2, 3):
        side = order * order
        states = random_states(30, order, seed=20 + order)
        for classes in (choice.CLASSES, ("open", "place", "cell", "both"), choice.orders()[9]):
            many = choice.roles(states, order, classes)
            assert set(many) == set(NEW)
            for number, state in enumerate(states):
                mine = choice.roles(state, order, classes)
                assert all((mine[name] == many[name][number]).all() for name in NEW)
                assert all(table.dtype == np.int64 for table in mine.values())
                # The counters of the cells and of the places of a digit.
                counts = state.sum(axis=1)
                places = state[circuit.units(order)].sum(axis=1)
                for least, word in ((2, "two"), (3, "three"), (4, "four")):
                    assert (mine[f"{word}_up"] == np.maximum(counts - least + 1, 0)).all()
                    assert (mine[f"{word}_places"] == np.maximum(places - least + 1, 0)).all()
                # The marks, and the class of a candidate as a sum of its marks.
                slow = slow_classes(state, order)
                for name, weights in choice.MARKS.items():
                    total = sum(weight * mine[mark] for mark, weight in weights.items())
                    assert (total == (slow == choice.CLASSES.index(name))).all()
                assert (mine["in_open"] == (slow >= 0)).all()
                # The classes that are there, the picked candidates and the guess.
                there = [(slow == choice.CLASSES.index(name)).any() for name in classes]
                assert mine["absent"].tolist() == [int(not any(there[: j + 1])) for j in range(4)]
                best = classes[there.index(True)] if any(there) else None
                picked = slow == choice.CLASSES.index(best) if best else np.zeros_like(state)
                assert (mine["pick"] == picked).all() and not mine["pick_over"].any()
                assert (mine["cell_pick"] == picked.sum(axis=1)).all()
                cells = np.flatnonzero(picked.any(axis=1))
                first = cells[0] if len(cells) else side * side
                assert (mine["first_cell"] == (np.arange(side * side) <= first)).all()
                guess = choice.choose(state, order, classes)
                assert mine["can_branch"].tolist() == [int(guess is not None)]
                assert mine["branch"].sum() == (guess is not None)
                assert guess is None or mine["branch"][guess] == 1


def depths(model, names):
    """Return for each group of `names` the number of rounds from a change of `cand` to its
    last change: the longest way to it in gx through these groups."""
    owner = np.full(model.count, -1)
    for number, name in enumerate(names):
        owner[model.groups[name].ravel()] = number
    inside = (owner[model.gx_target] >= 0) & (owner[model.gx_source] >= 0)
    pairs = set(zip(owner[model.gx_target[inside]], owner[model.gx_source[inside]], strict=True))
    depth = {names.index("cand"): 0}
    while len(depth) < len(names):
        before = len(depth)
        for number in range(len(names)):
            sources = [source for target, source in pairs if target == number]
            if number not in depth and all(source in depth for source in sources):
                depth[number] = 1 + max(depth[source] for source in sources)
        left = [name for number, name in enumerate(names) if number not in depth]
        assert len(depth) > before, f"The groups {left} are in a circle, or read none of them."
    return {names[number]: rounds for number, rounds in depth.items()}


def test_the_groups_and_the_times_of_the_choice():
    for order in (2, 3):
        present, model = build(order), build(order, classes=choice.CLASSES)
        old = {"pair", "open", "pick_pair", "pick_open"}
        assert set(present.groups) - set(model.groups) == old
        assert set(model.groups) - set(present.groups) == set(NEW) - set(present.groups)
        # Each group has a role. The role `on` is for a model with more than one task.
        assert set(choice.ROLES) - set(model.groups) == {"on"}
        assert set(model.groups) <= set(choice.ROLES)
        side = order * order
        cells = side * side
        for name, shape in (
            ("four_up", (cells,)),
            ("two_places", (3 * side, side)),
            ("in_open", (cells, side)),
            ("absent", (4,)),
            ("pick_over", (cells, side)),
            ("first_cell", (cells,)),
            ("branch", (cells, side)),
        ):
            assert model.groups[name].shape == shape
        # The new groups: 3 counters for each of 4 * cells causes, 4 marks for each
        # candidate, and the neurons of the pick.
        new = 3 * 4 * cells + 4 * cells * side + 4 + 2 * cells * side + 2 * cells
        assert model.count - present.count == new - (2 + 4) * cells
        # The search does not read `can_branch` before the round 5 after the last change of
        # the candidates, and `branch` not before the round 8 (`parts.Search`, with the
        # window of `circuit.py`): each has its last change by then.
        rounds = depths(model, ["cand", *NEW])
        assert [rounds[name] for name in NEW[:6]] == [1] * 6
        assert [rounds[name] for name in NEW[6:10]] == [2] * 4
        assert (rounds["absent"], rounds["pick"], rounds["pick_over"]) == (3, 4, 4)
        assert (rounds["cell_pick"], rounds["first_cell"], rounds["branch"]) == (5, 6, 7)
        assert rounds["can_branch"] == 4 <= circuit.WINDOW
        assert rounds["branch"] <= circuit.WINDOW + 3
        # The same count for the present model: the method of this test.
        names = ["cand", "two_up", "three_up", "pair", "open", "pick_pair", "pick_open"]
        rounds = depths(present, [*names, "branch", "can_branch"])
        assert (rounds["branch"], rounds["can_branch"]) == (4, 5)
    with pytest.raises(ValueError, match="each of these names one time"):
        build(2, classes=("both", "cell"))


def test_the_model_makes_the_guesses_of_the_program_for_each_order():
    puzzles = small_puzzles(150, seed=2)
    present = solve(FastKernel(build(2)), puzzles, LIMIT)
    counts = set()
    for classes in choice.orders():
        fast = FastKernel(build(2, classes=classes))
        result = solve(fast, puzzles, LIMIT)
        assert (result.rounds > 0).all()
        for number, puzzle in enumerate(puzzles):
            events = []
            solution, pushes, pops = search(puzzle, 2, events, classes=classes)
            assert (result.pushes[number], result.pops[number]) == (pushes, pops)
            # The model guesses the same digits in the same cells, in the same order.
            assert model_events(fast, puzzle, int(result.rounds[number])) == events
            assert result.done[number] == (solution is not None)
            assert result.failed[number] == (solution is None)
            expected = np.zeros_like(puzzle) if solution is None else solution
            assert np.array_equal(result.digits[number], expected)
        # A puzzle has an answer for this model if it has one for the present model.
        assert np.array_equal(result.done, present.done)
        counts.add((int(result.pushes.sum()), int(result.pops.sum())))
    # The orders give different searches, and some take guesses back.
    assert len(counts) > 5 and max(pops for _, pops in counts) > 50


def test_the_neurons_of_the_choice_are_their_roles_at_a_rest():
    cases = [(2, classes, small_puzzles(40, seed=5)) for classes in choice.orders()[::5]]
    full = random_clues(random_solutions(3, seed=3), seed=4, smallest=20, largest=28)
    cases.append((3, choice.CLASSES, full))
    most = 0
    for order, classes, puzzles in cases:
        fast = FastKernel(build(order, classes=classes))
        groups = fast.model.groups
        result = solve(fast, puzzles, LIMIT)
        names = ["cand", "decide", "push", *NEW]
        numbers = np.concatenate([groups[name].ravel() for name in names])
        ends = np.cumsum([groups[name].size for name in names])
        rests = 0
        # The groups that the search reads when it starts a guess, and those before them.
        early = [name for name in NEW if name not in ("first_cell", "branch")]
        for number, puzzle in enumerate(puzzles):
            y, _ = fast.record(puzzle, int(result.rounds[number]), numbers)
            parts = dict(zip(names, np.split(y, ends[:-1], axis=1), strict=True))
            # In each round, also when the search is not at rest: a guess is 0 or 1, and so
            # is a pick less what it has above 1.
            assert parts["branch"].max() <= 1
            assert set(np.unique(parts["pick"] - parts["pick_over"]).tolist()) <= {0, 1}
            most = max(most, int(parts["pick"].max()))
            # The round before each guess, and the last round: each group is its role.
            fired = np.flatnonzero(parts["decide"].any(axis=1))
            for at in [*(fired - 1).tolist(), len(y) - 1]:
                alive = parts["cand"][at].reshape(groups["cand"].shape) > 0
                mine = choice.roles(alive, order, classes)
                assert all((parts[name][at] == mine[name].ravel()).all() for name in NEW)
                rests += 1
            # The first pulse of a guess is 3 rounds before the guess. The search reads
            # `can_branch` in the round before this pulse: the groups up to the round 5 are
            # their roles there already.
            pulses = np.flatnonzero(parts["push"][:, 0])
            assert (pulses + 3 == fired).all()
            for at in (pulses - 1).tolist():
                alive = parts["cand"][at].reshape(groups["cand"].shape) > 0
                mine = choice.roles(alive, order, classes)
                assert all((parts[name][at] == mine[name].ravel()).all() for name in early)
                assert parts["can_branch"][at].tolist() == [1]
        assert rests > 2 * len(puzzles)
    # A pick is above 1 in some rounds: `pick_over` is needed.
    assert most > 1


def test_the_model_of_81_cells_with_the_choice():
    fast, present = FastKernel(build(3, classes=choice.CLASSES)), FastKernel(build(3))
    hard = np.array([int(character) for character in HARD], dtype=np.uint8)
    no_solution = hard.copy()
    no_solution[1] = 2
    clues = random_clues(random_solutions(8, seed=8), seed=9, smallest=20, largest=30)
    puzzles = np.concatenate([clues, [hard, no_solution, np.zeros(81, dtype=np.uint8)]])
    result, other = solve(fast, puzzles, LIMIT), solve(present, puzzles, LIMIT)
    assert (result.rounds > 0).all()
    for number, puzzle in enumerate(puzzles):
        events = []
        solution, pushes, pops = search(puzzle, 3, events, classes=choice.CLASSES)
        assert (result.pushes[number], result.pops[number]) == (pushes, pops)
        assert model_events(fast, puzzle, int(result.rounds[number])) == events
        expected = np.zeros_like(puzzle) if solution is None else solution
        assert np.array_equal(result.digits[number], expected)
    assert result.failed.tolist() == [False] * 8 + [False, True, False]
    assert np.array_equal(result.done, other.done) and result.pops[8] > 20
    # The puzzle with one answer has the answer of the present model. Its search is another.
    assert np.array_equal(result.digits[8], other.digits[8])
    assert (result.pushes[8], result.pops[8]) != (other.pushes[8], other.pops[8])
    # The synapses alone hold the state of the search: with each y set to 0 at each rest,
    # the model gives the same result.
    wiped = solve(fast, puzzles, LIMIT, wipe=True)
    for name in ("digits", "done", "failed", "pushes", "pops"):
        assert np.array_equal(getattr(result, name), getattr(wiped, name))
    assert np.array_equal(wiped.wipes, result.pushes + result.pops + 1)
    # The properties of the family, as for the present model: whole numbers on edges.
    model = fast.model
    for weights in (model.gx_weight, model.gy_weight):
        assert weights.dtype == np.int64 and (weights != 0).all()
    assert model.token_emb.shape == (10, 28) and model.encoder.shape == (28, model.count)
    # The shares of the active neurons, with the puzzles of the test of the present model.
    assert result.x_active[:8].max() < 0.15 and result.y_active[:8].max() < 0.08
    assert other.y_active[:8].max() < result.y_active[:8].max()
    assert result.x_peak.max() < 0.3 and result.y_peak.max() < 0.3


def test_the_classes_from_the_causes_of_the_answers():
    for order in (2, 3):
        side = order * order
        known = answers.known_causes(order)
        others = answers.other_causes(known, side)
        # The causes that are not the candidates of one cell: a digit in a row, a column
        # or a box.
        assert others.shape == (3 * side * side, side**3) and (others.sum(axis=1) == side).all()
        assert (others.sum(axis=0) == 3).all()
        for state in random_states(40, order, seed=30 + order):
            mine = answers.cause_classes(state.reshape(-1), others, side)
            assert (mine.reshape(state.shape) == choice.classes_of(state, order)).all()
    # With no cause of a row, a column or a box, no candidate has such a pair. In this state
    # the digit 1 has two places in the first row, and each cell has 8 candidates or more:
    # the two candidates are of the class "place" with the causes of the rows, and "open"
    # with none.
    cells = [cause for cause in known if len({number // side for number in cause}) == 1]
    none = answers.other_causes(cells, side)
    assert len(cells) == side * side and none.shape == (0, side**3)
    place, opened = choice.CLASSES.index("place"), choice.CLASSES.index("open")
    state = np.ones((side * side, side), dtype=bool)
    state[2:side, 0] = False
    whole = answers.cause_classes(state.reshape(-1), others, side).reshape(state.shape)
    alone = answers.cause_classes(state.reshape(-1), none, side).reshape(state.shape)
    assert whole[:2, 0].tolist() == [place, place] and alone[:2, 0].tolist() == [opened, opened]
    assert (whole != alone).sum() == 2 and (whole == choice.classes_of(state, 3)).all()
    differ = 0
    for state in random_states(40, 3, seed=7):
        counts = np.repeat(state.sum(axis=1), side)
        alone = answers.cause_classes(state.reshape(-1), none, side)
        assert (alone == choice.class_table(state.reshape(-1), counts, 0)).all()
        differ += (alone.reshape(state.shape) != choice.classes_of(state, 3)).any()
    assert differ > 20
    # A made-up cause of two candidates that share no cell, no row and no digit: in the
    # state with each candidate alive, the two are a pair, and no other candidate has one.
    made = answers.other_causes([(3, 40 * side + 5)], side)
    mine = answers.cause_classes(np.ones(side**3, dtype=bool), made, side)
    assert np.flatnonzero(mine == place).tolist() == [3, 40 * side + 5]
    assert (np.delete(mine, [3, 40 * side + 5]) == opened).all()


def test_the_count_of_the_cost_gives_the_order_of_the_classes(monkeypatch):
    quiz, grids = answers.puzzles_of(2, 200, seed=0)
    found, _ = answers.causes(grids, 2)
    assert sorted(found) == answers.known_causes(2)
    few = {"puzzles": 200, "states": 300, "tried": 3, "least": 10}
    first, facts = answers.choice_costs(quiz, grids, found, 2, seed=3, **few)
    # The puzzles of 16 cells with one answer need no guess: the count uses puzzles with
    # few clues, made from the answers.
    assert facts["few_clues"] and facts["guesses_before"] == 0 and facts["puzzles"] == 200
    assert 100 < facts["states"] <= min(300, facts["kept"]) and facts["capped"] == 0
    assert facts["capped_puzzles"] == 0
    # With a limit of 1 guess, each search that makes a guess reaches the limit.
    # The puzzles of the first step need no guess, and those with few clues do.
    low = answers.choice_costs(quiz, grids, found, 2, seed=3, **(few | {"limit": 1}))[1]
    assert 0 < low["capped_puzzles"] == low["guesses"] <= 200 and low["order"] is None
    assert low["capped"] == low["first_guesses"] > 0
    assert (low["capped_before"], facts["capped_before"]) == (0, 0)
    # Puzzles of the first step that need a guess: the count has no second step, and
    # `capped_puzzles` is of the first one.
    loose = answers.few_clues(grids, np.random.default_rng(5), 0.1, 0.3)
    low = answers.choice_costs(loose, grids, found, 2, seed=3, **(few | {"limit": 1}))[1]
    assert not low["few_clues"] and "capped_before" not in low and "guesses_before" not in low
    assert 0 < low["capped_puzzles"] == low["guesses"] <= 200
    # With the limit of 1 guess for the first step, and no guess in the second one (each
    # puzzle with "few clues" has each clue here): `capped_before` is of the first step.
    whole = few | {"limit": 1, "clues": (1.0, 1.0), "least": 10**6}
    low = answers.choice_costs(loose, grids, found, 2, seed=3, **whole)[1]
    assert low["few_clues"] and low["capped_puzzles"] == low["guesses"] == 0
    assert 0 < low["capped_before"] == low["guesses_before"] <= 200
    # With a limit of 2 guesses, some searches of the first step reach it and some do not,
    # and with the limit of the count none does: `capped_before` is no number of guesses.
    low = answers.choice_costs(loose, grids, found, 2, seed=3, **(whole | {"limit": 2}))[1]
    assert 0 < low["capped_before"] < low["guesses_before"] - low["capped_before"] < 400
    del whole["limit"]
    low = answers.choice_costs(loose, grids, found, 2, seed=3, **whole)[1]
    assert low["few_clues"] and low["guesses_before"] > 200 and low["capped_before"] == 0
    assert facts["order"] == first and set(facts["classes"]) == set(choice.CLASSES)
    assert sum(one["first_guesses"] for one in facts["classes"].values()) == facts["first_guesses"]
    assert all(one["states"] <= facts["states"] for one in facts["classes"].values())
    # A fact for each two classes, with the states that have both.
    pairs = list(zip(*np.triu_indices(4, 1), strict=True))
    names = [f"{choice.CLASSES[one]}-{choice.CLASSES[two]}" for one, two in pairs]
    assert list(facts["gaps"]) == names and len(names) == 6
    for name, fact in facts["gaps"].items():
        states = [facts["classes"][one]["states"] for one in name.split("-")]
        assert 10 <= fact["states"] <= min(states) and fact["error"] > 0
    # The same count with processes: each puzzle and each state has its own random numbers.
    again = answers.choice_costs(quiz, grids, found, 2, seed=3, workers=2, **few)
    assert again == (first, facts)
    assert answers.choice_costs(quiz, grids, found, 2, seed=4, **few)[1] != facts
    with pytest.raises(ValueError, match="has no number `first`"):
        answers.choice_costs(quiz, grids, found, 2, seed=3, first=2)

    # A made-up cost: the search of a first guess has as many guesses as the place of the
    # class of the guess in an order says. The count then gives this order.
    real, others = answers.random_search, answers.other_causes(found, 4)
    cost = {"noise": 2}

    def made_up(state, tables, side, rng, limit, first=None, seen=None):
        if first is None:
            return real(state, tables, side, rng, limit, first, seen)
        mine = answers.cause_classes(state, others, side)[first]
        return cost[choice.CLASSES[mine]] + int(rng.integers(cost["noise"]))

    monkeypatch.setattr(answers, "random_search", made_up)
    for classes in (choice.CLASSES, ("open", "cell", "both", "place")):
        cost.update({name: 10 * 3**place for place, name in enumerate(classes)})
        first, facts = answers.choice_costs(quiz, grids, found, 2, seed=3, **few)
        assert first == list(classes) and facts["order"] == first
        for name, fact in facts["gaps"].items():
            one, two = name.split("-")
            cheaper = one if classes.index(one) < classes.index(two) else two
            assert fact["first"] == cheaper and (fact["gap"] < 0) == (cheaper == one)
            assert abs(fact["gap"]) > 3 * fact["error"]
        costs = [facts["classes"][name]["cost"] for name in classes]
        assert costs == sorted(costs)
        # The gap of two classes is the difference of the means of the logarithms of their
        # costs: the cost of the best class is 10 or 11, and that of the next one 30 or 31.
        best, second = classes[:2]
        name = next(name for name in facts["gaps"] if set(name.split("-")) == {best, second})
        gap = facts["gaps"][name]["gap"] * (1 if name.startswith(best) else -1)
        assert np.log(10 / 31) < gap < np.log(11 / 30)
    # The rule of the errors. With a larger `clear`, the count says nothing of each two
    # classes whose mean gap is fewer errors from 0: `clear` is between two of the 6.
    assert first == ["open", "cell", "both", "place"]
    far = {name: abs(fact["gap"]) / fact["error"] for name, fact in facts["gaps"].items()}
    ranked = sorted(far.values())
    steps = [ranked[number + 1] / ranked[number] for number in range(5)]
    number = int(np.argmax(steps))
    assert steps[number] > 1.05
    clear = float(np.sqrt(ranked[number] * ranked[number + 1]))
    none, fewer = answers.choice_costs(quiz, grids, found, 2, seed=3, **(few | {"clear": clear}))
    assert none is None and fewer["order"] is None
    for name, fact in fewer["gaps"].items():
        assert (fact["first"] is None) == (far[name] < clear)
        assert fact | {"first": None} == facts["gaps"][name] | {"first": None}
    assert sum(fact["first"] is None for fact in fewer["gaps"].values()) == number + 1
    # Two classes with one cost, and no random part of a cost: each gap of the two is 0.
    # The count says nothing of the two, and gives no order. The gap of each other two
    # classes is the same in each state, with an error of 0, and it has an answer.
    cost.update(both=10, cell=30, place=30, open=90, noise=1)
    first, facts = answers.choice_costs(quiz, grids, found, 2, seed=3, **few)
    assert first is None and facts["order"] is None
    assert facts["gaps"]["cell-place"] == facts["gaps"]["cell-place"] | {"gap": 0, "first": None}
    assert facts["gaps"]["cell-place"]["error"] == 0
    assert [fact["first"] for fact in facts["gaps"].values()].count(None) == 1
    assert facts["gaps"]["both-cell"]["gap"] == round(float(np.log(10 / 30)), 4)
    assert facts["gaps"]["both-cell"]["error"] < 1e-9
    # Too few states with two classes say nothing of them.
    cost.update(both=10, cell=30, place=90, open=270, noise=2)
    least = min(fact["states"] for fact in facts["gaps"].values()) + 1
    first, facts = answers.choice_costs(quiz, grids, found, 2, seed=3, **(few | {"least": least}))
    assert first is None and sum("gap" not in fact for fact in facts["gaps"].values()) >= 1
    assert sum("gap" in fact for fact in facts["gaps"].values()) >= 1


def test_the_answers_for_each_two_classes_give_an_order():
    names = choice.CLASSES
    pairs = [(names[one], names[two]) for one, two in zip(*np.triu_indices(4, 1), strict=True)]
    for classes in choice.orders():
        cheaper = [one if classes.index(one) < classes.index(two) else two for one, two in pairs]
        assert answers.class_order(cheaper) == list(classes)
        # With no answer for two classes there is no order.
        for number in range(len(pairs)):
            assert answers.class_order(cheaper[:number] + [None] + cheaper[number + 1 :]) is None
        assert answers.class_order(cheaper[:-1]) is None
    # Three classes in a circle: "both" before "cell" before "place" before "both".
    circle = {("both", "cell"): "both", ("cell", "place"): "cell", ("both", "place"): "place"}
    cheaper = [circle.get(pair, pair[0]) for pair in pairs]
    assert cheaper.count(None) == 0 and answers.class_order(cheaper) is None
    assert answers.class_order([]) is None
