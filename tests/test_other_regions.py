"""Tests of the experiment `experiments/other_regions`: the puzzles of a Sudoku with other
regions, the scripts, and the texts against the logs of the runs."""

import dataclasses
import importlib
import json
import math
import re
import sys

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import answers, circuit, inner, maze, sat_answers, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "other_regions"
SIZE = inner.SMALL_SIZES
SCRIPTS = ("regions", "layouts", "train")
# The blocks of the model in which a weight depends on the rows, the columns or the boxes.
UNIT_BLOCKS = ("hidden", "writes", "no_place")


@pytest.fixture(scope="module")
def scripts():
    """The scripts of the experiment as modules. They import each other by their names, so
    their folder is on the path while the tests of this file run. A module that another
    test loaded with one of these names is set aside, and it comes back at the end."""
    kept = {name: sys.modules.pop(name) for name in SCRIPTS if name in sys.modules}
    sys.path.insert(0, str(FOLDER))
    try:
        yield {name: importlib.import_module(name) for name in SCRIPTS}
    finally:
        sys.path.remove(str(FOLDER))
        for name in SCRIPTS:
            sys.modules.pop(name, None)
        sys.modules.update(kept)


@pytest.fixture(scope="module")
def regions(scripts):
    return scripts["regions"]


@pytest.fixture(scope="module")
def model():
    """The small model with the hand-written weights, and with no net for the guess."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def sets_of(found):
    return sorted(sorted(cause) for cause in found)


def test_the_regions_of_the_task(regions):
    """The regions of the two sizes: each cell is in one region, a region has as many
    cells as the grid has rows, and they are not the boxes of Sudoku."""
    for layout, side in ((regions.SMALL, 4), (regions.FULL, 9)):
        assert len(layout) == side and all(len(region) == side for region in layout)
        assert sorted(cell for region in layout for cell in region) == list(range(side * side))
        assert all(list(region) == sorted(region) for region in layout)
        boxes = regions.boxes(side)
        assert sorted(cell for box in boxes for cell in box) == list(range(side * side))
        assert set(layout) != set(boxes)
    assert regions.boxes(4) == ((0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15))
    assert regions.boxes(9)[4] == (30, 31, 32, 39, 40, 41, 48, 49, 50)
    # The small grid: the boxes of Sudoku one row down. Two regions have the halves of the
    # last row and of the first row, so no region is a box.
    moved = {tuple(sorted((cell + 4) % 16 for cell in box)) for box in regions.boxes(4)}
    assert set(regions.SMALL) == moved and not set(regions.SMALL) & set(regions.boxes(4))
    # The full grid: 5 boxes of Sudoku and 4 other regions, each of one piece. It is the
    # layout of a seed and a number of trades (`layouts.py` says why this one).
    assert regions.FULL == regions.layout(9, 11, 6)
    assert len(set(regions.FULL) & set(regions.boxes(9))) == 5
    assert all(regions._joined(region, 9) for region in regions.FULL)
    other = [region for region in regions.FULL if region not in regions.boxes(9)]
    assert sorted(cell for region in other for cell in region) == sorted(
        cell for box in (0, 1, 3, 4) for cell in regions.boxes(9)[box]
    )


def test_a_layout_of_random_trades(regions, monkeypatch):
    """`layout`: the boxes after trades of cells between regions that are next to each
    other. Each region stays one piece, and the layout has an answer."""
    assert regions.layout(9, 3, 0) == regions.boxes(9)
    assert regions.layout(4, 0, 0) == regions.boxes(4)
    seen = set()
    for seed in range(4):
        layout = regions.layout(9, seed, 8)
        assert layout == regions.layout(9, seed, 8)
        assert sorted(cell for region in layout for cell in region) == list(range(81))
        assert all(len(region) == 9 and regions._joined(region, 9) for region in layout)
        assert layout != regions.boxes(9)
        (grid,) = regions.grids(layout, 1, 0)
        assert regions.fits(grid[None], layout).all()
        seen.add(layout)
    assert len(seen) == 4
    # The layouts of a seed are steps of one walk: two trades more move 4 cells at most.
    for seed in (0, 1, 2, 3, 11):
        fewer, more = (regions.layout(9, seed, trades) for trades in (4, 6))
        where = [{cell: number for number, own in enumerate(one) for cell in own}
                 for one in (fewer, more)]
        assert 0 < sum(where[0][cell] != where[1][cell] for cell in range(81)) <= 4
    # The walk of a seed has the random numbers of the first puzzle of a training of this
    # seed at the same size: NumPy fills a short key with zeros, and they are the kind
    # "training" and the number 0 of a puzzle. Another puzzle has other numbers.
    assert regions.KINDS.index("training") == 0
    keys = ([3, 9], [3, 9, 0, 0], [3, 9, 0, 1])
    walk, first, second = (np.random.default_rng(key) for key in keys)
    drawn = walk.random(8)
    assert np.array_equal(drawn, first.random(8)) and not np.array_equal(drawn, second.random(8))
    assert not regions._joined((0, 1, 2, 12), 4) and regions._joined((0, 1, 5, 9), 4)
    assert sorted(regions._near(5, 4)) == [1, 4, 6, 9] and sorted(regions._near(0, 4)) == [1, 4]
    # A layout with no answer is not returned: the function makes the next one.
    calls, real = [], regions._grid

    def grid(layout, rng, tries=None):
        calls.append(layout)
        return None if len(calls) == 1 else real(layout, rng, tries)

    monkeypatch.setattr(regions, "_grid", grid)
    found = regions.layout(9, 3, 8)
    assert len(calls) == 2 and found == calls[1] != calls[0]


def test_the_search_counts_the_grids_that_fit_a_puzzle(regions):
    """`solutions`: a plain search with the rows, the columns and the regions."""
    empty = np.zeros(16, dtype=np.int64)
    # A grid of 16 cells has 288 answers with the boxes of Sudoku, and as many with the
    # boxes one row down: an answer of the one is an answer of the other, one row down.
    assert regions.solutions(empty, regions.boxes(4), 1000) == 288
    assert regions.solutions(empty, regions.SMALL, 1000) == 288
    assert regions.solutions(empty, regions.SMALL) == 2
    assert regions.solutions(empty, regions.SMALL, 7) == 7
    # With four rows as regions, a region gives no rule: each grid with each digit once
    # in each row and each column fits.
    rows = tuple(tuple(range(4 * row, 4 * row + 4)) for row in range(4))
    assert regions.solutions(empty, rows, 1000) == 576
    # Answers of Sudoku with its boxes: some fit the boxes one row down too, and some do
    # not. One row down, each of them fits.
    boxed = regions.grids(regions.boxes(4), 40, 0)
    assert regions.fits(boxed, regions.boxes(4)).all()
    both = regions.fits(boxed, regions.SMALL)
    assert 0 < both.sum() < len(boxed)
    assert regions.fits(np.roll(boxed, 4, axis=1), regions.SMALL).all()
    grid = boxed[~both][0]
    down = np.roll(grid, 4)
    assert not regions.fits(down[None], regions.boxes(4)).any()
    assert regions.solutions(down, regions.SMALL) == 1
    assert regions.solutions(grid, regions.SMALL) == 0
    # Two clues that break a rule: the same digit two times in a region.
    puzzle = empty.copy()
    puzzle[[4, 9]] = 3
    assert regions.solutions(puzzle, regions.SMALL) == 0
    assert regions.solutions(puzzle, regions.boxes(4), 1000) > 0
    # `fits`: a digit two times in a row, in a column, or in a region.
    for cells in ((0, 1), (0, 4), (4, 9)):
        wrong = down.copy()
        wrong[cells[1]] = wrong[cells[0]]
        assert not regions.fits(wrong[None], regions.SMALL).any()
    # Two cells of one region change their digits. In one column: two rows are wrong, and
    # nothing else. In one row: two columns are wrong, and nothing else.
    for cells in ([4, 8], [4, 5]):
        assert all(cell in regions.SMALL[0] for cell in cells)
        wrong = down.copy()
        wrong[cells] = wrong[cells[::-1]]
        assert not regions.fits(wrong[None], regions.SMALL).any()
    assert regions.fits(np.stack([down, grid, down]), regions.SMALL).tolist() == [True, False, True]
    # A clue that is no digit of the grid is an error: the number of the candidate of a 5
    # would be that of a 1 in the next cell. The limit of a count is 1 or more.
    for cell, value in ((0, 5), (15, 5), (3, -1)):
        puzzle = empty.copy()
        puzzle[cell] = value
        with pytest.raises(ValueError, match="A clue is a digit from 1 to 4, or 0 for no clue."):
            regions.solutions(puzzle, regions.SMALL)
    puzzle = empty.copy()
    puzzle[0] = 4
    assert regions.solutions(puzzle, regions.SMALL, 1000) == 288 // 4
    for limit in (0, -1):
        with pytest.raises(ValueError, match="The limit of a count of answers is 1 or more."):
            regions.solutions(down, regions.SMALL, limit=limit)
    assert regions.solutions(down, regions.SMALL, limit=1) == 1


@pytest.mark.parametrize("size", ["small", "full"])
def test_the_puzzles_have_one_answer(size, regions):
    """`puzzles`: each puzzle has the clues of its answer and no other answer, and the
    answer fits the regions. The kinds and the seeds have other puzzles."""
    layout, count = (regions.SMALL, 40) if size == "small" else (regions.FULL, 6)
    cells = len(layout) ** 2
    quiz, grids = regions.puzzles(layout, count, 3)
    assert quiz.shape == grids.shape == (count, cells) and quiz.dtype == grids.dtype == np.int64
    assert regions.fits(grids, layout).all()
    assert ((quiz == 0) | (quiz == grids)).all()
    assert all(regions.solutions(puzzle, layout) == 1 for puzzle in quiz)
    clues = (quiz > 0).sum(axis=1)
    # A puzzle keeps the share of its draw or more: 0.3 of the cells at least, and some
    # cell has no clue.
    assert clues.min() >= round(0.3 * cells) and clues.max() < cells
    assert clues.max() <= round(0.6 * cells)
    half = regions.puzzles(layout, 10, 3, least=0.5, most=0.5)[0]
    assert ((half > 0).sum(axis=1) == round(0.5 * cells)).all()
    assert not regions.fits(grids, regions.boxes(len(layout))).all()
    # The same call gives the same puzzles, with one process or with more.
    again = regions.puzzles(layout, count, 3, workers=2)
    assert np.array_equal(again[0], quiz) and np.array_equal(again[1], grids)
    # Fewer puzzles are the first ones: a puzzle has random numbers of its own.
    fewer = regions.puzzles(layout, 3, 3)
    assert np.array_equal(fewer[0], quiz[:3]) and np.array_equal(fewer[1], grids[:3])
    # Another kind and another seed have other answers, and no kind has those of another
    # seed of another kind.
    seen = {"training": grids}
    for kind in regions.KINDS[1:]:
        seen[kind] = regions.puzzles(layout, count, 3, kind)[1]
    seen["seed"] = regions.puzzles(layout, count, 4)[1]
    seen["test of 2"] = regions.puzzles(layout, count, 2, "test")[1]
    names = list(seen)
    for place, name in enumerate(names):
        for other in names[place + 1 :]:
            assert not np.array_equal(seen[name], seen[other])
    assert regions.KINDS == ("training", "test", "comparison")
    with pytest.raises(ValueError):
        regions.puzzles(layout, 2, 0, "check")
    # `grids`: answers alone, with each cell. They are the answers of the first puzzles
    # of a training of the seed.
    whole = regions.grids(layout, 5, 3)
    assert regions.fits(whole, layout).all() and whole.shape == (5, cells)
    assert np.array_equal(whole, grids[:5])
    # With a share of 0, a puzzle loses each digit that it can lose: each clue is needed.
    hard, solved = regions.puzzles(layout, 2, 1, least=0.0, most=0.0)
    for puzzle, grid in zip(hard, solved, strict=True):
        assert regions.solutions(puzzle, layout) == 1 and ((puzzle == 0) | (puzzle == grid)).all()
        for cell in np.flatnonzero(puzzle):
            less = puzzle.copy()
            less[cell] = 0
            assert regions.solutions(less, layout) == 2


@pytest.mark.parametrize("size", ["small", "full"])
def test_the_answers_give_the_sets_of_the_rules(size, regions):
    """`rules`: the sets of candidates of which an answer has exactly one, by the rules.
    The search for the causes finds these sets in the answers, and no more: the model has
    a place for each of them."""
    layout, order = (regions.SMALL, 2) if size == "small" else (regions.FULL, 3)
    side = order * order
    rules = regions.rules(layout)
    assert len(rules) == 4 * side * side == len({tuple(rule) for rule in rules})
    assert rules == sorted(rules) and all(rule == sorted(rule) for rule in rules)
    assert all(len(rule) == side for rule in rules)
    # The sets of the cells, and those of a digit in a region.
    lines = [list(range(cell * side, cell * side + side)) for cell in (0, side)]
    assert all(line in rules for line in lines)
    assert all(
        sorted(cell * side + digit for cell in region) in rules
        for region in layout
        for digit in range(side)
    )
    # They are not the sets of Sudoku: the boxes give other ones.
    known = sets_of(answers.known_causes(order))
    shared_ones = set(map(tuple, rules)) & set(map(tuple, known))
    assert rules != known and len(shared_ones) >= 3 * side * side
    assert regions.rules(regions.boxes(side)) == known
    grids = regions.grids(layout, 300 if size == "small" else 120, 0)
    found, facts = answers.causes(grids, order)
    assert sets_of(found) == rules and facts["causes"] == len(rules)
    other = regions.grids(layout, 50, 1)
    assert answers.misfits(other, found, order) == 0
    # An answer of Sudoku with its boxes does not fit them.
    boxed = regions.grids(regions.boxes(side), 20, 0)
    assert answers.misfits(boxed, found, order) > 0


def test_the_problems_of_the_task(scripts, regions):
    """What the task gives a lesson: puzzles of its regions for the training and other ones
    for the test, the sets of its rules as the known causes, and no teacher. The search
    for the causes and the counts are those of Sudoku."""
    train = scripts["train"]
    layout, sudoku = regions.SMALL, inner.PROBLEMS["sudoku"]
    given = train.problems_of(layout)
    assert given.teacher is False and sudoku.teacher is True
    for name in ("find", "misfits", "unfit", "counts", "form"):
        assert getattr(given, name) is getattr(sudoku, name)
    clues, grids = given.draw(30, SIZE, 5)
    again = given.draw(30, SIZE, 5)
    assert (clues == again[0]).all() and (grids == again[1]).all()
    assert regions.fits(grids, layout, clues).all()
    other, other_grids = given.fresh(30, SIZE, 5)
    assert (other == regions.puzzles(layout, 30, 5, "test")[0]).all()
    assert regions.fits(other_grids, layout, other).all() and not (other == clues).all()
    rules = regions.rules(layout)
    assert given.known([set(rule) for rule in reversed(rules)], SIZE)
    assert not given.known(rules[1:], SIZE)
    assert not given.known(regions.rules(regions.boxes(4)), SIZE)
    # The first half of a lesson with these problems: the answers give the sets of the
    # rules of the regions, and each answer of the test fits them.
    found = inner.found_of(given, SIZE, 300, 2)
    assert sets_of(found["found"]) == rules and found["facts"]["known"]
    assert found["check"]["answers"] == 60 and found["check"]["misfits"] == 0
    # With the puzzles of Sudoku for the test, answers do not fit the found sets.
    mixed = dataclasses.replace(given, fresh=sudoku.fresh)
    assert "failed" in inner.found_of(mixed, SIZE, 300, 2)


def test_the_hand_written_model_of_the_regions(scripts, regions, model, monkeypatch):
    """The model of the check has the rows, the columns and the regions as the units of
    its hand-written rules. With the boxes as the regions it is the model of Sudoku. With
    the regions of the task, it has other weights in the blocks of `UNIT_BLOCKS` only. The
    units of the module are back after the block, also after an error."""
    train = scripts["train"]
    kept = circuit.units
    with train.units_of(regions.boxes(4)):
        assert np.array_equal(circuit.units(2), kept(2))
    with pytest.raises(RuntimeError), train.units_of(regions.SMALL):
        units = circuit.units(2).tolist()
        assert units[:8] == kept(2)[:8].tolist()
        assert units[8:] == [sorted(region) for region in regions.SMALL]
        raise RuntimeError
    assert circuit.units is kept
    boxed = train.reference(SIZE, regions.boxes(4))
    other = train.reference(SIZE, regions.SMALL)
    assert circuit.units is kept
    for name in ("gx_target", "gx_source", "gx_weight"):
        assert np.array_equal(getattr(boxed, name), getattr(model, name))
    differ = set()
    for block in trained.BLOCKS["sudoku"]:
        tables = [trained.hand(one, "sudoku", block) for one in (other, model)]
        if not np.array_equal(*tables):
            differ.add(block.name)
    assert differ == set(UNIT_BLOCKS)

    def edges(one):
        order = np.lexsort((one.gx_weight, one.gx_source, one.gx_target))
        return np.stack([one.gx_target, one.gx_source, one.gx_weight])[:, order]

    # No other weight of the model depends on the regions: with the tables of these three
    # blocks of the model of Sudoku, the model of the regions is the model of Sudoku.
    assert not np.array_equal(edges(other), edges(model))
    back = trained.wire(other, tables_of(model, UNIT_BLOCKS))
    assert np.array_equal(edges(back), edges(model))
    assert np.array_equal(edges(trained.wire(model, tables_of(other, UNIT_BLOCKS))), edges(other))
    # The three chains of the task train these blocks, and three that read no unit.
    trained_ones = [(*chain.inner, *chain.taught) for chain in train.CHAINS.values()]
    others = {"naked", "empty_cell", "sound"}
    assert {name for names in trained_ones for name in names} == {*UNIT_BLOCKS, *others}
    # The hand-written model of the regions solves their puzzles, and that of Sudoku does
    # not: its runs end with a grid that is no answer.
    clues, grids = regions.puzzles(regions.SMALL, 60, 0, "comparison", least=0.0, most=0.0)
    line, result = train.runs(other, clues, regions.SMALL, 2)
    assert line["puzzles"] == line["stopped"] == line["right"] == 60
    assert (result.digits == grids).all()
    line, boxed_runs = train.runs(model, clues, regions.SMALL, 2)
    assert line["stopped"] == 60 and line["right"] < 60
    # Some of its runs end with a full grid and no conflict, and the grid does not fit the
    # regions: such a run is not right.
    ended = int((boxed_runs.done & ~boxed_runs.failed).sum())
    fit = int(regions.fits(boxed_runs.digits, regions.SMALL, clues).sum())
    assert line["right"] == fit < ended
    same, _ = train.runs(other, clues, regions.SMALL, 2, result)
    assert same["same_run"] == 60
    assert train.runs(model, clues, regions.SMALL, 2, result)[0]["same_run"] < 60
    # The same run: the grid, the rounds, the two ends, the guesses and those taken back.
    for name in ("digits", "rounds", "done", "failed", "pushes", "pops"):
        values = getattr(result, name)
        moved = ~values if values.dtype == bool else values + 1
        moved = dataclasses.replace(result, **{name: moved})
        assert train.runs(other, clues, regions.SMALL, 2, moved)[0]["same_run"] == 0, name
    # A run that the limit of the rounds ends did not stop by itself, and it is not right.
    monkeypatch.setattr(shared, "ROUNDS", 5)
    line, cut = train.runs(other, clues[:12], regions.SMALL, 2)
    assert (cut.rounds < 0).all() and line["stopped"] == line["right"] == 0
    assert line["rounds"] == 5.0


def test_the_sets_of_puzzles_of_the_comparison(scripts, regions):
    """The two sets: puzzles with one answer of which each clue is needed, and puzzles
    with few clues at random, which can have more answers: here, at the small size, most
    of 40 have. Each set has other random numbers, and so has each seed."""
    train = scripts["train"]
    layout = regions.SMALL
    quiz = train.sets_of(layout, 40, 3)
    assert list(quiz) == list(train.SETS) == ["one answer", "few clues"]
    assert all(clues.shape == (40, 16) for clues in quiz.values())
    counts = [regions.solutions(clues, layout, limit=2) for clues in quiz["one answer"]]
    assert counts == [1] * 40
    for clues in quiz["one answer"][:10]:
        for cell in np.flatnonzero(clues):
            less = clues.copy()
            less[cell] = 0
            assert regions.solutions(less, layout, limit=2) == 2
    more = [regions.solutions(clues, layout, limit=2) for clues in quiz["few clues"]]
    assert set(more) == {1, 2} and more.count(2) > 20
    shares = (quiz["few clues"] > 0).mean(axis=1)
    assert 0.25 <= shares.min() and shares.max() <= 0.45
    dug = regions.puzzles(layout, 40, 3, "comparison", 0.0, 0.0)[0]
    assert (quiz["one answer"] == dug).all()
    # The second set has the seed 1,000 more.
    few = regions.puzzles(layout, 40, 1003, "comparison", least=0.25, most=0.45, one=False)[0]
    assert (quiz["few clues"] == few).all()
    assert not (train.sets_of(layout, 40, 4)["few clues"] == quiz["few clues"]).all()
    # A run on a puzzle with more answers is right with any of them.
    reference = train.reference(SIZE, layout)
    line, result = train.runs(reference, quiz["few clues"], layout, 2)
    assert line["right"] == line["stopped"] == 40 and line["with_guess"] > 0
    assert line["rounds"] == round(float(result.rounds.mean()), 2)
    assert line["guesses"] == round(float(result.pushes.mean()), 2)
    assert line["backs"] == round(float(result.pops.mean()), 2)
    assert line["with_guess"] == int((result.pushes > 0).sum())
    assert len({line["rounds"], line["guesses"], line["backs"]}) == 3
    assert regions.fits(result.digits, layout, quiz["few clues"]).all()
    wrong = result.digits.copy()
    wrong[:, [0, 1]] = wrong[:, [1, 0]]
    assert not regions.fits(wrong, layout).any()
    # A grid with each digit once in each unit and another digit than a clue is not right.
    grid = regions.grids(layout, 1, 0)[0]
    clue = np.zeros(16, dtype=grid.dtype)
    clue[0] = grid[0] % 4 + 1
    assert regions.fits(grid[None], layout).all()
    assert not regions.fits(grid[None], layout, clue[None]).any()


def tables_of(model, names):
    return {
        ("sudoku", name): trained.hand(model, "sudoku", trained.block_of("sudoku", name))
        for name in names
    }


def test_the_rule_of_a_chain_does_not_depend_on_the_places(scripts, regions, model):
    """Two inner neurons of a chain change places: the tables are other ones, and the rule
    of the chain is the same (`rule_of`). With another weight, or with the boxes of Sudoku,
    the rule is another one."""
    train = scripts["train"]
    reference = train.reference(SIZE, regions.SMALL)
    conflict, writes = train.CHAINS["conflict"], train.CHAINS["writes"]
    for chain in train.CHAINS.values():
        assert train.rule_of(reference, chain) == train.rule_of(reference, chain)
        boxed = train.rule_of(model, chain) == train.rule_of(reference, chain)
        assert boxed == (chain.name == "naked")
    # An inner neuron of `empty_cell` and one of `no_place` change their weights. The
    # block `sound` reads each of them with the same weight.
    learned = tables_of(reference, (*conflict.inner, *conflict.taught))
    first, second = learned["sudoku", "empty_cell"], learned["sudoku", "no_place"]
    assert first.shape[1] == second.shape[1] and not np.array_equal(first[0], second[0])
    first[0], second[0] = second[0].copy(), first[0].copy()
    moved = inner.wire(reference, learned, SIZE)
    assert not np.array_equal(
        trained.hand(moved, "sudoku", trained.block_of("sudoku", "empty_cell")),
        trained.hand(reference, "sudoku", trained.block_of("sudoku", "empty_cell")),
    )
    assert train.rule_of(moved, conflict) == train.rule_of(reference, conflict)
    # One weight of an inner neuron less: another rule.
    column = int(np.flatnonzero(first[0])[0])
    first[0, column] = 0
    less = inner.wire(reference, learned, SIZE)
    assert train.rule_of(less, conflict) != train.rule_of(reference, conflict)
    # Another weight from an inner neuron to a neuron with a target: another rule.
    learned = tables_of(reference, (*conflict.inner, *conflict.taught))
    sound = learned["sudoku", "sound"]
    _, sources = trained.neurons(reference, "sudoku", trained.block_of("sudoku", "sound"))
    inner_ones, _ = trained.neurons(reference, "sudoku", trained.block_of("sudoku", "empty_cell"))
    column = [int(source) for source in sources].index(int(inner_ones[0]))
    sound[int(np.flatnonzero(sound[:, column])[0]), column] *= 2
    heavy = inner.wire(reference, learned, SIZE)
    assert train.rule_of(heavy, conflict) != train.rule_of(reference, conflict)
    # Two inner neurons of `hidden` change their weights, and `writes` reads each with its
    # old weights: another rule. With the weights of `writes` moved too, the same rule.
    learned = tables_of(reference, (*writes.inner, *writes.taught))
    hidden, table = learned["sudoku", "hidden"], learned["sudoku", "writes"]
    block = trained.block_of("sudoku", "writes")
    _, sources = trained.neurons(reference, "sudoku", block)
    inner_ones, _ = trained.neurons(reference, "sudoku", trained.block_of("sudoku", "hidden"))
    place = {int(neuron): number for number, neuron in enumerate(sources)}
    a, b = 0, len(hidden) - 1
    assert not np.array_equal(hidden[a], hidden[b])
    hidden[[a, b]] = hidden[[b, a]]
    swapped = inner.wire(reference, learned, SIZE)
    assert train.rule_of(swapped, writes) != train.rule_of(reference, writes)
    columns = [place[int(inner_ones[a])], place[int(inner_ones[b])]]
    table[:, columns] = table[:, columns[::-1]]
    both = inner.wire(reference, learned, SIZE)
    assert train.rule_of(both, writes) == train.rule_of(reference, writes)
    old = trained.hand(reference, "sudoku", block)
    assert not np.array_equal(trained.hand(both, "sudoku", block), old)
    # A chain whose inner neurons read inner neurons has no rule of this form: the guess.
    guess = next(chain for chain in inner.ANSWER_CHAINS["sudoku"] if chain.name == "guess")
    with pytest.raises(ValueError, match="An inner neuron of the chain guess reads an inner"):
        train.rule_of(model, guess)


def test_a_chain_of_the_task_learns_with_no_teacher(scripts, regions, model, monkeypatch):
    """The chain `conflict` trained on the CPU with the puzzles of the regions of the task
    and their answers, and with the model of Sudoku. No function of the teacher runs: not
    for a state, not for a target, and not for a check after the training. The learned rule
    is that of the hand-written model of the regions, and not that of Sudoku."""
    train = scripts["train"]
    layout, chain = regions.SMALL, train.CHAINS["conflict"]
    few = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
    few |= {"harden": 1500, "batch": 1024, "device": "cpu", "seed": 2}
    for name in ("teacher", "_cause_sites", "states_of"):
        monkeypatch.setattr(inner, name, no_teacher)
    # The rule function of the teacher and its search, which those three call.
    for name in ("sudoku_roles", "sudoku_steps", "search_states", "roles_of"):
        monkeypatch.setattr(trained, name, no_teacher)
    seen, asked, real = [], [], inner.learn
    drawn, real_few = [], inner.sudoku_few

    def few_states(count, order, seed, **more):
        drawn.append((count, seed))
        return real_few(count, order, seed, **more)

    monkeypatch.setattr(inner, "sudoku_few", few_states)

    def learn(layout, given, targets, **named):
        asked.append((given, targets, named["sites"]))
        seen.append(real(layout, given, targets, **named))
        return seen[-1]

    monkeypatch.setattr(inner, "learn", learn)
    keyed, real_keys = [], inner._keys

    def keys(values):
        keyed.append(values)
        return real_keys(values)

    monkeypatch.setattr(inner, "_keys", keys)
    given = {"sudoku": train.problems_of(layout)}
    learned, (fact,) = inner.train(
        SIZE, model, ("sudoku",), {"sudoku": (chain,)}, problems=given, **few
    )
    assert (fact["chain"], fact["method"], fact["source"]) == ("conflict", "shared", "answers")
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    # The states with few candidates: those of the lesson, and a fifth as many for its
    # test with a seed that is 5 higher. So the test of a seed has the random numbers of
    # the lesson of the seed that is 5 higher.
    start = few["seed"] + 10 * trained.TASKS.index("sudoku")
    assert drawn == [(20_000, start + 3), (4_000, start + 5 + 3)]
    assert fact["examples"] == 40_000 and fact["test_examples"] == 8_000
    assert not [name for name in fact if name.startswith("teacher")]
    # Some examples of the test are no new state: the training has the same candidates.
    # The count is that of the examples of the test with a state of the lesson.
    assert "test_seen" in fact and len(keyed) == 2
    own, test = (np.asarray(values["cand"]) for values in keyed[:2])
    assert set(keyed[0]) == set(keyed[1]) == {"cand"}
    assert len(own) == 40_000 and len(test) == 8_000
    states = {row.tobytes() for row in np.ascontiguousarray(own.reshape(len(own), -1))}
    count = sum(row.tobytes() in states for row in np.ascontiguousarray(test.reshape(8_000, -1)))
    assert 0 < fact["test_seen"] == count < 8_000
    # The sites add the states with one cause alone to the examples of a training: 5 for
    # each of the 64 causes. The count of the seen examples is of the lesson, and not of
    # these: here no example of the test is one of them that the lesson does not have.
    taught = np.asarray(asked[0][0]["cand"])
    taught = np.ascontiguousarray(taught.reshape(len(taught), -1))
    assert len(taught) == 40_000 + 5 * 64
    assert np.array_equal(taught[:40_000], own.reshape(40_000, -1))
    added = {row.tobytes() for row in taught[40_000:]}
    assert len(added) == 320 and len(added - states) > 300
    rows_of_test = [row.tobytes() for row in np.ascontiguousarray(test.reshape(8_000, -1))]
    assert not any(row in added - states for row in rows_of_test)
    told = fact["answers"]
    assert (told["answers"], told["causes"], told["known"]) == (300, 64, True)
    assert told["check"] == {"answers": 60, "misfits": 0, "states": 8_000}
    assert 1 <= len(fact["tried"]) == len(seen) <= inner.SHARED["tries"]
    assert fact["tried"][-1]["fits"] and fact["tried"][-1]["wrong"] == 0
    # The inner neurons have the sets of the rules of the regions, one each.
    empty, place = learned["sudoku", "empty_cell"], learned["sudoku", "no_place"]
    both = np.concatenate([empty, place])
    assert sorted(np.flatnonzero(line[:64]).tolist() for line in both) == regions.rules(layout)
    reference = train.reference(SIZE, layout)
    wired = inner.wire(model, learned, SIZE)
    assert train.rule_of(wired, chain) == train.rule_of(reference, chain)
    assert train.rule_of(wired, chain) != train.rule_of(model, chain)
    line = train.line_of(2, fact, learned, {"reference": reference, "boxes": model}, wired)
    assert line["reference_rule"] is True and line["boxes_rule"] is False
    assert line["causes"] == 64 and line["known"] is True and line["exact"] is True
    assert line["test_seen"] == fact["test_seen"]
    assert not [name for name in line if name.startswith("teacher")]
    # With a teacher for the check, the same call with the same trainings asks it.
    results = iter(list(seen))
    monkeypatch.setattr(inner, "learn", lambda *given, **named: next(results))
    with pytest.raises(AssertionError, match="The teacher got a question"):
        again = {"sudoku": dataclasses.replace(given["sudoku"], teacher=True)}
        inner.train(SIZE, model, ("sudoku",), {"sudoku": (chain,)}, problems=again, **few)
    assert next(results, None) is None

    # The training does not read the hand-written weights of the blocks that it trains:
    # with a model in which each of them is 0, each training gets the same examples and
    # the same sites.
    names = (*chain.inner, *chain.taught)
    blank = {key: np.zeros_like(table) for key, table in tables_of(model, names).items()}
    empty = inner.wire(model, blank, SIZE)
    assert not any(tables_of(empty, names)[key].any() for key in blank)
    results, checked = iter(list(seen)), []

    def same(layout, given, targets, **named):
        old_given, old_targets, old_sites = asked[len(checked)]
        for mine, old in ((given, old_given), (targets, old_targets)):
            assert set(mine) == set(old)
            assert all(np.array_equal(mine[name], old[name]) for name in old)
        sites = named["sites"]
        assert np.array_equal(sites.spots, old_sites.spots)
        for mine, old in ((sites.site, old_sites.site), (sites.kind, old_sites.kind)):
            assert set(mine) == set(old)
            assert all(np.array_equal(mine[name], old[name]) for name in old)
        checked.append(True)
        return next(results)

    monkeypatch.setattr(inner, "learn", same)
    again, (other,) = inner.train(
        SIZE, empty, ("sudoku",), {"sudoku": (chain,)}, problems=given, **few
    )
    assert len(checked) == len(seen) and other["exact"]
    assert all(np.array_equal(again[key], learned[key]) for key in learned)
    # The check `known` of the record is a fact of the log, and nothing more: with a
    # record that says False, each training gets the same examples and the same sites.
    results = iter(list(seen))
    checked.clear()
    unknown = {"sudoku": dataclasses.replace(given["sudoku"], known=lambda found, size: False)}
    again, (other,) = inner.train(
        SIZE, model, ("sudoku",), {"sudoku": (chain,)}, problems=unknown, **few
    )
    assert len(checked) == len(seen) and other["exact"]
    assert other["answers"]["known"] is False and fact["answers"]["known"] is True
    assert all(np.array_equal(again[key], learned[key]) for key in learned)


def test_the_lines_of_the_script_of_the_training(scripts, regions, model, monkeypatch, capsys):
    """Trainings that are made up: the tables of the hand-written model of the regions, a
    chain that is not solved, the tables of the model of Sudoku, and the arguments."""
    train = scripts["train"]
    layout = regions.SMALL
    reference = train.reference(SIZE, layout)
    names = {chain.name: (*chain.inner, *chain.taught) for chain in train.CHAINS.values()}
    assert list(names) == ["writes", "conflict", "naked"]
    calls = []

    def made_up(size, given, tasks, chains, **options):
        calls.append((size, given, tasks, chains, options))
        seed = options["seed"]
        record = options["problems"]["sudoku"]
        record.draw(options["searches"], size, seed + 7)
        record.fresh(options["searches"] // 5, size, seed + 7)
        learned, facts = {}, []
        for chain in chains["sudoku"]:
            solved = seed != 3 or chain.name != "writes"
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5, "exact": solved}
            if solved:
                learned |= tables_of(reference if seed == 0 else model, names[chain.name])
                check = {"answers": 6, "misfits": 0, "states": 9}
                known = seed == 0
                fact["answers"] = {"causes": 64, "known": known, "check": check, "sizes": [4]}
                fact |= {"examples": 7, "wrong_examples": 0}
                fact |= {"test_examples": 3, "test_wrong_examples": 0, "made": 11}
                fact |= {"test_seen": 2}
                tried = [{"seed": seed, "fits": False, "stopped": "made up"}]
                fact["tried"] = tried + [{"seed": seed + 1000, "fits": True, "wrong": 0}]
            else:
                fact |= {"failed": "made up"}
            facts.append(fact)
        return learned, facts

    monkeypatch.setattr(inner, "train", made_up)
    arguments = ("seeds=0,3,5", "lesson=30", "random=7", "few=5", "device=cuda")
    lines = run(train, monkeypatch, capsys, *arguments, "compare=40", "workers=1", "threads=2")
    head, where, *lines = lines
    text = "small size, regions other, {'random': 7, 'few': 5}, device cuda, lesson 30"
    assert head == f"{text}, compare 40, chains writes,conflict,naked"
    assert json.loads(where) == {"regions": [list(region) for region in layout]}
    # Each training has the model of Sudoku, the three chains, and the problems of the task.
    for (size, given, tasks, chains, options), seed in zip(calls, (0, 3, 5), strict=True):
        assert size == SIZE and tasks == ("sudoku",)
        assert chains == {"sudoku": tuple(train.CHAINS.values())}
        assert np.array_equal(given.gx_weight, model.gx_weight)
        assert np.array_equal(given.gx_source, model.gx_source)
        (task, problems), = options.pop("problems").items()
        assert task == "sudoku" and problems.teacher is False
        assert options == {"searches": 30, "random": 7, "few": 5, "seed": seed, "device": "cuda"}
    lines = [json.loads(line) for line in lines]
    assert [line["seed"] for line in lines] == [0] * 7 + [3] * 7 + [5] * 7
    # The line of the repeated puzzles of each seed comes after the lines of its chains.
    counts = [lines.pop(start) for start in (17, 10, 3)][::-1]
    for line, seed in zip(counts, (0, 3, 5), strict=True):
        assert list(line) == ["seed", "lesson", "quiz"] and line["seed"] == seed
        clues, grids = regions.puzzles(layout, 30, seed + 7)
        test, test_grids = regions.puzzles(layout, 6, seed + 7, "test")
        mine, other = ({tuple(row) for row in table.tolist()} for table in (clues, test))
        answers = {tuple(grid) for grid in grids.tolist()}
        others = {tuple(grid) for grid in test_grids.tolist()}
        assert line["lesson"] == {
            "seeds": [seed + 7],
            "puzzles": len(mine),
            "answers": len(answers),
            "test": len(other),
            "test_answers": len(others),
            "test_new": len(other - mine),
            "test_answers_new": len(others - answers),
        }
        quiz = train.sets_of(layout, 40, seed)
        assert [one["kind"] for one in line["quiz"]] == list(quiz)
        for one, clues in zip(line["quiz"], quiz.values(), strict=True):
            rows = [tuple(row) for row in clues.tolist()]
            assert one["puzzles"] == 40 and one["different"] == len(set(rows))
            assert one["new"] == sum(row not in mine | other for row in rows)
    for start in (0, 6, 12):
        assert [line.get("chain") for line in lines[start : start + 3]] == list(names)
        models = [line.get("model") for line in lines[start + 3 : start + 6]]
        assert models == ["reference", "boxes", "learned"]
    # The seed 0: the tables of the hand-written model of the regions.
    for line in lines[:3]:
        name = line["chain"]
        assert line == {
            "seed": 0,
            "chain": name,
            "method": "shared",
            "source": "answers",
            "causes": 64,
            "known": True,
            "check": {"answers": 6, "misfits": 0, "states": 9},
            "exact": True,
            "examples": 7,
            "wrong_examples": 0,
            "test_examples": 3,
            "test_wrong_examples": 0,
            "test_seen": 2,
            "trainings": 2,
            "tried": [{"stopped": "made up", "fits": False}, {"fits": True, "wrong": 0}],
            "weights": line["weights"],
            "reference": {block: True for block in names[name]},
            "reference_rule": True,
            "boxes": line["boxes"],
            "boxes_rule": name == "naked",
            "seconds": 1.5,
        }
        tables = tables_of(reference, names[name])
        assert line["weights"] == {
            block: int(np.count_nonzero(tables["sudoku", block])) for block in names[name]
        }
        assert line["boxes"] == {
            block: block in ("naked", "empty_cell", "sound") for block in names[name]
        }
    kinds = ["one answer", "few clues"]
    hand, boxed, learned = lines[3:6]
    for line in (hand, boxed, learned):
        assert [one["kind"] for one in line["sets"]] == kinds
        assert all(one["puzzles"] == one["stopped"] == 40 for one in line["sets"])
    assert set(hand) == set(boxed) == {"seed", "model", "sets", "seconds"}
    assert [one["right"] for one in hand["sets"]] == [40, 40]
    assert all(one["right"] < 40 for one in boxed["sets"])
    assert (learned["solved"], learned["blocks"]) == (3, 6)
    for mine, other in zip(learned["sets"], hand["sets"], strict=True):
        assert mine == other | {"same_run": 40}
        assert list(mine) == [
            "kind", "puzzles", "stopped", "right", "same_run", "rounds", "guesses", "backs",
            "with_guess",
        ]
    assert hand["sets"][1]["with_guess"] > 0 == hand["sets"][0]["with_guess"]
    # The seed 3: a chain that is not solved. No model has the learned tables.
    failed, *rest = lines[6:9]
    assert failed == {
        "seed": 3, "chain": "writes", "method": "shared", "source": "answers", "exact": False,
        "failed": "made up", "trainings": 0, "tried": [], "weights": {}, "reference": {},
        "boxes": {}, "seconds": 1.5,
    }
    assert all("reference_rule" not in line and "boxes_rule" not in line for line in rest)
    # The chain `conflict` of this seed has the tables of Sudoku: the block of the regions
    # is another one, and the two blocks that read no unit are the same.
    assert rest[0]["exact"] and rest[0]["chain"] == "conflict" and rest[0]["known"] is False
    assert rest[0]["reference"] == {"empty_cell": True, "no_place": False, "sound": True}
    assert {key: lines[11][key] for key in lines[11] if key != "seconds"} == {
        "seed": 3, "model": "learned", "solved": 2, "blocks": 4,
    }
    assert lines[9]["sets"] != hand["sets"]
    # The seed 5: the tables of the model of Sudoku, which is the model before a training.
    for line in lines[12:15]:
        assert line["exact"] and all(line["boxes"].values()) and line["boxes_rule"] is True
        assert line["known"] is False
        assert line["reference_rule"] is (line["chain"] == "naked")
    assert lines[17]["solved"] == 3
    for mine, other, right in zip(lines[17]["sets"], lines[16]["sets"], lines[15]["sets"]):
        assert mine["right"] == other["right"] < right["right"] == 40
        assert mine["same_run"] < 40
    # The puzzles of the comparison of a seed are those of `sets_of`.
    quiz = train.sets_of(layout, 40, 5)
    for kind, counts in zip(kinds, lines[16]["sets"], strict=True):
        assert {"kind": kind} | train.runs(model, quiz[kind], layout, 2)[0] == counts

    # The boxes of Sudoku as the regions, one chain, and no comparison.
    calls.clear()
    head, where, line = run(train, monkeypatch, capsys, "regions=boxes", "chains=naked")
    assert head.startswith("small size, regions boxes, {'random': ")
    assert head.endswith(", device cpu, lesson 2000, compare 0, chains naked")
    assert json.loads(where) == {"regions": [list(box) for box in regions.boxes(4)]}
    assert json.loads(line)["chain"] == "naked"
    ((_, _, _, chains, options),) = calls
    assert chains == {"sudoku": (train.CHAINS["naked"],)}
    numbers = {name: inner.SMALL_TRAINING[name] for name in ("random", "few")}
    assert {name: options[name] for name in numbers} == numbers
    assert options["searches"] == 2000 and options["device"] == "cpu" and options["seed"] == 0
    boxes = options["problems"]["sudoku"]
    assert boxes.known(regions.rules(regions.boxes(4)), SIZE) and boxes.teacher is False

    # The full size: the regions of the task with 81 cells, the numbers of the states of
    # the module for this size, and the model of 81 cells. The training is made up, with
    # no chain.
    assert train.layout_of("small") == layout and train.layout_of("full") == regions.FULL
    assert train.layout_of("small", "boxes") == regions.boxes(4)
    assert train.layout_of("full", "boxes") == regions.boxes(9)
    calls.clear()

    def no_chain(size, given, tasks, chains, **options):
        calls.append((size, given, tasks, chains, options))
        return {}, []

    monkeypatch.setattr(inner, "train", no_chain)
    arguments = ("size=full", "lesson=5", "workers=1", "threads=1")
    head, where = run(train, monkeypatch, capsys, *arguments)
    numbers = {name: inner.TRAINING[name] for name in ("random", "few")}
    text = f"full size, regions other, {numbers}, device cpu, lesson 5"
    assert head == f"{text}, compare 0, chains writes,conflict,naked"
    assert json.loads(where) == {"regions": [list(region) for region in regions.FULL]}
    ((size, given, _, _, options),) = calls
    assert size == shared.Sizes(3, **shared.BASE)
    assert len(given.gx_weight) > len(model.gx_weight)
    assert {name: options[name] for name in numbers} == numbers and options["searches"] == 5
    assert options["problems"]["sudoku"].known(regions.rules(regions.FULL), size)
    assert not options["problems"]["sudoku"].known(regions.rules(regions.boxes(9)), size)

    def no_training(*given, **named):
        raise AssertionError("A training started with a wrong argument.")

    monkeypatch.setattr(inner, "train", no_training)
    wrong = {
        "size=large": "The argument `size` is small or full.",
        "regions=rows": "The argument `regions` is other or boxes.",
        "steps=3": "The script has no argument `steps`.",
        "seeds=-1": "The argument `seeds` is 0 or more.",
        "compare=-1": "The argument `compare` is 0 or more.",
        "few=-1": "The argument `few` is 0 or more.",
        "lesson=0": "The argument `lesson` is 1 or more.",
        "workers=0": "The argument `workers` is 1 or more.",
        "threads=0": "The argument `threads` is 1 or more.",
        "seeds=1,1": "A seed or a chain is there twice.",
        "seeds=0,1000": "The argument `seeds` has numbers under 1000.",
        "chains=naked,naked": "A seed or a chain is there twice.",
        "chains=guess": "There is no chain `guess`.",
        "device=": "The argument `device` is cpu or cuda.",
        "device=gpu": "The argument `device` is cpu or cuda.",
    }
    calls.clear()
    for argument, text in wrong.items():
        monkeypatch.setattr(sys, "argv", ["train.py", argument])
        with pytest.raises(SystemExit, match=text):
            train.main()
    # An argument that is there twice is an error: the first one would have no effect.
    monkeypatch.setattr(sys, "argv", ["train.py", "seeds=0", "lesson=30", "seeds=100"])
    with pytest.raises(SystemExit, match="The argument `seeds` is there twice."):
        train.main()
    assert not calls
    assert train.options_of(["a=1", "b=x=y"]) == {"a": "1", "b": "x=y"}


def test_the_counts_of_the_repeated_puzzles(scripts, regions):
    """The line of a seed with the puzzles that are there more than once: a small grid has
    few answers, so a puzzle of a test or of the comparison can be one of the training."""
    train = scripts["train"]
    one = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0]])
    grids = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [4, 2, 1, 3], [2, 4, 3, 1]])
    test = np.array([[1, 0, 0, 0], [0, 0, 0, 4], [0, 0, 0, 4]])
    test_grids = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [3, 1, 2, 4]])
    drawn = [("training", 9, one[:2], grids[:2]), ("test", 9, test, test_grids)]
    drawn += [("training", 9, one, grids), ("training", 4, one[3:], grids[3:])]
    quiz = {"first": np.array([[0, 2, 0, 0], [0, 0, 0, 4], [0, 0, 0, 0], [0, 0, 0, 0]])}
    quiz["second"] = np.array([[4, 4, 4, 4]])
    line = train.repeats(drawn, quiz)
    assert line == {
        "lesson": {
            "seeds": [4, 9],
            "puzzles": 3,
            "answers": 3,
            "test": 2,
            "test_answers": 2,
            "test_new": 1,
            "test_answers_new": 1,
        },
        "quiz": [
            {"kind": "first", "puzzles": 4, "different": 3, "new": 2},
            {"kind": "second", "puzzles": 1, "different": 1, "new": 1},
        ],
    }
    assert json.loads(json.dumps(line)) == line
    # Each count is of its own puzzles or answers: 3 puzzles with 1 answer, and a test of
    # 2 puzzles with 1 answer.
    other = [("training", 1, one, grids[[0, 0, 0, 0]]), ("test", 1, test, grids[[3, 3, 3]])]
    counts = train.repeats(other, {})["lesson"]
    names = ("puzzles", "answers", "test", "test_answers", "test_new", "test_answers_new")
    assert [counts[name] for name in names] == [3, 1, 2, 1, 1, 1]
    assert train.repeats([], {}) == {
        "lesson": {
            "seeds": [],
            "puzzles": 0,
            "answers": 0,
            "test": 0,
            "test_answers": 0,
            "test_new": 0,
            "test_answers_new": 0,
        },
        "quiz": [],
    }
    # The record of a lesson adds each call for puzzles to a list.
    drawn = []
    record = train.problems_of(regions.SMALL, drawn=drawn)
    clues, answers = record.draw(5, SIZE, 3)
    other, _ = record.fresh(2, SIZE, 3)
    assert [(kind, seed) for kind, seed, _, _ in drawn] == [("training", 3), ("test", 3)]
    assert drawn[0][2] is clues and drawn[0][3] is answers and drawn[1][2] is other
    assert (clues == regions.puzzles(regions.SMALL, 5, 3)[0]).all()
    assert (other == regions.puzzles(regions.SMALL, 2, 3, "test")[0]).all()
    # A real lesson at the small size: the grid has 288 answers, so nearly each answer of
    # the test is an answer of the training, and puzzles repeat.
    drawn.clear()
    found = inner.found_of(record, SIZE, 2000, 0)
    assert "failed" not in found
    lesson = train.repeats(drawn, {})["lesson"]
    assert 250 < lesson["answers"] <= 288 and lesson["test_answers_new"] <= 10
    assert lesson["test_new"] < lesson["test"] <= 400 and lesson["puzzles"] <= 2000


def test_the_script_of_the_layouts(scripts, regions, monkeypatch, capsys):
    """The count of the layouts of the small grid, with each of its answers, and one
    layout of the full grid: the one of the task."""
    layouts = scripts["layouts"]
    grids = layouts.latin(4)
    assert grids.shape == (576, 16) and len({tuple(grid) for grid in grids.tolist()}) == 576
    square = grids.reshape(576, 4, 4)
    assert (np.sort(square, axis=1) == np.arange(1, 5)[:, None]).all()
    assert (np.sort(square, axis=2) == np.arange(1, 5)).all()
    cut = list(layouts.cuts(4))
    assert len(cut) == len(set(cut)) == 117 and regions.boxes(4) in cut
    for layout in cut:
        assert sorted(cell for region in layout for cell in region) == list(range(16))
    # The layout of the task is none of them: two of its regions are not one piece. Its
    # answers give the sets of its rules, 64 different ones.
    assert tuple(sorted(regions.SMALL)) not in {tuple(sorted(layout)) for layout in cut}
    fine = regions.fits(grids, regions.SMALL)
    assert fine.sum() == 288
    assert layouts.count_of(regions.SMALL, grids[fine], 2000) == (64, True)
    assert layouts.different(regions.SMALL) == layouts.different(regions.boxes(4)) == 64
    # A layout with two rows as regions: 56 different sets of the rules, and the answers
    # give 64 sets, which are thus not those of the rules.
    rows = ((0, 1, 2, 3), (4, 5, 8, 9), (6, 7, 10, 11), (12, 13, 14, 15))
    assert rows in cut and layouts.different(rows) == 56
    assert layouts.count_of(rows, grids[regions.fits(grids, rows)], 2000) == (64, False)
    assert layouts.count_of(rows, grids[regions.fits(grids, rows)], 63) == (None, False)
    # Its answers are the answers of the layout of the task: the two regions of the task
    # that are not one piece follow from the columns and the two other regions. So the two
    # layouts have the same causes, and the rules of the task name each of them.
    assert np.array_equal(regions.fits(grids, rows), fine)
    # With 3 answers a cell has 3 of its 4 digits at most: a candidate is in none of them,
    # and the count says so with a 0. With each answer but those with one candidate too.
    assert layouts.count_of(regions.SMALL, grids[fine][:3], 2000) == (0, False)
    most = grids[fine & (grids[:, 0] != 1)]
    assert len(most) == 216 and layouts.count_of(regions.SMALL, most, 2000) == (0, False)
    assert layouts.boxes_of(rows) == 0 and layouts.boxes_of(regions.boxes(4)) == 4
    assert layouts.boxes_of(regions.FULL) == 5

    head, line, totals = run(layouts, monkeypatch, capsys, "size=small")
    assert head == "small size: each layout of 4 regions, with each of its answers"
    assert json.loads(line) == {
        "answers": 288,
        "sets": 64,
        "boxes": 4,
        "regions": [list(box) for box in regions.boxes(4)],
    }
    assert totals.startswith("totals ")
    other = {"48": 2, "64": 6, "78": 12, "124": 40, "200": 2, "228": 18, "over": 28}
    assert json.loads(totals.removeprefix("totals ")) == {
        "layouts": 117, "no_answer": 8, "rules": 1, "sudoku": 1, "again": 0, "never": 0,
        "other": other,
    }
    assert sum(other.values()) + 8 + 1 == 117
    numbers = [int(regions.fits(grids, layout).sum()) for layout in cut]
    assert numbers.count(0) == 8 and numbers.count(1) == 0

    # The layout of the task at the full size: the trades 6 of the seed 11.
    asked, real = [], regions.grids

    def answers_of(layout, count, seed):
        asked.append((count, seed))
        return real(layout, count, seed)

    monkeypatch.setattr(regions, "grids", answers_of)
    seed, trades, layout, drawn, sets, same, again = layouts._full((11, 6, 120, 2000))
    assert (seed, trades, layout, sets, same) == (11, 6, regions.FULL, 324, True)
    # The answers of a layout have the seed 0, whatever the seed of the layout.
    assert (drawn, again) == (120, False) and asked == [(120, 0)]
    arguments = ("size=full", "seeds=1", "trades=4", "answers=40", "workers=1")
    head, *lines, totals = run(layouts, monkeypatch, capsys, *arguments)
    assert head == "full size: 1 seeds, trades 4, 40 answers, limit 2000"
    totals = json.loads(totals.removeprefix("totals "))
    assert totals["layouts"] == 1 and totals["no_answer"] == 0
    # 40 answers are too few for 729 candidates: one of them is in none. The layout gets
    # 160 answers, which have each candidate, and the search runs. With 8 answers and then
    # 32, a candidate is still in none: the layout is under `never`, and not over the limit.
    assert totals["rules"] == len(lines) == 0
    assert (totals["again"], totals["never"], sum(totals["other"].values())) == (1, 0, 1)
    for number in (0, 1):
        asked.clear()
        seed, trades, layout, drawn, sets, same, again = layouts._full((number, 4, 40, 2000))
        assert (seed, trades, drawn, again, same) == (number, 4, 160, True, False)
        assert sets is None or sets > 324
        # The more answers have the seed 0 too, whatever the seed of the layout.
        assert asked == [(40, 0), (160, 0)]
        assert layouts.count_of(layout, real(layout, 40, 0), 2000) == (0, False)
    full = ("size=full", "seeds=1", "trades=4", "workers=1")
    for more, counts in (("answers=120", (0, 0, 1)), ("answers=8", (1, 1, 0))):
        *_, totals = run(layouts, monkeypatch, capsys, *full, more)
        totals = json.loads(totals.removeprefix("totals "))
        assert (totals["again"], totals["never"], sum(totals["other"].values())) == counts
        assert totals["rules"] == totals["no_answer"] == 0 and totals["layouts"] == 1
    wrong = {
        "size=large": "The argument `size` is small or full.",
        "steps=3": "The script has no argument `steps`.",
        "seeds=0": "The argument `seeds` is 1 or more.",
        "answers=0": "The argument `answers` is 1 or more.",
        "limit=0": "The argument `limit` is 1 or more.",
        "workers=0": "The argument `workers` is 1 or more.",
        "trades=4,0": "The argument `trades` is 1 or more.",
        "trades=4,6,4": "A number of trades is there twice.",
    }
    for argument, text in wrong.items():
        monkeypatch.setattr(sys, "argv", ["layouts.py", "size=full", argument])
        if argument.startswith("size="):
            monkeypatch.setattr(sys, "argv", ["layouts.py", argument])
        with pytest.raises(SystemExit, match=text):
            layouts.main()
    # The small size takes each layout with each answer: an argument of the draws of the
    # full size would have no effect there, so it is an error.
    for name in ("seeds", "answers", "trades", "workers", "steps"):
        for arguments in ([f"{name}=4"], ["size=small", f"{name}=4"]):
            monkeypatch.setattr(sys, "argv", ["layouts.py", *arguments])
            with pytest.raises(SystemExit, match=f"The size small has no argument `{name}`."):
                layouts.main()
    monkeypatch.setattr(sys, "argv", ["layouts.py", "seeds=1", "size=full", "seeds=2"])
    with pytest.raises(SystemExit, match="The argument `seeds` is there twice."):
        layouts.main()
    # The lines of the full size, with layouts that are made up: each has its seed, its
    # trades, the number of its answers and the number of its boxes of Sudoku.

    def made_up(job):
        seed, trades, count, limit = job
        return seed, trades, regions.FULL, count * (1 + 3 * seed), 324, True, bool(seed)

    monkeypatch.setattr(layouts, "_full", made_up)
    arguments = ("size=full", "seeds=2", "trades=6,9", "answers=120", "workers=1")
    head, *lines, totals = run(layouts, monkeypatch, capsys, *arguments)
    where = [list(region) for region in regions.FULL]
    assert [json.loads(line) for line in lines] == [
        {"seed": seed, "trades": trades, "answers": count, "sets": 324, "boxes": 5,
         "regions": where}
        for seed, count in ((0, 120), (1, 480))
        for trades in (6, 9)
    ]
    assert json.loads(totals.removeprefix("totals ")) == {
        "layouts": 4, "no_answer": 0, "rules": 4, "sudoku": 0, "again": 2, "never": 0,
        "other": {},
    }


class Asked(Exception):
    """A training asked for its first training: the test has what it wanted."""


@pytest.mark.parametrize("name", ["writes", "conflict", "naked"])
def test_a_lesson_reads_no_table_of_its_blocks(name, scripts, regions, model, monkeypatch):
    """Each chain of the task gets the same examples and the same sites with the model of
    Sudoku and with a model in which each weight of the blocks of the chain is 0. So a
    lesson reads no hand-written table of a block that it trains: no rule of the boxes
    comes into a training this way."""
    train = scripts["train"]
    chain = train.CHAINS[name]
    few = {"searches": 300, "random": 4_000, "few": 4_000, "device": "cpu", "seed": 2}
    for teacher in ("teacher", "_cause_sites", "states_of"):
        monkeypatch.setattr(inner, teacher, no_teacher)
    for teacher in ("sudoku_roles", "sudoku_steps", "search_states", "roles_of"):
        monkeypatch.setattr(trained, teacher, no_teacher)
    names = (*chain.inner, *chain.taught)
    assert any(table.any() for table in tables_of(model, names).values())
    blank = {key: np.zeros_like(table) for key, table in tables_of(model, names).items()}
    empty = inner.wire(model, blank, SIZE)
    assert not any(table.any() for table in tables_of(empty, names).values())
    asked = []

    def learn(layout, given, targets, **named):
        asked.append((given, targets, named["sites"]))
        raise Asked

    monkeypatch.setattr(inner, "learn", learn)
    for one in (model, empty):
        given_by = {"sudoku": train.problems_of(regions.SMALL)}
        with pytest.raises(Asked):
            inner.train(SIZE, one, ("sudoku",), {"sudoku": (chain,)}, problems=given_by, **few)
    (given, targets, sites), (other_given, other_targets, other_sites) = asked
    for mine, other in ((given, other_given), (targets, other_targets)):
        assert set(mine) == set(other) and mine
        assert all(np.array_equal(mine[key], other[key]) for key in mine)
        assert all(len(values) > 0 for values in mine.values())
    assert np.array_equal(sites.spots, other_sites.spots)
    for mine, other in ((sites.site, other_sites.site), (sites.kind, other_sites.kind)):
        assert set(mine) == set(other)
        assert all(np.array_equal(mine[key], other[key]) for key in mine)


CHAIN_NAMES = ("writes", "conflict", "naked")
SET_NAMES = ("one answer", "few clues")
SEEDS = {"train": "0,1,2,3,4,5", "boxes": "0,1,2,3,4,5", "fresh": "100,101,102,103,104,105"}
TRAININGS = ("train_small", "boxes_small", "train_full", "fresh_small", "fresh_full")
COUNTS = ("layouts_small", "layouts_full", "layouts_few", "layouts_more")
START = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python "
MODELS = {
    "reference": "Hand-written, with the regions",
    "boxes": "Hand-written, with the boxes: the model before a training",
    "learned": "With the learned tables",
}


def read_training(name):
    """Return the facts of a log of the trainings: its regions, and the lines of each chain,
    of the repeated puzzles and of each model, for its 6 seeds."""
    command, head, where, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    kind, size = name.split("_")
    more = " regions=boxes" if kind == "boxes" else ""
    assert command == (
        f"{START}train.py size={size}{more} seeds={SEEDS[kind]} device=cuda compare=2000 "
        "workers=16 threads=16"
    )
    # The numbers of the states of a lesson are those of the module for the size.
    numbers = inner.SMALL_TRAINING if size == "small" else inner.TRAINING
    states = {name: numbers[name] for name in ("random", "few")}
    assert head == (
        f"{size} size, regions {'boxes' if more else 'other'}, {states}, device cuda, "
        "lesson 2000, compare 2000, chains writes,conflict,naked"
    )
    lines = [json.loads(line) for line in lines]
    seeds = [int(seed) for seed in SEEDS[kind].split(",")]
    # The lines of a seed: its three chains, its repeated puzzles, and three models.
    assert len(lines) == 6 * 7
    for number, seed in enumerate(seeds):
        own = lines[7 * number : 7 * number + 7]
        assert [line["seed"] for line in own] == [seed] * 7
        assert [line.get("chain") for line in own[:3]] == list(CHAIN_NAMES)
        assert own[3]["lesson"]["seeds"] == [seed] and len(own[3]["quiz"]) == 2
        assert [line.get("model") for line in own[4:]] == list(MODELS)
    return {
        "states": states,
        "regions": json.loads(where)["regions"],
        "chains": {name: [line for line in lines if line.get("chain") == name]
                   for name in CHAIN_NAMES},
        "models": {name: [line for line in lines if line.get("model") == name]
                   for name in MODELS},
        "repeats": [line for line in lines if "lesson" in line],
    }


def read_count(name):
    """Return the lines of the layouts of a log of the count, and its totals."""
    command, head, *lines, totals = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    assert command.startswith(f"{START}layouts.py size=") and totals.startswith("totals ")
    return head, [json.loads(line) for line in lines], json.loads(totals[len("totals ") :])


def sums_of(logs, model, kind):
    """Return the sums of the runs of a model on a set of puzzles, over the seeds of some
    logs, and the means of a run."""
    found = [
        one
        for log in logs
        for line in log["models"][model]
        for one in line["sets"]
        if one["kind"] == kind
    ]
    assert len(found) == 6 * len(logs)
    names = ("puzzles", "stopped", "right", "with_guess")
    total = {name: sum(one[name] for one in found) for name in names}
    if model == "learned":
        total["same_run"] = sum(one["same_run"] for one in found)
    for name in ("guesses", "backs", "rounds"):
        total[name] = sum(one[name] * one["puzzles"] for one in found) / total["puzzles"]
    return total


def table_after(rows, start):
    """Return the lines of the first table after the line that starts with `start`,
    without its two lines of heads. There is one such line."""
    (place,) = [number for number, row in enumerate(rows) if row.startswith(start)]
    first = next(number for number in range(place, len(rows)) if rows[number].startswith("|"))
    assert not [row for row in rows[place + 1 : first] if row.startswith("#")]
    last = first
    while last < len(rows) and rows[last].startswith("|"):
        last += 1
    return rows[first + 2 : last]


def span(values):
    values = list(values)
    low, high = min(values), max(values)
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


def test_the_chain_of_the_conflict_needs_as_many_causes_as_places(
    scripts, regions, model, monkeypatch
):
    """A lesson of regions whose answers give more causes than the model has places for
    them, or fewer, has no training of the chain `conflict`. The text of the experiment
    says so of the layouts of the small size."""
    train, layouts = scripts["train"], scripts["layouts"]
    grids = layouts.latin(4)

    def started(*given, **named):
        raise AssertionError("A training started.")

    monkeypatch.setattr(inner, "learn", started)
    numbers = {"searches": 2000, "random": 20_000, "few": 20_000, "device": "cpu", "seed": 0}
    texts = {
        # Two rows and two other regions: the answers give 78 sets, and the rules name 56.
        ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 12), (11, 13, 14, 15)): (
            78,
            "There are more causes than places for inner neurons.",
        ),
        # The four rows: the answers give the 48 sets of the rules, and the rule of a
        # region is the rule of a row.
        ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)): (
            48,
            "An inner group does not have a whole number of neurons for each cause.",
        ),
    }
    for layout, (count, text) in texts.items():
        found, same = layouts.count_of(layout, grids[regions.fits(grids, layout)], 2000)
        assert (found, same) == (count, False)
        given = {"sudoku": train.problems_of(layout)}
        chains = {"sudoku": (train.CHAINS["conflict"],)}
        learned, (fact,) = inner.train(SIZE, model, ("sudoku",), chains, problems=given, **numbers)
        assert not learned and fact["exact"] is False and fact["failed"] == text
    flat = " ".join((FOLDER / "README.md").read_text().split())
    text_of = "The chain `conflict` fails before a training if the answers give more causes than"
    text_of = f"{text_of} the model has places, or if the number of its inner neurons is no whole"
    assert f"{text_of} number for each cause. A test runs a lesson of each kind." in flat
    text_of = "The chain `conflict` fails before a training with the four rows, since 64 inner"
    assert f"{text_of} neurons are no whole number for each of 48 causes: a test runs" in flat
    # The example of the text, with two rows as regions: 64 causes, as many as the places,
    # of which the rules name 56. Its lesson fits the model, and a training starts.
    two_rows = ((0, 1, 2, 3), (4, 5, 8, 9), (6, 7, 10, 11), (12, 13, 14, 15))
    found = layouts.count_of(two_rows, grids[regions.fits(grids, two_rows)], 2000)
    assert found == (64, False) and layouts.different(two_rows) == 56
    with pytest.raises(AssertionError, match="A training started."):
        inner.train(
            SIZE, model, ("sudoku",), chains, problems={"sudoku": train.problems_of(two_rows)},
            **numbers,
        )
    text_of = "it has 64 causes, as many as the places, and its trainings start."
    assert text_of in flat
    rows = list(texts)[1]
    found, _ = answers.causes(grids[regions.fits(grids, rows)], 2, limit=2000)
    assert {tuple(sorted(cause)) for cause in found} == {tuple(r) for r in regions.rules(rows)}
    assert len(found) == layouts.different(rows) == 48 < len(regions.rules(rows)) == 64


def test_the_logs_of_the_trainings(scripts, regions):
    """The five logs of the trainings: each chain of each seed is solved with no wrong
    example and with no fact of the teacher, its rule is that of the hand-written model of
    its regions, and the learned model runs as that model does."""
    layouts = {"small": regions.SMALL, "full": regions.FULL}
    for name in TRAININGS:
        log = read_training(name)
        kind, size = name.split("_")
        side = 4 if size == "small" else 9
        layout = regions.boxes(side) if kind == "boxes" else layouts[size]
        assert log["regions"] == [list(region) for region in layout]
        causes = len(regions.rules(layout))
        assert causes == (64 if size == "small" else 324)
        for chain, lines in log["chains"].items():
            trained_ones = scripts["train"].CHAINS[chain]
            for line in lines:
                assert list(line["weights"]) == [*trained_ones.inner, *trained_ones.taught]
                assert line["method"] == "shared" and line["source"] == "answers"
                assert line["exact"] is True and line["known"] is True
                assert line["causes"] == causes
                assert line["wrong_examples"] == line["test_wrong_examples"] == 0
                # The examples of a lesson are its states, and its test has a fifth of them.
                count = sum(log["states"].values())
                assert line["examples"] == count and line["test_examples"] == count // 5
                assert line["check"] == {"answers": 400, "misfits": 0, "states": count // 5}
                assert not [key for key in line if key.startswith("teacher")]
                assert line["trainings"] == len(line["tried"]) >= 1
                assert line["tried"][-1] == {"fits": True, "wrong": 0}
                assert 0 <= line["test_seen"] <= line["test_examples"]
                # The rule is that of the regions of the lesson, and for `naked`, which
                # reads the candidates of a cell only, also that of the other regions.
                assert line["reference_rule"] is True
                assert line["boxes_rule"] is (kind == "boxes" or chain == "naked")
        for line in log["models"]["learned"]:
            assert line["solved"] == 3 and line["blocks"] == 6
            for one in line["sets"]:
                assert one["puzzles"] == one["same_run"] == 2000
        # The line of a learned model has the numbers of the line of the hand-written model
        # of its regions for the same seed: its runs are the runs of that model.
        pairs = zip(log["models"]["learned"], log["models"]["reference"], strict=True)
        for mine, hand in pairs:
            assert mine["seed"] == hand["seed"]
            for one, other in zip(mine["sets"], hand["sets"], strict=True):
                assert one == other | {"same_run": 2000}
        # No run of a log reached the limit of the rounds.
        for lines in log["models"].values():
            assert all(one["stopped"] == one["puzzles"] for line in lines for one in line["sets"])
        for model in ("reference", "learned"):
            for line in log["models"][model]:
                assert [one["kind"] for one in line["sets"]] == list(SET_NAMES)
                # A run that stops by itself ends with a right grid.
                assert all(one["right"] == one["stopped"] for one in line["sets"])
                assert line["sets"][0]["right"] == 2000
        for line in log["repeats"]:
            facts = line["lesson"]
            assert facts["test_new"] <= facts["test"] <= 400 and facts["puzzles"] <= 2000
            assert facts["test_answers_new"] <= facts["test_answers"] <= facts["test"]
            assert [one["kind"] for one in line["quiz"]] == list(SET_NAMES)
            assert all(one["new"] <= 2000 and one["different"] <= 2000 for one in line["quiz"])
            if size == "full":
                # No puzzle of the full size is there twice, and each one of a check is new.
                assert facts["puzzles"] == facts["answers"] == 2000
                assert facts["test"] == facts["test_new"] == 400
                assert facts["test_answers"] == facts["test_answers_new"] == 400
                assert all(one["different"] == one["new"] == 2000 for one in line["quiz"])
            else:
                assert facts["answers"] <= 288
    # The control with the boxes: each learned model is right where the model of Sudoku is.
    control = read_training("boxes_small")
    for kind in SET_NAMES:
        total = sums_of([control], "learned", kind)
        assert total["puzzles"] == total["right"] == total["same_run"] == 12_000
        assert sums_of([control], "boxes", kind)["right"] == 12_000


def test_the_texts_of_the_experiment_and_the_logs(scripts, regions):
    """The numbers of `README.md` of the experiment, and of the part of the main README, are
    those of the logs."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    rows = text.splitlines()
    layouts = scripts["layouts"]
    # Each log is a run of `runs.sh`, with its command.
    runs_text = " ".join((FOLDER / "runs.sh").read_text().replace("\\\n", " ").split())
    text_of = f" seeds={SEEDS['train']} fresh={SEEDS['fresh']} ./run.sh layouts_small"
    assert text_of in runs_text
    for old, new in (("$seeds", SEEDS["train"]), ("$fresh", SEEDS["fresh"])):
        runs_text = runs_text.replace(old, new)
    for name in (*COUNTS, *TRAININGS):
        command = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0]
        assert command.startswith(START)
        assert f"./run.sh {name} {command[len(START):]}" in runs_text
        assert f"`logs/{name}.log`" in flat
    assert runs_text.count("./run.sh ") == len(COUNTS) + len(TRAININGS) == 9

    logs = {name: read_training(name) for name in TRAININGS}
    small = [logs["train_small"], logs["fresh_small"]]
    full = [logs["train_full"], logs["fresh_full"]]
    every = [
        line for log in (*small, *full) for name in CHAIN_NAMES for line in log["chains"][name]
    ]
    assert len(every) == 72 and all(line["exact"] for line in every)
    trainings = sum(line["trainings"] for line in every)
    first = sum(line["trainings"] == 1 for line in every)
    most = max(line["trainings"] for line in every)

    # The tables of the trainings, and of the examples of a test that a training had.
    heads = {"small": "The small size, 4 by 4 cells:", "full": "The full size, 9 by 9 cells:"}
    for size, some in (("small", small), ("full", full)):
        expected, seen = [], []
        for name in CHAIN_NAMES:
            lines = [line for log in some for line in log["chains"][name]]
            assert len(lines) == 12
            numbers = {(line["examples"], line["test_examples"]) for line in lines}
            assert len(numbers) == 1
            own, test = numbers.pop()
            blocks = ", ".join(f"`{block}`" for block in lines[0]["weights"])
            wrong = sum(line["wrong_examples"] + line["test_wrong_examples"] for line in lines)
            expected.append(
                f"| `{name}` | {blocks} | {sum(line['exact'] for line in lines)} | "
                f"{sum(line['trainings'] for line in lines)} | {own:,} and {test:,} | {wrong} | "
                f"{sum(line['reference_rule'] for line in lines)} of 12 | "
                f"{sum(line['boxes_rule'] for line in lines)} of 12 |"
            )
            seen.append(
                f"| `{name}` | {sum(line['test_examples'] for line in lines):,} | "
                f"{sum(line['test_seen'] for line in lines):,} |"
            )
        assert table_after(rows, heads[size]) == expected
        assert table_after(rows, f"The examples of the tests, the {size} size:") == seen
    text_of = f"**{len(every)} of {len(every)} chains are solved**, with {trainings} trainings:"
    assert f"{text_of} the first training solves {first} of them, and no chain needed" in flat
    assert f"no chain needed more than {most}." in flat
    assert f"{len(every)} of {len(every)} chains are solved, with {trainings} trainings." in flat
    assert f"72 of 72 chains are solved, with {trainings} trainings." in main
    # Each second training is of the chain with no inner neuron: its weights start at 0.
    again = [line["chain"] for line in every if line["trainings"] > 1]
    assert set(again) == {"naked"} and len(again) == trainings - len(every) and most == 2
    assert f"The {len(again)} second trainings of the logs are all of `naked`." in flat
    assert scripts["train"].CHAINS["naked"].inner == ()
    assert "The chain `naked` has no inner neuron, and its weights start at 0 each time" in flat

    # The table of the repeated puzzles.
    def lesson(some, key):
        return span(line["lesson"][key] for log in some for line in log["repeats"])

    def quiz(some, kind, key):
        return span(
            one[key]
            for log in some
            for line in log["repeats"]
            for one in line["quiz"]
            if one["kind"] == kind
        )

    names = [
        ("Different puzzles of a training, of 2,000", lambda some: lesson(some, "puzzles")),
        ("Different answers of a training", lambda some: lesson(some, "answers")),
        ("Different puzzles of a test, of 400", lambda some: lesson(some, "test")),
        ("Of these, no puzzle of the training", lambda some: lesson(some, "test_new")),
        ("Different answers of a test", lambda some: lesson(some, "test_answers")),
        ("Of these, no answer of the training", lambda some: lesson(some, "test_answers_new")),
    ]
    for kind in SET_NAMES:
        names += [
            (
                f"Different puzzles of the set `{kind}`, of 2,000",
                lambda some, kind=kind: quiz(some, kind, "different"),
            ),
            (
                f"Puzzles of the set `{kind}` that are no puzzle of the lesson",
                lambda some, kind=kind: quiz(some, kind, "new"),
            ),
        ]
    expected = [f"| {name} | {count(small)} | {count(full)} |" for name, count in names]
    assert table_after(rows, "The counts of a seed:") == expected
    most_answers = max(line["lesson"]["answers"] for log in small for line in log["repeats"])
    assert f"and a training has up to {most_answers} of them." in flat

    # The tables of the runs.
    for size, some in (("small", small), ("full", full)):
        expected = []
        for kind in SET_NAMES:
            for model, name in MODELS.items():
                total = sums_of(some, model, kind)
                same = f"{total['same_run']:,}" if model == "learned" else ""
                expected.append(
                    f"| {kind} | {name} | {total['puzzles']:,} | {total['stopped']:,} | "
                    f"{total['right']:,} | {total['with_guess']:,} | {total['guesses']:.2f} | "
                    f"{total['backs']:.2f} | {same} |"
                )
        assert table_after(rows, f"The runs, the {size} size:") == expected
    one, few = (sums_of(full, "learned", kind) for kind in SET_NAMES)
    hand_one, hand_few = (sums_of(full, "reference", kind) for kind in SET_NAMES)
    box = sums_of(full, "boxes", "one answer")
    box_small = sums_of(small, "boxes", "one answer")
    for some in (small, full):
        for kind in SET_NAMES:
            total = sums_of(some, "learned", kind)
            assert total["puzzles"] == total["same_run"] == 24_000
    assert one["right"] == hand_one["right"] == 24_000 and few["right"] == hand_few["right"]
    text_of = f"grid for {box['right']:,} of {box['puzzles']:,} puzzles of the task with one answer"
    assert text_of in flat and text_of in main
    text_of = f"{one['right']:,} of {one['puzzles']:,} runs on puzzles with one answer end with"
    assert f"{text_of} the answer, and {few['right']:,} of {few['puzzles']:,} runs on" in flat
    text_of = f"learned models end {one['right']:,} of {one['puzzles']:,} runs on other"
    assert f"{text_of} puzzles" in main
    text_of = f"ends {box['right']:,} of {box['puzzles']:,} runs on puzzles with one answer with a"
    assert f"{text_of} right grid at the full size, and {box_small['right']:,} of" in flat
    text_of = f"makes {hand_one['guesses']:.2f} guesses on average at the full size, and takes"
    assert f"{text_of} {hand_one['backs']:.2f} of them back" in flat
    # The small size: each mean of the guesses taken back is 0.00, of 2,000 runs. So fewer
    # than 10 guesses of a line are taken back: the logs do not say that there is none.
    for log in (*small, logs["boxes_small"]):
        for lines in log["models"].values():
            found = [one for line in lines for one in line["sets"]]
            assert all(one["backs"] == 0 and one["puzzles"] == 2000 for one in found)
    text_of = "At the small size the mean of the guesses taken back is 0.00 for each line of"
    assert f"{text_of} 2,000 runs: fewer than 10 guesses of a line are taken back." in flat
    left = few["puzzles"] - few["stopped"]
    assert left == hand_few["puzzles"] - hand_few["stopped"]
    assert f"{left:,} of {few['puzzles']:,} runs on puzzles with few clues reach it" in flat

    # The counts of the layouts.
    head, lines, totals = read_count("layouts_small")
    assert (totals["layouts"], totals["no_answer"], totals["rules"], totals["sudoku"]) == (
        117,
        8,
        1,
        1,
    )
    assert len(lines) == 1 and lines[0]["boxes"] == 4
    others = sum(totals["other"].values())
    assert others == 117 - 8 - 1
    text_of = f"each of the {totals['layouts']} ways to cut the grid into 4 regions of one piece"
    assert text_of in flat
    assert f"{totals['no_answer']} layouts have no answer. {totals['rules']} layout" in flat
    over = totals["other"]["over"]
    by_sets = {int(name): count for name, count in totals["other"].items() if name != "over"}
    more = over + sum(count for sets, count in by_sets.items() if sets > 64)
    fewer = sum(count for sets, count in by_sets.items() if sets < 64)
    assert more + by_sets[64] + fewer == others and fewer == by_sets[48]
    text_of = f"{totals['rules']} layout gives the sets of its rules and nothing more: the boxes"
    assert f"{text_of} of Sudoku." in flat
    text_of = f"Of the other {others}, {more} give more than 64 sets ({over} more than 2,000):"
    assert f"{text_of} the model has no places for them." in flat
    text_of = f"{by_sets[64]} give 64 sets, 8 more than their rules name, as the example above:"
    text_of = f"{text_of} the model has the places, and the rules do not name each set."
    assert f"{text_of} {fewer} give the 48 sets of their rules: the four rows" in flat
    # The layouts with 48 sets and with 64: the rows or the columns as the regions, and
    # the layouts whose rules name 56 sets.
    grids, kinds = layouts.latin(4), {}
    for layout in layouts.cuts(4):
        own = grids[regions.fits(grids, layout)]
        found, same = layouts.count_of(layout, own, 2000) if len(own) else (-1, False)
        if found in (48, 64) and not same:
            kinds.setdefault((found, layouts.different(layout)), []).append(layout)
    lines_of = [tuple(range(row * 4, row * 4 + 4)) for row in range(4)]
    columns = [tuple(range(column, 16, 4)) for column in range(4)]
    assert sorted(kinds) == [(48, 48), (64, 56)] and len(kinds[64, 56]) == by_sets[64]
    assert sorted(sorted(layout) for layout in kinds[48, 48]) == sorted([lines_of, columns])
    assert totals["again"] == totals["never"] == 0
    head, lines, big = read_count("layouts_full")
    assert head == "full size: 150 seeds, trades 4,6,8,10,14,20,30, 120 answers, limit 2000"
    assert big["layouts"] == 150 * 7 == 1050 and big["no_answer"] == big["never"] == 0
    assert big["rules"] == len(lines) == 3 and big["sudoku"] == 1
    assert big["rules"] + sum(big["other"].values()) == 1050
    # The layouts that got more answers: each candidate is in one of them, and their sets
    # are more than those of their rules.
    text_of = f"At the full size it was so for {big['again']} layouts with their 120 answers."
    assert text_of in flat and big["again"] == 2
    assert "Both are among the layouts with more sets than their rules name." in flat
    assert "At the small size this is so for no layout." in flat
    assert all(line["answers"] == 120 for line in lines)
    full_regions = [list(region) for region in regions.FULL]
    (mine,) = [line for line in lines if line["regions"] == full_regions]
    assert (mine["seed"], mine["trades"], mine["boxes"], mine["sets"]) == (11, 6, 5, 324)
    assert sorted(line["boxes"] for line in lines) == [5, 5, 9]
    least = min(int(name) for name in big["other"] if name != "over")
    assert f"it draws {big['layouts']:,} layouts" in flat
    text_of = f"{big['rules']} layouts give the 324 sets of their rules: Sudoku itself, and two"
    assert f"{text_of} layouts with 5 boxes of Sudoku each." in flat
    assert f"Each other layout gave {least:,} sets or more" in flat
    assert f"and {big['other']['over']} gave more than 2,000" in flat
    assert f"and {big['other']['over']} gave more than 2,000: more than the places." in flat
    assert least > 324
    text_of = f"`layouts.py` draws {big['layouts']:,} random layouts of regions, 7 steps of each"
    text_of = f"{text_of} of 150 random walks from the boxes, with 120 answers each:"
    text_of = f"{text_of} {big['rules'] - 1} other than Sudoku gave exactly the sets of their"
    assert f"{text_of} rules, and each other gave {least:,} sets or more." in flat
    text_of = f"Of {big['layouts']:,} random layouts of regions (7 steps of each of 150 random"
    text_of = f"{text_of} walks, with 120 answers each), {big['rules'] - 1} other than Sudoku"
    assert f"{text_of} gave exactly the sets of their rules." in main
    # The same layouts with more answers give the same numbers.
    few_head, few_lines, few_totals = read_count("layouts_few")
    more_head, more_lines, more_totals = read_count("layouts_more")
    assert few_head == "full size: 10 seeds, trades 4,6,8,10,14,20,30, 120 answers, limit 2000"
    assert more_head == few_head.replace("120 answers", "1000 answers")
    assert few_totals == more_totals and few_totals["layouts"] == 70
    assert few_totals["rules"] == few_totals["again"] == few_totals["never"] == 0
    assert not few_lines and not more_lines
    text_of = f"and {few_totals['other']['over']} give more than 2,000 sets, with 120 answers"
    assert text_of in flat
    # The layouts that the second count did not take have one count. Those that got more
    # answers are among them: none of the first 70 did.
    text_of = f"The other {big['layouts'] - few_totals['layouts']:,} layouts have one count only,"
    text_of = f"{text_of} with 120 answers, and the {big['again']} of the paragraph before with"
    assert f"{text_of} 480." in flat

    # The two figures of the regions, and the example of a layout with two rows.
    # The lines of the text that are a row of letters are the 9 rows of the full grid and
    # then the 4 rows of the small grid, in their order, and each figure is one block.
    figures = []
    for layout, side in ((regions.FULL, 9), (regions.SMALL, 4)):
        letter = {cell: "ABCDEFGHI"[number] for number, own in enumerate(layout) for cell in own}
        figures.append(
            ["    " + " ".join(letter[row * side + column] for column in range(side))
             for row in range(side)]
        )
    drawn = [number for number, row in enumerate(rows) if re.fullmatch("    [A-I]( [A-I])+", row)]
    assert [rows[number] for number in drawn] == figures[0] + figures[1]
    assert drawn[:9] == list(range(drawn[0], drawn[0] + 9))
    assert drawn[9:] == list(range(drawn[9], drawn[9] + 4)) and drawn[9] > drawn[8] + 1
    boxes = set(regions.boxes(9))
    names = ", ".join(
        "ABCDEFGHI"[number] for number, own in enumerate(regions.FULL) if own in boxes
    )
    assert f"Five regions are boxes of Sudoku ({names}), and four are not." in flat
    two_rows = ((0, 1, 2, 3), (4, 5, 8, 9), (6, 7, 10, 11), (12, 13, 14, 15))
    grids = layouts.latin(4)
    found, same = layouts.count_of(two_rows, grids[regions.fits(grids, two_rows)], 2000)
    assert (layouts.different(two_rows), found, same) == (56, 64, False)
    assert "Its rules name 56 different sets" in flat and "and its answers give 8 more." in flat
    assert len(regions.rules(regions.SMALL)) == layouts.different(regions.SMALL) == 64
    assert len(regions.rules(regions.FULL)) == layouts.different(regions.FULL) == 324
    empty = np.zeros(16, dtype=np.int64)
    assert regions.solutions(empty, regions.SMALL, 1000) == 288
    assert "The small grid has 288 answers with these regions" in flat

    # The code that the text counts.
    code = len((FOLDER / "regions.py").read_text().splitlines())
    assert f"**The data** (`regions.py`, {code} lines)" in flat
    assert len(dataclasses.fields(inner.Problems)) == 9
    old = inner.PROBLEMS["sudoku"]
    made = scripts["train"].problems_of(regions.SMALL)
    changed = [
        field.name
        for field in dataclasses.fields(inner.Problems)
        if getattr(made, field.name) is not getattr(old, field.name)
        and getattr(made, field.name) != getattr(old, field.name)
    ]
    assert sorted(changed) == ["draw", "fresh", "known", "teacher"]
    text_of = "the record of Sudoku with four other fields (`problems_of`). Three are functions"
    assert text_of in flat
    assert "the record of Sudoku with 4 other fields. Three are functions" in flat
    text_of = "The fourth, `teacher`, is the switch: it says that the teacher does not know the"
    assert f"{text_of} task." in flat
    assert all(callable(getattr(made, name)) for name in ("draw", "fresh", "known"))
    assert made.teacher is False
    # The numbers of a lesson and of the runs. `read_training` checks the head of each log:
    # 2,000 puzzles of a lesson and 2,000 puzzles of each of the two sets of the runs.
    train = scripts["train"]
    assert "1. Draw 2,000 puzzles of the task with their answers." in flat
    assert "3. Check the causes with 400 other puzzles: each of their answers must fit." in flat
    assert "each of the 12 learned models runs 4,000 other puzzles" in flat
    text_of = "Each of the 48,000 runs of a size ends as the run of the hand-written model of the"
    assert f"{text_of} regions does" in flat
    # The numbers of the states of a lesson, and the states that a training of the chain
    # `conflict` gets on top: for each cause, one state and one more for each candidate.
    big_ones, small_ones = inner.TRAINING, inner.SMALL_TRAINING
    text_of = f"{big_ones['random']:,} at the full size and {small_ones['random']:,} at the small"
    assert f"{text_of} size." in flat
    assert f"{big_ones['few']:,} and {small_ones['few']:,}. A target is a sum" in flat
    text_of = "5 at the small size and 10 at the full size, which is"
    assert f"{text_of} {(1 + 4) * 64} and {(1 + 9) * 324:,} states." in flat
    assert logs["train_small"]["states"] == {name: small_ones[name] for name in ("random", "few")}
    assert logs["train_full"]["states"] == {name: big_ones[name] for name in ("random", "few")}
    text_of = "The three rule chains train for 6 seeds, and for 6 more seeds that no trial ran"
    assert text_of in flat
    assert SEEDS["train"] == "0,1,2,3,4,5" and "Each chain trains for the seeds 0 to 5" in flat
    assert SEEDS["fresh"] == "100,101,102,103,104,105"
    assert "Then the seeds 100 to 105 ran once, after each choice" in flat
    assert "The three rule chains train for 12 seeds at each of two sizes" in main
    found = {
        size: {line["causes"] for log in some for lines in log["chains"].values() for line in lines}
        for size, some in (("small", small), ("full", full))
    }
    assert found == {"small": {64}, "full": {324}}
    assert "it finds 324 sets at the full size and 64 at the small size, for each seed" in flat
    blocks = [block for name in CHAIN_NAMES for block in full[0]["chains"][name][0]["weights"]]
    assert len(blocks) == len(set(blocks)) == 6 and "The three chains have 6 blocks." in flat
    least, most_clues = (train.SETS["few clues"][key] for key in ("least", "most"))
    assert f"2,000 have the digits of {least:.0%} to {most_clues:.0%} of the cells" in flat
    # A chain has as many trainings as the method allows, and no more.
    tries = inner.SHARED["tries"]
    for chain in train.CHAINS.values():
        assert chain.method == "shared" and chain.tries is None
        assert "tries" not in dict(chain.options)
    assert most <= tries and f"a chain has up to {tries} trainings." in flat
    # The share of the examples of the tests that are a state of the training of the seed.
    # The text has the least and the most for one chain of one seed: the least is rounded
    # down and the most is rounded up.
    of_seed = {}
    for size, some in (("small", small), ("full", full)):
        found = [
            100 * line["test_seen"] / line["test_examples"]
            for log in some
            for name in CHAIN_NAMES
            for line in log["chains"][name]
        ]
        assert len(found) == 36
        of_seed[size] = (math.floor(min(found) * 10) / 10, math.ceil(max(found) * 10) / 10)
    low, high = of_seed["small"]
    text_of = f"and {low:.1f}% to {high:.1f}% of the examples of the test of a chain of a seed"
    assert f"{text_of} are a state of its training" in flat
    low, high = of_seed["full"]
    assert f"The full size is the measure: there it is {low:.1f}% to {high:.1f}%." in flat
    # The places of the model for the causes of a conflict: as many as each size has rules.
    assert train.CHAINS["conflict"].inner == ("empty_cell", "no_place")
    places = []
    for size, layout in ((SIZE, regions.SMALL), (shared.Sizes(3, **shared.BASE), regions.FULL)):
        built = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
        sizes = inner.sizes_of(built, "sudoku")
        places.append(sizes["empty_cell"] + sizes["no_place"])
        side = round(len(regions.rules(layout)) ** 0.5 / 2)
        assert places[-1] == len(regions.rules(layout)) == len(regions.rules(regions.boxes(side)))
    text_of = f"The chain `conflict` of the model of Sudoku has {places[1]} inner neurons for the"
    text_of = f"{text_of} causes of a conflict at the full size, and {places[0]} at the small"
    assert f"{text_of} size" in flat
    assert f"as Sudoku has rules: {places[1]}." in flat
    assert f"as Sudoku has rules: {places[1]}." in main
    # The counts of the layouts that the text names, from the heads of the logs.
    text_of = "For each of 150 seeds, one random walk starts from the boxes of Sudoku, and two"
    assert f"{text_of} regions trade a cell in each step." in flat
    text_of = "The layouts of a seed are this walk after 4, 6, 8, 10, 14, 20 and 30 trades:"
    assert text_of in flat and "120 answers of each layout are searched" in flat
    text_of = f"It takes the first {few_totals['layouts']} layouts, those of the seeds 0 to 9,"
    assert f"{text_of} with 120 answers and with 1,000" in flat
    # The control with the boxes.
    lines = [line for name in CHAIN_NAMES for line in logs["boxes_small"]["chains"][name]]
    assert len(lines) == 18 and all(line["exact"] and line["boxes_rule"] for line in lines)
    assert "Each of the 18 chains is solved, and each learned rule is the rule of Sudoku." in flat
    assert "Each learned model ends each of its 4,000 runs with a right grid" in flat
    assert "The small grid has 288 answers, so its tests are a weak check" in main
    assert "the task, with 4 fields other than those of Sudoku" in main
    # No line of the text is longer than 100 characters, but a line of a table.
    assert not [row for row in rows if len(row) > 100 and not row.startswith("|")]


def test_what_the_text_says_about_the_code(scripts, regions):
    """The sentences of the text about the code and the runs: the answers that the count of
    the layouts read, the switch of the module, and the code that differs from the code of
    the logs."""
    flat = " ".join((FOLDER / "README.md").read_text().split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    # The count of the layouts draws the answers of a layout with the random numbers of a
    # training of the seed 0: for the regions of the task, the answers of its first puzzles.
    drawn = regions.grids(regions.FULL, 3, 0)
    assert np.array_equal(drawn, regions.puzzles(regions.FULL, 3, 0)[1])
    assert not np.array_equal(drawn, regions.puzzles(regions.FULL, 3, 0, "test")[1])
    assert not np.array_equal(drawn, regions.puzzles(regions.FULL, 3, 100)[1])
    text_of = "its 120 answers are the answers of the first 120 puzzles of the training of the"
    assert f"{text_of} seed 0 at the full size." in flat
    # The walks of the count: those of the seeds of the trainings too, and none of them is
    # the layout of the task.
    text_of = "42 layouts of the seeds 100 to 105, of which none is the layout of the task, which"
    assert f"{text_of} has the seed 11." in flat
    head, lines, _ = read_count("layouts_full")
    assert head.startswith("full size: 150 seeds, trades 4,6,8,10,14,20,30,")
    assert regions.FULL == regions.layout(9, 11, 6) and 7 * 6 == 42
    # The log has a line for each layout with the sets of its rules, as the task has: a
    # layout of another seed that is the layout of the task would have a line.
    task = [list(region) for region in regions.FULL]
    assert [line["seed"] for line in lines if line["regions"] == task] == [11]
    assert not [line for line in lines if line["seed"] in (*range(6), *range(100, 106))]
    text_of = "So the seeds 100 to 105 are the measure of which no choice read a puzzle, an"
    assert f"{text_of} answer or a result." in flat
    # The first choice of the small regions has the answers of the regions of the task.
    two_rows = ((0, 1, 2, 3), (4, 5, 8, 9), (6, 7, 10, 11), (12, 13, 14, 15))
    grids = scripts["layouts"].latin(4)
    assert np.array_equal(regions.fits(grids, two_rows), regions.fits(grids, regions.SMALL))
    assert "the 288 grids are the same, and a test compares them." in flat
    # The states with few candidates of a test: made in parts of 50,000, each with the
    # random numbers of its seed and its place. So the first whole parts of a test are the
    # first parts of a lesson with the same seed, and a part of another size is not.
    first, whole = (inner.sudoku_few(count, 2, 8, part=50) for count in (120, 600))
    for name in ("alive", "recall", "decide"):
        assert np.array_equal(first[name][:100], whole[name][:100])
    assert not np.array_equal(first["alive"][100:], whole["alive"][100:120])
    assert not np.array_equal(whole["alive"][:50], whole["alive"][50:100])
    text_of = "the first 100,000 of the 120,000 such states of a test are states of that lesson"
    assert text_of in flat and inner.TRAINING["few"] // 5 == 120_000
    assert "a stop of the machine cut a first run of the same command" in flat
    # One switch of the module: the field `teacher` of the record of a task.
    assert [field.name for field in dataclasses.fields(inner.Problems)][-1] == "teacher"
    assert inner.PROBLEMS["sudoku"].teacher is True
    assert "**One switch in the module** (`inner.py`), which is not about this task" in flat
    assert "that switch in the module, which is not about this task" in flat
    assert "one switch of the module, which is not about this task" in main
    assert "`runs.sh` has the runs of the nine logs in their order." in flat
    assert "The four counts of the layouts need no graphics card." in flat
    assert "and each of the three chains gets the same examples and the same sites." in flat
    # The code that differs from the code of the logs of the trainings: each name of the
    # text is there, and the directions of the module are a tuple.
    names = {
        inner: ("_link_sites", "_formula_sites", "_same_causes", "states_of"),
        sat_answers: ("cause_form",),
        trained: ("maze_roles", "maze_steps", "search_states"),
        maze: ("escape", "agreement"),
    }
    for module, some in names.items():
        short = module.__name__.rsplit(".", 1)[-1]
        for name in some:
            assert callable(getattr(module, name)) and f"`{short}.{name}`" in flat
    assert isinstance(maze.DIRECTIONS, tuple)
    made = scripts["train"].problems_of(regions.SMALL)
    assert made.known is not inner.PROBLEMS["sudoku"].known
    assert "The record of this folder has a `known` of its own." in flat
    # A second run of the three small trainings with the code of the text: a report.
    small = [name for name in TRAININGS if name.endswith("_small")]
    lines = sum(7 * len(read_training(name)["repeats"]) for name in small)
    text_of = "the three trainings of the small size ran again on the same graphics card, and"
    assert f"{text_of} each of the {lines} lines of their logs came out the same" in flat
    assert lines == 126 and "The two trainings of the full size did not run again" in flat
    # The three things in which the two scripts differ from the copy of the logs.
    text_of = "`train.py` and `regions.py` differ from the copy in three things, and no logged run"
    assert f"{text_of} reaches one of them:" in flat
    assert "a seed of 1,000 or more as an argument of `train.py`" in flat
    assert "`rule_of` refuses a chain whose inner neurons read inner neurons." in flat
    assert all(not chain.late for chain in scripts["train"].CHAINS.values())
    assert "Each logged run stopped before the limit." in flat
    assert "the limit of 4,000,000 rounds of a run" in flat and shared.ROUNDS == 4_000_000
    assert "With the code of this folder the four counts ran again" in flat
