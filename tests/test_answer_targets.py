"""Tests of the experiment `experiments/answer_targets`: the causes of a conflict of Sudoku that
answers alone give, and the targets that a puzzle and its answer give."""

import collections
import importlib
import itertools
import json
import multiprocessing
import re
import sys
import types
import zlib

import numpy as np
import pytest

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers as bdh_answers
from bdh_sudoku.backtracking import inner, shared, trained
from bdh_sudoku.backtracking import search as program
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "answer_targets"
SIZE = shared.Sizes(2, 3, 4, 5, 8)
SCRIPTS = ("answers", "rate", "causes", "table", "model_run", "look", "writes", "other_rules")
SCRIPTS += ("module", "repeats", "guess", "classes", "order")

# A Sudoku of 16 cells and a puzzle of it with one answer: the cells with a 0 have no clue.
GRID = np.array([1, 2, 3, 4, 3, 4, 1, 2, 2, 1, 4, 3, 4, 3, 2, 1])
PUZZLE = np.array([1, 0, 0, 4, 0, 4, 1, 0, 2, 0, 0, 3, 0, 3, 2, 0])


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
def answers(scripts):
    return scripts["answers"]


@pytest.fixture(scope="module")
def written():
    """The small model with the hand-written weights."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, order=SIZE.order)


@pytest.fixture(scope="module")
def made(answers):
    """Made-up puzzles of 16 cells with one answer each, their answers, and the causes that
    the answers give."""
    puzzles, grids = answers.puzzles_of(2, 300, seed=3)
    found, facts = answers.causes(grids, 2)
    return puzzles, grids, found, facts


def conflict_chain():
    return next(chain for chain in inner.SHARED_CHAINS["sudoku"] if chain.name == "conflict")


def rule_causes(order):
    """Return the causes of a conflict from the rules of Sudoku, each as a sorted tuple of
    candidates (cell * side + digit): a cell, and a digit in a row, a column or a box."""
    side = order * order
    causes = {tuple(cell * side + digit for digit in range(side)) for cell in range(side**2)}
    for digit in range(side):
        for line in range(side):
            causes.add(tuple((line * side + column) * side + digit for column in range(side)))
            causes.add(tuple((row * side + line) * side + digit for row in range(side)))
            top, left = order * (line // order), order * (line % order)
            box = [(top + i) * side + left + j for i in range(order) for j in range(order)]
            causes.add(tuple(sorted(cell * side + digit for cell in box)))
    return [list(cause) for cause in sorted(causes)]


def test_the_puzzles_of_a_training_have_one_answer(answers, made):
    puzzles, grids, _, _ = made
    assert puzzles.shape == grids.shape == (300, 16)
    assert answers.solutions(PUZZLE, 2) == 1 and answers.solutions(GRID, 2) == 1
    assert answers.solutions(np.zeros(16, dtype=int), 2) == 2
    assert answers.solutions(np.zeros(16, dtype=int), 2, limit=5) == 5
    # Two clues with the same digit in a row: no answer.
    assert answers.solutions(np.array([1, 1] + [0] * 14), 2) == 0
    for puzzle, grid in zip(puzzles[:40], grids[:40], strict=True):
        assert answers.solutions(puzzle, 2) == 1 and (puzzle == 0).sum() >= 2
        assert ((puzzle == 0) | (puzzle == grid)).all()
        assert answers.solutions(grid, 2) == 1
    # The puzzles of a check are made with another seed. For the seeds of the runs of the
    # README, none of them is a puzzle of the training, and each of their answers is one of
    # the 96 different answers of the training.
    # A training with the targets of the teacher has the puzzles of the module, which are
    # others: one puzzle of the check of the seed 0 is among them.
    again = []
    for seed in (0, 1, 2):
        mine, known = answers.puzzles_of(2, 2000, 100 * seed + 7)
        other, their = answers.puzzles_of(2, 400, 100 * seed + 7, fresh=True)
        assert not {bytes(puzzle) for puzzle in other} & {bytes(puzzle) for puzzle in mine}
        known = {bytes(grid) for grid in known}
        assert len(known) == 96 and {bytes(grid) for grid in their} <= known
        module = trained.problems("sudoku", inner.SMALL_SIZES, 2000, seed)
        module = {tuple(int(digit) for digit in np.ravel(puzzle)) for puzzle in module}
        again.append(sum(tuple(int(digit) for digit in puzzle) in module for puzzle in other))
    assert again == [1, 0, 0]
    with pytest.raises(ValueError, match="16 or of 81 cells"):
        answers.puzzles_of(4, 10, seed=0)


def test_the_answer_says_which_states_are_alive_and_which_are_dead(answers):
    """`labels` and `kinds`: a state that fits the answer is alive. A state inside the puzzle
    that does not fit is dead: an end, or a soft example. Each other state has no target."""
    hot = answers.one_hot(GRID[None], 4)[0]
    within = answers.candidates(PUZZLE[None], GRID[None], 4)[0]
    assert hot.shape == within.shape == (16, 4) and hot.sum() == 16
    assert (within[PUZZLE > 0] == hot[PUZZLE > 0]).all() and within[PUZZLE == 0].all()
    everything = np.ones((16, 4), dtype=bool)
    # The cell 1 has no clue, and its answer is 2.
    lacks = within.copy()
    lacks[1, 1] = False
    wrong_end = hot.copy()
    wrong_end[1] = [True, False, False, False]
    empty_end = hot.copy()
    empty_end[1] = False
    # Not inside the puzzle (the cell 0 has the clue 1) and not the answer.
    outside = hot.copy()
    outside[0] = [False, True, False, False]
    states = np.stack([hot, everything, within, lacks, wrong_end, empty_end, outside])
    owners = np.zeros(len(states), dtype=int)
    facts = answers.labels(states, owners, PUZZLE[None], GRID[None], 2)
    assert facts["fits"].tolist() == [True, True, True, False, False, False, False]
    assert facts["inside"].tolist() == [True, False, True, True, True, True, False]
    assert facts["end"].tolist() == [True, False, False, False, True, True, True]
    kinds = answers.kinds(facts)
    assert kinds.tolist() == ["alive", "alive", "alive", "soft", "end", "end", "none"]
    # The examples: no state without a target, and a factor for each soft example.
    given, targets = answers.examples(states, facts, soft=0.25)
    assert given["cand"].shape == (6, 64) and (given["cand"] == states[:6].reshape(6, 64)).all()
    assert targets["sound"][:, 0].tolist() == [1, 1, 1, 0, 0, 0]
    assert targets[inner.SOFT][:, 0].tolist() == [1, 1, 1, 0.5, 1, 1]
    given, targets = answers.examples(states, facts, soft=0)
    assert len(given["cand"]) == 5 and targets["sound"][:, 0].tolist() == [1, 1, 1, 0, 0]
    assert (targets[inner.SOFT] == 1).all()
    # With the weight 1, each dead state is a normal example. A weight outside 0 to 1, and
    # one below 1 whose factor is 1 in the numbers of a training, are errors.
    assert (answers.examples(states, facts, soft=1)[1][inner.SOFT] == 1).all()
    for soft, text in ((-0.1, "from 0 to 1"), (1.5, "from 0 to 1"), (0.99999999, "too near")):
        with pytest.raises(ValueError, match=text):
            answers.examples(states, facts, soft=soft)
    # The rule of the teacher: the state that lacks one digit shows no conflict.
    sound = answers.teacher_sound(states, 2)
    assert sound.tolist() == [True, True, True, True, False, False, False]


def test_the_random_states_of_an_answer_have_three_kinds(answers, made):
    puzzles, grids, _, _ = made
    states, owners = answers.random_states(puzzles, grids, 2, 3000, seed=4)
    assert states.shape == (3000, 16, 4) and owners.min() >= 0 and owners.max() < 300
    facts = answers.labels(states, owners, puzzles, grids, 2)
    kinds = answers.kinds(facts)
    number = np.arange(3000) % 3
    assert (kinds[number == 0] == "alive").all() and (kinds[number == 2] == "end").all()
    # A dead state with few candidates can be an end by chance.
    assert set(kinds[number == 1]) == {"soft", "end"}
    assert (kinds[number == 1] == "soft").sum() > 500
    # The teacher has no conflict in a state that fits, and one in each dead end. Some dead
    # states show no conflict.
    sound = answers.teacher_sound(states, 2)
    assert sound[number == 0].all() and not sound[number == 2].any()
    assert sound[number == 1].any() and not sound[number == 1].all()
    # With more random candidates, fewer dead states show a conflict.
    crowded, _ = answers.random_states(puzzles, grids, 2, 3000, seed=4, crowd=0.9)
    assert answers.teacher_sound(crowded, 2)[number == 1].sum() > sound[number == 1].sum()
    again, same = answers.random_states(puzzles, grids, 2, 3000, seed=4)
    assert (again == states).all() and (same == owners).all()
    # No random state: two empty tables that join with other states.
    none, nobody = answers.random_states(puzzles, grids, 2, 0, seed=4)
    assert none.shape == (0, 16, 4) and none.dtype == bool and nobody.shape == (0,)
    assert np.concatenate([nobody, owners]).dtype == owners.dtype
    # The states of the searches of puzzles with one answer: each is alive or dead.
    steps, theirs = answers.search_states(puzzles[:50], grids[:50], 2, seed=5)
    assert theirs.tolist() == sorted(theirs.tolist()) and set(theirs.tolist()) == set(range(50))
    facts = answers.labels(steps, theirs, puzzles, grids, 2)
    assert set(answers.kinds(facts)) <= {"alive", "end", "soft"}
    with pytest.raises(ValueError, match="did not find the answer"):
        answers.search_states(puzzles[:1], grids[1:2], 2, seed=5)


def test_the_answers_give_the_causes_of_a_conflict(answers, made):
    """`causes`: the sets of candidates of which each answer has exactly one are the cells,
    and the digits in the rows, the columns and the boxes. The search reads answers only."""
    _, grids, found, facts = made
    assert found == rule_causes(2) == answers.known_causes(2)
    assert facts["answers"] == 300 and 2 <= facts["distinct"] <= 288
    assert facts["causes"] == 64 and facts["sizes"] == [4]
    # 320 pairs of candidates share a cause. With few answers, more pairs are apart.
    assert 320 <= facts["pairs_apart"] < 400 and facts["steps"] >= 64
    assert answers.misfits(grids, found, 2) == 0
    _, other = answers.puzzles_of(2, 100, seed=3, fresh=True)
    assert answers.misfits(other, found, 2) == 0
    # The order of the answers does not change the causes.
    again, _ = answers.causes(grids[::-1], 2)
    assert again == found
    # Too few answers: more sets, and answers that the search did not get do not fit them.
    # The four grids with the digits of one grid moved on have each candidate once.
    moved = np.stack([(GRID - 1 + step) % 4 + 1 for step in range(4)])
    few_grids = np.concatenate([moved, grids[:8]])
    few, facts = answers.causes(few_grids, 2)
    assert facts["causes"] == len(few) > 64 and all(cause in few for cause in found)
    assert answers.misfits(few_grids, few, 2) == 0 < answers.misfits(other, few, 2)
    # Each choice of one candidate of each of the four grids is a set: 16 ** 4.
    with pytest.raises(ValueError, match="More than 1000 sets"):
        answers.causes(moved, 2, limit=1000)
    with pytest.raises(ValueError, match="A candidate is in no answer"):
        answers.causes(grids[:2], 2)
    # A set that is no cause: the answer has two candidates of it, or none.
    assert answers.misfits(GRID[None], [[0, 5]], 2) == answers.misfits(GRID[None], [[1]], 2) == 1
    assert answers.misfits(GRID[None], [[0, 1, 2, 3]], 2) == 0


def test_the_answers_of_81_cells_give_the_causes_too(answers):
    """The made-up grids of 81 cells (the rows, the columns and the digits of one grid in a
    random order) give the 324 causes of Sudoku."""
    _, grids = trained.sudoku_puzzles(400, 3, seed=5)
    found, facts = answers.causes(grids, 3)
    assert found == rule_causes(3) == answers.known_causes(3)
    assert facts["causes"] == 324 and facts["sizes"] == [9]
    _, other = trained.sudoku_puzzles(100, 3, seed=6)
    assert answers.misfits(other, found, 3) == 0


def test_the_sites_of_the_answers_are_those_of_the_search_with_the_teacher(answers, made, written):
    """`cause_sites` and `alone_states` give what `inner._cause_sites` gives with the answers
    of the teacher: the same sites, and the same states with one cause alone."""
    _, _, found, _ = made
    layout = inner.Layout("sudoku", conflict_chain(), inner.sizes_of(written, "sudoku"), 4)
    given, targets = inner.examples(layout, inner.states_of("sudoku", SIZE, 60, 3000, 1000, seed=3))
    ask = inner.teacher("sudoku", SIZE, layout)
    sites, more, goals, facts = inner._cause_sites(layout, given, targets, ask, 0, "cpu")
    assert facts["sites"] == 64 and facts["asked"] > 65_536
    mine = answers.cause_sites("cand", found, 64)
    assert (mine.spots == sites.spots).all()
    assert set(mine.site) == set(sites.site) == {"cand"} == set(mine.kind)
    assert (mine.site["cand"] == sites.site["cand"]).all()
    assert (mine.kind["cand"] == sites.kind["cand"]).all()
    alone, off = answers.alone_states(found, 64)
    assert alone.shape == (64 * 5, 64) and off.sum() == 64 == facts["made"] // 5
    assert (more["cand"][len(given["cand"]) :] == alone).all()
    assert (goals["sound"][len(given["cand"]) :, 0] == ~off).all()
    assert (answers.cause_off(alone, found) == off).all()
    # Causes of two sizes, and a candidate in no cause, fit no model.
    with pytest.raises(ValueError, match="same number"):
        answers.cause_sites("cand", [*found[:-1], found[-1][:3]], 64)
    with pytest.raises(ValueError, match="in no cause"):
        answers.cause_sites("cand", found[:16], 64)


def test_the_causes_give_the_targets_of_the_teacher(answers, made):
    """`cause_roles`: the roles of the rule neurons of Sudoku that the causes give are the
    roles of the teacher, in the states of a training with clues and guesses."""
    _, _, found, _ = made
    roles = inner.states_of("sudoku", SIZE, 60, 3000, 1000, seed=3)
    assert roles["recall"].any() and roles["decide"].any()
    mine = answers.cause_roles(roles["cand"], roles["recall"], roles["decide"], found, 2)
    assert set(mine) == {"sound", "naked", "hidden", "causes"}
    hidden = roles["hidden_row"].astype(int) + roles["hidden_column"] + roles["hidden_box"]
    assert (mine["sound"] == roles["sound"]).all() and not roles["sound"].all()
    assert (mine["naked"] == roles["naked"]).all() and roles["naked"].any()
    assert (mine["hidden"] == hidden).all() and hidden.max() == 3
    assert (mine["causes"] == roles["causes"]).all() and roles["causes"].max() > 3
    assert (answers.cause_off(roles["cand"], found) == (roles["sound"][:, 0] == 0)).all()
    # With one cause less, the roles differ.
    less = answers.cause_roles(roles["cand"], roles["recall"], roles["decide"], found[1:], 2)
    assert (less["sound"] != roles["sound"]).any() and (less["causes"] != roles["causes"]).any()


def test_the_examples_of_the_causes_have_the_targets_of_the_teacher(answers, made):
    puzzles, grids, found, _ = made
    states, _ = answers.random_states(puzzles, grids, 2, 3000, seed=4)
    given, targets = answers.cause_examples(states, found, 2)
    assert set(given) == {"cand"} and set(targets) == {"sound"}
    assert given["cand"].shape == (3000 + 320, 64) and targets["sound"].shape == (3320, 1)
    assert (given["cand"][:3000] == states.reshape(3000, 64)).all()
    sound = answers.teacher_sound(given["cand"].reshape(-1, 16, 4), 2)
    assert (targets["sound"][:, 0] == sound).all()
    assert 0 < targets["sound"].mean() < 1


def test_a_training_with_the_causes_of_the_answers_gives_the_rule_of_the_teacher(
    answers, made, written, monkeypatch
):
    """The chain `conflict` of Sudoku of the module, trained on the CPU. The sites and the
    examples come from answers: the search with the teacher does not run, and the teacher
    gives no target of the training. The result is right in each example of the teacher,
    and it has the hand-written neurons."""
    puzzles, grids, found, _ = made
    states, _ = answers.random_states(puzzles, grids, 2, 40_000, seed=4)
    mine = answers.cause_examples(states, found, 2)

    def sites_of_answers(layout, given, targets, ask, *rest, **named):
        source = layout.given[0]
        sites = answers.cause_sites(source, found, layout.width[source])
        return sites, *mine, {"sites": len(found), "asked": 0, "made": 0}

    monkeypatch.setattr(inner, "_cause_sites", sites_of_answers)
    few = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
    few |= {"harden": 1500, "batch": 1024, "device": "cpu", "seed": 2}
    chain = conflict_chain()
    learned, (fact,) = inner.train(SIZE, written, ("sudoku",), {"sudoku": (chain,)}, **few)
    assert fact["exact"] and fact["asked"] == 0 and fact["sites"] == 64
    # The two checks of the module use states and targets of the teacher: the examples of
    # its own training, which this training did not get, and those of other states.
    assert fact["examples"] > 40_000 and fact["wrong_examples"] == 0
    assert fact["test_examples"] > 8_000 and fact["test_wrong_examples"] == 0
    assert fact["in_use"] == fact["places"] == {"empty_cell+no_place": 64}
    empty, place, sound = (learned["sudoku", name] for name in ("empty_cell", "no_place", "sound"))
    both = np.concatenate([empty, place])
    assert (both[:, 64] == 1).all() and set(np.unique(both[:, :64])) == {-1, 0}
    assert sorted(np.flatnonzero(line[:64]).tolist() for line in both) == found
    assert sound.tolist() == [[-1] * 64 + [1]]
    # Each other example of the teacher is right too.
    layout = inner.Layout("sudoku", chain, inner.sizes_of(written, "sudoku")).narrow()
    given, targets = inner.examples(layout, inner.states_of("sudoku", SIZE, 60, 3000, 1000, seed=7))
    tables = {"empty_cell+no_place": both, "sound": sound}
    assert inner.wrong(layout, tables, given, targets, "cpu") == 0
    assert layout.split(tables).keys() == {"empty_cell", "no_place", "sound"}


def test_the_checks_of_a_result_of_the_script(scripts, answers, made, written):
    """`judge` of `rate.py`: the hand-written rule is the rule of the teacher, and a rule
    with no neuron for the boxes misses conflicts and gives no alarm."""
    rate = scripts["rate"]
    puzzles, grids, found, _ = made
    assert [rate.value_of(text) for text in ("True", "None", "3", "1e-4", "digits")] == [
        *(True, None, 3, 0.0001, "digits")
    ]
    chain = next(chain for chain in inner.CHAINS["sudoku"] if chain.name == "conflict")
    layout = inner.Layout("sudoku", chain, inner.sizes_of(written, "sudoku")).narrow()
    hand = {block.name: trained.hand(written, "sudoku", block) for block in layout.blocks}
    given, targets = inner.examples(layout, inner.states_of("sudoku", SIZE, 60, 3000, 1000, seed=3))
    states, facts, taught = rate.states_of(2, 100, 3000, 1, seed=9, fresh=True)
    kind = answers.kinds(facts)
    assert rate.counts(states, facts, taught)["alive"] == {
        "states": int((kind == "alive").sum()),
        "teacher_conflict": 0,
    }
    fresh = {"cand": states.reshape(len(states), -1).astype(np.float32), "kind": kind}
    fresh["teacher"] = taught
    sums = rate.sound_sums(layout, hand, fresh["cand"], "cpu")
    assert ((sums > 0.5) == taught).all() and set(np.unique(sums)) <= set(range(-64, 2))
    teacher, check = rate.judge(layout, hand, given, targets, fresh)
    assert teacher["examples"] == len(given["cand"]) and teacher["same"] is True
    assert teacher["missed"] == teacher["alarms"] == teacher["wrong"] == 0
    assert check["alarms"] == check["ends_missed"] == 0 < check["alive"]
    assert check["found"] == check["teacher_found"] < check["soft"]
    assert check["ends"] == int((kind == "end").sum())
    # The rule with no neuron for a box: the last 16 neurons of `no_place`.
    weak = {name: np.array(table) for name, table in hand.items()}
    (pool,) = [name for name in weak if "no_place" in name]
    assert (np.abs(weak[pool][-16:, :64]).sum(axis=1) == 4).all()
    weak[pool][-16:] = 0
    teacher, check = rate.judge(layout, weak, given, targets, fresh)
    assert teacher["missed"] == teacher["wrong"] > 0 == teacher["alarms"] and not teacher["same"]
    assert check["alarms"] == 0 and check["found"] < check["teacher_found"]


def test_the_table_of_the_logs_counts_the_trainings(scripts, tmp_path):
    table = scripts["table"]
    solved = {"solved": True, "teacher": {"same": True, "alarms": 0, "missed": 0}}
    solved["fresh"] = {"alarms": 0}
    weak = {"solved": True, "teacher": {"same": False, "alarms": 0, "missed": 30}}
    weak["fresh"] = {"alarms": 2}
    failed = {"solved": False, "stopped": "the search"}
    lines = [
        {"seed": 0, "training": number} | line
        for number, line in enumerate((solved, weak, failed))
    ]
    path = tmp_path / "some.log"
    path.write_text("\n".join(["$ python rate.py", "seed 0: text", *map(json.dumps, lines)]) + "\n")
    assert table.lines_of(path) == lines
    assert table.counts(lines) == {
        "trainings": 3,
        "solved": 2,
        "by_seed": [2],
        "same": 1,
        "alarms": 1,
        "missed_mean": 15.0,
        "stopped": {"the search": 1},
    }
    assert table.counts([lines[2]])["missed_mean"] is None
    assert table.counts([lines[0], lines[2] | {"seed": 1}])["by_seed"] == [1, 0]
    # A training with no stop that is not solved: its whole numbers do not fit the places
    # of the model, or they are wrong in an example.
    large = failed | {"stopped": None, "fits": False, "wrong": 0}
    bad = failed | {"stopped": None, "fits": True, "wrong": 3}
    others = [{"seed": 0, "training": number} | line for number, line in enumerate((large, bad))]
    assert table.counts(others)["stopped"] == {"too many neurons": 1, "wrong examples": 1}


def test_the_check_of_a_grid_of_the_model_run(scripts):
    run = scripts["model_run"]
    wrong = GRID.copy()
    wrong[[0, 1]] = wrong[[1, 0]]
    other = np.array([2, 1, 4, 3, 4, 3, 2, 1, 1, 2, 3, 4, 3, 4, 1, 2])
    grids = np.stack([GRID, wrong, other, np.zeros(16, dtype=int)])
    clues = np.stack([PUZZLE] * 4)
    # The grid of the puzzle, a grid with two digits of a row in the other order, a correct
    # Sudoku with other clues, and no grid.
    assert run.correct(grids, clues, 2).tolist() == [True, False, False, False]
    assert run.correct(other[None], np.zeros((1, 16), dtype=int), 2).tolist() == [True]
    # Grids that break one rule of Sudoku only, with no clue: the boxes, the columns, and
    # the rows.
    boxes = np.array([1, 2, 3, 4, 2, 3, 4, 1, 3, 4, 1, 2, 4, 1, 2, 3])
    columns = np.array([1, 2, 3, 4, 3, 4, 1, 2, 1, 2, 3, 4, 3, 4, 1, 2])
    rows = columns.reshape(4, 4).T.reshape(16)
    for grid, fine in ((boxes, (1, 1, 0)), (columns, (1, 0, 1)), (rows, (0, 1, 1))):
        square = grid.reshape(4, 4)
        parts = square.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
        three = (square, square.T, parts)
        kept = [(np.sort(part, axis=1) == np.arange(1, 5)).all() for part in three]
        assert tuple(int(rule) for rule in kept) == fine
    none = np.zeros((3, 16), dtype=int)
    assert run.correct(np.stack([boxes, columns, rows]), none, 2).tolist() == [False] * 3


def test_the_model_run_takes_the_tables_of_another_file_of_the_seed(scripts, tmp_path):
    """`tables_of` of `model_run.py`: with `join`, the tables of the first file of the seed
    of the other folder come in the place of the tables of the same blocks."""
    run = scripts["model_run"]
    both, other = tmp_path / "both", tmp_path / "other"
    both.mkdir()
    other.mkdir()
    np.savez(both / "seed1.npz", hidden=np.full((2, 3), 1), sound=np.full((1, 3), 2))
    np.savez(other / "seed1_training4.npz", sound=np.full((1, 3), 5), empty_cell=np.zeros((2, 3)))
    np.savez(other / "seed1_training2.npz", sound=np.full((1, 3), 7), empty_cell=np.ones((2, 3)))
    np.savez(other / "seed11_training0.npz", sound=np.full((1, 3), 9))
    tables, joined = run.tables_of(both / "seed1.npz")
    assert joined is None and sorted(tables) == ["hidden", "sound"] and (tables["sound"] == 2).all()
    tables, joined = run.tables_of(both / "seed1.npz", other)
    assert joined == "seed1_training2.npz" and sorted(tables) == ["empty_cell", "hidden", "sound"]
    assert (tables["sound"] == 7).all() and (tables["hidden"] == 1).all()
    assert (tables["empty_cell"] == 1).all()


def test_the_names_of_the_causes_that_neurons_read(scripts, written):
    """`look.py`: the hand-written inner neurons read the 16 cells, and the 16 digits of the
    rows, of the columns and of the boxes."""
    look = scripts["look"]
    for cause in rule_causes(2):
        assert look.kind_of(cause, 2) in ("cell", "row", "column", "box")
    assert [look.kind_of(cause, 2) for cause in ([0, 1, 2, 3], [0, 4, 8, 12])] == ["cell", "row"]
    others = ([0, 16, 32, 48], [0, 4, 16, 20])
    assert [look.kind_of(cause, 2) for cause in others] == ["column", "box"]
    # Two digits, three candidates, and four cells of no unit.
    for cause in ([0, 5, 8, 12], [0, 4, 8], [0, 4, 16, 40]):
        assert look.kind_of(cause, 2) == "other"
    kinds = [look.kind_of(cause, 3) for cause in rule_causes(3)]
    assert {kind: kinds.count(kind) for kind in set(kinds)} == dict.fromkeys(
        ("cell", "row", "column", "box"), 81
    )
    blocks = {block.name: block for block in trained.BLOCKS["sudoku"]}
    hand = {
        name: trained.hand(written, "sudoku", blocks[name]) for name in ("empty_cell", "no_place")
    }
    assert look.kinds(hand) == {"box": 16, "cell": 16, "column": 16, "row": 16}
    weak = {name: np.array(table) for name, table in hand.items()}
    weak["no_place"][32:] = 0
    weak["empty_cell"][0, 4] = -1
    assert look.kinds(weak) == {"cell": 15, "column": 16, "other": 1, "row": 16}


def test_the_roles_of_the_teacher_with_one_kind_of_states_less(scripts):
    """`teacher_roles` of `rate.py` gives the states of `inner.states_of`, and it can leave
    out a kind of states. `compare` of `causes.py` counts the states in which the roles of
    the causes are not those of the teacher."""
    rate, causes, answers = scripts["rate"], scripts["causes"], scripts["answers"]
    whole = inner.states_of("sudoku", SIZE, 30, 1000, 500, seed=4)
    same = rate.teacher_roles(SIZE, 30, 1000, 500, 4)
    assert set(same) == set(whole) and all((same[name] == whole[name]).all() for name in whole)
    searches = rate.teacher_roles(SIZE, 30, 0, 0, 4)
    others = rate.teacher_roles(SIZE, 0, 1000, 500, 4)
    assert len(others["cand"]) == 1500 and len(searches["cand"]) == len(whole["cand"]) - 1500
    assert (np.concatenate([searches["cand"], others["cand"]]) == whole["cand"]).all()
    found = answers.known_causes(2)
    fact = causes.compare(found, SIZE, (30, 1000, 500), seed=4)
    assert fact["states"] == len(whole["cand"])
    assert fact["differ"] == {"sound": 0, "naked": 0, "hidden": 0, "causes": 0}
    # With no cause of a cell: no naked single, and other targets.
    units = [cause for cause in found if cause[1] - cause[0] > 1]
    fact = causes.compare(units, SIZE, (30, 1000, 500), 4)
    assert fact["differ"]["naked"] > 0 and fact["differ"]["causes"] > 0
    assert fact["differ"]["hidden"] == 0


def test_the_states_and_the_roles_of_the_chain_writes(answers, made, written):
    """`write_states` gives states with clues and guesses, with no search. `write_roles`
    gives what the chain `writes` reads in them, from the causes of the answers: the same
    numbers as the teacher."""
    puzzles, grids, found, _ = made
    recall, decide = answers.marks(20_000, 2, seed=1)
    assert recall.shape == decide.shape == (20_000, 16, 4)
    # A tenth of the states have clues, in 3 of 10 cells. 3 of 10 states have one guess.
    with_clues = recall.any(axis=(1, 2))
    assert 0.08 < with_clues.mean() < 0.12 and recall.sum(axis=2).max() == 1
    assert 0.27 < recall[with_clues].any(axis=2).mean() < 0.33
    assert 0.27 < decide.any(axis=(1, 2)).mean() < 0.33 and decide.sum(axis=(1, 2)).max() == 1
    other = answers.marks(20_000, 2, seed=2)
    assert not (recall == other[0]).all() and not (decide == other[1]).all()

    states = answers.write_states(puzzles, grids, 2, 3000, 1000, seed=5)
    assert list(states) == ["alive", "recall", "decide"]
    assert all(table.shape == (4000, 16, 4) for table in states.values())
    alive, _ = answers.random_states(puzzles, grids, 2, 3000, seed=5)
    assert (states["alive"][:3000] == alive).all()
    few = inner.sudoku_few(1000, 2, seed=7)
    assert all((states[name][3000:] == few[name]).all() for name in states)
    assert len(answers.write_states(puzzles, grids, 2, 3000, 0, seed=5)["alive"]) == 3000

    roles = answers.write_roles(states, found, 2)
    teacher = trained.sudoku_roles(**states, order=2)
    assert set(roles) == {"cand", "recall", "decide", "naked", "causes"}
    for name, table in roles.items():
        assert table.shape == (4000, 64) and (table == teacher[name]).all()
        assert table.dtype == teacher[name].dtype == np.int8
    assert roles["naked"].any() and roles["causes"].max() > 1
    # These are the groups that a training of the chain reads.
    chain = next(chain for chain in inner.SHARED_CHAINS["sudoku"] if chain.name == "writes")
    layout = inner.Layout("sudoku", chain, inner.sizes_of(written, "sudoku"), 4)
    given, targets = inner.examples(layout, roles)
    assert set(given) == {"cand", "naked", "recall", "decide"} and set(targets) == {"writes"}
    assert (targets["writes"] == np.concatenate([roles["causes"]] * 2, axis=1)).all()


def test_the_script_of_the_module_trains_with_the_functions_of_the_module(
    scripts, monkeypatch, capsys, tmp_path
):
    """`module.py`: `inner.train` does the work, with chains of `inner.ANSWER_CHAINS` that
    have the source "answers": the two rule chains, or those of the key `chains`. The script
    puts nothing in the place of a function of the module, and it counts the seeds with a
    solved chain."""
    module, calls = scripts["module"], []
    kept = {name: getattr(inner, name) for name in ("learn", "sites_of", "_cause_sites")}
    kept |= {name: getattr(inner, name) for name in ("answer_states", "examples", "wrong")}

    def train(size, model, tasks, chains, **named):
        assert all(getattr(inner, name) is function for name, function in kept.items())
        calls.append((size, shared.sizes(model), tasks, chains, named))
        facts = []
        for chain in chains["sudoku"]:
            exact = (named["seed"], chain.name) != (1, "writes")
            fact = {"chain": chain.name, "exact": exact, "seconds": 1.5, "examples": 30}
            fact |= {"tried": [{"seed": named["seed"], "fits": exact}], "in_use": {"a": 1}}
            fact |= {"answers": {"causes": 64, "known": True, "check": {"misfits": 0}}}
            if exact:
                wrong = int((named["seed"], chain.name) == (1, "conflict"))
                fact |= {"wrong_examples": 0, "test_examples": 6, "test_wrong_examples": 0}
                fact |= {"teacher_examples": 40, "teacher_wrong_examples": 0}
                fact |= {"teacher_test_examples": 8, "teacher_test_wrong_examples": wrong}
            else:
                fact["failed"] = "None of 1 trainings gave whole numbers that are right"
            facts.append(fact)
        return {}, facts

    monkeypatch.setattr(inner, "train", train)
    monkeypatch.setattr(sys, "argv", ["module.py", "seeds=0,1", "random=500"])
    module.main()
    first, *lines, last = capsys.readouterr().out.splitlines()
    numbers = inner.SMALL_TRAINING | {"random": 500}
    assert first.startswith(f"small size, {numbers}, trainings=1, (Chain(name='writes'")
    assert [call[4] for call in calls] == [numbers | {"seed": seed, "tries": 1} for seed in (0, 1)]
    known = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
    for size, sizes, tasks, chains, _ in calls:
        assert size == sizes == inner.SMALL_SIZES and tasks == ("sudoku",)
        assert chains == {"sudoku": (known["writes"], known["conflict"])}
        assert all(chain.source == "answers" for chain in chains["sudoku"])
    lines = [json.loads(line) for line in lines]
    assert [(line["seed"], line["chain"], line["solved"]) for line in lines] == [
        (0, "writes", True),
        (0, "conflict", True),
        (1, "writes", False),
        (1, "conflict", True),
    ]
    teacher = {"examples": 40, "wrong_examples": 0, "test_examples": 8, "test_wrong_examples": 0}
    assert lines[0]["teacher"] == teacher | {"same": True} == lines[1]["teacher"]
    assert lines[3]["teacher"] == teacher | {"test_wrong_examples": 1, "same": False}
    assert "teacher" not in lines[2] and lines[2]["failed"].startswith("None of 1 trainings")
    assert lines[0]["answers"] == {"causes": 64, "known": True, "check": {"misfits": 0}}
    assert (lines[0]["examples"], lines[0]["test_examples"], lines[0]["seconds"]) == (30, 6, 1.5)
    assert json.loads(last.removeprefix("totals ")) == {
        "writes": {"seeds": 2, "solved": 1, "same": 1},
        "conflict": {"seeds": 2, "solved": 2, "same": 1},
    }
    # The full size has the numbers of the module, and a key can change one.
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["module.py", "size=full", "chains=conflict", "trainings=3"])
    module.main()
    capsys.readouterr()
    numbers = {name: value for name, value in inner.TRAINING.items() if name != "seed"}
    ((size, _, _, chains, named),) = calls
    assert size == shared.Sizes(3, **shared.BASE) and chains == {"sudoku": (known["conflict"],)}
    assert named == numbers | {"seed": 0, "tries": 3}
    # A chain that Sudoku does not have, a chain of the teacher, a key that the script does
    # not have, and a seed or a chain twice: the last line counts seeds.
    wrong = ((["chains=moves"], "There is no chain `moves`"), (["soft=1"], "no key `soft`"))
    wrong += ((["seeds=1,2,1"], "is there twice"), (["chains=conflict,conflict"], "is there twice"))
    for keys, why in wrong:
        monkeypatch.setattr(sys, "argv", ["module.py", *keys])
        with pytest.raises(SystemExit, match=why):
            module.main()
    assert len(calls) == 1
    teachers = {"sudoku": tuple(inner.SHARED_CHAINS["sudoku"])}
    monkeypatch.setattr(inner, "ANSWER_CHAINS", teachers)
    monkeypatch.setattr(sys, "argv", ["module.py", "chains=guess"])
    with pytest.raises(SystemExit, match="with the source `answers`"):
        module.main()
    monkeypatch.undo()

    # The chain for the guess: its examples of two states and those of the teacher are in
    # the line, and `same` reads them. `save` writes the tables of a seed whose chains are
    # all solved.
    def guess(size, model, tasks, chains, **named):
        learned, (fact,) = train(size, model, tasks, chains, **named)
        fact |= {"two_states": 30, "test_two_states": 6, "test_two_states_wrong": 0}
        fact |= {"teacher_two_states": 8, "teacher_two_states_wrong": named["seed"] % 2}
        fact["answers"] |= {"guess": {"first": "more", "check": {"first": "more"}}}
        fact["exact"] = named["seed"] != 2
        tables = {("sudoku", "branch"): np.full((2, 3), named["seed"])}
        return (tables if fact["exact"] else {}), [fact]

    calls.clear()
    monkeypatch.setattr(inner, "train", guess)
    folder = tmp_path / "tables" / "guess"
    keys = ["chains=guess", "trainings=24", "seeds=0,1,2", f"save={folder}"]
    monkeypatch.setattr(sys, "argv", ["module.py", *keys])
    module.main()
    first, *lines, last = capsys.readouterr().out.splitlines()
    assert ", trainings=24, (Chain(name='guess'" in first and "source='answers'" in first
    assert [call[3] for call in calls] == [{"sudoku": (known["guess"],)}] * 3
    assert [call[4]["tries"] for call in calls] == [24] * 3
    lines = [json.loads(line) for line in lines]
    assert [(line["seed"], line["chain"], line["solved"]) for line in lines] == [
        (0, "guess", True),
        (1, "guess", True),
        (2, "guess", False),
    ]
    for line in lines:
        assert (line["two_states"], line["test_two_states"]) == (30, 6)
        assert line["test_two_states_wrong"] == 0
        assert line["teacher"] == teacher | {
            "two_states": 8,
            "two_states_wrong": line["seed"] % 2,
            "same": line["seed"] % 2 == 0,
        }
        assert line["answers"]["guess"] == {"first": "more", "check": {"first": "more"}}
    assert json.loads(last.removeprefix("totals ")) == {
        "guess": {"seeds": 3, "solved": 2, "same": 1}
    }
    assert sorted(file.name for file in folder.iterdir()) == ["seed0.npz", "seed1.npz"]
    with np.load(folder / "seed1.npz") as store:
        assert store.files == ["branch"] and (store["branch"] == 1).all()
    # A folder with the tables of a seed of the run: the script stops before a training. A
    # seed that is not solved writes no file, and the file of the earlier run would stay.
    calls.clear()
    for seeds, old in (("0,1,2", 0), ("2,1", 1)):
        monkeypatch.setattr(sys, "argv", ["module.py", *keys[:2], f"seeds={seeds}", keys[3]])
        with pytest.raises(SystemExit, match=f"has the tables of the seed {old} of an earlier"):
            module.main()
    monkeypatch.setattr(sys, "argv", ["module.py", "chains=guess", "seeds=2", keys[3]])
    module.main()
    assert len(calls) == 1 and len(capsys.readouterr().out.splitlines()) == 3
    assert sorted(file.name for file in folder.iterdir()) == ["seed0.npz", "seed1.npz"]

    # The key `choice` is a control: a share of states for the choice of a guess in the
    # lesson of the chain `guess`, for the trainings of this run only. The module has 0.
    assert inner.GUESS_CHOICE == 0
    shares = []

    def share(size, model, tasks, chains, **named):
        shares.append(inner.GUESS_CHOICE)
        if named["seed"] == 1:
            raise RuntimeError("a training that fails")
        return guess(size, model, tasks, chains, **named)

    monkeypatch.setattr(inner, "train", share)
    monkeypatch.setattr(sys, "argv", ["module.py", "chains=guess", "choice=0.5"])
    module.main()
    first, second, *lines = capsys.readouterr().out.splitlines()
    assert first.startswith("small size, ") and len(lines) == 2
    text = "choice=0.5: this share of the number of the random states of a lesson are its"
    assert second == f"{text} states for the choice of a guess"
    assert shares == [0.5] and inner.GUESS_CHOICE == 0
    monkeypatch.setattr(sys, "argv", ["module.py", "chains=guess", "choice=0.25", "seeds=0,1"])
    with pytest.raises(RuntimeError, match="a training that fails"):
        module.main()
    capsys.readouterr()
    assert shares == [0.5, 0.25, 0.25] and inner.GUESS_CHOICE == 0
    # With no key the share is the one of the module.
    monkeypatch.setattr(sys, "argv", ["module.py", "chains=guess"])
    module.main()
    assert len(capsys.readouterr().out.splitlines()) == 3 and shares.pop() == 0
    for value in ("2", "-0.5", "half"):
        monkeypatch.setattr(sys, "argv", ["module.py", "chains=guess", f"choice={value}"])
        with pytest.raises(SystemExit, match="The key `choice` is a share from 0 to 1."):
            module.main()
    # The lesson of the two rule chains has no such states.
    for keys in (["choice=0"], ["chains=writes,conflict", "choice=0.5"]):
        monkeypatch.setattr(sys, "argv", ["module.py", *keys])
        with pytest.raises(SystemExit, match="The key `choice` is for the chain `guess`."):
            module.main()
    assert len(shares) == 3
    # The share in a lesson: none of these states with 0, as in the module.
    monkeypatch.undo()
    for value, count in ((0.0, 0), (0.25, 75), (0.5, 150)):
        monkeypatch.setattr(inner, "GUESS_CHOICE", value)
        lesson = inner._answer_lesson(SIZE, 300, 300, 100, 3, guess=True)
        assert lesson["facts"]["guess"]["choice_states"] == count
        assert len(lesson["roles"]["cand"]) == 400 + count and lesson["facts"]["states"] == 400


def test_the_script_of_the_chain_writes_gives_a_training_no_example_of_the_teacher(
    scripts, monkeypatch, tmp_path, capsys
):
    """`writes.py`: `inner.train` hands the examples of the teacher to a training, and the
    script puts the examples of the causes of the answers in their place. A solved seed
    keeps its tables, with the tables of the chain `conflict` of the folder `join`."""
    writes, answers = scripts["writes"], scripts["answers"]
    seen = []

    def learn(layout, given, targets, **named):
        seen.append((given, targets, named))
        return "tables", {"rounds": [0]}

    def train(size, model, tasks, chains, **named):
        (chain,) = chains["sudoku"]
        layout = inner.Layout("sudoku", chain, inner.sizes_of(model, "sudoku"), named["spare"])
        teacher = inner.examples(layout, inner.states_of("sudoku", size, 5, 100, 50, named["seed"]))
        assert inner.learn(layout, *teacher, seed=named["seed"]) == ("tables", {"rounds": [0]})
        fact = {"exact": named["seed"] == 0, "test_wrong_examples": 0, "seconds": 1.0}
        learned = {("sudoku", "hidden"): np.ones((2, 2)), ("sudoku", "writes"): np.zeros((1, 3))}
        return learned, [fact | {"examples": len(teacher[0]["cand"]), "wrong_examples": 0}]

    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(inner, "train", train)
    join, save = tmp_path / "conflict", tmp_path / "rules"
    join.mkdir()
    np.savez(join / "seed0_training2.npz", sound=np.full((1, 4), 7))
    np.savez(join / "seed0_training5.npz", sound=np.full((1, 4), 8))
    np.savez(join / "seed1_training0.npz", sound=np.full((1, 4), 9))
    keys = ["seeds=0,1", "puzzles=60", "random=900", "few=300", f"save={save}", f"join={join}"]
    monkeypatch.setattr(sys, "argv", ["writes.py", *keys])
    writes.main()
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()[1:]]
    assert [(line["seed"], line["solved"], line["own_examples"]) for line in lines] == [
        (0, True, 1200),
        (1, False, 1200),
    ]
    assert lines[0]["joined"] == "seed0_training2.npz" and "joined" not in lines[1]
    assert all(line["causes"]["known"] and line["causes"]["causes"] == 64 for line in lines)
    assert [path.name for path in save.iterdir()] == ["seed0.npz"]
    with np.load(save / "seed0.npz") as store:
        assert sorted(store.files) == ["hidden", "sound", "writes"]
        assert (store["sound"] == 7).all() and (store["hidden"] == 1).all()
    # The examples of each training: those of `write_states` and `write_roles` for the
    # puzzles of the seed, and not the examples of the teacher.
    for seed, (given, targets, named) in enumerate(seen):
        quiz, grids = answers.puzzles_of(2, 60, 100 * seed + 7)
        found, _ = answers.causes(grids, 2)
        states = answers.write_states(quiz, grids, 2, 900, 300, 100 * seed + 11)
        roles = answers.write_roles(states, found, 2)
        assert set(given) == {"cand", "naked", "recall", "decide"} and named == {"seed": seed}
        assert all((given[name] == roles[name]).all() for name in given)
        assert (targets["writes"] == np.concatenate([roles["causes"]] * 2, axis=1)).all()
    # A seed with no file in the folder of `join` stops the script before its training: a
    # run of the model would else have the hand-written weights of `conflict`. A seed with
    # no state stops it too.
    for more, why in (
        (["seeds=0,2", *keys[1:]], "no file of the seed 2"),
        (["seeds=1", "puzzles=60", "random=0", "few=0"], "no state"),
    ):
        seen.clear()
        monkeypatch.setattr(inner, "learn", learn)
        monkeypatch.setattr(sys, "argv", ["writes.py", *more])
        with pytest.raises(SystemExit, match=why):
            writes.main()
        assert [named["seed"] for _, _, named in seen] == [0] * more[0].startswith("seeds=0")


def test_the_script_of_the_chain_conflict_gives_a_training_the_examples_of_the_answers(
    scripts, monkeypatch, capsys
):
    """`rate.py` with targets from answers: the examples and the sites that reach the
    training are those of `answers.py`, and not the examples of the teacher that
    `inner.train` makes. With `searches=0` they have no state of a search, and with
    `random=0` only such states. The training itself is not run here."""
    rate, answers = scripts["rate"], scripts["answers"]
    seen = []

    def learn(layout, given, targets, **named):
        seen.append((given, targets, named))
        return None, {"rounds": [], "in_use": {}, "stopped": "the test"}

    def no_search(*given, **named):
        raise AssertionError("the search with the teacher ran")

    few = {"searches": 30, "random": 400, "few": 400, "spare": 4}
    monkeypatch.setattr(inner, "SMALL_TRAINING", few)
    keys = ["sites_from=answers", "puzzles=150", "trainings=1"]
    runs = (("causes", 0, 600), ("causes", 1, 600), ("answers", 1, 600), ("answers", 1, 0))
    for labels, searches, random in runs:
        # The sites of the answers are those that the search with the teacher returns, so
        # the sites alone do not say where they come from: this search fails if it runs.
        monkeypatch.setattr(inner, "_cause_sites", no_search)
        monkeypatch.setattr(inner, "learn", learn)
        more = [f"labels={labels}", f"searches={searches}", f"random={random}"]
        monkeypatch.setattr(sys, "argv", ["rate.py", *keys, *more])
        rate.main()
        lines = capsys.readouterr().out.splitlines()
        last = "seed 0: 0 of 1 trainings solved the chain, 0 gave the rule of the teacher"
        assert lines[-1] == last
        line = json.loads(lines[-2])
        assert (line["solved"], line["fits"], line["stopped"]) == (False, False, "the test")
        # The examples of `answers.py` for the puzzles of the seed.
        quiz, grids = answers.puzzles_of(2, 150, 7)
        states, owners = answers.random_states(quiz, grids, 2, random, 8)
        if searches:
            steps, theirs = answers.search_states(quiz, grids, 2, 9)
            states, owners = np.concatenate([states, steps]), np.concatenate([owners, theirs])
        found, _ = answers.causes(grids, 2)
        if labels == "causes":
            mine = answers.cause_examples(states, found, 2)
        else:
            mine = answers.examples(states, answers.labels(states, owners, quiz, grids, 2), 0.1)
        given, targets, named = seen.pop()
        assert not seen and named["seed"] == 0
        assert set(given) == {"cand"} and (given["cand"] == mine[0]["cand"]).all()
        assert set(targets) == set(mine[1])
        assert all((targets[name] == mine[1][name]).all() for name in targets)
        assert (inner.SOFT in targets) == (labels == "answers")
        # With no state of a search, the examples are the random states and those with one
        # cause alone: 5 for each of the 64 causes.
        assert searches or len(given["cand"]) == 600 + 5 * 64
        sites = answers.cause_sites("cand", found, 64)
        assert (named["sites"].spots == sites.spots).all()
        for name in ("site", "kind"):
            ours, theirs = getattr(named["sites"], name), getattr(sites, name)
            assert set(ours) == {"cand"} and (ours["cand"] == theirs["cand"]).all()
    # Without `sites_from=answers`, the search with the teacher runs.
    monkeypatch.setattr(inner, "_cause_sites", no_search)
    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(sys, "argv", ["rate.py", *keys[1:], "labels=causes", "searches=0"])
    with pytest.raises(AssertionError, match="the search with the teacher ran"):
        rate.main()
    assert not seen
    capsys.readouterr()
    # A run with no state at all stops.
    monkeypatch.setattr(inner, "_cause_sites", no_search)
    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(sys, "argv", ["rate.py", *keys, "labels=answers", "searches=0", "random=0"])
    with pytest.raises(SystemExit, match="no state"):
        rate.main()
    # The source of the chain is no key: with the source "answers", `inner.train` would
    # hand the examples of the answers to the script as those of the teacher.
    for labels in ("teacher", "answers"):
        monkeypatch.setattr(inner, "train", no_search)
        monkeypatch.setattr(sys, "argv", ["rate.py", f"labels={labels}", "chain.source=answers"])
        with pytest.raises(SystemExit, match="`chain.source` is no key here"):
            rate.main()


def test_the_tables_of_the_text_have_the_counts_of_the_logs(scripts):
    """Each line of a table of the README that names a log of `rate.py` has the counts of
    this log (`table.py`), and what the line says of the run is in the command of the log:
    the keys that it names, the targets, the weight of the soft examples, the seeds, and if
    the run has states of searches. Each run is whole. Another log in the folder is not
    read."""
    table, rate = scripts["table"], scripts["rate"]
    chains = {chain.name: chain for chain in inner.SHARED_CHAINS["sudoku"]}
    text = (FOLDER / "README.md").read_text()
    form = r"^\| (.+) \| (\d+ of \d+) \| (\d+) \| (.*) \| `([\w.]+)` \|$"
    rows = re.findall(form, text, re.M)
    names = [row[4] for row in rows]
    digits = ["small_teacher", "small_soft0.1", "small_soft1", "small_soft0"]
    small = ["small_causes", "small_causes_no_searches", "small_answers_cause_sites"]
    sweep = [f"small_answers_cause_sites{end}" for end in ("_soft0", "_soft0.03", "", "_soft0.3")]
    full = ["full_causes", "full_causes_no_searches", "full_answers_cause_sites"]
    full += [f"full_answers_cause_sites{end}" for end in ("_more", "_soft0.03", "_soft0.3")]
    layout = ["base", "sites_answers", "no_sites", "no_limit", "no_inhibit", "no_below", "rate"]
    layout += ["cost", "steps", "no_again", "plain", "no_few", "no_random", "no_searches"]
    layout = [f"layout_{name}" for name in layout]
    layout.insert(2, "small_teacher")
    large = [f"full_layout_{name}" for name in ("base", "no_limit", "no_below", "plain")]
    before = [*digits, *small, *sweep, "small_answers_cause_sites_soft1", *full]
    assert names == [*before, *layout, *large]
    logs = {name: table.lines_of(FOLDER / "logs" / f"{name}.log") for name in names}

    def words(path):
        return path.read_text().splitlines()[0].split()

    def options(path):
        # The keys of the command of a log. The scripts take the last value of a key.
        command = words(path)
        return dict(word.split("=", 1) for word in command[command.index("rate.py") + 1 :])

    def by_number(lines, numbers, name, seeds=(0, 1, 2)):
        # Each training of each seed is there one time, and no other line.
        found = {(line["seed"], line["training"]): line for line in lines}
        wanted = {(seed, number) for seed in seeds for number in numbers}
        assert len(lines) == len(found) and found.keys() == wanted, name
        return found

    for what, *cells, name in rows:
        count = table.counts(logs[name])
        assert tuple(cells) == table.cells(count), name
        assert count["trainings"] == (12 if name.startswith("full_") else 18), name
        command = words(FOLDER / "logs" / f"{name}.log")
        seeds = [int(seed) for seed in options(FOLDER / "logs" / f"{name}.log")["seeds"].split(",")]
        by_number(logs[name], range(count["trainings"] // 3), name, seeds)
        keys = set(re.findall(r"`(\w[\w.]*=[\w.+-]+)`", what))
        assert keys <= set(command), name
        assert ("CUDA_VISIBLE_DEVICES=" in command) == name.startswith("layout_"), name
        assert ("size=full" in command) == name.startswith("full_"), name
        # What the line says of the run, against the keys of the command.
        keys = dict(item.split("=", 1) for item in command if "=" in item and "/" not in item)
        teacher = name.startswith("layout_") or name in ["small_teacher", *large]
        causes = what.startswith("the causes of the answers")
        labels = "teacher" if teacher else "causes" if causes else "answers"
        assert keys.get("labels", "answers") == labels, name
        assert (keys.get("chain.sites") == "digits") == (name in digits), name
        from_answers = name in [*small, *sweep, sweep[2] + "_soft1", *full, layout[1]]
        assert (keys.get("sites_from") == "answers") == from_answers, name
        seeds = re.search(r"the seeds ([\d, and]+)", what)
        seeds = ",".join(re.findall(r"\d+", seeds[1])) if seeds else "0,1,2"
        assert keys["seeds"] == seeds, name
        stated = re.search(r"(?:weight |^)(\d[\d.]*)(?:[ :|]|$)", what)
        weight = float(stated[1]) if stated else 0.0 if "no soft example" in what else 0.1
        assert ("no soft example" in what) == (weight == 0) or labels != "answers", name
        assert labels != "answers" or float(keys.get("soft", "0.1")) == weight, name
        if name.startswith("layout_") or name in large:
            # A line of the layout names each key that its run changes. The run with one
            # site also names each other setting of the chain of the module.
            changed = {f"{key}={value}" for key, value in keys.items()}
            changed -= {"labels=teacher", "seeds=0,1,2", "PYTHONPATH=../../src"}
            changed -= {"CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=4", "MKL_NUM_THREADS=4"}
            if name in large:
                assert {"size=full", "trainings=4"} <= changed, name
                changed -= {"size=full", "trainings=4"}
            if name == "layout_no_sites":
                own = dict(chains["conflict"].options) | {
                    "chain.cost": chains["conflict"].cost,
                    "chain.steps": chains["conflict"].steps,
                }
                given = {key: rate.value_of(value) for key, value in keys.items() if key in own}
                assert given == own, name
                changed -= {f"{key}={keys[key]}" for key in own}
            assert changed == set(re.findall(r"`(\w[\w.]*=[\w.+-]+)`", what)), name
        if what.endswith(("| yes", "| no")):
            assert (keys.get("searches") == "0") == what.endswith("| no"), name
        else:
            assert "searches" not in keys, name
    # The earlier runs of `experiments/shared_weights` that the text of the layout names
    # have the first trainings of runs here. On the graphics card, each of them has the
    # same result in both. The text has the count of an earlier log beside its name.
    plain = " ".join(text.split())
    # The run on the graphics card has the command of the run on the processor, with 2
    # trainings for a seed.
    card = FOLDER / "logs" / "layout_no_below_card.log"
    threads = ["CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=4", "MKL_NUM_THREADS=4"]
    slow = words(FOLDER / "logs" / "layout_no_below.log")
    assert words(card) == [word for word in slow if word not in threads] + ["trainings=2"]
    assert [word for word in slow if word in threads] == threads
    pairs = [
        ("rate_conflict_causes_full", "full_layout_base", "12 of 12", 4),
        ("rate_conflict_causes_full_not_below", "full_layout_no_below", "4 of 6", 2),
        ("rate_conflict_causes_small_not_below", "layout_no_below_card", "5 of 6", 2),
    ]
    for name, mine, share, count in pairs:
        path = FOLDER.parent / "shared_weights" / "logs" / f"{name}.log"
        first = by_number(table.lines_of(path), range(count), name)
        mine = FOLDER / "logs" / f"{mine}.log"
        ours = by_number(table.lines_of(mine), range(2 if mine == card else 4), name)
        assert f"{sum(line['solved'] for line in first.values())} of {len(first)}" == share, name
        assert f"(`logs/{name}.log` there, {share})" in plain, name
        for key, line in first.items():
            result = line["solved"], table.where(line)
            assert result == (ours[key]["solved"], table.where(ours[key])), (name, key)
        # The two scripts get the same keys, apart from the number of trainings. The other
        # script needs the name of the chain, and it has the targets of the teacher only.
        theirs, here = options(path), options(mine)
        assert theirs.pop("chain") == "conflict" and here.pop("labels") == "teacher", name
        assert int(theirs.pop("trainings")) == count, name
        assert int(here.pop("trainings")) == (2 if mine == card else 4), name
        assert theirs == here, name
    # The 6 more trainings at 81 cells, and the 6 trainings of the small model on the
    # processor with the seeds of the run on the graphics card.
    more = by_number(logs["full_layout_no_below"], range(4), "more")
    more = [line["solved"] for (_, number), line in more.items() if number >= 2]
    assert (sum(more), len(more)) == (4, 6)
    assert "adds 6 trainings to that run, and 4 of these 6 solved the chain" in plain
    slow = by_number(logs["layout_no_below"], range(6), "slow")
    slow = [line["solved"] for (_, number), line in slow.items() if number < 2]
    assert (sum(slow), len(slow)) == (2, 6)
    assert "2 of the 6 trainings with these seeds solved the chain" in plain
    # No solved training gave an alarm, and each one has a conflict in each dead end of
    # the puzzles of the check.
    for name, lines in logs.items():
        for line in lines:
            if line["solved"]:
                assert line["teacher"]["alarms"] == line["fresh"]["alarms"] == 0, name
                assert line["fresh"]["ends_missed"] == 0, name


def cause_lines(cells, found):
    """Return the lines of the table of the README for the lines of a log of `causes.py`:
    one for each number of answers, and one for the numbers in a row with the same result."""
    by = {}
    for row in found:
        by.setdefault(row["answers"], []).append(row)
    lines = []
    for count, rows in by.items():
        others = [
            f"{row['causes']:,} sets" if "causes" in row else "a candidate in no answer"
            for row in rows
            if not row.get("known")
        ]
        others = others[:1] if len(set(others)) == 1 else others
        result = (f"{len(rows) - sum(not row.get('known') for row in rows)} of {len(rows)}",)
        result += (", ".join(others),)
        if lines and lines[-1][1] == result:
            lines[-1][0].append(count)
        else:
            lines.append(([count], result))
    texts = []
    for counts, (share, others) in lines:
        numbers = [f"{count:,}" for count in counts]
        numbers = " and ".join([", ".join(numbers[:-1]), numbers[-1]] if numbers[1:] else numbers)
        texts.append(f"| {cells} cells | {numbers} | {share} | {others} |")
    return texts


def test_the_other_logs_of_the_text():
    """The logs of the search for the causes, of the chain `writes`, of the runs of the model
    and of `look.py` have the numbers of the README."""
    text = (FOLDER / "README.md").read_text()

    def read(name, start="{"):
        lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
        return [json.loads(line[line.index("{") :]) for line in lines if line.startswith(start)]

    # The search for the causes: the table of the text has a line for each number of
    # answers, with the seeds that gave the causes of the teacher and what the others gave.
    # A result with other sets fails the check with other answers.
    flat = " ".join(text.split())
    misfits, apart = [], {}
    for cells, name, causes in ((16, "causes_small", 64), (81, "causes_full", 324)):
        found = read(name)
        for row in found:
            if "failed" in row:
                assert row["failed"].startswith("A candidate is in no answer")
            else:
                assert row["known"] == (row["fresh_misfits"] == 0) == (row["causes"] == causes)
                misfits += [] if row["known"] else [row["fresh_misfits"]]
        lines = cause_lines(cells, found)
        assert len(lines) == (4 if cells == 16 else 3) and all(line in text for line in lines)
        most = [row for row in found if row["answers"] == 2000]
        assert len(most) == 3 and all(row["known"] for row in most)
        # The answers of the check that the search got too: none at 81 cells, and each
        # one with 2,000 answers at 16 cells.
        same = {row["fresh_same"] for row in found}
        assert same == {0} if cells == 81 else {row["fresh_same"] for row in most} == {400}
        least = [row["fresh_same"] for row in found if row["answers"] == 10]
        if cells == 16:
            assert f"with 10 answers the search got {min(least)} to {max(least)} of the 400" in flat
        (apart[cells],) = {row["pairs_apart"] for row in most}
        (distinct,) = {row["distinct"] for row in most}
        assert f"are {distinct:,} different grids" in flat
        roles = read(name, "roles ")
        assert [row["seed"] for row in roles] == [0, 1, 2]
        assert all(set(row["differ"].values()) == {0} for row in roles)
        states = [row["states"] for row in roles]
        assert f"| {cells} cells | {min(states):,} to {max(states):,} | 0 for " in text
    assert "{:,}, {:,} and {:,} pairs of a set and an answer do not fit".format(*misfits) in flat
    assert f"{apart[16]:,} pairs of candidates are in no answer together at 16 cells" in flat
    assert f"and {apart[81]:,} at 81 cells" in flat

    # Puzzles with other rules: the sets of the search and their kinds.
    lines = (FOLDER / "logs" / "other_rules.log").read_text().splitlines()[1:]
    others = {line.split(": ", 1)[0]: json.loads(line.split(": ", 1)[1]) for line in lines}
    units = {"cell": 16, "column": 16, "row": 16}
    assert others == {
        "latin": {"answers": 576, "sets": 48} | units,
        "boxes": {"answers": 288, "sets": 64, "region": 16} | units,
        "jigsaw": {"answers": 96, "sets": 228, "region": 16, "other": 164} | units,
        "diagonals": {"answers": 48, "sets": 112, "region": 24, "other": 40} | units,
    }
    kinds = "16 cells, 16 rows, 16 columns"
    for line in (
        f"| none | 576 | 48 | {kinds} |",
        f"| the 4 boxes of Sudoku | 288 | 64 | {kinds}, 16 regions |",
        f"| 4 regions of another shape | 96 | 228 | {kinds}, 16 regions, 164 others |",
        f"| the 4 boxes and the 2 diagonals | 48 | 112 | {kinds}, 24 regions, 40 others |",
    ):
        assert line in text

    # The chain `writes`: each seed is solved, and the table has the numbers of the lines.
    form = r"^\| (\d+) cells \| (\d) \| (\d+) \| 0 of ([\d,]+) \| 0 of ([\d,]+) \| ([\d,]+) \|$"
    rows = [
        tuple(int(cell.replace(",", "")) for cell in row) for row in re.findall(form, text, re.M)
    ]
    lines = [(16, line) for line in read("small_writes")]
    lines += [(81, line) for line in read("full_writes")]
    assert len(rows) == len(lines) == 6
    for row, (cells, line) in zip(rows, lines, strict=True):
        assert line["solved"] and line["wrong_examples"] == line["test_wrong_examples"] == 0
        assert line["causes"]["known"] and line["tried"][-1] == {
            "seed": line["seed"] + 1000 * (len(line["tried"]) - 1),
            "fits": True,
            "wrong": 0,
        }
        (in_use,) = line["in_use"].values()
        assert row == (
            *(cells, line["seed"], len(line["tried"])),
            *(line["examples"], line["test_examples"], in_use),
        )
        assert line["joined"] == f"seed{line['seed']}_training0.npz"

    # The runs of the model: each run of each file ends as the run of the hand-written model.
    files = {"full_causes": 12, "full_causes_no_searches": 12, "full_answers_cause_sites": 9}
    both = {"small_rules": 3, "full_rules": 3, "full_rules_no_searches": 3}
    for name, count in (files | both).items():
        runs = read(f"run_{name}")
        assert len(runs) == count, name
        names = [run["file"] for run in runs]
        assert name not in both or names == [f"seed{n}.npz" for n in range(3)]
        for run in runs:
            assert run["puzzles"] == 1000, name
            assert run["stopped"] == run["right"] == run["same_answer"] == run["same_run"] == 1000
            if name.startswith("full_"):
                assert (run["guesses"], run["backs"]) == (58.15, 55.38)
    assert "58.15 guesses" in text and "55.38" in text
    # The tables of `conflict` in the files with both chains: those of the first training
    # of the seed, of the run with the targets of the causes. One run of the model has
    # those of the run with no state of a search in their place.
    def command(name):
        return (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0].split()

    assert "join=tables/small_causes" in command("small_writes")
    assert "join=tables/full_causes" in command("full_writes")
    assert "join=tables/full_causes_no_searches" in command("run_full_rules_no_searches")
    assert not any(key.startswith("join=") for key in command("run_full_rules"))
    joined = [run["joined"] for run in read("run_full_rules_no_searches")]
    assert joined == [f"seed{n}_training0.npz" for n in range(3)]

    # `look.py`: the causes that the inner neurons of the saved trainings read.
    def kinds(name):
        lines = (FOLDER / "logs" / f"look_{name}.log").read_text().splitlines()
        return sorted(line for line in lines if " files: " in line)

    four = '{"box": %d, "cell": %d, "column": %d, "row": %d}'
    for name, count in files.items():
        assert kinds(name) == [f"{count} files: {four % (81, 81, 81, 81)}"]
    for name in ("small_causes", "small_answers_cause_sites"):
        assert kinds(name) == [f"18 files: {four % (16, 16, 16, 16)}"]
    assert kinds("small_soft0.1") == [
        '1 files: {"box": 4, "column": 16, "row": 12}',
        '1 files: {"column": 12, "other": 4, "row": 16}',
        '15 files: {"column": 16, "row": 16}',
    ]


def test_the_search_finds_the_rules_that_the_answers_have(scripts):
    """`other_rules.py`: with the answers of grids that have no rule of a box, the search for
    the causes returns no box. With regions of another shape, it returns these regions."""
    other = scripts["other_rules"]
    latin = other.grids_of(())
    assert latin.shape == (576, 16) and len({bytes(grid) for grid in latin}) == 576
    for grid in latin[::40].reshape(-1, 4, 4):
        assert (np.sort(grid, axis=0) == np.arange(1, 5)[:, None]).all()
        assert (np.sort(grid, axis=1) == np.arange(1, 5)).all()
    assert len(other.grids_of(other.BOXES)) == 288
    assert other.count(()) == {"answers": 576, "sets": 48, "cell": 16, "column": 16, "row": 16}
    jigsaw = other.PUZZLES["jigsaw"]
    assert sorted(cell for region in jigsaw for cell in region) == list(range(16))
    # The regions of the four puzzles of the table of the README.
    assert list(other.PUZZLES) == ["latin", "boxes", "jigsaw", "diagonals"]
    squares = [(row, column) for row in (0, 2) for column in (0, 2)]
    assert other.BOXES == tuple(
        tuple(4 * (row + down) + column + right for down in (0, 1) for right in (0, 1))
        for row, column in squares
    )
    assert other.PUZZLES["latin"] == () and other.PUZZLES["boxes"] == other.BOXES
    assert len(other.BOXES) == len(jigsaw) == 4 and set(jigsaw) != set(other.BOXES)
    assert other.PUZZLES["diagonals"] == (*other.BOXES, (0, 5, 10, 15), (3, 6, 9, 12))
    fact = other.count(jigsaw)
    assert (fact["answers"], fact["region"], fact["row"]) == (96, 16, 16)
    # The kinds: a cell, a row, a column, a region of the list, and each other set.
    assert other.kind_of([4, 5, 6, 7], ()) == "cell" and other.kind_of([0, 4, 8, 12], ()) == "row"
    assert other.kind_of([1, 17, 33, 49], ()) == "column"
    box = [cell * 4 + 2 for cell in other.BOXES[0]]
    assert other.kind_of(box, other.BOXES) == "region" and other.kind_of(box, ()) == "other"
    assert other.kind_of([0, 4, 8], ()) == other.kind_of([0, 5, 8, 12], ()) == "other"


def test_the_logs_of_the_script_of_the_module():
    """The logs of `module.py`, and the facts of the run of the module with `--answers`, have
    the numbers of part 6 of the README: for each seed, the first training solves each of
    the two chains, and no example of the teacher is wrong."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    chains = ("writes", "conflict")
    in_use = {("writes", 16): 192, ("conflict", 16): 64, ("writes", 81): 2187}
    in_use |= {("conflict", 81): 324}
    full = {name: value for name, value in inner.TRAINING.items() if name != "seed"}
    teacher, tests = {16: [], 81: []}, {16: [], 81: []}
    for cells, name, keys, numbers, seeds in (
        (16, "module_small", "seeds=0,1,2,3,4,5", inner.SMALL_TRAINING, range(6)),
        (81, "module_full", "size=full seeds=1,2", full, (1, 2)),
    ):
        first, second, *lines, last = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
        assert first == f"$ PYTHONPATH=../../src python module.py {keys}"
        size = "small" if cells == 16 else "full"
        assert second.startswith(f"{size} size, {numbers}, trainings=1, (Chain(name='writes', ")
        assert second.count("source='answers'") == 2 and "source='teacher'" not in second
        count = {"seeds": len(seeds), "solved": len(seeds), "same": len(seeds)}
        assert json.loads(last.removeprefix("totals ")) == {chain: count for chain in chains}
        lines = [json.loads(line) for line in lines]
        assert [(line["seed"], line["chain"]) for line in lines] == [
            (seed, chain) for seed in seeds for chain in chains
        ]
        examples = numbers["random"] + numbers["few"]
        for line in lines:
            assert line["solved"] and "failed" not in line
            assert line["tried"] == [{"seed": line["seed"], "fits": True, "wrong": 0}]
            assert (line["examples"], line["test_examples"]) == (examples, examples // 5)
            assert line["wrong_examples"] == line["test_wrong_examples"] == 0
            assert list(line["in_use"].values()) == [in_use[line["chain"], cells]]
            # The search found the causes of the teacher, and each answer of the puzzles
            # of the test has exactly one candidate of each cause.
            told = line["answers"]
            assert told["known"] and told["causes"] == (64 if cells == 16 else 324)
            assert (told["answers"], told["states"]) == (numbers["searches"], examples)
            assert told["check"] == {"answers": 400, "misfits": 0, "states": examples // 5}
            # The check with the teacher.
            check = line["teacher"]
            assert check["same"] and check["wrong_examples"] == check["test_wrong_examples"] == 0
            assert check["examples"] > examples and check["test_examples"] > examples // 5
            teacher[cells].append(check["examples"])
            tests[cells].append(check["test_examples"])
    # The seed 0 at 81 cells is the run of the module: the same numbers, and the seed 0.
    run = json.loads((REPO_DIR / inner.ANSWERS_TRAINING_FILE).read_text())
    assert run["options"] == inner.TRAINING | {"chains": run["options"]["chains"]}
    assert inner.TRAINING["seed"] == 0
    facts = [fact for fact in run["weights"]["sudoku-3"]["chains"] if fact["chain"] in chains]
    assert [fact["chain"] for fact in facts] == list(chains)
    assert all(fact["source"] == "answers" for fact in facts)
    for fact in facts:
        assert fact["exact"] and fact["tried"] == [{"seed": 0, "fits": True, "wrong": 0}]
        assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
        assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
        assert fact["answers"]["known"] and fact["answers"]["check"]["misfits"] == 0
        teacher[81].append(fact["teacher_examples"])
        tests[81].append(fact["teacher_test_examples"])
        # The chain `conflict` also trains with the states of one cause alone.
        assert fact.get("made") == (3240 if fact["chain"] == "conflict" else None)
    for line in (
        "| 16 cells | `writes` | 6 | 6 | 6 |",
        "| 16 cells | `conflict` | 6 | 6 | 6 |",
        "| 81 cells | `writes` | 3 | 3 | 3 |",
        "| 81 cells | `conflict` | 3 | 3 | 3 |",
    ):
        assert line in text
    assert "In each of these 18 trainings, the search found the causes of the teacher" in flat
    assert "300,000 examples of its own at 16 cells and 900,000 at 81" in flat
    counts = (min(teacher[16]), max(teacher[16]), min(teacher[81]), max(teacher[81]))
    words = "They are {:,} to {:,} examples at 16 cells and {:,} to {:,} at 81 cells"
    assert words.format(*counts) in flat
    counts = (min(tests[16]), max(tests[16]), min(tests[81]), max(tests[81]))
    words = "The test of the teacher has {:,} to {:,} examples at 16 cells and {:,} to {:,} at 81."
    assert words.format(*counts) in flat
    assert "320 states at 16 cells and 3,240 at 81, with targets of the causes" in flat
    made = [
        len(bdh_answers.alone_states(bdh_answers.known_causes(order), order**6)[0])
        for order in (2, 3)
    ]
    assert made == [320, 3240]
    words = "100,000 of the examples of the teacher at 16 cells and 600,000 at 81 are states of"
    assert f"{words} the training, and the 20,000 and 120,000 of its test are those of" in flat
    # The puzzles of a test at 16 cells are made with another seed than those of its
    # training: some come again, and each answer is among the grids of the training.
    again, grids = 0, set()
    for seed in range(6):
        quiz, known = bdh_answers.puzzles_of(2, inner.SMALL_TRAINING["searches"], seed)
        fresh, their = bdh_answers.puzzles_of(2, 400, seed, fresh=True)
        again += len({tuple(line) for line in fresh} & {tuple(line) for line in quiz})
        known = {tuple(line) for line in known}
        assert all(tuple(line) in known for line in their)
        grids.add(len(known))
    assert (again, grids) == (3, {96})
    assert "3 of the 2,400 puzzles of a test are puzzles of its training too" in flat
    assert "each answer of a test is among the 96 grids of its training" in flat
    assert "200,000 and 100,000 in the small model, and 300,000 and 600,000 at 81 cells" in flat
    assert (inner.SMALL_TRAINING["random"], inner.SMALL_TRAINING["few"]) == (200_000, 100_000)
    assert (inner.TRAINING["random"], inner.TRAINING["few"]) == (300_000, 600_000)


def test_the_script_counts_the_states_of_a_check_that_the_training_had(
    scripts, monkeypatch, capsys
):
    """`repeats.py`: for a seed, the states of the test of a chain and those of the teacher
    that are states of the training from answers too. A count by hand, with the rows of the
    tables as they are, gives the same numbers."""
    repeats, size = scripts["repeats"], inner.SMALL_SIZES
    numbers = {"searches": 200, "random": 300, "few": 100}
    line = repeats.repeats(size, seed=3, **numbers)

    def rows(roles, names, begin=0, end=None):
        tables = [np.asarray(roles[name][begin:end]) for name in names]
        flat = np.concatenate([table.reshape(len(table), -1) > 0 for table in tables], axis=1)
        return [tuple(row) for row in flat.tolist()]

    roles, causes, _ = inner.answer_states(size, 200, 300, 100, 3)
    fresh, _, _ = inner.answer_states(size, 40, 60, 20, 3, causes=causes)
    alone, _ = bdh_answers.alone_states(causes, 64)
    whole = ("cand", "recall", "decide")
    had = {"candidates": set(rows(roles, ("cand",))) | set(rows({"cand": alone}, ("cand",)))}
    had["whole"] = set(rows(roles, whole))

    def count(some, begin, end):
        both = (("candidates", ("cand",)), ("whole", whole))
        counts = {
            label: sum(row in had[label] for row in rows(some, names, begin, end))
            for label, names in both
        }
        return {"states": end - begin} | counts

    assert line["seed"] == 3 and line["misfits"] == 0
    assert line["training"] == {
        "states": 400,
        "candidates": len(set(rows(roles, ("cand",)))),
        "whole": len(had["whole"]),
        "alive": sum(all(row) for row in rows(roles, ("cand",))),
        "alone": 320,
    }
    assert line["test"] == {"random": count(fresh, 0, 60), "few": count(fresh, 60, 80)}
    # A state comes again here: the count is no count of nothing.
    assert line["test"]["few"]["candidates"] > 0 and line["training"]["candidates"] < 400
    for label, own, given in (
        ("teacher", roles, (200, 300, 100, 3)),
        ("teacher_test", fresh, (40, 60, 20, 8)),
    ):
        taught = inner.states_of("sudoku", size, *given)
        other = len(taught["cand"]) - given[2]
        part = count(taught, 0, other)
        part["alive"] = sum(all(row) for row in rows(taught, ("cand",), 0, other))
        assert line[label] == {"few": given[2], "few_same": True, "other": part}
        # The states with few candidates of the teacher are those of the chain.
        assert rows(taught, whole, other) == rows(own, whole, len(own["cand"]) - given[2])
        assert other > 200 and part["alive"] > 0
    # Each search of the teacher starts with each candidate alive: such a state is one of
    # the training only if a random state of the training has each candidate alive.
    alive = line["training"]["alive"] > 0
    assert (line["teacher"]["other"]["candidates"] >= line["teacher"]["other"]["alive"]) == alive
    # A seed whose chains have no training has no counts: too few answers for the search,
    # an answer of the puzzles of the test that does not fit a cause, or causes that are
    # not those of the rules.
    few = repeats.repeats(size, seed=3, searches=3, random=5, few=5)
    text = "A candidate is in no answer: the search needs more answers."
    assert few == {"seed": 3, "failed": text}
    real = inner._answer_lesson
    wrong = [[0, 1, 2, 4], *bdh_answers.known_causes(2)[1:]]
    search = bdh_answers.causes
    monkeypatch.setattr(
        bdh_answers, "causes", lambda grids, order: (wrong, search(grids, order)[1])
    )
    line = repeats.repeats(size, seed=3, **numbers)
    assert set(line) == {"seed", "failed"}
    assert " do not fit: the search for the causes" in line["failed"]
    monkeypatch.undo()

    def unknown(*given, **named):
        mine = real(*given, **named)
        return mine | {"facts": mine["facts"] | {"known": False}}

    monkeypatch.setattr(inner, "_answer_lesson", unknown)
    text = "The causes are not those of the rules of Sudoku: the search needs more answers."
    assert repeats.repeats(size, seed=3, **numbers) == {"seed": 3, "failed": text}
    monkeypatch.undo()
    line = repeats.repeats(size, seed=3, **numbers)
    # The script: a line for a seed, with the numbers of the module for the size.
    keys = [f"{name}={value}" for name, value in numbers.items()]
    monkeypatch.setattr(sys, "argv", ["repeats.py", "seeds=3", *keys])
    repeats.main()
    first, second = capsys.readouterr().out.splitlines()
    assert first == f"small size, {numbers}" and json.loads(second) == line
    calls = []
    monkeypatch.setattr(repeats, "repeats", lambda size, **named: calls.append((size, named)) or {})
    monkeypatch.setattr(sys, "argv", ["repeats.py", "size=full", "seeds=1,2"])
    repeats.main()
    assert capsys.readouterr().out.splitlines()[0].startswith("full size, {'searches': 2000, ")
    full = {name: inner.TRAINING[name] for name in ("searches", "random", "few")}
    assert calls == [(shared.Sizes(3, **shared.BASE), full | {"seed": seed}) for seed in (1, 2)]
    monkeypatch.undo()
    for keys, why in (
        (["seeds=1,1"], "A seed is there twice."),
        (["soft=1"], "no key `soft`"),
        (["random=4"], "`random` and `few` are 5 or more."),
        (["few=0"], "`random` and `few` are 5 or more."),
    ):
        monkeypatch.setattr(sys, "argv", ["repeats.py", *keys])
        with pytest.raises(SystemExit, match=why):
            repeats.main()


def test_the_logs_of_the_states_that_come_again():
    """The logs of `repeats.py` have the counts of part 6 of the README, and their states
    are those of the trainings of the logs of `module.py`: the teacher has as many."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    before = "$ CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=../../src"
    full = {name: inner.TRAINING[name] for name in ("searches", "random", "few")}
    # The examples of the teacher in the trainings: the logs of `module.py`, and for the
    # seed 0 at 81 cells the facts of the run of the module.
    taught = {}
    for cells, name in ((16, "module_small"), (81, "module_full")):
        for line in (FOLDER / "logs" / f"{name}.log").read_text().splitlines():
            if line.startswith("{"):
                line = json.loads(line)
                check = (line["teacher"]["examples"], line["teacher"]["test_examples"])
                assert taught.setdefault((cells, line["seed"]), check) == check
    run = json.loads((REPO_DIR / inner.ANSWERS_TRAINING_FILE).read_text())
    for fact in run["weights"]["sudoku-3"]["chains"]:
        if fact["source"] == "answers":
            check = (fact["teacher_examples"], fact["teacher_test_examples"])
            assert taught.setdefault((81, 0), check) == check

    def span(values):
        low, high = min(values), max(values)
        return f"{low:,}" if low == high else f"{low:,} to {high:,}"

    logs = {}
    for cells, name, keys, numbers, seeds in (
        (16, "repeats_small", "seeds=0,1,2,3,4,5", inner.SMALL_TRAINING, range(6)),
        (81, "repeats_full", "size=full seeds=0,1,2", full, range(3)),
    ):
        first, second, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
        assert first == f"{before} python repeats.py {keys}"
        size = "small" if cells == 16 else "full"
        numbers = {name: numbers[name] for name in ("searches", "random", "few")}
        assert second == f"{size} size, {numbers}"
        lines = logs[cells] = [json.loads(line) for line in lines]
        assert [line["seed"] for line in lines] == list(seeds)
        random, few = numbers["random"], numbers["few"]
        for line in lines:
            assert line["misfits"] == 0 and line["training"]["states"] == random + few
            assert line["training"]["alone"] == (320 if cells == 16 else 3240)
            assert line["training"]["alive"] > 0
            assert line["test"]["random"]["states"] == random // 5
            assert line["test"]["few"]["states"] == few // 5
            for label, count, place in (("teacher", few, 0), ("teacher_test", few // 5, 1)):
                check = line[label]
                assert check["few"] == count and check["few_same"] is True
                assert check["other"]["states"] + count == taught[cells, line["seed"]][place]
                # The state with each candidate alive is a state of each training.
                assert check["other"]["candidates"] >= check["other"]["alive"] > 0
                assert check["other"]["whole"] <= check["other"]["candidates"]
            for part in line["test"].values():
                assert part["whole"] <= part["candidates"] <= part["states"]
        for label, part in (
            ("The test of a chain: states made from other puzzles", ("test", "random")),
            ("The test of a chain: states with few candidates", ("test", "few")),
            ("The teacher: its other states", ("teacher", "other")),
            ("The test of the teacher: its other states", ("teacher_test", "other")),
        ):
            parts = [line[part[0]][part[1]] for line in lines]
            names = ("states", "candidates", "whole")
            cols = [span([one[name] for one in parts]) for name in names]
            assert f"| {cells} cells | {label} | {' | '.join(cols)} |" in text
        label = "The teacher: its states with few candidates"
        assert f"| {cells} cells | {label} | {few:,} | {few:,} | {few:,} |" in text
    # The sentences on the run of the module (the seed 0 at 81 cells), and on the small model.
    saved = logs[81][0]
    assert saved["seed"] == 0 == inner.TRAINING["seed"]
    part = saved["test"]["random"]
    words = f"{part['candidates']} of the 60,000 have the candidates of a state of the training,"
    assert f"{words} and {part['whole']} have its clues and its guess too." in flat
    assert part["whole"] <= part["candidates"] < 30
    part = saved["test"]["few"]
    words = f"{part['candidates']:,} of the 120,000 of the test of that run have the candidates"
    words += f" of a state of the training, and {part['whole']:,} have its clues and its guess too."
    assert words in flat
    other = saved["teacher"]["other"]
    words = f"{other['candidates']:,} of these {other['states']:,} states have the candidates"
    words += f" of a state of the training, and {other['alive']:,} of those have each candidate"
    words += " alive"
    assert words in flat
    new = round(other["states"] - other["candidates"], -3)
    words = f"the teacher checks the chain `conflict` in about {new:,} states that its training"
    words += f" did not have, and the chain `writes` in nearly each of the {other['states']:,}."
    assert words in flat and other["whole"] < 100
    assert f"{other['whole']} of the {other['states']:,} have its clues and its guess too." in flat
    tests = [
        line["test"]["random"]["candidates"] + line["test"]["few"]["candidates"]
        for line in logs[16]
    ]
    assert f"{span(tests)} of the 60,000 states of the test of a chain have the candidates" in flat
    assert all(0.28 < count / 60_000 < 0.33 for count in tests) and "about 3 of 10" in flat
    wholes = [line["test"]["random"]["whole"] + line["test"]["few"]["whole"] for line in logs[16]]
    assert f"{span(wholes)} have its clues and its guess too: about 2 of 10." in flat
    assert all(0.18 < count / 60_000 < 0.22 for count in wholes)


def test_the_table_script_reads_the_logs_of_its_script_only(scripts, monkeypatch, capsys):
    """`table.py` with no argument reads each log of the folder. A log of another script
    has no result of a training of `rate.py`: its lines are left out, also if they have
    the word `training`."""
    table = scripts["table"]
    logs = sorted((FOLDER / "logs").glob("*.log"))
    mine = [path for path in logs if " python rate.py " in path.read_text().splitlines()[0]]
    assert len(mine) > 10 and len(logs) - len(mine) > 10
    for path in logs:
        # A log with results is a log of `rate.py`. A log of `rate.py` can have none: a run
        # in which no training ran.
        lines = table.lines_of(path)
        assert not lines or path in mine, path.name
        assert all({"solved", "training", "stopped"} <= set(line) for line in lines)
    assert sum(bool(table.lines_of(path)) for path in mine) > 10
    for name in ("repeats_small", "repeats_full", "module_small", "module_full"):
        assert not table.lines_of(FOLDER / "logs" / f"{name}.log")
    assert '"training"' in (FOLDER / "logs" / "repeats_small.log").read_text()
    monkeypatch.setattr(sys, "argv", ["table.py"])
    table.main()
    out = capsys.readouterr().out.splitlines()
    told = [path.stem for path in mine if table.lines_of(path)]
    assert [line.split(":")[0] for line in out] == told


# A known hard puzzle of 81 cells with one answer: the two rules of the search do not solve
# it, so each search of it makes guesses and takes guesses back.
HARD = "800000000003600000070090200050007000000045700000100030001000068008500010090000400"


def hard_puzzle():
    """Return the hard puzzle, its answer, and the numbers of the guesses of the normal
    search program and of those that it takes back."""
    clues = np.array([int(digit) for digit in HARD], dtype=np.uint8)
    assert bdh_answers.solutions(clues, 3) == 1
    answer, pushes, pops = program.search(clues, 3)
    return clues, answer, pushes, pops


def test_the_plain_search_of_the_guess_makes_the_guesses_of_the_program(scripts, monkeypatch):
    """`guess.py`: with the rule of the teacher, the plain search with the causes makes the
    guesses of the normal search program, and it takes the same guesses back."""
    guess = scripts["guess"]
    clues, answer, pushes, pops = hard_puzzle()
    rules = guess.rules_of(bdh_answers.known_causes(3), 3)
    mine, theirs = [], []
    facts, kept = guess.search(clues, answer, rules, "teacher", events=mine)
    assert program.search(clues, 3, theirs)[1:] == (pushes, pops) and mine == theirs
    assert (facts["guesses"], facts["backs"]) == (pushes, pops) and pops > 10
    assert facts["solved"] == 1 and facts["stopped"] == 0 and kept == []
    # The search keeps its right guesses only, and a right guess is one in a state that
    # fits the answer.
    assert facts["guesses"] - facts["backs"] == facts["right"] <= facts["fits"] < pushes
    # With a limit of the guesses, the search stops.
    few, _ = guess.search(clues, answer, rules, "teacher", limit=3)
    assert (few["guesses"], few["stopped"], few["solved"]) == (3, 1, 0)
    # Made-up puzzles with more than one answer, of 16 and of 81 cells.
    for order, count, shares in ((2, 40, (0.1, 0.3)), (3, 4, (0.26, 0.32))):
        rules = guess.rules_of(bdh_answers.known_causes(order), order)
        puzzles, grids = trained.sudoku_puzzles(count, order, 3, *shares)
        guesses = 0
        for clues, answer in zip(puzzles, grids, strict=True):
            mine, theirs = [], []
            facts, _ = guess.search(clues, answer, rules, "teacher", events=mine)
            solution, pushes, pops = program.search(clues, order, theirs)
            assert mine == theirs and (facts["guesses"], facts["backs"]) == (pushes, pops)
            assert facts["solved"] == int((solution == answer).all())
            guesses += pushes
        assert guesses > count
    # Each rule of the guess finds the answer of the hard puzzle. A rule with a table has a
    # table with one row here.
    clues, answer, pushes, pops = hard_puzzle()
    rules = guess.rules_of(bdh_answers.known_causes(3), 3)
    backs = {}
    for rule in guess.RULES:
        facts, _ = guess.search(clues, answer, rules, rule, table={(2, 2, 2, 2): 0.5})
        assert facts["solved"] == 1 and facts["guesses"] - facts["backs"] == facts["right"]
        backs[rule] = facts["backs"]
    assert backs["teacher"] == pops and len(set(backs.values())) > 3
    # The search tells a rule if the state fits the answer, in each state of a guess.
    hot = bdh_answers.one_hot(answer[None], 9).reshape(-1)
    told, choose = [], guess.choose

    def watched(rule, flat, rules, table=None, fits=False):
        told.append((fits, bool(flat[hot].all())))
        return choose(rule, flat, rules, table, fits)

    monkeypatch.setattr(guess, "choose", watched)
    facts, _ = guess.search(clues, answer, rules, "answers_if_fits", table={(2, 2, 2, 2): 0.5})
    monkeypatch.setattr(guess, "choose", choose)
    assert len(told) == facts["guesses"] and all(fits is real for fits, real in told)
    assert 0 < sum(fits for fits, _ in told) == facts["fits"] < len(told)
    # So this rule makes other guesses than the two rules that it is made of.
    assert backs["answers"] != backs["answers_if_fits"] != backs["teacher"]


def test_the_rules_of_the_guess_of_the_plain_search(scripts):
    """`guess.py`: what the search knows from the causes, the features of a candidate, and
    the guess of each rule, with a count by hand."""
    guess = scripts["guess"]
    known = bdh_answers.known_causes(2)
    rules = guess.rules_of(known, 2, seed=4)
    assert rules.side == 4 and rules.causes.shape == (64, 4)
    # The causes of the cells come first.
    cells = [[cell * 4 + digit for digit in range(4)] for cell in range(16)]
    assert rules.causes[:16].tolist() == cells
    assert sorted(rules.causes.tolist()) == sorted(known)
    for candidate in range(64):
        assert all(candidate in rules.causes[cause] for cause in rules.of[candidate])
    assert (rules.of[:, 0] == np.arange(64) // 4).all() and (rules.of[:, 1:] >= 16).all()
    # Two candidates share a cause: they are in one cell, or they are one digit in two cells
    # of a row, a column or a box.
    _, _, peer = trained._sudoku_tables(2)
    cell, digit = np.divmod(np.arange(64), 4)
    same = (cell[:, None] == cell) | ((digit[:, None] == digit) & (peer[cell][:, cell] > 0))
    assert (rules.near == (same & ~np.eye(64, dtype=bool))).all()
    assert rules.orders["teacher"].tolist() == list(range(16))
    by_column = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    assert rules.orders["column"].tolist() == by_column
    shuffled = rules.orders["shuffled"].tolist()
    assert sorted(shuffled) == list(range(16)) and shuffled != list(range(16))
    assert guess.rules_of(known, 2, seed=5).orders["shuffled"].tolist() != shuffled
    with pytest.raises(ValueError, match="another number of candidates"):
        guess.rules_of([[0, 1, 2], *known[1:]], 2)
    with pytest.raises(ValueError, match="not in the cause of a cell and in 3 other causes"):
        guess.rules_of(known[:-1], 2)
    # The features: the numbers of the candidates of the four causes, that of the cell first.
    flat = np.ones(64, dtype=bool)
    assert (guess.features(flat, rules) == 4).all() and guess.can_be(flat, rules).all()
    flat[2:4] = False  # The cell 0 has the digits 1 and 2.
    mine = guess.features(flat, rules)
    assert mine[0].tolist() == [2, 4, 4, 4]
    # The digit 3 of the cell 1: its row and its box have 3 places for it, its column 4.
    assert mine[1 * 4 + 2].tolist() == [4, 3, 3, 4]
    flat[5:8] = False  # The cell 1 has the digit 1 only: it is no cell for a guess.
    can = guess.can_be(flat, rules)
    assert can.sum() == flat.sum() - 1 == 58 and not can[4] and flat[4]

    def by_hand(rule, alive, table, fits):
        """Return the guess of a rule, with loops."""
        flat = alive.reshape(-1)
        counts = alive.sum(axis=1)
        if rule == "answers_if_fits":
            rule = "answers" if fits else "teacher"
        if rule in ("teacher", "column", "shuffled", "answers_digit"):
            order = rules.orders.get(rule, rules.orders["teacher"]).tolist()
            pairs = [cell for cell in order if counts[cell] == 2]
            cell = pairs[0] if pairs else next(cell for cell in order if counts[cell] > 1)
            digits = np.flatnonzero(alive[cell]).tolist()
            if rule != "answers_digit":
                return cell * 4 + digits[0]
            # The cell of the teacher, and its candidate with the largest share.
            mine = guess.features(flat, rules).tolist()
            score = [table.get(tuple(mine[cell * 4 + digit]), guess.MISSING) for digit in digits]
            return cell * 4 + digits[score.index(max(score))]
        if rule == "fewest":
            least = min(count for count in counts.tolist() if count > 1)
            cell = counts.tolist().index(least)
            return cell * 4 + int(np.flatnonzero(alive[cell])[0])
        sizes = [int(flat[cause].sum()) for cause in rules.causes]
        if rule == "cause":
            least = min(size for size in sizes if size > 1)
            cause = rules.causes[sizes.index(least)]
            return int(next(candidate for candidate in cause if flat[candidate]))
        can = [number for number in range(64) if flat[number] and counts[number // 4] > 1]
        if rule == "random":
            # The bits of the state give a number, and the number gives the candidate.
            bits = "".join("1" if bit else "0" for bit in flat.tolist())
            return can[zlib.crc32(int(bits, 2).to_bytes(8, "big")) % len(can)]
        if rule == "removes":
            least = {
                number: min(sizes[cause] for cause in rules.of[number] if sizes[cause] > 1)
                for number in can
            }
            can = [number for number in can if least[number] == min(least.values())]
            score = {number: int((rules.near[number] & flat).sum()) for number in can}
        else:
            sign = 1 if rule == "answers" else -1
            mine = guess.features(flat, rules).tolist()
            score = {number: table.get(tuple(mine[number])) for number in can}
            score = {n: guess.MISSING if v is None else sign * v for n, v in score.items()}
        return next(number for number in can if score[number] == max(score.values()))

    rng = np.random.default_rng(0)
    table = {(2, 2, 2, 2): 0.9, (2, 2, 2, 3): 0.5, (3, 2, 2, 3): 0.7, (2, 2, 3, 3): -0.4}
    table |= {(3, 2, 3, 3): 0.5, (2, 1, 2, 2): 0.1}
    differ, states, places = set(), 0, []
    for _ in range(400):
        alive = rng.random((16, 4)) < rng.uniform(0.3, 0.9)
        alive[np.arange(16), rng.integers(4, size=16)] = True
        if alive.sum(axis=1).max() < 2:
            continue
        states += 1
        flat = alive.reshape(-1)
        # The rule of the teacher is the guess of the rule function of the teacher.
        branch = trained.sudoku_roles(alive[None], order=2)["branch"][0]
        assert branch.sum() == 1
        assert guess.choose("teacher", flat, rules) == int(branch.argmax())
        mine = {}
        for rule in guess.RULES:
            for fits in (False, True):
                mine[rule, fits] = guess.choose(rule, flat, rules, table, fits)
                assert mine[rule, fits] == by_hand(rule, alive, table, fits)
                # A guess is a candidate of a cell with more than one.
                assert flat[mine[rule, fits]] and alive[mine[rule, fits] // 4].sum() > 1
        assert mine["answers_if_fits", True] == mine["answers", False]
        assert mine["answers_if_fits", False] == mine["teacher", False]
        # The rule `answers_digit` has the cell of the teacher, and a rule with a table of
        # costs takes the table that it gets.
        assert mine["answers_digit", True] // 4 == mine["teacher", True] // 4
        assert mine["cost_random", True] == mine["cost", True]
        can = np.flatnonzero(guess.can_be(flat, rules)).tolist()
        places.append(can.index(mine["random", True]) / max(1, len(can) - 1))
        differ |= {rule for rule in guess.RULES if mine[rule, True] != mine["teacher", True]}
    # Each other rule makes another guess than the teacher in some state.
    assert states > 300 and differ == set(guess.RULES) - {"teacher"}
    # The random candidate is anywhere among the candidates, with no place more often.
    assert 0.4 < np.mean(places) < 0.6 and min(places) == 0 and max(places) == 1
    assert 0.2 < np.mean(np.array(places) < 0.25) < 0.3
    with pytest.raises(ValueError, match="no rule `first`"):
        guess.choose("first", flat, rules)


def test_the_counts_and_the_costs_of_the_plain_search(scripts, monkeypatch):
    """`guess.py`: the states that a search keeps, the counter of the candidates of the
    states that fit the answer, and the cost of a first guess, each with a count by hand."""
    guess = scripts["guess"]
    clues, answer, pushes, _ = hard_puzzle()
    rules = guess.rules_of(bdh_answers.known_causes(3), 3)
    seen = collections.Counter()
    facts, kept = guess.search(clues, answer, rules, "teacher", keep=1.0, seen=seen)
    assert len(kept) == pushes == facts["guesses"]
    hot = bdh_answers.one_hot(answer[None], 9).reshape(-1)
    fits = [state for state in kept if state[hot].all()]
    assert len(fits) == facts["fits"] > 1
    # A state of a guess: nothing to take away, no conflict, and a cell with more than one.
    for state in kept[:20]:
        copy = state.copy()
        assert guess.propagate(copy, rules) and (copy == state).all()
        assert state.reshape(81, 9).sum(axis=1).max() > 1
    assert (kept[0] <= guess.first_state(clues, rules)).all()
    by_hand = collections.Counter()
    for state in fits:
        alive = state.reshape(81, 9)
        mine = guess.features(state, rules).tolist()
        for cell in np.flatnonzero(alive.sum(axis=1) > 1).tolist():
            digits = np.flatnonzero(alive[cell]).tolist()
            by_hand[len(digits), digits[0] == answer[cell] - 1] += 1
            for digit in digits:
                by_hand[tuple(mine[cell * 9 + digit]), digit == answer[cell] - 1] += 1
    assert seen == by_hand
    # A cell has one right candidate: 1 of n candidates of the cells with n is right.
    table, cell, about = guess.answer_table(seen)
    assert len(cell) > 2 and about["candidates"] == sum(v["candidates"] for v in cell.values())
    for count, counts in cell.items():
        assert counts["right"] == counts["cells"] >= counts["smallest"] >= 0
        assert counts["candidates"] == int(count) * counts["cells"]
    assert sum(counts["smallest"] for counts in cell.values()) > 0
    # A share of the states: the same ones for a seed, and others for another seed.
    some = guess.search(clues, answer, rules, "teacher", keep=0.3, seed=[0, 1])[1]
    again = guess.search(clues, answer, rules, "teacher", keep=0.3, seed=[0, 1])[1]
    other = guess.search(clues, answer, rules, "teacher", keep=0.3, seed=[0, 2])[1]
    assert 0 < len(some) < pushes and len(some) == len(again)
    assert all((one == two).all() for one, two in zip(some, again, strict=True))
    assert len(other) != len(some) or any((a != b).any() for a, b in zip(some, other))

    def walk(flat, first=None, later="teacher"):
        """Return the number of the guesses of the search of a state, and if it ends with
        an answer: a search that calls itself for each guess."""
        total = 0
        while flat.sum() > 81:
            choice = guess.choose(later, flat, rules) if first is None else first
            first = None
            total += 1
            below = flat.copy()
            below[choice // 9 * 9 : choice // 9 * 9 + 9] = False
            below[choice] = True
            if guess.propagate(below, rules):
                more, found = walk(below, None, later)
                total += more
                if found:
                    return total, True
            flat[choice] = False
            if not guess.propagate(flat, rules):
                return total, False
        return total, True

    # The cost of the guess of the teacher in the first state is the whole search.
    first = guess.choose("teacher", kept[0], rules)
    assert guess.cost_of(kept[0], first, rules) == pushes == walk(kept[0].copy())[0]
    assert guess.cost_of(kept[0], first, rules, limit=5) == 5
    state = kept[len(kept) // 2]
    costs = {}
    other = {}
    for candidate in np.flatnonzero(guess.can_be(state, rules))[::7].tolist():
        costs[candidate] = guess.cost_of(state, candidate, rules)
        assert costs[candidate] == walk(state.copy(), candidate)[0] >= 1
        # With the rule `random` for each later guess.
        other[candidate] = guess.cost_of(state, candidate, rules, "random")
        assert other[candidate] == walk(state.copy(), candidate, "random")[0] >= 1
    assert len(set(costs.values())) > 1 and other != costs
    # The costs of random first guesses: their features, and the logarithm of the cost
    # over the cost of the guess of the teacher.
    rows = guess.costs_of(state, rules, 5, seed=[0, 4, 1])
    assert rows == guess.costs_of(state, rules, 5, seed=[0, 4, 1]) and len(rows) == 5
    can = np.flatnonzero(guess.can_be(state, rules))
    drawn = np.random.default_rng([0, 4, 1]).permutation(can)[:5].tolist()
    base = guess.cost_of(state, guess.choose("teacher", state, rules), rules)
    mine = guess.features(state, rules).tolist()
    for (features, value), candidate in zip(rows, drawn, strict=True):
        assert features == tuple(mine[candidate])
        assert value == pytest.approx(np.log(guess.cost_of(state, candidate, rules) / base))
    assert len(guess.costs_of(state, rules, 1000, seed=0)) == len(can)
    # With another rule, this rule makes the later guesses and the guess of the comparison.
    rows = guess.costs_of(state, rules, 5, [0, 4, 1], "random")
    base = guess.cost_of(state, guess.choose("random", state, rules), rules, "random")
    for (features, value), candidate in zip(rows, drawn, strict=True):
        cost = guess.cost_of(state, candidate, rules, "random")
        assert features == tuple(mine[candidate]) and value == pytest.approx(np.log(cost / base))
    assert rows != guess.costs_of(state, rules, 5, [0, 4, 1])
    # Each later guess is that of the teacher, also where no cell has 2 candidates: the
    # first cell with more than one, and not the cell with the fewest.
    whole = np.ones(729, dtype=bool)
    assert guess.cost_of(whole, 0, rules) == walk(whole.copy(), 0)[0] > 20
    # The table of the costs: the mean of the values of the candidates with the same
    # features, for the features that enough candidates have.
    monkeypatch.setattr(guess, "LEAST", 3)
    monkeypatch.setattr(guess, "SHOWN", 4)
    states = kept[::8]
    table, about = guess.cost_table(None, rules, states, 6, seed=7)
    # The table of the rule `random`: other draws, and this rule in the searches.
    random_table, random_about = guess.cost_table(None, rules, states, 6, 7, "random")
    values = collections.defaultdict(list)
    for number, state in enumerate(states):
        for features, value in guess.costs_of(state, rules, 6, [7, 5, number], "random"):
            values[features].append(value)
    means = {mine: float(np.mean(some)) for mine, some in values.items() if len(some) >= 3}
    assert random_table == pytest.approx(means) and len(means) > 3 and random_table != table
    assert random_about["guesses"] == sum(len(some) for some in values.values())
    values, cells = collections.defaultdict(list), collections.defaultdict(list)
    for number, state in enumerate(states):
        for features, value in guess.costs_of(state, rules, 6, seed=[7, 4, number]):
            values[features].append(value)
            cells[str(features[0])].append(value)
    means = {mine: float(np.mean(some)) for mine, some in values.items() if len(some) >= 3}
    assert table == pytest.approx(means) and len(table) > 3
    assert len(table) < len(values) and len({round(value, 6) for value in table.values()}) > 3
    tried = sum(len(some) for some in values.values())
    assert (about["states"], about["guesses"], about["rows"]) == (len(states), tried, len(table))
    assert about["cell"] == {
        count: [round(float(np.mean(some)), 4), len(some)] for count, some in sorted(cells.items())
    }
    shown = sorted((value, mine) for mine, value in table.items() if len(values[mine]) >= 4)
    assert about["best"] == [
        [list(mine), round(value, 4), len(values[mine])] for value, mine in shown[:8]
    ]
    assert 1 < len(about["best"]) <= 8 and len(shown) < len(table)


def test_the_tables_and_the_lines_of_the_script_of_the_guess(scripts, monkeypatch, capsys):
    """`guess.py`: the two tables, the line of a seed, and the arguments of the script."""
    guess = scripts["guess"]
    seen = collections.Counter({((2, 2, 2, 2), True): 30, ((2, 2, 2, 2), False): 10})
    seen |= {((3, 2, 2, 2), True): 5, ((3, 2, 2, 2), False): 10, ((2, 2, 2, 3), True): 8}
    seen |= {((2, 2, 2, 3), False): 12, (2, True): 22, (2, False): 16, (3, False): 5}
    table, cell, about = guess.answer_table(seen)
    # A row needs 20 candidates.
    assert table == {(2, 2, 2, 2): 0.75, (2, 2, 2, 3): 0.4}
    assert cell == {
        "2": {"right": 38, "candidates": 60, "smallest": 22, "cells": 38},
        "3": {"right": 5, "candidates": 15, "smallest": 0, "cells": 5},
    }
    assert about == {"rows": 2, "candidates": 75, "best": []}
    numbers = {(2, 2, 2, 2): 40, (2, 2, 2, 3): 20}
    monkeypatch.setattr(guess, "SHOWN", 20)
    assert guess.best(table, numbers, largest=True) == [
        [[2, 2, 2, 2], 0.75, 40],
        [[2, 2, 2, 3], 0.4, 20],
    ]
    assert guess.best(table, numbers, largest=False)[0] == [[2, 2, 2, 3], 0.4, 20]
    monkeypatch.setattr(guess, "SHOWN", 21)
    assert guess.best(table, numbers, largest=True) == [[[2, 2, 2, 2], 0.75, 40]]
    monkeypatch.undo()

    # Puzzles of 16 cells with few clues need a guess. They have more than one answer.
    def made(order, count, seed, fresh=False):
        return trained.sudoku_puzzles(count, order, [seed, int(fresh)], 0.1, 0.3)

    monkeypatch.setattr(bdh_answers, "puzzles_of", made)
    monkeypatch.setattr(guess, "LEAST", 5)
    line = guess.measure(2, 200, 60, 6, seed=3)
    assert line == guess.measure(2, 200, 60, 6, seed=3, workers=2)
    assert list(line) == ["seed", "causes", "puzzles", "training", "cell", "answers", "costs"] + [
        "random",
        "costs_random",
        "check",
    ]
    assert (line["seed"], line["causes"], line["puzzles"]) == (3, 64, 200)
    assert list(line["check"]) == list(guess.RULES)
    rules = guess.rules_of(bdh_answers.known_causes(2), 2, 3)
    names = ("guesses", "backs", "fits", "right", "solved", "stopped")
    for label, fresh in (("training", False), ("check", True)):
        total, counted = collections.Counter(), collections.Counter()
        for clues, answer in zip(*made(2, 200, 3, fresh), strict=True):
            total.update(guess.search(clues, answer, rules, "teacher", seen=counted)[0])
        facts = line[label] if label == "training" else line[label]["teacher"]
        assert facts == {name: total[name] for name in names} and facts["guesses"] > 200
    by_answers, cell, about = guess.answer_table(counted)
    for facts in line["check"].values():
        assert facts["stopped"] == 0 and facts["backs"] < facts["guesses"]
    assert len({facts["guesses"] for facts in line["check"].values()}) > 3
    # The tables are those of the puzzles of the training.
    total, counted = collections.Counter(), collections.Counter()
    for clues, answer in zip(*made(2, 200, 3), strict=True):
        guess.search(clues, answer, rules, "teacher", seen=counted)
    by_answers, cell, about = guess.answer_table(counted)
    assert (line["cell"], line["answers"]) == (cell, about) and about["rows"] > 3
    costs = line["costs"]
    assert 20 < costs["states"] < 120 and costs["guesses"] <= 6 * costs["states"]
    assert costs["rows"] > 3 and sum(row[1] for row in costs["cell"].values()) == costs["guesses"]
    # A table of costs: from 60 states of the searches of the puzzles of the training with
    # its rule, with 6 first guesses at most in a state.
    training, check = made(2, 200, 3), made(2, 200, 3, True)
    tables = {"answers": by_answers, "answers_if_fits": by_answers, "answers_digit": by_answers}
    for name, later in (("cost", "teacher"), ("cost_random", "random")):
        facts = guess.run(None, rules, *training, later)[0]
        assert facts == (line["training"] if later == "teacher" else line["random"])
        kept = guess.run(None, rules, *training, later, keep=60 / facts["guesses"], seed=3)[1]
        tables[name], about = guess.cost_table(None, rules, kept, 6, 3, later)
        assert about == line["costs" if later == "teacher" else "costs_random"]
        assert about["states"] == len(kept) and about["rows"] > 3
    assert tables["cost"] != tables["cost_random"]
    # Each rule of the check has its table, and the puzzles of the check.
    for rule in guess.RULES:
        facts = guess.run(None, rules, *check, rule, tables.get(rule))[0]
        assert line["check"][rule] == facts
    # With the table of another rule, or with the puzzles of the training, the counts are
    # other ones.
    for rule, wrong in (("cost", "answers"), ("answers_if_fits", "cost"), ("cost_random", "cost")):
        facts = guess.run(None, rules, *check, rule, tables[wrong])[0]
        assert facts != line["check"][rule]
    assert guess.run(None, rules, *training, "cost", tables["cost"])[0] != line["check"]["cost"]
    assert len({str(line["check"][rule]) for rule in tables}) == len(tables)
    # Processes that do not start: the script stops, and it does not wait for ever.
    class Stuck:
        def __init__(self, *given):
            self.given = given

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def apply_async(self, function):
            return self

        def get(self, timeout):
            assert timeout == guess.START == 300 and self.given[0] == 2
            raise multiprocessing.TimeoutError

    asked, real = [], multiprocessing.get_context
    context = types.SimpleNamespace(Pool=Stuck)
    monkeypatch.setattr(multiprocessing, "get_context", lambda name: asked.append(name) or context)
    with pytest.raises(SystemExit, match="The processes did not start in 300 seconds."):
        guess.measure(2, 200, 60, 6, seed=3, workers=2)
    monkeypatch.setattr(multiprocessing, "get_context", real)
    assert asked == ["forkserver"]
    # A seed with too few answers, or with other causes than the rules of Sudoku.
    text = "A candidate is in no answer: the search needs more answers."
    assert guess.measure(2, 3, 60, 6, seed=3) == {"seed": 3, "failed": text}
    wrong = [[0, 1, 2, 4], *bdh_answers.known_causes(2)[1:]]
    monkeypatch.setattr(bdh_answers, "causes", lambda grids, order: (wrong, {}))
    text = "The causes are not those of the rules of Sudoku: the search needs more answers."
    assert guess.measure(2, 200, 60, 6, seed=3) == {"seed": 3, "failed": text}
    monkeypatch.undo()
    # The script: a line for a seed. The made-up puzzles of 16 cells need no guess.
    monkeypatch.setattr(sys, "argv", ["guess.py", "seeds=4", "puzzles=30", "workers=1"])
    guess.main()
    first, second = capsys.readouterr().out.splitlines()
    assert first == "small size, {'puzzles': 30, 'states': 500, 'tried': 24}"
    assert json.loads(second) == guess.measure(2, 30, 500, 24, seed=4)
    assert json.loads(second)["training"] == dict(zip(names, (0, 0, 0, 0, 30, 0), strict=True))
    calls = []
    monkeypatch.setattr(guess, "measure", lambda order, **named: calls.append((order, named)) or {})
    monkeypatch.setattr(sys, "argv", ["guess.py", "size=full", "seeds=1,2", "workers=7"])
    guess.main()
    assert capsys.readouterr().out.splitlines()[0] == (
        "full size, {'puzzles': 2000, 'states': 8000, 'tried': 24}"
    )
    numbers = {"puzzles": 2000, "states": 8000, "tried": 24, "workers": 7}
    assert calls == [(3, numbers | {"seed": seed}) for seed in (1, 2)]
    for keys, why in (
        (["seeds=1,1"], "A seed is there twice."),
        (["soft=1"], "no key `soft`"),
        (["tried=0"], "Each number is 1 or more."),
        (["workers=0"], "Each number is 1 or more."),
    ):
        monkeypatch.setattr(sys, "argv", ["guess.py", *keys])
        with pytest.raises(SystemExit, match=why):
            guess.main()


def test_the_script_of_the_two_classes_of_cells_of_a_guess(scripts, monkeypatch, capsys):
    """`classes.py`: the count of the cost of a first guess of a lesson of the module, and
    a plain search with each order of the two classes of cells. With a cell with 2
    candidates first, the search is the one of the normal search program."""
    classes, guess = scripts["classes"], scripts["guess"]
    assert classes.answers is bdh_answers and classes.LIMIT == 200_000

    def by_hand(clues, order, first):
        """A search with the functions of `guess.py` and a guess by hand: return the
        numbers of its guesses and of those that it took back."""
        side = order * order
        rules = guess.rules_of(bdh_answers.known_causes(order), order)
        flat = guess.first_state(clues, rules)
        stack, guesses, back, fine = [], 0, 0, guess.propagate(flat, rules)
        while True:
            if not fine:
                if not stack:
                    return guesses, back
                flat, taken = stack.pop()
                flat[taken] = False
                back += 1
            else:
                counts = flat.reshape(-1, side).sum(axis=1).tolist()
                if max(counts) == 1:
                    return guesses, back
                pairs = [cell for cell, count in enumerate(counts) if count == 2]
                mores = [cell for cell, count in enumerate(counts) if count > 2]
                cell = (pairs + mores if first == "pair" else mores + pairs)[0]
                taken = cell * side + int(np.flatnonzero(flat[cell * side : (cell + 1) * side])[0])
                guesses += 1
                stack.append((flat.copy(), taken))
                flat[cell * side : (cell + 1) * side] = False
                flat[taken] = True
            fine = guess.propagate(flat, rules)

    # The hard puzzle: each order by hand, and the order "pair" is the program.
    clues, _, pushes, pops = hard_puzzle()
    tables = bdh_answers.search_tables(bdh_answers.known_causes(3), 3)
    first = bdh_answers.clue_state(clues, 9)
    found = {name: classes.ordered_search(first, tables, 3, name) for name in ("pair", "more")}
    assert found["pair"] == (pushes, pops) == by_hand(clues, 3, "pair") and pops > 10
    assert found["more"] == by_hand(clues, 3, "more") != found["pair"]
    # With a limit of the guesses, the search stops.
    few = classes.ordered_search(first, tables, 3, "pair", limit=5)
    assert few[0] == 5 and few[1] <= 5 < pushes
    assert bdh_answers.clue_state(clues, 9).tolist() == first.tolist()
    # Made-up puzzles with more than one answer, of 16 and of 81 cells.
    for order, count, shares in ((2, 60, (0.1, 0.3)), (3, 4, (0.26, 0.32))):
        tables = bdh_answers.search_tables(bdh_answers.known_causes(order), order)
        puzzles, _ = trained.sudoku_puzzles(count, order, 3, *shares)
        totals = {"pair": [0, 0], "more": [0, 0]}
        for clues in puzzles:
            first = bdh_answers.clue_state(clues, order * order)
            for name in ("pair", "more"):
                mine = classes.ordered_search(first, tables, order, name)
                assert mine == by_hand(clues, order, name)
                totals[name] = [totals[name][0] + mine[0], totals[name][1] + mine[1]]
            _, pushes, pops = program.search(clues, order)
            assert classes.ordered_search(first, tables, order, "pair") == (pushes, pops)
        told = classes.searches(puzzles, tables, order)
        for name in ("pair", "more"):
            assert (told[name]["guesses"], told[name]["back"]) == tuple(totals[name])
            assert told[name]["stopped"] == 0 and 0 < told[name]["with_guess"] <= count
        assert totals["pair"][0] != totals["more"][0] > count / 2
        assert told["fewer"] == ("pair" if totals["pair"][0] < totals["more"][0] else "more")
    # The same number of guesses with both orders: no order has fewer.
    monkeypatch.setattr(classes, "ordered_search", lambda *given: (3, 1))
    assert classes.searches(puzzles[:2], tables, 3) == {
        "pair": {"guesses": 6, "back": 2, "with_guess": 2, "stopped": 0},
        "more": {"guesses": 6, "back": 2, "with_guess": 2, "stopped": 0},
        "fewer": None,
    }
    monkeypatch.undo()

    # The lines of the script: the two counts of a lesson of the module for the seed, and
    # the searches of puzzles with few clues that are made from the answers of the check.
    monkeypatch.setattr(sys, "argv", ["classes.py", "seeds=3,4", "puzzles=300"])
    classes.main()
    first, *lines = capsys.readouterr().out.splitlines()
    lines, told = lines[:-4], lines[-4:]
    assert first == f"small size, 300 puzzles, {bdh_answers.GUESS}"
    # Four lines: counters of the form of the training first, then those that count down.
    assert classes.LARGEST == (4, 12)
    forms = [(most, down) for down in (False, True) for most in classes.LARGEST]
    for line, (most, down) in zip(told, forms, strict=True):
        assert json.loads(line.removeprefix("settings ")) == classes.settings(4, most, down)
    lines = [json.loads(line) for line in lines]
    assert [line["seed"] for line in lines] == [3, 4] and all(line["known"] for line in lines)
    tables = bdh_answers.search_tables(bdh_answers.known_causes(2), 2)
    for line in lines:
        seed = line["seed"]
        lesson = inner._answer_lesson(SIZE, 300, 30, 10, seed, guess=True)
        cost = lesson["facts"]["guess"]
        assert line["first"] == cost["first"] == "more" == line["cost"]["first"]
        # The lesson also says how many states for the choice of a guess it has: none.
        assert line["cost"] | {"choice_states": 0} == {
            name: fact for name, fact in cost.items() if name != "check"
        }
        assert line["check"] | {"choice_states": 0} == cost["check"]
        assert line["check"]["few_clues"]
        _, grids = bdh_answers.puzzles_of(2, 60, seed, fresh=True)
        loose = bdh_answers.few_clues(grids, np.random.default_rng([seed, 17]), 0.1, 0.3)
        assert line["search"] == {"puzzles": 60, "few_clues": True} | classes.searches(
            loose, tables, 2
        )
        assert line["search"]["more"]["guesses"] < line["search"]["pair"]["guesses"]
        assert line["search"]["fewer"] == "more"
    monkeypatch.setattr(sys, "argv", ["classes.py", "state=1"])
    with pytest.raises(SystemExit, match="There is no key `state`"):
        classes.main()
    # Too few puzzles: no causes, or causes that are no rules for a plain search.
    capsys.readouterr()
    for keys, why in (
        (["puzzles=3"], "The seed 0 has no count: "),
        (["puzzles=12", "seeds=650"], "The seed 650 has no count: A cause has another number"),
    ):
        monkeypatch.setattr(sys, "argv", ["classes.py", *keys])
        with pytest.raises(SystemExit, match=why):
            classes.main()
        assert len(capsys.readouterr().out.splitlines()) == 1


def test_the_whole_numbers_of_the_blocks_of_the_guess_for_an_order(scripts, written):
    """`settings` of `classes.py`: the pairs of counters of a cell that have the two kinds of
    an order of the two classes, next to a count by hand and to the hand-written weights."""
    classes = scripts["classes"]

    def by_hand(side, most, down):
        """Each counter and each kind in a loop of its own: return for each order the set
        of the pairs of outputs of two counters that have both kinds."""
        counts, numbers = range(side + 1), range(-most, most + 1)
        counters = {
            tuple(max(weight * n + bias, 0) for n in counts)
            for weight in numbers
            for bias in numbers
            if down or weight >= 0
        }
        # A counter that is 0 for each cell is none.
        counters.discard((0,) * (side + 1))
        wanted = {"pair": [n == 2 for n in counts], "more": [n > 2 for n in counts]}
        found = {"pair": set(), "more": set()}
        for one, two in itertools.combinations(sorted(counters), 2):
            kinds = {
                tuple(max(a * first + b * second, 0) for first, second in zip(one, two))
                for a in numbers
                for b in numbers
            }
            for name, other in (("pair", "more"), ("more", "pair")):
                lead = tuple(int(value) for value in wanted[name])
                last = [
                    kind
                    for kind in kinds
                    if kind[0] == kind[1] == 0
                    and all(value == 1 for value, mine in zip(kind, wanted[other]) if mine)
                ]
                if lead in kinds and last:
                    found[name].add((one, two))
        return len(counters), found

    forms = ((4, 1, True), (4, 2, True), (4, 4, True), (4, 4, False), (9, 2, True))
    forms += ((9, 3, False), (9, 3, True))
    for side, most, down in forms:
        told = classes.settings(side, most, down)
        counters, found = by_hand(side, most, down)
        assert (told["most"], told["down"], told["counters"]) == (most, down, counters)
        assert {name: told[name] for name in ("pair", "more")} == {
            name: len(pairs) for name, pairs in found.items()
        }
        assert set(told["first"]) == {name for name, pairs in found.items() if pairs}
        assert set(told) == {"most", "down", "counters", "pair", "more", "first"}
        # The first pair of counters of an order, and its kinds: the outputs for each
        # number of candidates of a cell are those that the order needs.
        counts = np.arange(side + 1)
        for name, first in told["first"].items():
            outputs = [np.maximum(weight * counts + bias, 0) for weight, bias in first["counters"]]
            assert down or all(weight >= 0 for weight, _ in first["counters"])
            lead, last = (
                np.maximum(a * outputs[0] + b * outputs[1], 0) for a, b in first["kinds"]
            )
            mine = counts == 2 if name == "pair" else counts > 2
            other = counts > 2 if name == "pair" else counts == 2
            assert (lead == mine).all()
            assert last[:2].tolist() == [0, 0] and (last[other] == 1).all()
    assert classes.settings(4, 3) == classes.settings(4, 3, True)
    # The training keeps the weight of a counter for the candidates at 0 or above: the
    # counters of the chain are a block of `alike`. With such counters, a cell with 2
    # candidates first has two kinds at both sizes, and a cell with more first has none,
    # also with numbers up to 12.
    (chain,) = [one for one in inner.ANSWER_CHAINS["sudoku"] if one.name == "guess"]
    assert chain.alike == ("counters",)
    for side in (4, 9):
        low, high = (classes.settings(side, most, False) for most in classes.LARGEST)
        assert (low["pair"], low["more"], high["pair"], high["more"]) == (6, 0, 98, 0)
    # With a counter whose weight is below 0, numbers up to 3 give the other order too: 3
    # less the number of the candidates, and 0 from 3 candidates on, next to a counter that
    # is 1 for each cell. A count that leaves this second counter out finds the order with
    # a number of 9 or more only.
    assert [classes.settings(4, most)["more"] for most in (2, 3, 4)] == [0, 1, 1]
    for side in (4, 9):
        told = classes.settings(side, 4)
        assert (told["pair"], told["more"]) == (6, 1)
        assert told["first"]["more"] == {"counters": [[-1, 3], [0, 1]], "kinds": [[-4, 1], [-3, 4]]}
        counts = np.arange(side + 1)
        one, two = (np.maximum(w * counts + b, 0) for w, b in told["first"]["more"]["counters"])
        assert one[:5].tolist() == [3, 2, 1, 0, 0] and not one[5:].any() and (two == 1).all()
        lead, last = (np.maximum(a * one + b * two, 0) for a, b in told["first"]["more"]["kinds"])
        assert lead.tolist() == [0, 0, 0] + [1] * (side - 2)
        assert last.tolist() == [0, 0, 1] + [4] * (side - 2)
    high = {side: classes.settings(side, 12) for side in (4, 9)}
    assert [(told["pair"], told["more"]) for told in high.values()] == [(98, 15), (98, 12)]
    # The hand-written rule is the first setting of the order "pair". A counter has one
    # weight for each candidate of its cell and a bias, and a kind reads the two counters of
    # its cell: the 16 neurons `two_up` and `pair` come first in their tables, then the 16
    # neurons `three_up` and `open`.
    blocks = {block.name: block for block in trained.BLOCKS["sudoku"]}
    counters = np.asarray(trained.hand(written, "sudoku", blocks["counters"]))
    kinds = np.asarray(trained.hand(written, "sudoku", blocks["kinds"]))
    assert counters.shape == (32, 65) and kinds.shape == (32, 32)
    for row in (0, 16):
        assert (counters[row, :4] == 1).all() and (counters[row, 4:64] == 0).all()
        assert np.flatnonzero(kinds[row]).tolist() == [0, 16]
    hand = {
        "counters": [[1, int(counters[16, 64])], [1, int(counters[0, 64])]],
        "kinds": [[int(kinds[row, 16]), int(kinds[row, 0])] for row in (0, 16)],
    }
    assert hand == {"counters": [[1, -2], [1, -1]], "kinds": [[-4, 1], [-1, 1]]}
    assert classes.settings(4, 4, False)["first"] == {"pair": hand}


def test_the_script_with_an_order_of_the_classes_by_hand(scripts, monkeypatch, capsys):
    """`order.py`: the script of the module trains the chain `guess`, and the order of the
    two classes of cells is the one of the key `first`, in the place of the counted one.
    The count itself is made, and the line has its order as `counted`."""
    order, module = scripts["order"], scripts["module"]
    assert order.module is module and order.answers is bdh_answers
    count, calls, seen = bdh_answers.guess_costs, [], []

    def train(size, model, tasks, chains, **named):
        (chain,) = chains["sudoku"]
        calls.append((size, chain.name, named["seed"], named["tries"], named["random"]))
        lesson = inner._answer_lesson(size, 300, 30, 10, named["seed"], guess=True)
        seen.append(lesson)
        fact = {"chain": chain.name, "exact": False, "failed": "no training", "seconds": 1.0}
        return {}, [fact | {"answers": lesson["facts"]}]

    monkeypatch.setattr(inner, "train", train)
    for first in ("pair", "more"):
        keys = [f"first={first}", "trainings=7", "seeds=3", "random=50"]
        monkeypatch.setattr(sys, "argv", ["order.py", *keys])
        order.main()
        # The count and the arguments of the script are back in their places.
        assert bdh_answers.guess_costs is count and sys.argv == ["order.py", *keys]
        told, start, line, totals = capsys.readouterr().out.splitlines()
        assert told == f"first={first}: an order by hand in the place of the order of the count"
        assert start.startswith("small size, ") and ", trainings=7, (Chain(name='guess'" in start
        assert calls.pop() == (inner.SMALL_SIZES, "guess", 3, 7, 50) and not calls
        line, lesson = json.loads(line), seen.pop()
        assert line["answers"] == lesson["facts"] and "no_guess" not in lesson
        cost = line["answers"]["guess"]
        assert (cost["first"], cost["counted"]) == (first, "more")
        assert (cost["check"]["first"], cost["check"]["counted"]) == (first, "more")
        # The roles of the lesson are those of the order by hand, and the count is the
        # count of the module.
        mine = bdh_answers.guess_roles(lesson["roles"]["cand"] > 0, 2, first)
        assert (lesson["roles"]["branch"] == mine["branch"]).all()
        assert (lesson["roles"]["pick"] == mine["pick"]).all()
        other = bdh_answers.guess_roles(lesson["roles"]["cand"] > 0, 2, "pair")
        assert (mine["branch"] == other["branch"]).all() == (first == "pair")
        plain = inner._answer_lesson(inner.SMALL_SIZES, 300, 30, 10, 3, guess=True)
        counted = {name: fact for name, fact in cost.items() if name not in ("counted", "check")}
        assert counted | {"first": "more"} == {
            name: fact for name, fact in plain["facts"]["guess"].items() if name != "check"
        }
        assert json.loads(totals.removeprefix("totals ")) == {
            "guess": {"seeds": 1, "solved": 0, "same": 0}
        }
    # A key that is not there, and an order that the chain does not have. The count stays
    # in its place after an error of the script of the module too.
    wrong = ((["seeds=1"], "The key `first` must be one of: pair, more."),)
    wrong += ((["first=open"], "The key `first` must be one of"),)
    wrong += ((["first=pair", "chains=writes"], "There is no key `chains`"),)
    wrong += ((["first=pair", "soft=1"], "There is no key `soft`"),)
    for keys, why in wrong:
        monkeypatch.setattr(sys, "argv", ["order.py", *keys])
        with pytest.raises(SystemExit, match=why):
            order.main()
        assert bdh_answers.guess_costs is count and sys.argv == ["order.py", *keys]
    assert not calls


def test_the_logs_of_the_cost_of_a_guess_in_two_classes_of_cells(scripts):
    """The logs of `classes.py` have the numbers of the count of part 8 of the README: the
    order of the two classes of cells at each size, the whole searches with each order,
    and the whole numbers of the blocks of the chain `guess`."""
    classes = scripts["classes"]
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    before = "$ CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=../../src"
    numbers = bdh_answers.GUESS
    assert (numbers["puzzles"], numbers["states"], numbers["tried"]) == (200, 400, 6)
    assert (numbers["clear"], numbers["limit"], numbers["clues"]) == (3.0, 20_000, (0.1, 0.3))
    words = "it draws 400 of them at most. In each of these states, 6 random candidates of each"
    assert f"{words} class at most are the first guess of a search of its own." in flat
    assert (numbers["least"], numbers["clues"]) == (30, (0.1, 0.3))
    words = "Else the count gives no order, and the chain has no training. A mean of the gaps"
    assert bdh_answers.TIE == 1e-9
    assert f"{words} within 1e-9 of 0 gives no order either, with each error" in flat
    words = "3 errors for an order and a floor of 1e-9 for the mean of the gaps,"
    assert f"{words} the limit of a search" in flat
    words = "the four numbers above (200, 400, 6 and 3), a limit of 20,000 guesses for a search,"
    assert f"{words} 30 states as the least for a result, and the chance of a clue" in flat
    words = "a puzzle has a random chance from 10 to 30%, and each cell of its answer stays a"
    assert f"{words} clue with this chance. Most of these puzzles have more than one" in flat

    def span(values, digits=0):
        shape = f"{{:,.{digits}f}}"
        low, high = shape.format(min(values)), shape.format(max(values))
        return low if low == high else f"{low} to {high}"

    logs, told = {}, {}
    sizes = (("small", "seeds=0,1,2", "more"), ("full", "size=full seeds=0,1,2", "pair"))
    for size, keys, order in sizes:
        first, second, *lines = (
            (FOLDER / "logs" / f"classes_{size}.log").read_text().splitlines()
        )
        assert first == f"{before} python classes.py {keys}"
        assert second == f"{size} size, 2000 puzzles, {numbers}"
        told[size] = [json.loads(line.removeprefix("settings ")) for line in lines[-4:]]
        lines = logs[size] = [json.loads(line) for line in lines[:-4]]
        assert [line["seed"] for line in lines] == [0, 1, 2]
        for line in lines:
            cost, check, search = line["cost"], line["check"], line["search"]
            # The causes are those of the rules, and both counts and the whole searches
            # give the same order, each count by more than 10 times its error.
            assert line["known"] and line["first"] == cost["first"] == check["first"] == order
            assert search["fewer"] == order and search["puzzles"] == 400
            for part in (cost, check):
                assert part["puzzles"] == 200 and part["capped"] == 0
                assert part["few_clues"] == (size == "small") == search["few_clues"]
                assert abs(part["gap"]) > 10 * part["error"]
                assert (part["gap"] < 0) == (order == "pair")
                assert part["states"] == min(part["kept"], 400) >= 290
                assert part["first_guesses"] <= 2 * 6 * part["states"]
            for name in ("pair", "more"):
                assert search[name]["stopped"] == 0
                assert search[name]["with_guess"] == search["pair"]["with_guess"]
            row = "| {} | {:+.2f} ± {:.2f} | {:+.2f} ± {:.2f} | `{}` | {:,} | {:,} |".format(
                line["seed"],
                cost["gap"],
                cost["error"],
                check["gap"],
                check["error"],
                order,
                search["pair"]["guesses"],
                search["more"]["guesses"],
            )
            assert row in text
    small, full = logs["small"], logs["full"]
    # 81 cells: the puzzles of the file need guesses, and a cell with 2 candidates is
    # the cheaper class.
    assert all(line["cost"]["states"] == line["check"]["states"] == 400 for line in full)


    def both(lines, name):
        # The numbers of the two counts of each seed: the training, and its test.
        return [line[part][name] for line in lines for part in ("cost", "check")]

    times = span([np.exp(gap) for gap in both(full, "gap")], 1)
    words = f"candidates costs about {times} times as many guesses as one in a cell with more. The"
    words += " counting searches of the 200 puzzles of a count made {} guesses, and a count has {}"
    guesses, firsts = span(both(full, "guesses")), span(both(full, "first_guesses"))
    assert words.format(guesses, firsts) + " first guesses in 400 states." in flat
    # `capped` counts the searches of a first guess that ended at the limit.
    assert set(both(full, "capped")) == {0}
    assert "No search of a first guess ended at the limit of 20,000 guesses." in flat
    change = [
        100 * (line["search"]["more"]["guesses"] / line["search"]["pair"]["guesses"] - 1)
        for line in full
    ]
    needed = span([line["search"]["pair"]["with_guess"] for line in full])
    words = f"with `more` first, the searches of the 400 puzzles make {span(change)}% more guesses."
    assert f"{words} {needed} of the 400 puzzles need a guess." in flat
    # 16 cells: a puzzle with one answer needs no guess, and in puzzles with few clues a
    # cell with more candidates is the cheaper class.
    for line in small:
        assert line["cost"]["guesses_before"] == line["check"]["guesses_before"] == 0
    assert "the counting searches of the 200 puzzles made none, with each seed." in flat
    times = span([np.exp(gap) for gap in both(small, "gap")], 1)
    words = f"costs about {times} times as many guesses as one in a cell with more. The counting"
    words += " searches of a count made {} guesses, and a count has {} first guesses in {} states."
    assert words.format(
        span(both(small, "guesses")),
        span(both(small, "first_guesses")),
        span(both(small, "states")),
    ) in flat
    change = [
        100 * (1 - line["search"]["more"]["guesses"] / line["search"]["pair"]["guesses"])
        for line in small
    ]
    words = f"searches of 400 such puzzles make {span(change)}% fewer guesses than with"
    assert f"{words} `pair` first" in flat
    needed = span([line["search"]["pair"]["with_guess"] for line in small])
    back = span([line["search"][name]["back"] for line in small for name in ("pair", "more")])
    words = f"{needed} of the 400 puzzles need a guess, and the searches of a seed take back"
    assert f"{words} {back} guesses in all" in flat
    # Which order two counters can hold: the counts of the function, at each size. First
    # counters of the form of the training, then counters that can count down.
    assert classes.LARGEST == (4, 12)
    forms = [(most, down) for down in (False, True) for most in classes.LARGEST]
    for size, side in (("small", 4), ("full", 9)):
        assert told[size] == [classes.settings(side, most, down) for most, down in forms]
        up, up_high, down, down_high = told[size]
        assert (up["pair"], up["more"], up_high["pair"], up_high["more"]) == (6, 0, 98, 0)
        assert (down["pair"], down["more"]) == (6, 1)
        assert down["first"]["more"]["counters"] == [[-1, 3], [0, 1]]
    words = "`classes.py` counts the pairs of counters that have both kinds, with whole numbers"
    assert f"{words} up to 4 and up to 12." in flat
    words = "With such counters and numbers up to 4, 6 pairs of counters have the kinds of `pair`"
    assert f"{words} first, at both sizes: the first of them is the hand-written rule." in flat
    words = "No pair has the kinds of `more` first, at both sizes, also with numbers up to 12."
    assert words in flat
    words = "A counter with a weight below 0 is not larger for a cell with more candidates, and"
    words += " it is 0 from some number of them on. With such counters too, numbers up to 4 give"
    words += " 1 pair of counters for `more` first, at both sizes: a counter that is 3 less the"
    words += " number of the candidates, and 0 from 3 candidates on, and a counter that is 1 for"
    assert f"{words} each cell." in flat
    more = [told[size][3]["more"] for size in ("small", "full")]
    assert more == [15, 12]
    words = f"With numbers up to 12 there are {more[0]} such pairs at 16 cells and {more[1]} at 81."
    assert words in flat
    # The same counts in the short results and in the limits.
    words = "In a count of whole numbers up to 12, two counters of the form of the training have"
    assert f"{words} the kinds of cells of one of the two orders only." in flat
    words = "A count of whole numbers up to 12 finds two such counters with the kinds of `pair`"
    words += " first, and none with those of `more` first. With a counter whose weight can be"
    assert f"{words} below 0 it finds them for `more` first too, with numbers up to 4." in flat


def test_the_logs_of_the_chain_guess_with_no_teacher():
    """The logs of the trainings of part 8 of the README, and the facts of the run of the
    module with `--answers`: the chain `guess` with the source "answers" at 81 cells, the
    control with states for the choice of a guess, and at 16 cells the order of the count
    and the control with the order by hand."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    before = "$ PYTHONPATH=../../src python"
    names = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
    names += ("ninth", "tenth", "eleventh", "twelfth")
    names += tuple(f"{count}th" for count in range(13, 25))
    places = {
        "the fade": "when the spare neurons left",
        "the search": "in the search for whole numbers",
        "the stage of counters": "after the whole numbers of the counters",
    }

    def read(name, keys):
        first, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
        assert first == f"{before} {keys}", name
        return lines

    def stopped(lines):
        counts = collections.Counter(
            one["stopped"] for line in lines for one in line["tried"] if "stopped" in one
        )
        told = [f"{many} {places[name]}" for name, many in counts.most_common()]
        return ", ".join(told[:-1]) + (" and " if len(told) > 1 else "") + told[-1]

    def span(values):
        low, high = f"{min(values):,}", f"{max(values):,}"
        return low if low == high else f"{low} to {high}"

    # The states of one cell alone and of two cells alone, for 16 and for 81 cells.
    alone = {cells: cells * side * 2 + cells * (cells - 1) // 2 * side * side
             for cells, side in ((16, 4), (81, 9))}
    assert alone == {16: 2048, 81: 263_898}
    words = "each other cell has no candidate: 263,898 at 81 cells and 2,048 at 16."
    assert words in flat

    # 81 cells: the seeds 1 and 2 of the log, and the seed 0 of the run of the module.
    keys = "size=full chains=guess trainings=24 seeds=1,2"
    second, *lines, last = read("module_guess_full", f"module.py {keys} save=tables/full_guess")
    numbers = {name: value for name, value in inner.TRAINING.items() if name != "seed"}
    assert second.startswith(f"full size, {numbers}, trainings=24, (Chain(name='guess', ")
    assert second.count("source='answers'") == 1 and "source='teacher'" not in second
    assert json.loads(last.removeprefix("totals ")) == {
        "guess": {"seeds": 2, "solved": 2, "same": 2}
    }
    full = [json.loads(line) for line in lines]
    assert [(line["seed"], line["chain"], line["solved"]) for line in full] == [
        (1, "guess", True),
        (2, "guess", True),
    ]
    run = json.loads((REPO_DIR / inner.ANSWERS_TRAINING_FILE).read_text())
    (zero,) = [fact for fact in run["weights"]["sudoku-3"]["chains"] if fact["chain"] == "guess"]
    assert zero["source"] == "answers" and zero["exact"] and zero["made"] == alone[81]
    assert (zero["examples"], zero["two_states"]) == (900_000, 900_000)
    assert zero["wrong_examples"] == zero["test_wrong_examples"] == 0
    assert zero["test_two_states_wrong"] == zero["teacher_two_states_wrong"] == 0
    assert zero["teacher_wrong_examples"] == zero["teacher_test_wrong_examples"] == 0
    tries = [len(zero["tried"])] + [len(line["tried"]) for line in full]
    teacher = [zero["teacher_examples"]] + [line["teacher"]["examples"] for line in full]
    two = [zero["teacher_two_states"]] + [line["teacher"]["two_states"] for line in full]
    summary = json.loads((REPO_DIR / inner.ANSWERS_SUMMARY_FILE).read_text())["sudoku"]
    assert summary["puzzles"] == summary["solved"] == summary["same_as_alone"] == 191_600
    assert summary["compared_guesses"] == summary["same_guesses"] == 2000
    sample = f"{summary['puzzles']:,}"
    row = f"| 0 | {tries[0]} | {teacher[0]:,} | 0 | {two[0]:,} | 0 | {sample} of {sample} |"
    assert row in text
    for line in full:
        cost, check = line["answers"]["guess"], line["teacher"]
        assert cost["first"] == cost["check"]["first"] == "pair" and not cost["few_clues"]
        assert (cost["choice_states"], cost["check"]["choice_states"]) == (0, 0)
        assert (line["examples"], line["two_states"]) == (900_000, 900_000)
        assert (line["test_examples"], line["test_two_states"]) == (180_000, 180_000)
        assert line["wrong_examples"] == line["test_wrong_examples"] == 0
        assert line["test_two_states_wrong"] == 0 and line["tried"][-1]["fits"]
        assert check["same"] and check["wrong_examples"] == check["test_wrong_examples"] == 0
        assert check["two_states_wrong"] == 0 and line["answers"]["known"]
        row = "| {} | {} | {:,} | 0 | {:,} | 0 | 1,000 of 1,000 |"
        assert row.format(
            line["seed"], len(line["tried"]), check["examples"], check["two_states"]
        ) in text
    cost = zero["answers"]["guess"]
    assert cost["first"] == cost["check"]["first"] == "pair"
    assert (cost["choice_states"], cost["check"]["choice_states"]) == (0, 0)
    words = "A training has 900,000 examples of one state, as many examples of two states, and"
    assert f"{words} the 263,898 states with cells alone." in flat
    words = "The chain was solved for each of the 3 seeds: the table has the training that"
    assert f"{words} solved it." in flat
    assert zero["teacher_test_examples"] == zero["teacher_two_states"]
    assert all(line["teacher"]["test_examples"] == line["teacher"]["two_states"] for line in full)
    words = f"{span(teacher)} examples of one state, {span(two)} of its test, and as many"
    words += " examples of two states, made from the states of this test. So 3 of"
    stops = stopped([zero, *full])
    words += f" {sum(tries)} trainings solved the chain. The {sum(tries) - 3} others stopped"
    assert f"{words} {stops}." in flat
    # With the teacher: the counts of the README of the method.
    other = (REPO_DIR / "experiments" / "shared_weights" / "README.md").read_text()
    assert "| with the changes | 81 cells | 12 | 7 |" in other
    assert "4, 2, 2, 2, 4 and 1 of them solved the chain with the seeds 0 to 5" in " ".join(
        other.split()
    )
    # The same counts in the logs of the trainings with the teacher.
    rates = {}
    for size, files in (
        ("full", ("rate_guess_full", "rate_guess_full_trainings_2_3")),
        ("small", ("rate_guess_small", "rate_guess_small_seeds_3_5")),
    ):
        folder = REPO_DIR / "experiments" / "shared_weights" / "logs"
        lines = "".join((folder / f"{name}.log").read_text() for name in files).split("\n")
        trainings = [json.loads(line) for line in lines if line.startswith("{")]
        rates[size] = sum(line["solved"] for line in trainings), len(trainings)
    assert rates == {"full": (7, 12), "small": (15, 36)}
    with_teacher = "With the teacher, {} of {} trainings".format(*rates["full"])
    assert f"{with_teacher} at 81 cells solved the chain" in flat
    words = "With the teacher, {} of {} trainings of the small model".format(*rates["small"])
    assert f"{words} solved the chain" in flat
    # The model with the tables of each seed of the log.
    second, *lines = read("run_full_guess", "model_run.py tables/full_guess size=full puzzles=1000")
    assert second == "full size, 1000 puzzles, seed 0"
    runs = [json.loads(line) for line in lines]
    assert [line["file"] for line in runs] == ["seed1.npz", "seed2.npz"]
    for line in runs:
        assert line["puzzles"] == line["stopped"] == line["right"] == line["same_run"] == 1000
        assert line["same_answer"] == 1000 and line["rounds"] == line["alone_rounds"]
        assert (line["guesses"], line["backs"]) == (line["alone_guesses"], line["alone_backs"])
        assert (line["guesses"], line["backs"]) == (runs[0]["guesses"], runs[0]["backs"])
    words = f"rounds ({runs[0]['guesses']:.2f} guesses and {runs[0]['backs']:.2f} guesses taken"
    assert f"{words} back for a puzzle)" in flat
    words = f"the whole model of the run with `--answers` ran the {sample} puzzles of the sample"
    words += " of the comparison: each run ended as the run of the hand-written model, and in the"
    words += f" {summary['compared_guesses']:,} puzzles whose guesses the comparison reads, each"
    assert f"{words} guess was the guess of the program." in flat
    words = "puts the five tables of the learned chain into the hand-written model and runs"
    assert f"{words} {runs[0]['puzzles']:,} puzzles of the second half of `data/train.csv`" in flat
    # The same numbers in the short results, in part 6, in the limits and in the main text.
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    ranks = [names[count - 1] for count in tries]
    words = "The chain was solved for each of 3 seeds, by its {}, {} and {} training, and each"
    words += " result is right in each example of the teacher. That is 3 of"
    words = f"{words.format(*ranks)} {sum(tries)} trainings. {with_teacher}"
    assert f"{words} solved the chain, and no run tests why fewer do here." in flat
    words = f"ran the {sample} puzzles of the sample of the comparison, and a model with the chain"
    words += f" of each of the two other seeds ran {runs[0]['puzzles']:,} puzzles: each run ended"
    assert f"{words} as the run of the hand-written model." in flat
    words = f"the chain `guess` by its {ranks[0]} training (part 8), the chain of the maze"
    assert words in flat and f"It solved each of the {sample} puzzles, and each run ended" in flat
    words = f"At 81 cells 3 of {sum(tries)} trainings solved the chain, and with the teacher 7 of"
    assert f"{words} 12 did." in flat
    words = f"In the saved run the {ranks[0]} training solved the chain: the {tries[0] - 1} before"
    words += " it gave no whole numbers. The result was right in each of its examples. Then it was"
    words += f" right in each of the {teacher[0]:,} examples of the teacher, in the {two[0]:,} of"
    words += f" its test, and in its {two[0]:,} examples of two states."
    assert words in main
    words = f"for this chain alone, the {ranks[1]} and the {ranks[2]} training solved it, with no"
    words += f" wrong example of the teacher. That is 3 of {sum(tries)} trainings, and with the"
    assert f"{words} teacher 7 of 12 trainings solved the chain." in main
    assert f"an example of two states for each of them, and {alone[81]:,} states with one" in main
    assert f"The model solved each of the {sample} puzzles of the sample, and each run" in main

    # The control at 81 cells: the same seeds with states for the choice of a guess.
    second, third, *lines, last = read("module_guess_full_choice", f"module.py {keys} choice=0.5")
    assert second.startswith(f"full size, {numbers}, trainings=24, (Chain(name='guess', ")
    assert third.startswith("choice=0.5: this share of the number of the random states")
    control = [json.loads(line) for line in lines]
    assert [(line["seed"], line["solved"]) for line in control] == [(1, True), (2, True)]
    for line, plain in zip(control, full, strict=True):
        cost = line["answers"]["guess"]
        assert (cost["choice_states"], cost["check"]["choice_states"]) == (150_000, 30_000)
        assert (line["examples"], line["two_states"]) == (1_050_000, 1_050_000)
        assert line["teacher"]["same"] and line["teacher"]["two_states_wrong"] == 0
        words = "has the trainings of the seeds 1 and 2 again with"
        assert f"{words} {cost['choice_states']:,} such states in the lesson (`choice=0.5`)" in flat
        # The first weights of each training are those of the run without these states.
        seeds = [one["seed"] for one in line["tried"]]
        assert seeds == [line["seed"] + 1000 * number for number in range(len(seeds))]
        assert [one["seed"] for one in plain["tried"]][: len(seeds)] == seeds[: len(plain["tried"])]
    with_them = [len(line["tried"]) for line in control]
    words = "The chain was solved by the {} and the {} training, against the {} and the {}"
    words += " without these states: 2 of {} trainings with them, and 2 of {} without."
    assert words.format(
        *(names[count - 1] for count in (*with_them, *tries[1:])), sum(with_them), sum(tries[1:])
    ) in flat
    # The same control in the short results and in the limits.
    both = [names[count - 1] for count in (*with_them, *tries[1:])]
    words = "a control with them solved the chain by the {} and the {} training of 2 seeds,"
    assert (words + " against the {} and the {} without them").format(*both) in flat
    words = "solved the chain by the {} and the {} training of its 2 seeds, against the {} and"
    assert (words + " the {}: 2 seeds are too few").format(*both) in flat

    # 16 cells: the order of the count is `more`, and no training solves the chain.
    keys = "trainings=6 seeds=0,1,2,3,4,5"
    second, *lines, last = read("module_guess_small", f"module.py chains=guess {keys}")
    start = f"small size, {inner.SMALL_TRAINING}, trainings=6, (Chain(name='guess', "
    assert second.startswith(start) and "source='answers'" in second
    assert json.loads(last.removeprefix("totals ")) == {
        "guess": {"seeds": 6, "solved": 0, "same": 0}
    }
    small = [json.loads(line) for line in lines]
    assert [line["seed"] for line in small] == list(range(6))
    for line in small:
        cost = line["answers"]["guess"]
        assert cost["first"] == cost["check"]["first"] == "more" and cost["few_clues"]
        assert (cost["choice_states"], cost["check"]["choice_states"]) == (0, 0)
        assert (line["examples"], line["two_states"]) == (300_000, 300_000)
        assert not line["solved"] and len(line["tried"]) == 6 and "teacher" not in line
        assert line["failed"].startswith("None of 6 trainings")
    words = "A seed has 6 trainings here: none of the 36 solved the chain. They stopped"
    assert f"{words} {stopped(small)}." in flat
    assert sum(len(line["tried"]) for line in small) == 36
    words = f"A training has {small[0]['examples']:,} examples of one state, as many examples of"
    assert f"{words} two states, and the {alone[16]:,} states with cells alone." in flat
    assert "None of 36 trainings solved the chain with it." in flat
    # The control: the order `pair` by hand, with the same states and first weights.
    keys = "first=pair trainings=24 seeds=0,1,2,3,4,5 save=tables/small_guess_pair"
    second, *lines, last = read("order_small_pair", f"order.py {keys}")
    pair = [json.loads(line) for line in lines if line.startswith("{")]
    assert [line["seed"] for line in pair] == list(range(6))
    solved = [line for line in pair if line["solved"]]
    assert json.loads(last.removeprefix("totals ")) == {
        "guess": {"seeds": 6, "solved": len(solved), "same": len(solved)}
    }
    for line, plain in zip(pair, small, strict=True):
        cost = line["answers"]["guess"]
        assert (cost["first"], cost["counted"]) == ("pair", "more")
        assert (line["examples"], line["two_states"]) == (300_000, 300_000)
        seeds = [one["seed"] for one in line["tried"]]
        assert seeds[:6] == [one["seed"] for one in plain["tried"]][: len(seeds)]
    for line in solved:
        check = line["teacher"]
        assert check["same"] and check["two_states_wrong"] == 0
        assert line["wrong_examples"] == line["test_wrong_examples"] == 0
    assert len(solved) == 6
    counts = [str(len(line["tried"])) for line in pair]
    told = ", ".join(counts[:-1]) + f" and {counts[-1]}"
    words = "it solved the chain for each of the 6 seeds, with"
    words += f" {sum(len(line['tried']) for line in pair)} trainings in all"
    assert f"{words} ({told} for the seeds 0 to 5)." in flat
    words = "With the order of the search program by hand, each of 6 seeds was solved, in"
    assert f"{words} {sum(len(line['tried']) for line in pair)} trainings." in flat
    assert max(len(line["tried"]) for line in pair) == 3
    assert flat.count("each of 6 seeds was solved within 3 trainings (part 8).") == 1
    words = "Each solved result is right in each example of the teacher: {} of one state and {}"
    assert words.format(
        span([line["teacher"]["examples"] for line in solved]),
        span([line["teacher"]["two_states"] for line in solved]),
    ) + " of two states." in flat
    second, *lines = read("run_small_guess_pair", "model_run.py tables/small_guess_pair")
    runs = [json.loads(line) for line in lines if line.startswith("{")]
    assert [line["file"] for line in runs] == [f"seed{line['seed']}.npz" for line in solved]
    for line in runs:
        assert line["puzzles"] == line["stopped"] == line["right"] == line["same_run"] == 2000
        assert line["guesses"] == line["alone_guesses"] == runs[0]["guesses"] > 0.5
    words = "each run ended with a correct grid and as the run of the hand-written model, with"
    assert f"{words} {runs[0]['guesses']} guesses for a puzzle." in flat


def test_the_logs_of_the_rules_of_the_guess(scripts):
    """The logs of `guess.py` have the counts of part 7 of the README, and of the sentences
    on it in the short results and in the README of the repository."""
    guess = scripts["guess"]
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    before = "$ CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=../../src"
    logs = {}
    for size, keys, numbers in (
        ("small", "seeds=0,1,2", {"puzzles": 200, "states": 500, "tried": 24}),
        ("full", "size=full seeds=0,1,2", {"puzzles": 2000, "states": 8000, "tried": 24}),
    ):
        first, second, *lines = (FOLDER / "logs" / f"guess_{size}.log").read_text().splitlines()
        assert first == f"{before} python guess.py {keys}"
        assert second == f"{size} size, {numbers}"
        lines = logs[size] = [json.loads(line) for line in lines]
        assert [line["seed"] for line in lines] == [0, 1, 2]
        for line in lines:
            assert line["puzzles"] == numbers["puzzles"]
            assert list(line["check"]) == list(guess.RULES)
            for facts in (line["training"], line["random"], *line["check"].values()):
                # Each search ended with the answer, and it kept its right guesses only.
                assert facts["solved"] == numbers["puzzles"] and facts["stopped"] == 0
                assert facts["guesses"] - facts["backs"] == facts["right"] <= facts["fits"]
    assert "Each search of each rule ended with the answer." in flat
    # 16 cells: no puzzle needs a guess.
    for line in logs["small"]:
        assert line["causes"] == 64 and line["training"]["guesses"] == 0
        assert all(facts["guesses"] == 0 for facts in line["check"].values())
        assert line["cell"] == {} and line["answers"]["rows"] == 0 == line["costs"]["states"]
        assert line["random"]["guesses"] == 0 == line["costs_random"]["states"]
    words = "None of the 400 puzzles of a seed (200 of the training and 200 of the check) needs"
    assert f"{words} a guess, with each of 3 seeds" in flat
    full = logs["full"]
    assert all(line["causes"] == 324 for line in full)

    def span(values, digits=0, sign=False):
        shape = f"{{:{'+' if sign else ''},.{digits}f}}"
        low, high = shape.format(min(values)), shape.format(max(values))
        return low if low == high else f"{low} to {high}"

    def total(rule, name):
        return sum(line["check"][rule][name] for line in full)

    def change(rule, line=None):
        if line is None:
            return 100 * (total(rule, "backs") / total("teacher", "backs") - 1)
        return 100 * (line["check"][rule]["backs"] / line["check"]["teacher"]["backs"] - 1)

    def right(rule):
        return 100 * total(rule, "right") / total(rule, "fits")

    def under(rule):
        return total(rule, "backs") / (total(rule, "fits") - total(rule, "right"))

    # The table of the rules: the sums of the 3 seeds.
    names = {
        "teacher": "the rule of the teacher",
        "column": "the same, the cells column by column",
        "shuffled": "the same, the cells in a random order",
        "random": "a random candidate",
        "fewest": "the first cell with the fewest candidates",
        "cause": "the first cause with the fewest candidates",
        "removes": "the candidate that takes away the most",
        "answers": "the table of the answers",
        "answers_if_fits": "this table where the state fits the answer",
        "answers_digit": "this table for the digit, in the cell of the teacher",
        "cost": "the table of the costs",
        "cost_random": "the table of the costs with random guesses",
    }
    assert list(names) == list(guess.RULES)
    words = "counts of a rule below are those of the 6,000 puzzles of the check. Two seeds have 2"
    words += " puzzles of the check in common, so 5,994 of them are different puzzles."
    assert words in flat and sum(line["puzzles"] for line in full) == 6000
    # The numbers of the puzzles of the check in the file: no file is read for them.
    half = bdh_answers.most_puzzles(3)
    drawn = [bdh_answers.dataset_lines(2000, seed, half, data.TRAIN_PUZZLES) for seed in range(3)]
    assert len(set(np.concatenate(drawn).tolist())) == 5994
    for one, two in ((0, 1), (0, 2), (1, 2)):
        assert len(set(drawn[one].tolist()) & set(drawn[two].tolist())) == 2
    for rule, name in names.items():
        against = "" if rule == "teacher" else f"{change(rule):+.1f}%"
        seeds = span([change(rule, line) for line in full], 1, sign=True) + "%"
        seeds = "" if rule == "teacher" else seeds
        row = f"| `{rule}`: {name} | {total(rule, 'backs'):,} | {against} | {seeds} |"
        assert f"{row} {right(rule):.0f}% | {under(rule):.1f} |" in text
    # About 1 of 10 guesses is in a state that fits the answer.
    fits = sum(line["training"]["fits"] for line in full)
    guesses = sum(line["training"]["guesses"] for line in full)
    words = f"made {fits:,} of their {guesses:,} guesses in a state that fits the answer: about"
    assert f"{words} 1 of 10." in flat and 0.09 < fits / guesses < 0.11
    # A candidate of a cell with n candidates is right in exactly 1 of n cases, and the
    # smallest candidate of a cell is right as often as another one.
    for line in full:
        for count, counts in line["cell"].items():
            assert counts["right"] == counts["cells"] >= counts["smallest"]
            assert counts["candidates"] == int(count) * counts["cells"]
    cells = [line["cell"] for line in full]
    cell = cells[0]
    words = " and ".join(
        f"{cell[count]['right']:,} of {cell[count]['candidates']:,} with {count}{more}"
        for count, more in (("2", " candidates,"), ("3", ""), ("4", " (the seed 0, the states"))
    )
    assert f"only check it: {words.replace(', and ', ', ', 1)} that fit the answer" in flat
    shares = {
        count: [100 * part[count]["smallest"] / part[count]["cells"] for part in cells]
        for count in ("2", "3")
    }
    words = f"in {cell['2']['smallest']:,} of the {cell['2']['cells']:,} cells with 2 candidates"
    words += f" of the seed 0 ({span(shares['2'], 1)}% by seed), and in {span(shares['3'], 1)}%"
    assert f"{words} of the cells with 3." in flat
    assert all(49.5 < share < 50.5 for share in shares["2"])
    assert all(33 < share < 33.7 for share in shares["3"])
    # The table of the answers, and its rule.
    rows = span([line["answers"]["rows"] for line in full])
    assert f"candidates have: {rows} rows." in flat
    pairs = [row for line in full for row in line["answers"]["best"] if row[0] == [2, 2, 2, 2]]
    assert len(pairs) == 3
    words = f"(2, 2, 2, 2): {span([row[1] for row in pairs], 2)}, with"
    assert f"{words} {span([row[2] for row in pairs])} candidates." in flat
    for line in full:
        assert all(0.5 < row[1] < 0.65 for row in line["answers"]["best"])
    words = f"it is right in {right('answers'):.0f}% of its guesses, and the rule of the teacher"
    words += f" in {right('teacher'):.0f}%. Its searches take back {change('answers'):.0f}% more"
    assert f"{words} guesses than those of the teacher." in flat
    assert right("answers") > right("teacher") + 10 and change("answers") > 40
    # The digit of this table in the cell of the teacher.
    seeds = span([change("answers_digit", line) for line in full], 1, sign=True)
    words = f"It is right in {right('answers_digit'):.0f}% of its guesses, and its searches take"
    words += f" back {change('answers_digit'):.0f}% more guesses than those of the teacher"
    assert f"{words} ({seeds}% by seed)." in flat
    assert all(change("answers_digit", line) > 10 for line in full)
    assert right("answers") > right("answers_digit") > right("teacher") + 3
    words = f"Its searches still take back {change('answers_if_fits'):.0f}% more guesses"
    assert words in flat and all(change("answers_if_fits", line) > 5 for line in full)
    words = f"It is {under('teacher'):.1f} for the rule of the teacher and"
    assert f"{words} {under('answers_if_fits'):.1f} for `answers_if_fits`." in flat
    # The table of the costs, and its rule.
    costs = [line["costs"] for line in full]
    words = f"makes a guess ({span([part['states'] for part in costs])} states for a seed)."
    assert words in flat
    words = f"({span([part['rows'] for part in costs])} rows from"
    assert f"{words} {span([part['guesses'] for part in costs])} candidates)" in flat
    two = span([part["cell"]["2"][0] for part in costs], 2)
    three = span([part["cell"]["3"][0] for part in costs], 2)
    words = f"The mean is {two} for the candidates of a cell with 2 candidates, and {three} for"
    assert f"{words} those of a cell with 3." in flat
    assert all(part["cell"]["2"][0] < 0 < part["cell"]["3"][0] for part in costs)
    words = f"Its searches take back {-change('cost'):.0f}% fewer guesses than those of the"
    words += f" teacher ({span([-change('cost', line) for line in full])}% by seed). It is right"
    words += f" about as often as the rule of the teacher ({right('cost'):.0f}% and"
    words += f" {right('teacher'):.0f}%), and a wrong guess costs {under('cost'):.1f} guesses"
    assert f"{words} and not {under('teacher'):.1f}." in flat
    assert abs(right("cost") - right("teacher")) < 1
    # The table with random guesses in the place of the rule of the teacher, and its rule.
    other = [line["costs_random"] for line in full]
    words = f"No rule of the teacher is in this table ({span([part['states'] for part in other])}"
    words += f" states, {span([part['rows'] for part in other])} rows from"
    assert f"{words} {span([part['guesses'] for part in other])} candidates)." in flat
    assert all(7000 < part["states"] < 9000 and part["rows"] > 100 for part in other)
    seeds = span([-change("cost_random", line) for line in full])
    words = "The rule `cost_random` does the same with the table `costs_random`. Its searches"
    words += f" take back {-change('cost_random'):.0f}% fewer guesses than those of the teacher"
    times = total("random", "backs") / total("teacher", "backs")
    words += f" ({seeds}% by seed). The rule `random` itself, from which this table is made,"
    assert f"{words} takes back {times:.1f} times the guesses of the teacher." in flat
    assert all(change("cost_random", line) < -40 for line in full) and times > 3
    lowest = [row[0] for part in other for row in part["best"]]
    assert len(lowest) == 24 and all(2 in row[:2] for row in lowest)
    assert all(row[1] < 0 for part in other for row in part["best"])
    words = "In each of the 24 best rows of the table `costs_random`, a cause of the candidate"
    words += f" has 2 candidates: its cell in {sum(row[0] == 2 for row in lowest)} rows, and one"
    assert f"{words} of its three other causes in {sum(row[1] == 2 for row in lowest)}." in flat
    best = [row[0] for part in costs for row in part["best"]]
    # In each best row the digit has 2 places in one of the three other causes.
    assert len(best) == 24 and all(row[1] == 2 for row in best)
    assert all(row[1] < 0 for part in costs for row in part["best"])
    pair = sum(row[0] == 2 for row in best)
    assert f"and in {pair} of these 24 rows its cell has 2 candidates." in flat
    words = f"Its searches take back {-change('removes'):.0f}% fewer guesses. It is right in"
    words += f" {right('removes'):.0f}% of its guesses only, and a wrong guess of it costs"
    assert f"{words} {under('removes'):.1f} guesses." in flat
    assert right("removes") < right("teacher") - 5
    # The guesses taken back are the wrong guesses times the cost of each: neither number
    # alone gives the order of the rules.
    words = f"a wrong guess of the rule `random` costs {under('random'):.1f} guesses, fewer than"
    words += f" one of the rule `answers` ({under('answers'):.1f}), and the rule `random` makes"
    assert f"{words} more of them." in flat and under("random") < under("answers")
    wrong = {rule: total(rule, "fits") - total(rule, "right") for rule in ("random", "answers")}
    assert wrong["random"] > 2 * wrong["answers"]
    assert total("random", "backs") > 2 * total("answers", "backs")
    # The order of the cells.
    assert f"the count does not change ({change('column'):+.1f}%)." in flat
    assert all(abs(change("column", line)) < 1 for line in full)
    assert f"the searches take back {-change('shuffled'):.0f}% fewer guesses." in flat
    words = f"changes little ({change('fewest'):+.1f}%), and so does the first cause with the"
    assert f"{words} fewest candidates (`cause`, {change('cause'):+.1f}%)." in flat
    # The short results, and the README of the repository.
    numbers = (right("answers"), right("teacher"), change("answers"), -change("cost"))
    numbers += (-change("cost_random"),)
    words = "In such states it is right in {:.0f}% of its guesses, and the rule of the teacher in"
    words += " {:.0f}%. The searches of this rule still take back {:.0f}% more guesses than those"
    assert words.format(*numbers[:3]) + " of the teacher." in flat
    words = f"A rule from a table of these costs takes back {numbers[3]:.0f}% fewer guesses than"
    assert f"{words} the rule of the teacher." in flat
    words = "With random guesses in its place, the rule from the table takes back"
    words += f" {numbers[4]:.0f}% fewer. The rule of the teacher with the cells in a random order"
    assert f"{words} takes back {-change('shuffled'):.0f}% fewer." in flat
    assert "it ran 6,000 puzzles of 81 cells with each of 12 rules of the guess." in flat
    assert "- `guess.py`: runs a plain search with 12 rules of the guess" in flat
    assert len(guess.RULES) == 12
    whole = " ".join((REPO_DIR / "README.md").read_text().split())
    words = "is right in {:.0f}% of its guesses where a digit can be right, and the rule of the"
    words += " teacher in {:.0f}%. On 6,000 puzzles, the searches of that rule still take back"
    words += " {:.0f}% more guesses than those of the teacher."
    assert words.format(*numbers[:3]) in whole
    words = "A rule from a table of these costs takes back {:.0f}% fewer guesses than the rule of"
    words += " the teacher, and {:.0f}% fewer if random guesses are in the place of the rule of"
    assert words.format(*numbers[3:]) + " the teacher in the count." in whole
