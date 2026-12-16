"""Tests of the experiment `experiments/answer_targets`: the causes of a conflict of Sudoku that
answers alone give, and the targets that a puzzle and its answer give."""

import importlib
import json
import re
import sys

import numpy as np
import pytest

from bdh_sudoku.backtracking import answers as bdh_answers
from bdh_sudoku.backtracking import inner, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "answer_targets"
SIZE = shared.Sizes(2, 3, 4, 5, 8)
SCRIPTS = ("answers", "rate", "causes", "table", "model_run", "look", "writes", "other_rules")
SCRIPTS += ("module", "repeats")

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
    scripts, monkeypatch, capsys
):
    """`module.py`: `inner.train` does the work, with the two chains of `inner.ANSWER_CHAINS`
    that have the source "answers". The script puts nothing in the place of a function of
    the module, and it counts the seeds with a solved chain."""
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
    # A chain of the teacher, a key that the script does not have, and a seed or a chain
    # twice: the last line counts seeds.
    wrong = ((["chains=guess"], "with the source `answers`"), (["soft=1"], "no key `soft`"))
    wrong += ((["seeds=1,2,1"], "is there twice"), (["chains=conflict,conflict"], "is there twice"))
    for keys, why in wrong:
        monkeypatch.setattr(sys, "argv", ["module.py", *keys])
        with pytest.raises(SystemExit, match=why):
            module.main()
    assert len(calls) == 1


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
    facts = [fact for fact in run["weights"]["sudoku-3"]["chains"] if fact["source"] == "answers"]
    assert [fact["chain"] for fact in facts] == list(chains)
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
