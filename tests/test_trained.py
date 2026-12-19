"""Tests of the rules that the model for three tasks learns from the normal programs.

The tests train a small model on the CPU: a Sudoku of 16 cells, a maze of 3 rows and 4 columns,
and formulas with 5 variables. They compare the teacher of the training with the three normal
programs and with the hand-written weights, and they run the trained model against the programs.
"""

import json
import types

import numpy as np
import pytest
from made_up import random_clues, random_solutions
from test_relayed import made_up_rule

from bdh_sudoku.backtracking import circuit, graph, maze, relayed, sat, shared, trained
from bdh_sudoku.backtracking import trained_report as report
from bdh_sudoku.backtracking.fast import FastKernel
from bdh_sudoku.backtracking.search import search
from bdh_sudoku.paths import REPO_DIR

# A limit of rounds for the runs of the tests: an endless run fails a test and does not block it.
LIMIT = 5_000_000

# The sizes of the small model.
SIZE = shared.Sizes(2, 3, 4, 5, 8)

# The blocks of the small model whose learned weights are not the hand-written weights. They
# give the same numbers in each example (see `test_the_training_learns_each_block_exactly`).
OTHER_WEIGHTS = {
    ("sudoku", "kinds"),
    ("sudoku", "pick_open"),
    ("sudoku", "can_branch"),
    ("maze", "move"),
    ("maze", "can_move"),
}


def build(size):
    return shared.build(size.rows, size.columns, size.variables, size.clauses, order=size.order)


@pytest.fixture(scope="module")
def written():
    """The small model with the hand-written weights."""
    return build(SIZE)


@pytest.fixture(scope="module")
def lesson():
    """The learned weights of the small model and the facts of the training, on the CPU."""
    numbers = {"searches": 150, "random": 10_000, "practice": 10_000}
    return trained.train(SIZE, steps=1500, batch=1024, device="cpu", **numbers)


def block_of(task, name):
    return next(block for block in trained.BLOCKS[task] if block.name == name)


def hand_store(*sizes):
    """Return a store with the hand-written weights of the models with these sizes."""
    store = {}
    for size in sizes:
        model = build(size)
        for task in trained.TASKS:
            store[trained.key(task, size)] = {
                block.name: trained.hand(model, task, block) for block in trained.BLOCKS[task]
            }
    return store


def edges(model):
    """Return the edges of gx of a model as a set of (target, source, weight)."""
    return set(zip(model.gx_target.tolist(), model.gx_source.tolist(), model.gx_weight.tolist()))


def test_the_steps_make_the_guesses_of_the_programs():
    for order in (2, 3):
        puzzles, grids = trained.sudoku_puzzles(12, order, seed=3)
        assert puzzles.shape == grids.shape == (12, order**4)
        assert ((puzzles == 0) | (puzzles == grids)).all() and (puzzles == 0).any()
        for clues in puzzles:
            mine, theirs = [], []
            answer, states = trained.sudoku_steps(clues, order, mine)
            solution = search(clues, order=order, events=theirs)[0]
            assert mine == theirs and (answer == solution).all()
            side = order * order
            assert states["alive"].shape == (len(states["decide"]), side * side, side)
            # The first state has the clues, each one for its cell and its digit. Each state
            # after a guess has this guess, in the order of the guesses.
            given = np.zeros((side * side, side), dtype=bool)
            given[np.flatnonzero(clues), clues[clues > 0] - 1] = True
            assert (states["recall"][0] == given).all() and not states["recall"][1:].any()
            _, cells, digits = np.nonzero(states["decide"])
            guesses = [(cell, digit) for kind, cell, digit in mine if kind == "guess"]
            assert list(zip(cells.tolist(), digits.tolist(), strict=True)) == guesses
    # Two clues with the same digit in one row: there is no solution.
    clues = np.zeros(16, dtype=np.uint8)
    clues[:2] = 1
    mine, theirs = [], []
    assert trained.sudoku_steps(clues, 2, mine)[0] is None
    assert search(clues, order=2, events=theirs)[0] is None and mine == theirs

    size = shared.Sizes(2, 5, 7, 9, 30)
    moved = solved = 0
    for grid in trained.problems("maze", size, 60, seed=4):
        mine, theirs = [], []
        way, states = trained.maze_steps(grid, mine)
        assert way == maze.escape(grid, events=theirs) and mine == theirs
        assert states["here"].sum(axis=1).tolist() == [1] * len(states["here"])
        moved += bool(mine)
        solved += way is not None
    assert moved > 40 and 10 < solved < 60

    solvable = guessed = 0
    for formula in trained.problems("sat", size, 80, seed=5):
        mine, theirs = [], []
        values, states = trained.sat_steps(formula, size.variables, size.clauses, mine)
        assert values == sat.dpll(formula, size.variables, events=theirs) and mine == theirs
        assert states["tight"].shape == (len(states["alive"]), size.clauses)
        solvable += values is not None
        guessed += bool(mine)
    assert 10 < solvable < 80 and guessed > 40
    with pytest.raises(ValueError, match="2 clauses at most"):
        trained.sat_steps([[1], [2], [3]], 3, 2)
    # 128 clauses force one literal. This count is too large for a number of one byte.
    formula = [[1]] * 128
    mine, theirs = [], []
    values, states = trained.sat_steps(formula, 2, 128, mine)
    assert values == sat.dpll(formula, 2, events=theirs) and mine == theirs
    assert len(mine) == 1 and states["force"].max() == 128
    roles = trained.roles_of("sat", states, {})
    assert roles["falsify"].max() == 128 and roles["falsify"].dtype == np.int16
    assert roles["free"].dtype == np.int8
    assert trained._table(np.array([[127, -128]])).dtype == np.int8
    assert trained._table(np.array([[True]])).dtype == np.int8
    assert trained._table(np.array([[40_000.0]])).tolist() == [[40_000]]


def test_the_roles_are_the_numbers_of_the_hand_written_neurons(written):
    """The teacher of the training and the hand-written weights give the same numbers."""
    for task in trained.TASKS:
        roles = trained.task_roles(task, SIZE, searches=40, random=3000, seed=21)
        for block in trained.BLOCKS[task]:
            sets = [trained.examples(block, roles)]
            more = trained.practice(task, block, SIZE, 2000, seed=22)
            assert (more is None) == (not block.practice)
            if more is not None:
                sets.append(trained.examples(block, more))
            weights = trained.hand(written, task, block)
            for inputs, targets in sets:
                x = inputs.astype(np.int64) @ weights.T
                assert ((x if block.linear else np.maximum(x, 0)) == targets).all(), block.name
                assert targets.any() and inputs.shape[1] == weights.shape[1]
                assert not block.bias or (inputs[:, -1] == 1).all()
    # A block reads only its source groups. The other inputs of its neurons stay hand-written.
    assert trained.other_inputs(written, "sudoku", block_of("sudoku", "naked")) == 0
    assert trained.other_inputs(written, "sudoku", block_of("sudoku", "writes")) > 0
    assert trained.other_inputs(written, "maze", block_of("maze", "enters")) > 0
    targets, sources = trained.neurons(written, "maze", block_of("maze", "option"))
    assert sources[-1] == written.groups["maze.on"] and len(targets) == 3 * 4 * 4


def test_the_made_up_examples():
    states = trained.sudoku_random(600, 2, seed=31)
    assert {name: value.shape for name, value in states.items()} == {
        "alive": (600, 16, 4),
        "recall": (600, 16, 4),
        "decide": (600, 16, 4),
    }
    roles = trained.roles_of("sudoku", states, {"order": 2})
    kind = np.minimum(np.arange(600) % 6, 3)
    sound = roles["sound"][:, 0]
    # A correct grid with more candidates has no conflict. One fault makes a conflict.
    assert sound[kind == 1].all() and not sound[kind == 2].any()
    assert sound[kind == 0].mean() < 0.5
    # In the states for the choice of the guess, each cell is the picked cell in some states.
    picked = (roles["pick_pair"] + roles["pick_open"])[kind == 3]
    assert picked.sum(axis=1).max() == 1 and picked.any(axis=0).all()
    assert roles["pick_pair"][kind == 3].any() and roles["pick_open"][kind == 3].any()
    assert states["decide"].sum(axis=(1, 2)).max() == 1 and states["recall"].any()

    picks = trained.sudoku_picks(4000, 2, seed=32)
    assert (picks["pair"] <= picks["open"]).all()
    assert picks["pick_pair"].sum(axis=1).max() == picks["pick_open"].sum(axis=1).max() == 1
    assert not (picks["pick_pair"].any(axis=1) & picks["pick_open"].any(axis=1)).any()
    # Each pair of cells is alone in some examples.
    two = picks["open"][picks["open"].sum(axis=1) == 2]
    assert len(np.unique(two, axis=0)) == 16 * 15 // 2

    digits = trained.sudoku_digits(4000, 2, seed=33)
    marks = digits["pick_pair"] + digits["pick_open"]
    assert marks.max() == 1 and (marks.sum(axis=1) > 1).mean() > 0.5
    assert (digits["branch"] <= digits["cand"]).all() and digits["branch"].any(axis=0)[:3].all()
    # The candidates of a practice example are random. The last digit is the guess of a cell
    # if the cell is picked and has only this candidate.
    cand, branch = digits["cand"].reshape(-1, 16, 4), digits["branch"].reshape(-1, 16, 4)
    only = (marks == 1) & (cand.sum(axis=2) == 1) & (cand[:, :, 3] == 1)
    assert only.any() and (branch[:, :, 3] == only).all()
    # In a state, a guess is the smallest of 2 or more candidates: never the last digit.
    roles = trained.task_roles("sudoku", SIZE, searches=30, random=3000, seed=40)
    assert roles["branch"].any() and not roles["branch"].reshape(-1, 16, 4)[:, :, 3].any()

    places = trained.maze_places(2000, 3, 4, seed=34)
    assert (places["here"].sum(axis=1) > 1).mean() > 0.5 and places["option"].any(axis=0).sum() > 30
    # The roles for one place of the search are not in these examples.
    assert set(places) == {"here", "free", "option", "move"}
    for name, cells in (("maze", 12), ("sat", 10)):
        random = trained.random_states(name, SIZE, 500, seed=35)
        assert len(random["alive" if name == "sat" else "here"]) == 500
        assert random["alive" if name == "sat" else "free"].shape == (500, cells)

    for grid in trained.problems("maze", SIZE, 30, seed=36):
        assert grid.shape == (3, 4)
        assert (grid == maze.START).sum() == (grid == maze.GOAL).sum() == 1
    for formula in trained.problems("sat", SIZE, 30, seed=37):
        assert len(sat.literals_of(formula, SIZE.variables)) <= SIZE.clauses
    assert len(trained.problems("sudoku", SIZE, 7, seed=38)) == 7
    # A search gives a part of its states only.
    few = trained.search_states("maze", SIZE, 20, seed=39, keep=3)
    assert 20 <= len(few["here"]) <= 60
    assert len(trained.search_states("maze", SIZE, 20, seed=39)["here"]) > len(few["here"])


def test_the_training_of_one_block(monkeypatch):
    rng = np.random.default_rng(41)
    inputs = (rng.random((4000, 7)) < 0.5).astype(np.int8)
    inputs[:, -1] = 1
    # A neuron that fires if the first two inputs are active, and a neuron that counts.
    both = np.maximum(inputs[:, 0] + inputs[:, 1] - 1, 0)
    count = np.maximum(inputs[:, 2:5].sum(axis=1) - 1, 0)
    targets = np.stack([both, count], axis=1).astype(np.int8)
    weights = trained.learn(inputs, targets, linear=False, steps=1000, batch=512, device="cpu")
    assert weights.dtype == np.int64
    assert weights.tolist() == [[1, 1, 0, 0, 0, 0, -1], [0, 0, 1, 1, 1, 0, -1]]
    assert trained.wrong(weights, inputs, targets, False, "cpu") == (0, 0)
    weights[0, 0] = 2
    examples, values = trained.wrong(weights, inputs, targets, False, "cpu")
    assert examples == values == int(inputs[:, 0].sum())
    # A block that learns a sum with no relu.
    sums = np.stack([2 * inputs[:, 0] + inputs[:, 3], inputs[:, 5] - inputs[:, 1]], axis=1)
    weights = trained.learn(inputs[:, :6], sums, linear=True, steps=1000, batch=512, device="cpu")
    assert weights.tolist() == [[2, 0, 0, 1, 0, 0], [0, -1, 0, 0, 0, 1]]
    assert trained.wrong(weights, inputs[:, :6], sums, True, "cpu") == (0, 0)
    counts = trained.wrong(weights, inputs[:, :6], sums, False, "cpu")
    assert counts[0] > 0 and trained.wrong(weights, inputs[:, :6], sums, False, "cpu", 7) == counts
    # The check is exact for sums below 2**24 only.
    large = np.array([[2**24, 1 - 2**24]])
    one = np.ones((1, 1), dtype=np.int8)
    with pytest.raises(ValueError, match="too large for an exact check"):
        trained.wrong(large, np.ones((1, 2), dtype=np.int8), one, True, "cpu")
    small = np.array([[2**22 + 1, -(2**22)]])
    assert trained.wrong(small, np.ones((1, 2), dtype=np.int8), one, True, "cpu") == (0, 0)

    # A block with more examples than the memory uses a part of them. The limit counts
    # bytes: numbers of two bytes give a half of the examples.
    block = block_of("sat", "writes")
    roles = trained.task_roles("sat", SIZE, searches=20, random=500, seed=42)
    whole = trained._block_examples("sat", block, SIZE, roles, 0, seed=1)
    monkeypatch.setattr(trained, "MEMORY", 100 * (whole[0][:1].nbytes + whole[1][:1].nbytes))
    assert len(whole[0]) > 500
    assert len(trained._block_examples("sat", block, SIZE, roles, 0, seed=1)[0]) == 100
    wide = {name: value.astype(np.int16) for name, value in roles.items()}
    assert len(trained._block_examples("sat", block, SIZE, wide, 0, seed=1)[0]) == 50
    with pytest.raises(ValueError, match="1 made-up problem or more"):
        trained.train(SIZE, searches=0)
    with pytest.raises(ValueError, match="5 random states"):
        trained.kinds(SIZE, random=4)


def test_the_training_learns_each_block_exactly(lesson, written):
    learned, facts = lesson
    names = [(task, block.name) for task in trained.TASKS for block in trained.BLOCKS[task]]
    assert list(learned) == [(fact["task"], fact["block"]) for fact in facts] == names
    for fact in facts:
        # The rounded weights give each example exactly: the examples of the training, and
        # the examples of the test, which are another draw. Some of them can be equal to
        # examples of the training.
        assert fact["wrong_examples"] == fact["wrong_values"] == 0, fact
        assert fact["test_wrong_examples"] == fact["test_wrong_values"] == 0, fact
        assert fact["examples"] > fact["test_examples"] > 1000 and fact["weights"] > 0
    for task in trained.TASKS:
        blocks = {name: weights for (other, name), weights in learned.items() if other == task}
        for fact in trained.against_hand(written, task, blocks):
            # Most blocks learn the hand-written weights. The other blocks learn weights
            # that are different and give the same numbers.
            other = (task, fact["block"]) in OTHER_WEIGHTS
            assert (fact["differ"] > 0) == other, fact
            assert fact["hand_weights"] > 0
    # Two of these blocks. A cell with 2 candidates has `two_up` 1 and `three_up` 0, and one
    # with 3 candidates has 2 and 1. The hand-written weight from `three_up` is -4. The
    # training finds that -2 is sufficient.
    kinds = learned["sudoku", "kinds"]
    assert kinds[0, 0] == 1 and kinds[0, 16] == -2
    assert trained.hand(written, "sudoku", block_of("sudoku", "kinds"))[0, 16] == -4
    # `pick_open` of a cell needs no weight from `pair` of a cell before it: `open` of this
    # cell stops it already. The hand-written weights have -1 from each `pair`.
    pick_open = learned["sudoku", "pick_open"]
    assert not pick_open[5, 16 : 16 + 5].any() and (pick_open[5, 16 + 5 :] == -1).all()
    assert (pick_open[5, :5] == -1).all() and pick_open[5, 5] == 1 and not pick_open[5, 6:16].any()


def test_the_trained_model_makes_the_guesses_of_the_programs(lesson, written):
    model = trained.wire(written, lesson[0])
    assert model.count == written.count and model.groups.keys() == written.groups.keys()
    assert edges(model) != edges(written)
    inside = sum(int(np.count_nonzero(weights)) for weights in lesson[0].values())
    # More than a half of the edges of gx are learned. The other graphs are the hand-written
    # ones.
    assert inside > len(model.gx_weight) / 2
    for name in ("gy_target", "gy_value", "gy_weight", "gs_value", "gs_key", "encoder", "drive"):
        assert (getattr(model, name) == getattr(written, name)).all()
    fast, alone = FastKernel(model), FastKernel(circuit.build(order=2))

    clues = trained.sudoku_puzzles(60, 2, seed=51, least=0.1, most=0.4)[0]
    answers = np.stack([search(line, order=2)[0] for line in clues])
    counts = shared.compare_puzzles(fast, alone, clues, answers, 60, LIMIT)
    assert counts["puzzles"] == counts["stopped"] == counts["solved"] == 60
    assert counts["same_as_alone"] == counts["compared_guesses"] == counts["same_guesses"] == 60
    assert counts["guesses_max"] > 0

    mazes = maze.random_mazes(300, 3, 4, seed=52)
    counts = shared.compare_mazes(fast, mazes, LIMIT)
    assert counts["mazes"] == counts["stopped"] == 300
    assert counts["same_answer"] == counts["same_moves"] == 300 and 50 < counts["way_out"] < 300

    formulas = sat.mixed_formulas(150, 5, 0, 8, seed=53)
    formulas += sat.random_formulas(150, 5, 5, 8, seed=54)
    counts = shared.compare_formulas(fast, formulas, LIMIT)
    assert counts["formulas"] == counts["stopped"] == 300
    assert counts["same_answer"] == counts["same_guesses"] == 300
    assert counts["satisfied"] == counts["solvable"] and 100 < counts["solvable"] < 300

    # Each output of each neuron in each round: the maze and SAT are the same as with the
    # hand-written weights. `can_branch` of Sudoku has no weight from the `branch` neurons of
    # the last digit, which can fire between two states.
    check = report.rounds_check(written, model, count=4)
    assert [check[task]["runs"] for task in trained.TASKS] == [4, 4, 4]
    assert check["maze"]["differ"] == check["sat"]["differ"] == 0
    assert set(check["sudoku"]["groups"]) <= {"sudoku.can_branch"}
    text = report.rounds_text(check)
    assert f"- **The maze.** 4 runs, {check['maze']['rounds']:,} rounds in all. Each output" in text
    assert "Each output of each neuron in each round is the same." in text
    # A model with no rule for a cell with one candidate does other things.
    naked = np.zeros_like(lesson[0]["sudoku", "naked"])
    check = report.rounds_check(written, trained.wire(model, {("sudoku", "naked"): naked}), count=4)
    assert check["sudoku"]["differ"] == 4 and check["sudoku"]["groups"]["sudoku.naked"] > 0
    assert check["maze"]["differ"] == check["sat"]["differ"] == 0
    assert "In 4 of the runs, some outputs are not the same." in report.rounds_text(check)

    # Weights that are not exact can make a run with no end. A limit ends such a run, and it
    # counts as a run that did not stop.
    enters = np.zeros_like(lesson[0]["maze", "enters"])
    broken = FastKernel(trained.wire(model, {("maze", "enters"): enters}))
    counts = shared.compare_mazes(broken, mazes[:60], 3000)
    assert counts["stopped"] < 60 and counts["same_moves"] <= counts["stopped"]
    assert counts["rounds_max"] == 3000


def test_the_experiment_with_the_kinds_of_examples():
    seen = []
    numbers = {"searches": 60, "random": 4000, "practice": 4000}
    options = {"steps": 600, "batch": 512, "patience": 1, "device": "cpu"}
    facts = trained.kinds(SIZE, ("maze",), report=seen.append, **numbers, **options)
    assert seen == facts
    # A block has one training for each set of kinds, and none with practice examples if it
    # has none.
    assert [(fact["block"], tuple(fact["with"])) for fact in facts] == [
        (block.name, chosen)
        for block in trained.BLOCKS["maze"]
        for chosen in trained.SETS
        if block.practice or "practice" not in chosen
    ]
    for fact in facts:
        block = block_of("maze", fact["block"])
        last = len(fact["with"]) == (3 if block.practice else 2)
        assert list(fact["tests"]) == list(trained.KINDS[: 3 if block.practice else 2])
        assert fact["tests"]["random"]["examples"] == 800
        assert not block.practice or fact["tests"]["practice"]["examples"] == 800
        assert fact["task"] == "maze" and fact["wrong_examples"] == 0
        # The examples of each more kind come to the ones before.
        more = 4000 * (len(fact["with"]) - 1)
        assert fact["examples"] == facts[0]["examples"] + more > more
        # With each kind of example, a block is exact in each test.
        assert not last or not any(part["wrong_examples"] for part in fact["tests"].values())
    # `option` learns a wrong rule from the states of searches: it is right in these states,
    # and wrong in most practice examples.
    assert facts[0]["tests"]["practice"]["wrong_examples"] > 400
    assert facts[1]["tests"]["practice"]["wrong_examples"] > 400

    result = {"blocks": facts}
    table = report.kinds_table(result).splitlines()
    assert table[0] == (
        "| Examples of the training | Exact on its own examples | Test: other states of "
        "searches | Test: other random states | Test: other practice examples |"
    )
    assert table[2].startswith("| States of searches | 5 of 5 | ")
    assert table[2].endswith("| 0 of 2 |")
    assert table[4] == (
        "| States of searches, random states, practice examples | 5 of 5 | 5 of 5 | 5 of 5 | "
        "2 of 2 |"
    )
    blocks = report.kinds_blocks_table(result)
    assert "| The maze | `option` | states of searches | 0 | " in blocks
    assert blocks.splitlines()[0].startswith("| Task | Block | Trained with | Wrong: its own")
    # A training that is exact in each test is not in the second table.
    assert "`arrived`" not in blocks
    assert report._share({"wrong_examples": 1, "examples": 100_000}) == "<0.01%"
    assert report._share({"wrong_examples": 25, "examples": 1000}) == "2.5%"
    assert report._share({"wrong_examples": 0, "examples": 1000}) == "0"
    text = report.kinds_text(result)
    last = "- **Trained with: states of searches, random states, practice examples.** Blocks "
    assert last + "with a wrong example in the states of other searches: 0 of 5." in text
    # A training with wrong examples of its own did not end. The texts say so.
    worse = [dict(fact) for fact in facts]
    worse[0] = worse[0] | {"wrong_examples": 3}
    worse[0]["tests"] = worse[0]["tests"] | {"searches": {"examples": 9, "wrong_examples": 1}}
    text = report.kinds_text({"blocks": worse})
    assert "For 1 of them, the training did not end" in text
    table = report.kinds_table({"blocks": worse}).splitlines()
    assert table[2].startswith("| States of searches | 4 of 5 | ")
    row = f"| `option` | states of searches | {report._share(worse[0])} | 11% |"
    assert row in report.kinds_blocks_table({"blocks": worse})


def test_the_texts_of_the_notebook(lesson, written):
    learned, facts = lesson
    text = report.small_text(written, learned, facts)
    assert "1,725 neurons" in text and "**24 of the 24 blocks give" in text
    assert "19 blocks learned the hand-written weights" in text
    parts = report.parts_text(written, learned)
    assert "**782** of them are rule neurons" in parts
    assert "712 inputs of rule neurons from the search and from the memory" in parts
    assert f"gx has {len(written.gx_weight):,} edges" in parts
    for task in trained.TASKS:
        table = report.blocks_table(task)
        assert len(table.splitlines()) == 2 + len(trained.BLOCKS[task])
    assert "| `option` | The search is in the cell" in report.blocks_table("maze")
    assert "`here`, `free` and a threshold | its input x | yes |" in report.blocks_table("maze")
    assert "| a sum with no relu | no |" in report.blocks_table("sat")
    # The list of the sources has each group that a block reads and that no block learns.
    for task in trained.TASKS:
        read = {name for block in trained.BLOCKS[task] for name in block.sources}
        learn = {name for block in trained.BLOCKS[task] for name in block.targets}
        assert set(report.SOURCES[task]) == read - learn
    sources = report.sources_text()
    assert "- **The maze.** `here`: The search is in the cell.; `free`: " in sources
    assert "`tight`: A number for the clause" in sources and "`force` of SAT is a block" in sources
    assert set(report.MEANING) == {
        (task, block.name) for task in trained.TASKS for block in trained.BLOCKS[task]
    }

    naked = report.neuron_text(written, "sudoku", "naked", learned["sudoku", "naked"], 0)
    assert "The neuron `sudoku.naked[0,0]` can read 64 neurons" in naked
    assert "- weight +1 from `sudoku.cand[0,0]`\n- weight -1 from `sudoku.cand[0,1]`" in naked
    move = report.neuron_text(written, "maze", "move", learned["maze", "move"], 22)
    assert "- weight -1 from `maze.option[5,0]`, `maze.option[5,1]`" in move

    # The third state of the search of the maze of the notebook.
    grid, roles = report.maze_example(report.MAZE, 2)
    assert grid.shape == (3, 4)
    table = report.roles_table(written, "maze", roles, ("here", "option", "move", "can_move"))
    assert "| `here` | 12 | `maze.here[5]` |" in table
    assert "| `option` | 48 | `maze.option[5,1]`, `maze.option[5,2]` |" in table
    assert "| `move` | 48 | `maze.move[5,1]` |" in table
    sudoku = trained.roles_of("sudoku", trained.sudoku_random(6, 2, seed=81), {"order": 2})
    counts = report.roles_table(written, "sudoku", sudoku, ("two_up", "pick_pair"), 3)
    assert " = 2" in counts or " = 3" in counts
    figure, caption = report.maze_figure(report.MAZE, 2)
    assert figure.get_label() == "trained_maze_examples" and "A dot is a place" in caption
    assert len(figure.axes) == 2

    for task, name in (("sudoku", "pick_open"), ("maze", "option"), ("sat", "pick")):
        figure, caption = report.weights_figure(written, learned, task, name)
        assert figure.get_label() == f"trained_weights_{task}_{name}"
        same = (task, name) not in OTHER_WEIGHTS
        assert ("The two tables are the same." in caption) == same
    caption = report.weights_figure(written, learned, "sudoku", "pick_open")[1]
    assert "differ in 120 places" in caption
    figure, _ = report.weights_figure(written, learned, "sudoku", "writes", shown=(20, 30))
    assert figure.axes[0].images[0].get_array().shape == (20, 30)

    differences = report.differences_text(written, learned)
    assert "from `three_up` is -4. The training found -2." in differences
    assert "have 120 such weights. The training has 0 of them, and 272 weights" in differences
    assert "of the 64 `branch` neurons. 16 of them are for the largest digit." in differences
    assert "`move` has 68 learned weights, and 120 hand-written ones." in differences
    assert "`pick` (SAT)" not in differences
    store = {trained.key(task, SIZE): {name: learned[task, name]} for task, name in learned}
    for (task, name), weights in learned.items():
        store[trained.key(task, SIZE)][name] = weights
    assert list(trained.weights_of(store, SIZE)) == list(learned)
    # A store with a part of the blocks gives no weights: no text can call the hand-written
    # weights of the other blocks learned.
    part = {name: dict(blocks) for name, blocks in store.items()}
    del part[trained.key("sudoku", SIZE)]["naked"]
    with pytest.raises(ValueError, match="do not have each block"):
        trained.weights_of(part, SIZE)
    part = {name: blocks for name, blocks in store.items() if name != trained.key("sat", SIZE)}
    with pytest.raises(ValueError, match="There are no trained weights"):
        trained.weights_of(part, SIZE)
    assert "**`move` for the grid 3 by 4.** 68 weights." in report.move_text(store)
    assert "No weight comes from another cell." in report.move_text(store)
    # The neuron `move[5,3]` goes left from the cell 5. The option `option[0,1]` points from
    # the cell 0 to the cell 1, which is the neighbor of the cell 5 in the direction 0: a
    # negative weight from it changes no number.
    far = {"maze-3x4": {"move": learned["maze", "move"].copy()}}
    far["maze-3x4"]["move"][23, 1] = -1
    assert "and 1 come from an `option` neuron of another cell" in report.move_text(far)
    assert "Thus these weights change no number in a state of the search." in report.move_text(far)
    # A positive weight is not of this kind, and a weight from an option that points to a
    # later neighbor of the cell (`option[8,1]` for `move[5,1]`) or to no neighbor of the cell
    # (`option[11,0]` for `move[5,3]`, `option[5,0]` for `move[0,1]`) is not.
    for neuron, source, weight in ((23, 1, 1), (21, 33, -1), (23, 44, -1), (1, 20, -1)):
        other = {"maze-3x4": {"move": learned["maze", "move"].copy()}}
        other["maze-3x4"]["move"][neuron, source] = weight
        assert "**1 of them are NOT of the kind" in report.move_text(other), (neuron, source)
    near = report._near(3, 4)
    assert near[5].tolist() == [1, 6, 9, 4] and near[0].tolist() == [-1, 1, 4, -1]
    assert near[11].tolist() == [7, -1, -1, 10]

    check = report.small_check(trained.wire(written, learned), SIZE, count=40)
    assert "**Sudoku of 4 by 4.** 40 puzzles." in check
    assert "the same order on 40. The puzzle" in check
    assert "the same moves in the same order on 40." in check
    assert "the same guesses in the same order on 40." in check
    # A model with 2 variables has no formula with 3 different variables in a clause.
    tiny = shared.Sizes(2, 3, 4, 2, 8)
    model = trained.trained_model(hand_store(tiny), 3, 4, 2, 8, order=2)
    check = report.small_check(model, tiny, 6)
    assert "**Formulas with 2 variables.** 6 formulas" in check
    assert "the same guesses in the same order on 6." in check

    blocks = [fact for fact in facts if fact["task"] == "maze"]
    more = {name: weights for (task, name), weights in learned.items() if task == "maze"}
    plain = report.training_table(blocks, hand=False)
    assert "| `option` | 48 | 25 | 20,639 | 0 | 4,178 | 0 | 102 |" in plain
    hand = trained.against_hand(written, "maze", more)
    both = [fact | other for fact, other in zip(blocks, hand, strict=True)]
    assert "| 0 | 102 | 102 | yes |" in report.training_table(both)
    assert "| 0 | 68 | 120 | no |" in report.training_table(both)
    training = {
        "options": trained.TRAINING,
        "weights": {
            "maze-3x4": {"seconds": 90, "blocks": both},
            "sat-5x8": {"seconds": 30, "blocks": [dict(both[0], differ=0)]},
        },
    }
    text = report.training_text(training)
    assert "The script trained 6 blocks" in text and "**6 of them give each example" in text
    assert "the weights `maze-3x4` and `sat-5x8`" in text
    assert "4 blocks learned the hand-written weights" in text and "took 2 minutes" in text
    examples = report.examples_text(training | {"weights": {"maze-3x4": {"blocks": both}}}, SIZE)
    assert "2,000 made-up problems, 600,000 random states" in examples
    assert "- **The maze.** 10,639 examples for a block, and 20,639 for a block with" in examples
    assert "The test has 2,178 examples or more for a block." in examples
    assert "2 blocks learned other weights that give the same numbers" in text
    assert "NOT exact" not in text
    # A block with a wrong example does not count as a block with the same numbers.
    both[1]["test_wrong_examples"] = 1
    text = report.training_text(training)
    assert "**5 of them give each example" in text
    assert "1 blocks learned other weights" in text and "**Blocks that are NOT exact: 1.**" in text


def test_the_problems_that_the_training_and_the_comparison_share(monkeypatch):
    monkeypatch.setattr(maze, "SETS", (("random walls", 3, 4, 300), ("corridors", 5, 7, 20)))
    monkeypatch.setattr(sat, "SETS", (("3 literals", 4, 4, 8, 100), ("mixed", 3, 0, 8, 400)))
    counts = report.overlap(SIZE, searches=100, seed=0)
    assert set(counts) == {"maze", "sat"}
    fact = counts["sat"]
    assert (fact["training"], fact["test"], fact["comparison"]) == (100, 20, 500)
    # The empty formula is a formula of the training and of the comparison.
    empty = shared.formula_text([])
    made = [shared.formula_text(one) for one in trained.problems("sat", SIZE, 100, seed=20)]
    mixed = sat.mixed_formulas(400, 3, 0, 8, sat.SEED)
    assert fact["empty"] == sum(shared.formula_text(one) == empty for one in mixed) > 0
    assert empty in made and fact["shared"] >= made.count(empty)
    assert fact["known"] >= fact["empty"] and fact["again"] <= 20
    # The second set of mazes does not fit the grid: its model has its own training problems.
    fact = counts["maze"]
    assert (fact["training"], fact["test"], fact["comparison"]) == (200, 40, 320)
    grids = [np.asarray(one).tobytes() for one in trained.problems("maze", SIZE, 100, seed=10)]
    theirs = {grid.tobytes() for grid in maze.random_mazes(300, 3, 4, maze.SEED)}
    assert fact["shared"] >= sum(grid in theirs for grid in grids)
    text = report.overlap_text(counts)
    assert "- **Sudoku.** Not counted" in text and "are the empty formula, with no clause." in text
    assert f"{counts['sat']['shared']:,} of the 100 made-up formulas of the training" in text
    # The puzzles of the comparison: three of them are puzzles of the training, and one is
    # a grid that is no puzzle. A small puzzle can be in the training two times.
    made = [np.asarray(one, dtype=np.int8) for one in trained.problems("sudoku", SIZE, 100, seed=0)]
    puzzles = [*made[:3], np.ones(16, dtype=np.int8)]
    counts = report.overlap(SIZE, 100, 0, np.stack(puzzles))
    fact = counts["sudoku"]
    both = sum(any((one == other).all() for other in puzzles) for one in made)
    known = sum(any((one == other).all() for other in made) for one in puzzles)
    assert (fact["training"], fact["comparison"]) == (100, 4) and known == 3
    assert (fact["shared"], fact["known"]) == (both, known)
    assert f"- **Sudoku.** {both} of the 100 made-up puzzles" in report.overlap_text(counts)


def test_the_weights_go_into_the_model(written):
    by_hand = {
        (task, block.name): trained.hand(written, task, block)
        for task in trained.TASKS
        for block in trained.BLOCKS[task]
    }
    # With the hand-written weights of each block, the model does not change.
    assert edges(trained.wire(written, by_hand)) == edges(written)
    assert edges(trained.wire(written, {})) == edges(written)
    # A block of zeros takes the edges of the block out of the model, and no other edge.
    naked = by_hand["sudoku", "naked"]
    without = trained.wire(written, {("sudoku", "naked"): np.zeros_like(naked)})
    assert len(without.gx_weight) == len(written.gx_weight) - np.count_nonzero(naked)
    assert edges(without) < edges(written)
    # A weight of a block with other inputs: the other inputs stay.
    writes = by_hand["sudoku", "writes"].copy()
    writes[3, 7] += 5
    changed = trained.wire(written, {("sudoku", "writes"): writes})
    targets, sources = trained.neurons(written, "sudoku", block_of("sudoku", "writes"))
    assert len(edges(changed) ^ edges(written)) in (1, 2)
    assert (targets[3], sources[7]) in {edge[:2] for edge in edges(changed) ^ edges(written)}
    with pytest.raises(ValueError, match="wrong form"):
        trained.wire(written, {("sudoku", "naked"): naked[:, :-1]})
    with pytest.raises(ValueError, match="The task sudoku has no block no such block"):
        trained.wire(written, {("sudoku", "no such block"): naked})


def test_a_table_with_few_weights():
    rows = [np.array([2, 0, 2]), np.array([1, 2])]
    columns = [np.array([3, 1, 3]), np.array([0, 3])]
    table = graph.Sparse.of((3, 4), rows, columns, [np.array([5, -2, 4]), np.array([7, -9])])
    # The values of one place add up, a sum of 0 is no weight, and the places are in the
    # order of the rows.
    dense = np.array([[0, -2, 0, 0], [7, 0, 0, 0], [0, 0, 0, 0]])
    assert table.shape == (3, 4) and np.array_equal(table.dense(), dense)
    assert (table.rows.tolist(), table.columns.tolist()) == ([0, 1], [1, 0])
    assert table.values.tolist() == [-2, 7] and table.values.dtype == np.int64
    outputs = np.array([3, 10, 100, 1000])
    assert table.times(outputs).tolist() == (dense @ outputs).tolist() == [-20, 21, 0]
    rng = np.random.default_rng(0)
    places = rng.integers(0, 50, size=(2, 400))
    large = graph.Sparse.of((50, 50), [places[0]], [places[1]], [rng.integers(-9, 9, size=400)])
    outputs = rng.integers(-2**40, 2**40, size=50)
    assert np.array_equal(large.times(outputs), large.dense() @ outputs)
    assert (large.values != 0).all() and len(large.values) < 400
    none = graph.Sparse.of((2, 5), [], [], [])
    assert none.dense().tolist() == [[0] * 5] * 2
    assert none.times(np.ones(5, dtype=int)).tolist() == [0, 0]
    one = [np.array([1])]
    for row, column in ((3, 0), (0, 4), (-1, 0)):
        with pytest.raises(ValueError, match="A weight has a place outside its table"):
            graph.Sparse.of((3, 4), [np.array([row])], [np.array([column])], one)
    with pytest.raises(ValueError, match="A weight must be a whole number"):
        graph.Sparse.of((3, 4), [np.array([0])], [np.array([0])], [np.array([0.5])])
    for row, column in ((0.0, 0), (0, 0.0)):
        with pytest.raises(ValueError, match="A place of a weight must be a whole number"):
            graph.Sparse.of((3, 4), [np.array([row])], [np.array([column])], one)
    # The places of a table with more places than 32 bits count: also from 32-bit numbers.
    last = [np.array([99_999], dtype=np.int32)]
    wide = graph.Sparse.of((100_000, 100_000), last, last, one)
    assert (wide.rows.tolist(), wide.columns.tolist()) == ([99_999], [99_999])
    assert wide.rows.dtype == wide.columns.dtype == np.int64
    # The outputs of a product are one number for each column.
    for count in (3, 5):
        with pytest.raises(ValueError, match="one number for each column of the table"):
            table.times(np.ones(count, dtype=int))
    # A sum that does not fit into 64 bits is an error, and no wrapped number.
    big, place = 2**62, [np.array([0])]
    single = graph.Sparse.of((1, 1), place, place, [np.array([big])])
    assert single.times(np.array([1])).tolist() == [big]
    for output in (2, 4, -3):
        with pytest.raises(ValueError, match="The sum of a row of the table does not fit into"):
            single.times(np.array([output]))
    assert single.times(np.array([-2])).tolist() == [-(2**63)]
    rows, columns = [np.array([0, 0, 1, 1, 1])], [np.array([0, 1, 0, 1, 2])]
    pair = graph.Sparse.of((2, 3), rows, columns, [np.array([big, big, big, -big, 5])])
    with pytest.raises(ValueError, match="The sum of a row of the table does not fit into"):
        pair.times(np.array([1, 1, 1]))
    # A sum that fits is right, also if a product or a part of the sum does not fit.
    assert pair.times(np.array([1, 0, 1])).tolist() == [big, big + 5]
    three = [np.array([0, 0, 0])], [np.array([0, 1, 2])]
    cancel = graph.Sparse.of((1, 3), *three, [np.array([big, -big, 5])])
    assert cancel.times(np.array([4, 4, 3])).tolist() == [15]
    assert cancel.times(np.array([2, 2, 1])).tolist() == [5]
    assert cancel.times(np.array([1, 3, 0])).tolist() == [-(2**63)]
    with pytest.raises(ValueError, match="The sum of a row of the table does not fit into"):
        cancel.times(np.array([3, 1, 0]))
    edge = graph.Sparse.of((1, 3), *three, [np.array([big, big - 1, 0])])
    assert edge.times(np.array([1, 1, 9])).tolist() == [2**63 - 1]
    assert edge.times(np.array([-1, -1, 9])).tolist() == [1 - 2**63]
    # A table with more places than 64 bits count is an error: two places would be one.
    with pytest.raises(ValueError, match="A table has from 0 to 2\\*\\*63 - 1 places"):
        graph.Sparse.of((2**32 + 1, 2**32), place, place, one)
    with pytest.raises(ValueError, match="A table has from 0 to"):
        graph.Sparse.of((-1, 4), [], [], [])
    assert graph.Sparse.of((2**31, 2**31), place, place, one).shape == (2**31, 2**31)


def test_a_saved_table_with_more_rows_than_32_bits_count(tmp_path):
    """A file of weights has the places of a table as 32-bit numbers, if each fits. A table
    with more rows has them as 64-bit numbers: a place would be another place if not."""
    rows, columns = [np.array([2**32, 3])], [np.array([0, 0])]
    far = graph.Sparse.of((2**32 + 1, 1), rows, columns, [np.array([7, -2])])
    near = graph.Sparse.of((5, 2**31), [np.array([4])], [np.array([2**31 - 1])], [np.array([9])])
    trained.save(tmp_path / "far.npz", {"sudoku-2": {"mark": far, "sent": near}})
    with np.load(tmp_path / "far.npz") as data:
        assert data["sudoku-2/mark/rows"].dtype == data["sudoku-2/mark/columns"].dtype == np.int64
        assert data["sudoku-2/sent/rows"].dtype == data["sudoku-2/sent/columns"].dtype == np.int32
    back = trained.load(tmp_path / "far.npz")["sudoku-2"]
    assert back["mark"].shape == far.shape and back["mark"].rows.tolist() == [3, 2**32]
    assert back["mark"].values.tolist() == [-2, 7] and back["mark"].columns.tolist() == [0, 0]
    assert back["sent"].shape == near.shape and back["sent"].columns.tolist() == [2**31 - 1]
    assert back["sent"].rows.tolist() == [4] and back["sent"].values.tolist() == [9]


def net_model(form, score=None):
    """Return the small model whose Sudoku has the net of `relayed.py` with a form."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, form, score)


def tables_of(rule, form):
    return {("sudoku", name): table for name, table in relayed.tables(rule, form).items()}


def test_the_tables_of_a_rule_go_into_a_model_with_the_net(tmp_path, written):
    form = relayed.Form(3, 5, 6)
    empty = net_model(form)
    assert [block.name for block in trained.NET] == list(relayed.BLOCKS)
    for block in trained.NET:
        assert (block.targets, block.sources) == relayed.BLOCKS[block.name] and block.bias
        assert trained.block_of("sudoku", block.name) is block
    assert trained.block_of("sudoku", "naked") is block_of("sudoku", "naked")
    rules = [made_up_rule(2, 2, 4, 5, 0), made_up_rule(2, 3, 5, 2, 1), made_up_rule(2, 0, 2, 0, 2)]
    flat = tables_of(relayed.flat(rules[0].graph), form)
    for rule in rules:
        # The tables of a rule in the place of those of the rule with no weight give the
        # model that is built with the rule: each neuron and each edge.
        learned = tables_of(rule, form)
        wired, direct = trained.wire(empty, learned), net_model(form, rule)
        assert wired.count == direct.count == empty.count and edges(wired) == edges(direct)
        assert list(wired.groups) == list(direct.groups)
        assert len(edges(wired) ^ edges(empty)) > 100
        # A table with each of its numbers gives the same edges, and the tables of the rule
        # with no weight give the first model again.
        dense = {key: table.dense() for key, table in learned.items()}
        assert edges(trained.wire(empty, dense)) == edges(direct)
        assert edges(trained.wire(wired, flat)) == edges(empty)
    assert edges(trained.wire(empty, flat)) == edges(empty)
    # The causes in another order: the tables put each cause at another neuron, and the
    # model has the same number of edges.
    found = rules[0].graph.found
    turned = relayed.Rule(relayed.Graph(found[::-1], 64), rules[0].score)
    other = trained.wire(empty, tables_of(turned, form))
    assert len(other.gx_weight) == len(net_model(form, rules[0]).gx_weight)
    assert edges(other) != edges(net_model(form, rules[0]))
    # A block of the net is for a model with the neurons of the net, and of this form.
    learned = tables_of(rules[0], form)
    with pytest.raises(ValueError, match="The model has no group sudoku.sent for the block sent"):
        trained.wire(written, {("sudoku", "sent"): learned["sudoku", "sent"]})
    for small in (relayed.Form(2, 5, 6), relayed.Form(3, 4, 6), relayed.Form(3, 5, 5)):
        with pytest.raises(ValueError, match="of sudoku have a wrong form"):
            trained.wire(empty, tables_of(rules[0], small))
    with pytest.raises(ValueError, match="The task maze has no block sent"):
        trained.wire(empty, {("maze", "sent"): learned["sudoku", "sent"]})
    # A model with the net has no block of the other rule of a guess.
    by_hand = {
        name: trained.hand(written, "sudoku", block_of("sudoku", name)) for name in trained.NO_NET
    }
    assert set(by_hand) < {block.name for block in trained.BLOCKS["sudoku"]}
    for name, weights in by_hand.items():
        with pytest.raises(ValueError, match=f"with the net of `relayed.py` has no block {name}"):
            trained.wire(empty, {("sudoku", name): weights})
    # Each other block of the three tasks has its hand-written weights in such a model:
    # the weights of a store of the other model, less these blocks, change no edge.
    base = hand_store(SIZE)
    kept = trained.weights_of(base, SIZE, net=True)
    assert set(trained.weights_of(base, SIZE)) - set(kept) == {("sudoku", name) for name in by_hand}
    assert edges(trained.wire(empty, kept)) == edges(empty)
    both = trained.wire(empty, kept | learned)
    assert edges(both) == edges(net_model(form, rules[0]))
    # The file of a store keeps a table of the net as a table with few weights.
    store = {"sudoku-2": {name: table for (_, name), table in learned.items()}}
    store["sudoku-2"]["naked"] = base["sudoku-2"]["naked"]
    trained.save(tmp_path / "net.npz", store)
    again = trained.load(tmp_path / "net.npz")
    assert list(again) == ["sudoku-2"] and set(again["sudoku-2"]) == set(store["sudoku-2"])
    assert np.array_equal(again["sudoku-2"]["naked"], base["sudoku-2"]["naked"])
    for (_, name), table in learned.items():
        mine = again["sudoku-2"][name]
        assert isinstance(mine, graph.Sparse) and mine.shape == table.shape
        for part in ("rows", "columns", "values"):
            assert np.array_equal(getattr(mine, part), getattr(table, part))


def test_the_weights_file(tmp_path, written):
    store = hand_store(SIZE)
    assert list(store) == ["sudoku-2", "maze-3x4", "sat-5x8"]
    store["maze-3x4"]["move"][2, 1] = -7
    trained.save(tmp_path / "folder" / "weights.npz", store)
    again = trained.load(tmp_path / "folder" / "weights.npz")
    assert again.keys() == store.keys()
    for name, blocks in store.items():
        assert again[name].keys() == blocks.keys()
        for block, weights in blocks.items():
            assert again[name][block].dtype == np.int64 and (again[name][block] == weights).all()
    # The model gets the weights of the file: the changed weight is an edge of the model.
    model = trained.trained_model(again, 3, 4, 5, 8, order=2)
    target = int(written.groups["maze.move"].ravel()[2])
    source = int(written.groups["maze.option"].ravel()[1])
    assert edges(model) - edges(written) == {(target, source, -7)}
    store = hand_store(SIZE)
    model = trained.trained_model(store, 3, 4, 5, 8, order=2)
    assert edges(model) == edges(written)
    # A file name with no `.npz` stays as it is.
    trained.save(tmp_path / "weights", store)
    assert (tmp_path / "weights").exists() and not (tmp_path / "weights.npz").exists()
    assert trained.load(tmp_path / "weights").keys() == store.keys()
    # The weights of a task are for the sizes of this task.
    with pytest.raises(ValueError, match="maze-3x5"):
        trained.trained_model(store, 3, 5, 5, 8, order=2)
    with pytest.raises(ValueError, match="sudoku-3"):
        trained.trained_model(store, 3, 4, 5, 8)
    # A task with a part of its blocks is no trained task: the model would keep the
    # hand-written weights of the other blocks.
    part = hand_store(SIZE)
    del part["maze-3x4"]["move"]
    with pytest.raises(ValueError, match="maze-3x4 do not have each block"):
        trained.trained_model(part, 3, 4, 5, 8, order=2)
    # `shared.sizes` reads the columns of the maze from the positive weight of `option` of the
    # first cell for the direction down. A negative weight from another `free` neuron does
    # not change them. Weights that do not show the grid are an error.
    down = maze.DIRECTIONS.index((1, 0))
    extra = hand_store(SIZE)
    assert extra["maze-3x4"]["option"][down, 12 + 4] == 1
    extra["maze-3x4"]["option"][down, 12] = -1
    assert shared.sizes(trained.trained_model(extra, 3, 4, 5, 8, order=2)) == SIZE
    extra["maze-3x4"]["option"][:] = 0
    with pytest.raises(ValueError, match="do not show the grid of the maze"):
        trained.trained_model(extra, 3, 4, 5, 8, order=2)


def test_the_script_trains_and_compares(tmp_path, monkeypatch, capsys):
    clues = random_clues(random_solutions(30, 61), 62, smallest=24, largest=40)
    puzzles = types.SimpleNamespace(clues=clues, solutions=np.stack([search(c)[0] for c in clues]))
    base = {"rows": 4, "columns": 5, "variables": 6, "clauses": 14}
    monkeypatch.setattr(shared, "load_train", lambda path: puzzles)
    monkeypatch.setattr(shared, "REPO_DIR", tmp_path)
    monkeypatch.setattr(trained, "REPO_DIR", tmp_path)
    monkeypatch.setattr(shared, "BASE", base)
    monkeypatch.setattr(shared, "ROUNDS", LIMIT)
    monkeypatch.setattr(maze, "SETS", (("random walls", 3, 4, 50), ("corridors", 5, 7, 50)))
    monkeypatch.setattr(sat, "SETS", (("3 literals", 4, 6, 14, 50), ("mixed", 3, 0, 8, 50)))
    sizes = [shared.Sizes(3, 4, 5, 6, 14), shared.Sizes(3, 5, 7, 6, 14)]
    by_hand = hand_store(*sizes)
    calls = []

    def train(size, tasks, report, **options):
        """A training that is ready at once: it gives the hand-written weights."""
        calls.append((size, tasks, options))
        (task,) = tasks
        learned = {(task, name): w for name, w in by_hand[trained.key(task, size)].items()}
        facts = [
            {"task": task, "block": name, "weights": int(np.count_nonzero(weights)), "seconds": 0.0}
            | {"examples": 9, "wrong_examples": 0, "test_examples": 3, "test_wrong_examples": 0}
            for (_, name), weights in learned.items()
        ]
        for fact in facts:
            report(fact)
        return learned, facts

    monkeypatch.setattr(trained, "train", train)
    limits = []
    compare_mazes = shared.compare_mazes

    def mazes_with_limit(fast, grids, rounds=None):
        limits.append(rounds)
        return compare_mazes(fast, grids, rounds)

    monkeypatch.setattr(shared, "compare_mazes", mazes_with_limit)
    arguments = ["--puzzles", "20", "--mazes", "30", "--formulas", "30", "--events", "5"]
    monkeypatch.setattr("sys.argv", ["trained", *arguments, "--steps", "7", "--seed", "3"])
    trained.main()
    # Each run of a maze has the limit of rounds of the script.
    assert limits == [LIMIT, LIMIT]
    # The script trains each task one time for its sizes: the second model has a larger maze
    # and gets the weights of the Sudoku and of the formulas from the first one.
    assert [(trained.key(tasks[0], size)) for size, tasks, _ in calls] == [
        "sudoku-3",
        "maze-4x5",
        "sat-6x14",
        "maze-5x7",
    ]
    assert calls[0][2] == trained.TRAINING | {"steps": 7, "seed": 3}
    summary = json.loads((tmp_path / trained.SUMMARY_FILE).read_text())
    assert summary["base"]["neurons"] == shared.build(**base).count
    part = summary["sudoku"]
    assert part["puzzles"] == part["stopped"] == part["solved"] == part["same_as_alone"] == 20
    assert part["compared_guesses"] == part["same_guesses"] == 5
    for part in summary["mazes"]["sets"]:
        assert part["mazes"] == part["stopped"] == part["same_answer"] == part["same_moves"] == 30
    for part in summary["formulas"]["sets"]:
        assert part["formulas"] == part["same_guesses"] == part["same_answer"] == 30
    training = json.loads((tmp_path / trained.TRAINING_FILE).read_text())
    assert training["options"] == trained.TRAINING | {"steps": 7, "seed": 3}
    assert list(training["weights"]) == ["sudoku-3", "maze-4x5", "sat-6x14", "maze-5x7"]
    for part in training["weights"].values():
        assert all(fact["differ"] == 0 and fact["hand_weights"] > 0 for fact in part["blocks"])
    assert trained.load(tmp_path / trained.WEIGHTS_FILE).keys() == by_hand.keys()

    # A second run finds the weights in the file and does not train. `--train` trains again.
    calls.clear()
    monkeypatch.setattr("sys.argv", ["trained", *arguments])
    trained.main()
    assert not calls
    assert json.loads((tmp_path / trained.TRAINING_FILE).read_text()) == training
    monkeypatch.setattr("sys.argv", ["trained", *arguments, "--train"])
    trained.main()
    assert len(calls) == 4
    weights_file, facts_file = tmp_path / trained.WEIGHTS_FILE, tmp_path / trained.TRAINING_FILE
    new_file = weights_file.with_name(weights_file.name + ".new")
    assert not new_file.exists() and trained.load(weights_file).keys() == by_hand.keys()
    # The facts are the ones of the new training, with its numbers.
    again = json.loads(facts_file.read_text())
    assert again["options"] == trained.TRAINING
    assert again["weights"].keys() == training["weights"].keys()
    wrong_numbers = (
        ["--puzzles", "0"],
        ["--puzzles", "31"],
        ["--mazes", "0"],
        ["--events", "-1"],
        ["--searches", "0"],
        ["--steps", "0"],
        ["--random", "-1"],
        ["--kinds", "--practice", "4"],
        ["--train", "--puzzles", "31"],
    )
    calls.clear()
    for wrong in wrong_numbers:
        monkeypatch.setattr("sys.argv", ["trained", *wrong])
        with pytest.raises(SystemExit):
            trained.main()
    # A wrong number ends the script before a training.
    assert not calls and not new_file.exists()

    # A run with `--train` that does not end leaves the two files as they were. The new
    # weights are in files with `.new` at the end of the name.
    def stops(size, tasks, report, **options):
        if trained.key(tasks[0], size) == "maze-5x7":
            raise RuntimeError("stop")
        return train(size, tasks, report, **options)

    before = weights_file.read_bytes()
    monkeypatch.setattr(trained, "train", stops)
    monkeypatch.setattr("sys.argv", ["trained", *arguments, "--train"])
    with pytest.raises(RuntimeError, match="stop"):
        trained.main()
    assert weights_file.read_bytes() == before and json.loads(facts_file.read_text()) == again
    assert list(trained.load(new_file)) == ["sudoku-3", "maze-4x5", "sat-6x14"]
    monkeypatch.setattr(trained, "train", train)
    calls.clear()

    # The file with the facts must be for the weights of the weights file, and a task of the
    # weights file must have each of its blocks.
    kept = facts_file.read_text()
    monkeypatch.setattr("sys.argv", ["trained", *arguments])
    capsys.readouterr()
    facts_file.unlink()
    with pytest.raises(SystemExit):
        trained.main()
    assert "no file with the facts of its training" in capsys.readouterr().err
    other = json.loads(kept)
    del other["weights"]["maze-5x7"]
    facts_file.write_text(json.dumps(other))
    with pytest.raises(SystemExit):
        trained.main()
    assert "is not for the weights of the weights file" in capsys.readouterr().err
    facts_file.write_text(kept)
    part = trained.load(weights_file)
    del part["maze-4x5"]["move"]
    trained.save(weights_file, part)
    with pytest.raises(SystemExit):
        trained.main()
    assert "`maze-4x5` of the weights file do not have each block" in capsys.readouterr().err
    weights_file.write_bytes(before)
    assert not calls

    # A larger maze needs new weights. The weights of one file have the same numbers of the
    # training: the script does not add weights that are trained with other numbers.
    calls.clear()
    monkeypatch.setattr(maze, "SETS", (("random walls", 6, 6, 50),))
    monkeypatch.setattr("sys.argv", ["trained", *arguments, "--steps", "8"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        trained.main()
    assert not calls and "no weights `maze-6x6`" in capsys.readouterr().err
    assert trained.load(tmp_path / trained.WEIGHTS_FILE).keys() == by_hand.keys()

    # `--kinds` does the experiment only.
    made = []

    def kinds(size, report, **options):
        made.append((size, options))
        tests = {"searches": {"examples": 2, "wrong_examples": 1}}
        fact = {"task": "maze", "block": "option", "with": ["searches", "random"], "tests": tests}
        fact |= {"examples": 7, "wrong_examples": 3}
        report(fact)
        return [fact]

    monkeypatch.setattr(trained, "kinds", kinds)
    monkeypatch.setattr("sys.argv", ["trained", "--kinds", "--practice", "9"])
    trained.main()
    assert not calls and made == [(shared.Sizes(3, **base), trained.TRAINING | {"practice": 9})]
    result = json.loads((tmp_path / trained.KINDS_FILE).read_text())
    assert result["options"]["practice"] == 9 and result["sizes"] == {"order": 3, **base}
    assert len(result["blocks"]) == 1 and result["blocks"][0]["tests"] == {
        "searches": {"examples": 2, "wrong_examples": 1}
    }
    line = "maze option with searches + random: 3 of 7 training examples wrong; wrong in the "
    assert line + "test: 1 of 2 searches\n" in capsys.readouterr().out


def test_the_saved_weights_of_the_script():
    """The weights file of the repository gives fresh examples exactly."""
    store = trained.load(REPO_DIR / trained.WEIGHTS_FILE)
    assert set(store) == {"sudoku-3", "maze-16x16", "maze-31x31", "sat-50x240"}
    size = shared.Sizes(3, **shared.BASE)
    for task in trained.TASKS:
        roles = trained.task_roles(task, size, searches=10, random=1500, seed=71)
        for block in trained.BLOCKS[task]:
            weights = store[trained.key(task, size)][block.name]
            inputs, targets = trained._block_examples(task, block, size, roles, 1500, seed=72)
            counts = trained.wrong(weights, inputs, targets, block.linear, "cpu")
            assert counts == (0, 0), block.name
    training = json.loads((REPO_DIR / trained.TRAINING_FILE).read_text())
    assert set(training["weights"]) == set(store) and training["options"] == trained.TRAINING
    for name, part in training["weights"].items():
        for fact in part["blocks"]:
            assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0, (name, fact)
            assert fact["weights"] == np.count_nonzero(store[name][fact["block"]])

    # The model with these weights makes the guesses of the programs on some made-up problems.
    fast = FastKernel(trained.trained_model(store, **shared.BASE))
    clues = random_clues(random_solutions(4, 73), 74, smallest=24, largest=40)
    answers = np.stack([search(line)[0] for line in clues])
    counts = shared.compare_puzzles(fast, FastKernel(circuit.build()), clues, answers, 4, LIMIT)
    assert counts["solved"] == counts["same_as_alone"] == counts["same_guesses"] == 4
    counts = shared.compare_mazes(fast, maze.random_mazes(40, 16, 16, seed=75), LIMIT)
    assert counts["same_answer"] == counts["same_moves"] == 40
    formulas = sat.random_formulas(40, 20, 60, 100, seed=76)
    counts = shared.compare_formulas(fast, formulas, LIMIT)
    assert counts["same_answer"] == counts["same_guesses"] == 40 and counts["solvable"] > 5

    # Each output of each neuron in each round of some runs. Only `can_branch` of Sudoku has
    # other outputs than with the hand-written weights: the notebook says so.
    check = report.rounds_check(shared.build(**shared.BASE), fast.model)
    assert all(fact["runs"] == 6 for fact in check.values())
    assert check["maze"]["differ"] == check["sat"]["differ"] == 0
    assert check["sudoku"]["differ"] > 0 and set(check["sudoku"]["groups"]) == {"sudoku.can_branch"}
    # A learned weight of `move` from another cell changes no number in a state.
    moves = report.move_text(store)
    assert "for the grid 16 by 16." in moves and "for the grid 31 by 31." in moves
    assert "NOT of the kind" not in moves


def test_the_saved_counts_of_the_script():
    """The files of the repository say that the trained model makes the guesses and the moves
    of the three programs on each problem of the comparison."""
    summary = json.loads((REPO_DIR / trained.SUMMARY_FILE).read_text())
    by_hand = json.loads((REPO_DIR / shared.SUMMARY_FILE).read_text())
    part = summary["sudoku"]
    assert part["puzzles"] == part["stopped"] == part["solved"] == part["same_as_alone"]
    assert part["puzzles"] == by_hand["sudoku"]["puzzles"]
    assert part["compared_guesses"] == part["same_guesses"] == shared.EVENTS
    for part in summary["mazes"]["sets"]:
        assert part["mazes"] == part["stopped"] == part["same_answer"] == part["same_moves"]
    for part in summary["formulas"]["sets"]:
        assert part["formulas"] == part["stopped"] == part["same_answer"] == part["same_guesses"]
        assert part["satisfied"] == part["solvable"]
    # A run of the trained model has the rounds, the guesses and the moves of the run of the
    # model with the hand-written weights.
    parts = [summary["sudoku"], *summary["mazes"]["sets"], *summary["formulas"]["sets"]]
    others = [by_hand["sudoku"], *by_hand["mazes"]["sets"], *by_hand["formulas"]["sets"]]
    names = ("rounds_mean", "rounds_max", "guesses_max", "moves_max", "backs_max", "max_sigma")
    for part, other in zip(parts, others, strict=True):
        for name in names:
            assert part.get(name) == other.get(name), (part.get("kind"), name)
    assert summary["base"]["neurons"] == by_hand["base"]["neurons"]
    assert summary["base"]["gx_edges"] < by_hand["base"]["gx_edges"]
    # Each run of a maze and of a formula is much shorter than the limit of the script.
    assert max(part["rounds_max"] for part in parts[1:]) < shared.ROUNDS // 10
    text = report.comparison_text(summary, by_hand)
    assert "NOT" not in text and "484,000 of the 484,000 runs of a maze or of a formula" in text

    # The experiment: with each kind of example, each block is exact in each test.
    kinds = json.loads((REPO_DIR / trained.KINDS_FILE).read_text())
    assert kinds["options"] == trained.TRAINING
    last = report._trainings(kinds, trained.SETS[-1])
    assert len(last) == 24 and len(kinds["blocks"]) == 2 * 24 + 5
    for fact in last.values():
        assert not fact["wrong_examples"]
        assert not any(part["wrong_examples"] for part in fact["tests"].values()), fact
    assert "| 24 of 24 | 24 of 24 | 24 of 24 | 5 of 5 |" in report.kinds_table(kinds)
    # The numbers of the texts of the notebook and of the README.
    text = report.kinds_text(kinds)
    first = "the states of other searches: 15 of 24. 10 of them are exact on their own examples"
    assert first in text and "For 5 of them, the training did not end" in text
    assert "the states of other searches: 1 of 24. For 1 of them, the training did not" in text
    row = "| Sudoku | `branch` | states of searches, random states | 19% | 20% | 18% | 94% |"
    assert row in report.kinds_blocks_table(kinds)


def test_the_saved_notebook_of_the_trained_rules():
    """The saved outputs of the notebook have the numbers that the README names. The notebook
    makes them at the full size, which takes some minutes: this test reads them and does not
    make them again."""
    notebook = json.loads((REPO_DIR / "notebooks" / "trained.ipynb").read_text())
    outputs = [output for cell in notebook["cells"] for output in cell.get("outputs", [])]
    assert {output["output_type"] for output in outputs} == {"display_data", "stream"}
    shown = [output["data"] for output in outputs if output["output_type"] == "display_data"]
    text = "\n".join("".join(data.get("text/markdown", "")) for data in shown)
    # The problems of the training that are problems of the comparison.
    assert (
        "- **SAT.** 24 of the 2,000 made-up formulas of the training are also formulas of the "
        "comparison. 2,498 of the 262,000 formulas of the comparison are equal to one of them. "
        "2,463 of these are the empty formula, with no clause. 8 of the 400 formulas of the "
        "test are also formulas of the training."
    ) in text
    assert (
        "- **The maze.** 0 of the 4,000 made-up mazes of the training are also mazes of the "
        "comparison. 0 of the 222,000 mazes of the comparison are equal to one of them. 54 of "
        "the 800 mazes of the test are also mazes of the training."
    ) in text
    assert (
        "- **Sudoku.** 0 of the 2,000 made-up puzzles of the training are also puzzles of the "
        "comparison. 0 of the 3,831,994 puzzles of the comparison are equal to one of them."
    ) in text
    # Each output of each neuron in each round: only `can_branch` of Sudoku is not the same.
    assert text.count("Each output of each neuron in each round is the same.") == 2
    assert "They are outputs of these groups: `sudoku.can_branch` (" in text
    assert "NOT" not in text
