"""The tables, the figures and the texts of the notebook of the trained rules.

A function returns Markdown text, or a figure with its caption. `bdh_sudoku.report.show` shows
them in the notebook.
"""

import collections
import dataclasses

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import MaxNLocator

from bdh_sudoku.backtracking import circuit, maze, sat, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel
from bdh_sudoku.backtracking.search import search

BLUE = "#1b6ca8"
RED = "#b8442f"
GRAY = "#6b6b6b"

# The maze of the examples of the notebook: 3 rows and 4 columns.
MAZE = """
S.#.
#...
..#G
"""

TASK_NAMES = dict(zip(trained.TASKS, ("Sudoku", "The maze", "SAT"), strict=True))

# What a neuron of each block says.
MEANING = {
    ("sudoku", "naked"): "The candidate is the only one of its cell.",
    ("sudoku", "hidden"): (
        "The candidate is the only place of its digit in its row, its column or its box."
    ),
    ("sudoku", "empty_cell"): "The cell has no candidate: a conflict.",
    ("sudoku", "no_place"): "The unit has no place for the digit: a conflict.",
    ("sudoku", "sound"): "The state has no conflict.",
    ("sudoku", "counters"): "The number of candidates of the cell, less 1 and less 2.",
    ("sudoku", "kinds"): "The cell has 2 candidates. The cell is open: 2 candidates or more.",
    ("sudoku", "pick_pair"): "The cell is the first one with 2 candidates.",
    ("sudoku", "pick_open"): "The cell is the first open one, and no cell has 2 candidates.",
    ("sudoku", "branch"): "The guess: the smallest candidate of the picked cell.",
    ("sudoku", "can_branch"): "There is a guess.",
    ("sudoku", "writes"): "The number of causes that remove the candidate.",
    ("maze", "option"): "The search is in the cell, and its neighbor in the direction is free.",
    ("maze", "move"): "The first option of the cell: up, then right, down and left.",
    ("maze", "can_move"): "There is a move.",
    ("maze", "arrived"): "The search is in the goal.",
    ("maze", "enters"): "The move enters the cell.",
    ("sat", "free"): "The variable has no value.",
    ("sat", "force"): "The variable of the literal has no value: a clause can force the literal.",
    ("sat", "empty"): "The clause has no literal that can be true: a conflict.",
    ("sat", "sound"): "The state has no conflict.",
    ("sat", "pick"): "The variable is the first one with no value.",
    ("sat", "can_branch"): "There is a variable with no value.",
    ("sat", "writes"): "The number of causes that make the literal false.",
}


# What a neuron says in a group that a block reads and that no block learns. These groups
# are the inputs of the rules: the state of the search and its pulses.
SOURCES = {
    "sudoku": {
        "cand": "The digit is a candidate of the cell.",
        "recall": "The digit is the clue of the cell. Only in the first state of a search.",
        "decide": "The search guesses the digit for the cell. Only in the state after a guess.",
    },
    "maze": {
        "here": "The search is in the cell.",
        "free": "The cell is no wall, and the search did not enter it.",
        "arrive": "The search is in the cell, and the cell is the goal.",
    },
    "sat": {
        "alive": "The literal is not false.",
        "tight": (
            "A number for the clause: 1 if one of its literals is not false, 2 if none is, and "
            "0 with two or more."
        ),
        "decide": "The search guesses the value true for the variable. Only after a guess.",
        "undecide": "The search takes the guess for the variable back. Only after a step back.",
    },
}


def sources_text():
    """Return the list of the groups that the blocks read and that no block learns, with what
    a neuron of each group says."""
    lines = []
    for task in trained.TASKS:
        names = "; ".join(f"`{name}`: {text}" for name, text in SOURCES[task].items())
        lines.append(f"- **{TASK_NAMES[task]}.** {names}")
    lines.append(
        "- `force` of SAT is a block, and the block `writes` reads it. Its neuron of a literal "
        "learns its input: the variable has no value. Its output is this input multiplied by "
        "its gate. The gate reads the number of clauses that force the literal from the "
        "formula in the memory. Thus `writes` reads this number."
    )
    return "\n".join(lines)


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _yes(value):
    return "yes" if value else "NO"


def _groups(names):
    return ", ".join(f"`{name}`" for name in names)


def small_text(written, learned, facts):
    """Return the text about the training of a small model: `written` has the hand-written
    weights, and `learned` and `facts` are the result of `trained.train`."""
    exact = sum(not fact["wrong_examples"] and not fact["test_wrong_examples"] for fact in facts)
    same = 0
    for task in trained.TASKS:
        blocks = {name: weights for (other, name), weights in learned.items() if other == task}
        same += sum(fact["differ"] == 0 for fact in trained.against_hand(written, task, blocks))
    examples = sum(fact["examples"] for fact in facts)
    return (
        f"The small model has {written.count:,} neurons. The training learned its {len(facts)} "
        f"blocks from {examples:,} examples in all. **{exact} of the {len(facts)} blocks give "
        f"each training example and each test example exactly.** {same} blocks learned the "
        f"hand-written weights: each weight is the same."
    )


def small_check(model, size, count=300, seed=5, limit=5_000_000):
    """Return the text of a comparison of a small trained model with the three normal
    programs, on `count` made-up problems of each task. `size` has the sizes of the model."""
    fast = FastKernel(model)
    alone = FastKernel(circuit.build(order=size.order))
    clues = trained.sudoku_puzzles(count, size.order, seed, least=0.1, most=0.4)[0]
    answers = np.stack([search(line, order=size.order)[0] for line in clues])
    puzzles = shared.compare_puzzles(fast, alone, clues, answers, count, limit)
    grids = maze.random_mazes(count, size.rows, size.columns, seed + 1)
    mazes = shared.compare_mazes(fast, grids, limit)
    # A formula with 3 different variables in a clause needs 3 variables, and this kind has
    # one clause for a variable or more. A model that is too small for it gets the other kind.
    wide = 3 <= size.variables <= size.clauses
    half = count // 2 if wide else count
    made = sat.mixed_formulas(half, size.variables, 0, size.clauses, seed + 2)
    if wide:
        made += sat.random_formulas(
            count - half, size.variables, size.variables, size.clauses, seed + 3
        )
    formulas = shared.compare_formulas(fast, made, limit)
    side = size.order**2
    return (
        f"- **Sudoku of {side} by {side}.** {puzzles['puzzles']:,} puzzles. The trained model "
        f"stops with the correct solution on {puzzles['solved']:,}. It makes the guesses of "
        f"the normal program in the same order on {puzzles['same_guesses']:,}. The puzzle "
        f"with the most guesses needs {puzzles['guesses_max']}.\n"
        f"- **Mazes of {size.rows} by {size.columns}.** {mazes['mazes']:,} mazes, "
        f"{mazes['mazes'] - mazes['way_out']:,} of them with no way out. The same answer on "
        f"{mazes['same_answer']:,}, and the same moves in the same order on "
        f"{mazes['same_moves']:,}.\n"
        f"- **Formulas with {size.variables} variables.** {formulas['formulas']:,} formulas, "
        f"{formulas['formulas'] - formulas['solvable']:,} of them with no solution. The same "
        f"answer on {formulas['same_answer']:,}, and the same guesses in the same order on "
        f"{formulas['same_guesses']:,}."
    )


def parts_text(written, learned):
    """Return the text about the learned part and the hand-written part of a model.

    `written` is the model with the hand-written weights, and `learned` has the weights of
    each block.
    """
    model = trained.wire(written, learned)
    neurons = sum(len(weights) for weights in learned.values())
    inside = sum(int(np.count_nonzero(weights)) for weights in learned.values())
    edges = len(model.gx_weight)
    stay = sum(
        trained.other_inputs(written, task, block)
        for task in trained.TASKS
        for block in trained.BLOCKS[task]
    )
    return (
        f"The model has **{model.count:,} neurons**. **{neurons:,}** of them are rule neurons "
        f"with learned input weights ({100 * neurons / model.count:.0f}%).\n\n"
        f"- The graph gx has the input weights of each neuron: {edges:,} edges with a weight "
        f"that is not 0. **{inside:,} of them are learned ({100 * inside / edges:.0f}%).** The "
        f"other {edges - inside:,} are written by hand: the reading, the search, and "
        f"{stay:,} inputs of rule neurons from the search and from the memory.\n"
        f"- The graph gy has the gates ({len(model.gy_weight):,} edges) and the graph gs has "
        f"the places of the synapses ({len(model.gs_value):,}). They are written by hand, and "
        f"so are the weights that read a character.\n"
        f"- With the hand-written weights in each block, gx has {len(written.gx_weight):,} "
        f"edges."
    )


def blocks_table(task):
    """Return the table of the blocks of a task: the neurons that learn and what they read."""
    rows = []
    for block in trained.BLOCKS[task]:
        sources = _groups(block.sources) + (" and a threshold" if block.bias else "")
        target = "a sum with no relu" if block.linear else "its input x"
        practice = _yes(bool(block.practice)).lower()
        rows.append(
            (
                _groups(block.targets),
                MEANING[task, block.name],
                sources,
                target,
                practice,
            )
        )
    header = ("Neurons that learn", "What a neuron says", "It can read", "It learns")
    return _table((*header, "Practice examples"), rows)


def neuron_text(model, task, name, weights, number):
    """Return the learned weights of one neuron of a block as a text with the names of its
    source neurons."""
    block = next(block for block in trained.BLOCKS[task] if block.name == name)
    targets, sources = trained.neurons(model, task, block)
    names = model.names()
    parts = {}
    for place in np.flatnonzero(weights[number]):
        parts.setdefault(int(weights[number, place]), []).append(names[sources[place]])
    lines = [
        f"- weight {weight:+d} from {', '.join(f'`{source}`' for source in group)}"
        for weight, group in sorted(parts.items(), reverse=True)
    ]
    count = weights.shape[1]
    return (
        f"The neuron `{names[targets[number]]}` can read {count:,} neurons. After the training, "
        f"{np.count_nonzero(weights[number])} of its weights are not 0:\n\n" + "\n".join(lines)
    )


def examples_text(training, size):
    """Return the text about the numbers of examples of the training of the script."""
    options = training["options"]
    lines = []
    for task in trained.TASKS:
        part = training["weights"].get(trained.key(task, size))
        if part is None:
            continue
        blocks = part["blocks"]
        least = min(fact["examples"] for fact in blocks)
        most = max(fact["examples"] for fact in blocks)
        test = min(fact["test_examples"] for fact in blocks)
        line = f"- **{TASK_NAMES[task]}.** {least:,} examples for a block"
        if any(block.practice for block in trained.BLOCKS[task]):
            line += f", and {most:,} for a block with practice examples"
        lines.append(f"{line}. The test has {test:,} examples or more for a block.")
    return (
        f"The numbers of the script, for each task: {options['searches']:,} made-up problems, "
        f"{options['random']:,} random states and {options['practice']:,} practice examples. A "
        f"search gives 48 of its states at most.\n\n" + "\n".join(lines)
    )


def training_table(blocks, hand=True):
    """Return the table of the training of the blocks of one task. `blocks` has the facts of
    `trained.train`, and with `hand` also the facts of `trained.against_hand`."""
    rows = []
    for fact in blocks:
        row = [
            f"`{fact['block']}`",
            f"{fact['neurons']:,}",
            f"{fact['sources']:,}",
            f"{fact['examples']:,}",
            f"{fact['wrong_examples']:,}",
            f"{fact['test_examples']:,}",
            f"{fact['test_wrong_examples']:,}",
            f"{fact['weights']:,}",
        ]
        if hand:
            row += [f"{fact['hand_weights']:,}", _yes(fact["differ"] == 0).lower()]
        rows.append(row)
    header = ["Block", "Neurons", "Neurons that one of them can read", "Training examples"]
    header += ["Wrong", "Test examples", "Wrong", "Learned weights that are not 0"]
    if hand:
        header += ["Hand-written weights that are not 0", "The two tables are the same"]
    return _table(header, rows)


def training_text(training):
    """Return the main numbers of the training of the script: all blocks of all models."""
    blocks = [fact for part in training["weights"].values() for fact in part["blocks"]]
    exact = [
        not fact["wrong_examples"] and not fact["test_wrong_examples"] for fact in blocks
    ]
    same = sum(fact["differ"] == 0 for fact in blocks)
    other = sum(fact["differ"] != 0 and right for fact, right in zip(blocks, exact, strict=True))
    seconds = sum(part["seconds"] for part in training["weights"].values())
    names = [f"`{name}`" for name in training["weights"]]
    names = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    text = (
        f"The script trained {len(blocks)} blocks: the blocks of the weights {names}. A model "
        f"needs the weights of the Sudoku, of one grid of the maze and of one size of "
        f"formulas. **{sum(exact)} of them give each example exactly**: each training example, "
        f"and each test example. The test examples are another draw, made with other random "
        f"numbers. {same} blocks learned the hand-written weights: each weight is the same. "
        f"{other} blocks learned other weights that give the same numbers in each example."
    )
    if not all(exact):
        text += (
            f" **Blocks that are NOT exact: {len(blocks) - sum(exact)}.** Their weights give a "
            f"wrong number in some examples."
        )
    return f"{text} The training with the making of its examples took {seconds / 60:.0f} minutes."


def differences_text(written, learned):
    """Return the text about the blocks whose learned weights are not the hand-written ones,
    for the model of the comparison."""

    def tables(task, name):
        block = next(block for block in trained.BLOCKS[task] if block.name == name)
        return trained.hand(written, task, block), learned[task, name]

    lines = []
    hand, new = tables("sudoku", "kinds")
    side = shared.sizes(written).order ** 2
    cells = side * side
    values = sorted({int(value) for value in new[:cells, cells:].ravel() if value}, reverse=True)
    found = " and ".join(str(value) for value in values)
    lines.append(
        f"- **`pair` (Sudoku).** A cell with 2 candidates has `two_up` 1 and `three_up` 0. A "
        f"cell with 3 has 2 and 1. `pair` must be 1 in the first case and 0 in the second. The "
        f"hand-written weight from `three_up` is {hand[0, cells]}. The training found "
        f"{found}. A weight of -2 or less is sufficient."
    )
    hand, new = tables("sudoku", "pick_open")
    before = int(np.count_nonzero(np.tril(new[:, cells:], -1)))
    lines.append(
        f"- **`pick_open` (Sudoku).** The neuron of a cell must be 0 if a cell before it is "
        f"open, or if a cell has 2 candidates. The hand-written weights have -1 from `open` of "
        f"each cell before it and -1 from `pair` of each cell: {np.count_nonzero(hand):,} "
        f"weights in all. A cell with 2 candidates is open too. Thus `open` of a cell before "
        f"the neuron stops the neuron already, and the weight from `pair` of this cell is not "
        f"needed. The hand-written weights have {cells * (cells - 1) // 2:,} such weights. "
        f"The training has {before:,} of them, and {np.count_nonzero(new):,} weights in all."
    )
    hand, new = tables("sudoku", "can_branch")
    silent = np.count_nonzero(hand) - np.count_nonzero(new)
    lines.append(
        f"- **`can_branch` (Sudoku).** The hand-written neuron reads each of the "
        f"{np.count_nonzero(hand)} `branch` neurons. {silent} of them are for the largest "
        f"digit. In a state of the search, such a neuron is 0: a guess is the smallest of 2 "
        f"or more candidates, and the largest digit is never the smallest. The training gives "
        f"them no weight. In a run of the model, such a neuron can fire in some rounds "
        f"between two states. The hand-written `can_branch` then fires, and the learned one "
        f"does not: see the part about each neuron in each round."
    )
    hand, new = tables("maze", "move")
    lines.append(
        f"- **`move` and `can_move` (maze).** A cell at the border has no neighbor in one "
        f"direction, and its `option` neuron for this direction never fires. The hand-written "
        f"weights read these neurons too, and the training gives them no weight. `move` has "
        f"{np.count_nonzero(new):,} learned weights, and {np.count_nonzero(hand):,} "
        f"hand-written ones."
    )
    hand, new = tables("sat", "pick")
    if (hand != new).any():
        lines.append(
            f"- **`pick` (SAT).** {int((hand != new).sum())} of {np.count_nonzero(hand):,} "
            f"weights is another negative number: the neuron is 0 in both cases."
        )
    return "\n".join(lines)


KIND_NAMES = {
    "searches": "states of searches",
    "random": "random states",
    "practice": "practice examples",
}


def _trainings(result, chosen):
    """Return the training of each block of the experiment with the kinds `chosen`. A block
    with no practice examples has no training with them: its training with the random states
    is its last one, and it counts."""
    last = {}
    for fact in result["blocks"]:
        name = fact["task"], fact["block"]
        if set(fact["with"]) <= set(chosen):
            if name not in last or len(fact["with"]) > len(last[name]["with"]):
                last[name] = fact
    return last


def _set_name(chosen):
    names = [KIND_NAMES[kind] for kind in chosen]
    return names[0].capitalize() + "".join(f", {name}" for name in names[1:])


def _near(rows, columns):
    """Return the neighbor of each cell of a maze grid in each direction (cells, 4), or -1."""
    cell = np.arange(rows * columns)
    near = np.full((len(cell), len(maze.DIRECTIONS)), -1)
    for direction, (down, right) in enumerate(maze.DIRECTIONS):
        row, column = cell // columns + down, cell % columns + right
        inside = (0 <= row) & (row < rows) & (0 <= column) & (column < columns)
        near[inside, direction] = (row * columns + column)[inside]
    return near


def move_text(store):
    """Return the text about the weights of the block `move` of each maze grid of a store:
    how many of them come from the `option` neurons of another cell, and if each of these is
    a weight that changes no number.

    Such a weight changes no number if it is negative and its `option` neuron points to a
    neighbor of the cell of the `move` neuron in a direction that comes before the direction
    of the `move` neuron. This option says that the neighbor is free. Then the cell has an
    earlier option if the search is in it, and no option if the search is not in it.
    """
    lines = []
    for name, blocks in store.items():
        if not name.startswith("maze-"):
            continue
        rows, columns = (int(part) for part in name[len("maze-") :].split("x"))
        weights = blocks["move"]
        cells = rows * columns
        own = np.kron(np.eye(cells, dtype=bool), np.ones((4, 4), dtype=bool))
        inside = int(np.count_nonzero(weights[own]))
        target, source = np.nonzero((weights != 0) & ~own)
        line = (
            f"- **`move` for the grid {rows} by {columns}.** {inside + len(target):,} weights. "
            f"{inside:,} of them come from the `option` neurons of the cell of the neuron"
        )
        if not len(target):
            lines.append(line + ". No weight comes from another cell.")
            continue
        near = _near(rows, columns)
        pointed = near[source // 4, source % 4]
        before = np.arange(4) < (target % 4)[:, None]
        earlier = ((near[target // 4] == pointed[:, None]) & before).any(axis=1)
        idle = (weights[target, source] < 0) & (pointed >= 0) & earlier
        line += (
            f", and {len(target):,} come from an `option` neuron of another cell. The "
            f"hand-written weights have none of these. "
        )
        if idle.all():
            line += (
                "Each of them is negative. Each comes from an option that points to a "
                "neighbor of the cell of the neuron, in a direction that comes before the "
                "direction of the neuron. Such an option says that this neighbor is free. "
                "Then the neuron is 0 without this weight too: if the search is in its cell, "
                "the cell has an earlier option, and if the search is not there, the cell has "
                "no option. Thus these weights change no number in a state of the search."
            )
        else:
            line += (
                f"**{int((~idle).sum()):,} of them are NOT of the kind that changes no "
                f"number**: they are not negative, or their option does not point to a "
                f"neighbor of the cell in an earlier direction."
            )
        lines.append(line)
    return "\n".join(lines)


def kinds_table(result):
    """Return the table of the experiment with the kinds of examples (`trained.kinds`), with a
    line for each set of kinds of the training: the number of blocks whose training ended
    with weights that give each of its own examples exactly, and the number of blocks with no
    wrong test example, for each kind of test."""
    rows = []
    for chosen in trained.SETS:
        facts = _trainings(result, chosen).values()
        ended = sum(fact["wrong_examples"] == 0 for fact in facts)
        row = [_set_name(chosen), f"{ended} of {len(facts)}"]
        for kind in trained.KINDS:
            tested = [fact for fact in facts if kind in fact["tests"]]
            exact = sum(fact["tests"][kind]["wrong_examples"] == 0 for fact in tested)
            row.append(f"{exact} of {len(tested)}")
        rows.append(row)
    header = ["Examples of the training", "Exact on its own examples"]
    header += [f"Test: other {KIND_NAMES[kind]}" for kind in trained.KINDS]
    return _table(header, rows)


def _share(part):
    if not part["wrong_examples"]:
        return "0"
    share = 100 * part["wrong_examples"] / part["examples"]
    return f"{share:.2g}%" if share >= 0.01 else "<0.01%"


def kinds_blocks_table(result):
    """Return the table of the trainings of the experiment with the kinds of examples that
    have a wrong example: the share of wrong examples of the training itself and of each kind
    of test. A `-` is a test that the block has not."""
    rows = []
    for fact in result["blocks"]:
        tests = fact["tests"]
        wrong = fact["wrong_examples"] + sum(part["wrong_examples"] for part in tests.values())
        if not wrong:
            continue
        row = [TASK_NAMES[fact["task"]], f"`{fact['block']}`", _set_name(fact["with"]).lower()]
        row.append(_share(fact))
        row += [_share(tests[kind]) if kind in tests else "-" for kind in trained.KINDS]
        rows.append(row)
    header = ["Task", "Block", "Trained with", "Wrong: its own examples"]
    header += [f"Wrong: other {KIND_NAMES[kind]}" for kind in trained.KINDS]
    return _table(header, rows)


def kinds_text(result):
    """Return the main numbers of the experiment with the kinds of examples."""
    lines = []
    for chosen in trained.SETS:
        facts = list(_trainings(result, chosen).values())
        wrong = [fact for fact in facts if fact["tests"]["searches"]["wrong_examples"]]
        unfinished = sum(fact["wrong_examples"] > 0 for fact in wrong)
        line = (
            f"- **Trained with: {_set_name(chosen).lower()}.** Blocks with a wrong example in "
            f"the states of other searches: {len(wrong)} of {len(facts)}."
        )
        if len(wrong) > unfinished:
            line += (
                f" {len(wrong) - unfinished} of them are exact on their own examples: these "
                f"examples do not show each case of the rule."
            )
        if unfinished:
            line += (
                f" For {unfinished} of them, the training did not end: its weights are wrong "
                f"in some of its own examples too."
            )
        lines.append(line)
    return "\n".join(lines)


def _maze_picture(axis, rows, columns, roles, number, title, wall=None):
    """Draw one example of the maze: the cells that are not free, the places of the search,
    the options and the moves. `wall` says which cells are walls, if the example has walls."""
    axis.set_xlim(0, columns)
    axis.set_ylim(rows, 0)
    axis.set_aspect("equal")
    axis.set_xticks(range(columns + 1), labels=[])
    axis.set_yticks(range(rows + 1), labels=[])
    axis.tick_params(length=0)
    axis.grid(color="#c9c9c9", linewidth=0.6)
    axis.set_axisbelow(False)
    for side in axis.spines.values():
        side.set_color(GRAY)
        side.set_linewidth(0.6)
    axis.set_title(title, loc="left", fontsize=10)
    option = roles["option"][number].reshape(rows * columns, 4)
    move = roles["move"][number].reshape(rows * columns, 4)
    for cell in range(rows * columns):
        row, column = divmod(cell, columns)
        if not roles["free"][number, cell]:
            color = "#8c8c8c" if wall is not None and wall[cell] else "#dcdcdc"
            axis.add_patch(Rectangle((column, row), 1, 1, color=color, linewidth=0))
        if roles["here"][number, cell]:
            axis.add_patch(Circle((column + 0.5, row + 0.5), 0.12, color="#222222", zorder=3))
        for direction, (down, right) in enumerate(maze.DIRECTIONS):
            if not option[cell, direction]:
                continue
            chosen = bool(move[cell, direction])
            axis.annotate(
                "",
                xy=(column + 0.5 + 0.45 * right, row + 0.5 + 0.45 * down),
                xytext=(column + 0.5 + 0.14 * right, row + 0.5 + 0.14 * down),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": BLUE if chosen else GRAY,
                    "linewidth": 1.8 if chosen else 0.9,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
                zorder=4,
            )


def maze_example(drawing, number):
    """Return the grid of a maze from its drawing, and the roles of the maze in the state
    `number` of its search."""
    grid = maze.parse(drawing)
    states = trained.maze_steps(grid)[1]
    states = {name: value[number : number + 1] for name, value in states.items()}
    rows, columns = grid.shape
    return grid, trained.roles_of("maze", states, {"rows": rows, "columns": columns})


def maze_figure(drawing, number, seed=3):
    """Return the figure of two examples of the maze: the state `number` of the search of a
    maze, and one practice example for a grid of the same size."""
    grid, roles = maze_example(drawing, number)
    rows, columns = grid.shape
    more = trained.maze_places(40, rows, columns, seed)
    # A practice example of the figure has 3 or more places of the search with an option.
    busy = (more["option"].reshape(40, -1, 4).any(axis=2).sum(axis=1) >= 3).argmax()
    figure = Figure(figsize=(9.0, 0.8 + 3.9 * rows / columns), layout="constrained")
    figure.set_label("trained_maze_examples")
    axes = figure.subplots(1, 2, squeeze=False).ravel()
    wall = grid.ravel() == maze.WALL
    _maze_picture(axes[0], rows, columns, roles, 0, "A state of a search", wall)
    _maze_picture(axes[1], rows, columns, more, int(busy), "A practice example")
    caption = (
        "Two examples for the rule of the move of the maze. A dot is a place of the search. A "
        "white cell is free. An arrow is an option: the `option` neuron of this cell and this "
        "direction is 1. The thick blue arrow is the move: the first option of the cell in the "
        "order up, right, down, left. Left: a state of a search. The search is in one cell. A "
        "dark cell is a wall, and the search entered the light gray cells before. Right: a "
        "practice example. It has many places at a time, and a random set of its cells is not "
        "free (light gray). No search makes it. The rule gives each place its own move."
    )
    return figure, caption


def roles_table(model, task, roles, names, number=0):
    """Return the table of some roles of a task in one example: the neurons with a value
    that is not 0."""
    neuron_names = model.names()
    rows = []
    for name in names:
        numbers = model.groups[f"{task}.{name}"].ravel()
        values = roles[name][number]
        active = []
        for place in np.flatnonzero(values):
            value = f" = {values[place]}" if values[place] != 1 else ""
            active.append(f"`{neuron_names[numbers[place]]}`{value}")
        rows.append((f"`{name}`", len(numbers), ", ".join(active) if active else "none"))
    return _table(("Group", "Neurons", "Neurons with a value that is not 0"), rows)


def weights_figure(written, learned, task, name, shown=None):
    """Return the figure of the hand-written and the learned weights of one block.

    `shown` is the number of the neurons and of the sources of the figure: the first ones.
    """
    block = next(block for block in trained.BLOCKS[task] if block.name == name)
    hand = trained.hand(written, task, block)
    new = learned[task, name]
    rows, columns = shown or hand.shape
    figure = Figure(figsize=(9.0, 0.9 + 3.6 * rows / max(columns, 1) * 0.9), layout="constrained")
    figure.set_label(f"trained_weights_{task}_{name}")
    axes = figure.subplots(1, 2, squeeze=False).ravel()
    colors = ListedColormap([BLUE, "#ffffff", RED])
    norm = BoundaryNorm([-1e9, -0.5, 0.5, 1e9], colors.N)
    # The place of each source group in the columns, for the marks above the tables.
    sizes = [written.groups[f"{task}.{source}"].size for source in block.sources]
    sizes += [1] if block.bias else []
    ends = np.cumsum(sizes)
    middles = ends - np.array(sizes) / 2 - 0.5
    labels = [*block.sources, "on"] if block.bias else block.sources
    for axis, table, title in zip(axes, (hand, new), ("Hand-written", "Learned"), strict=True):
        image = axis.imshow(table[:rows, :columns], cmap=colors, norm=norm, aspect="auto")
        image.set_interpolation("nearest")
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_xlabel("Source neuron")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        if shown is None:
            for end in ends[:-1]:
                axis.axvline(end - 0.5, color=GRAY, linewidth=0.8)
            top = axis.secondary_xaxis("top")
            top.set_xticks(middles, labels=list(labels))
            top.tick_params(length=0, labelsize=8)
        axis.tick_params(length=2, labelsize=8)
        for side in axis.spines.values():
            side.set_color(GRAY)
            side.set_linewidth(0.6)
    axes[0].set_ylabel("Neuron of the block")
    differ = int((hand != new).sum())
    caption = (
        f"The weights of the block `{name}`: one line for each neuron of the block and one "
        f"column for each neuron that it can read. Blue is a negative weight, red is a positive "
        f"weight, and white is 0. Left: the weights that the program writes. Right: the weights "
        f"after the training. "
    )
    caption += (
        "The two tables are the same."
        if not differ
        else f"The two tables differ in {differ:,} places."
    )
    return figure, caption


def comparison_table(summary, hand):
    """Return the table of the comparison with the normal programs: the model with the
    hand-written weights (`hand`) next to the trained model (`summary`). Each number is from
    the summary of its own model."""

    def both(first, second, name):
        return f"{second[name]:,}", f"{first[name]:,}"

    rows = []
    sudoku, other = summary["sudoku"], hand["sudoku"]
    rows.append(("Sudoku", "puzzles", *both(sudoku, other, "puzzles")))
    for name, text in (
        ("solved", "the model stops with the correct solution"),
        ("same_as_alone", "the run ends as the run of the model for Sudoku alone"),
        ("compared_guesses", "puzzles with a comparison of each guess"),
        ("same_guesses", "of these: the guesses of the program in the same order"),
    ):
        rows.append(("", text, *both(sudoku, other, name)))
    for part, old in zip(summary["mazes"]["sets"], hand["mazes"]["sets"], strict=True):
        label = f"Mazes of {part['maze_rows']} by {part['maze_columns']}, {part['kind']}"
        rows.append((label, "mazes", *both(part, old, "mazes")))
        text = "the moves of the program in the same order"
        rows.append(("", text, *both(part, old, "same_moves")))
    for part, old in zip(summary["formulas"]["sets"], hand["formulas"]["sets"], strict=True):
        label = f"Formulas with {part['formula_variables']} variables, {part['kind']}"
        rows.append((label, "formulas", *both(part, old, "formulas")))
        rows.append(
            ("", "the guesses of the program in the same order", *both(part, old, "same_guesses"))
        )
    header = ("Set", "Number", "Hand-written weights", "Learned weights")
    return _table(header, rows)


def comparison_text(summary, hand):
    """Return the main numbers of the comparison of the trained model with the programs."""
    sudoku = summary["sudoku"]
    mazes, formulas = summary["mazes"]["sets"], summary["formulas"]["sets"]
    others = hand["mazes"]["sets"] + hand["formulas"]["sets"]
    rounds = all(sudoku[name] == hand["sudoku"][name] for name in ("rounds_mean", "rounds_max"))
    for part, old in zip(mazes + formulas, others, strict=True):
        rounds = rounds and part["rounds_mean"] == old["rounds_mean"]
        rounds = rounds and part["rounds_max"] == old["rounds_max"]
    names = ("guesses_mean", "guesses_max", "backs_max")
    guesses = all(sudoku[name] == hand["sudoku"][name] for name in names)
    text = (
        f"- **Sudoku.** {sudoku['puzzles']:,} puzzles. The trained model stops by itself with "
        f"the correct solution on **{sudoku['solved']:,}** of them. On "
        f"**{sudoku['same_as_alone']:,}** the run ends as the run of the hand-written model "
        f"for Sudoku alone: the same answer, the same numbers of guesses and of guesses taken "
        f"back, and the same number of rounds after the reading. For "
        f"{sudoku['compared_guesses']:,} puzzles, each guess was compared with the normal "
        f"program: the same guesses in the same order on **{sudoku['same_guesses']:,}**.\n"
        f"- **Mazes.** {sum(part['mazes'] for part in mazes):,} mazes. The trained model makes "
        f"the moves of the normal program in the same order on "
        f"**{sum(part['same_moves'] for part in mazes):,}** of them.\n"
        f"- **SAT.** {sum(part['formulas'] for part in formulas):,} formulas. The trained model "
        f"makes the guesses of the normal program in the same order on "
        f"**{sum(part['same_guesses'] for part in formulas):,}** of them.\n"
    )
    text += (
        "- The mean and the largest number of rounds of each set are the numbers of the model "
        "with the hand-written weights."
        if rounds
        else "- **The numbers of rounds are NOT the numbers of the hand-written model.**"
    )
    text += (
        " The mean and the largest number of guesses of a Sudoku puzzle are its numbers too."
        if guesses
        else " **The numbers of guesses of a Sudoku puzzle are NOT its numbers.**"
    )
    longest = max(part["rounds_max"] for part in mazes + formulas)
    stopped = sum(part["stopped"] for part in mazes + formulas)
    count = sum(part["mazes"] for part in mazes) + sum(part["formulas"] for part in formulas)
    text += (
        f"\n- {stopped:,} of the {count:,} runs of a maze or of a formula stop by themselves. "
        f"The longest one has {longest:,} rounds."
    )
    return text


def rounds_check(written, learned, count=6, seed=7, limit=400_000):
    """Compare each output of each neuron in each round, for the model with the hand-written
    weights (`written`) and the model with the learned weights (`learned`), on `count` made-up
    problems of each task.

    Return a dictionary for each task: the number of runs that ended in `limit` rounds
    (`runs`), their rounds, the runs with a different output (`differ`), and for each group
    the number of outputs that only one of the two models has (`groups`). The second model
    runs the rounds of the first one.
    """
    size = shared.sizes(written)
    hand, new = FastKernel(written), FastKernel(learned)
    numbers = np.arange(written.count)
    group_of = {}
    for name, group in written.groups.items():
        group_of |= {int(number): name for number in np.ravel(group)}
    texts = {
        "sudoku": map(shared.sudoku_text, trained.sudoku_puzzles(count, size.order, seed)[0]),
        "maze": map(
            shared.maze_text, maze.random_mazes(count, size.rows, size.columns, seed + 1)
        ),
        "sat": map(shared.formula_text, trained.problems("sat", size, count, seed + 2)),
    }
    result = {}
    for task, some in texts.items():
        some = list(some)
        ends = shared.run(hand, some, np.zeros(0, dtype=np.int64), limit).rounds
        fact = {"runs": 0, "rounds": 0, "differ": 0, "groups": collections.Counter()}
        for text, rounds in zip(some, ends, strict=True):
            if rounds <= 0:
                continue
            tokens = shared.tokens_of(text)
            first = {tuple(line) for line in hand.firings(tokens, int(rounds), numbers).tolist()}
            second = {tuple(line) for line in new.firings(tokens, int(rounds), numbers).tolist()}
            fact["runs"] += 1
            fact["rounds"] += int(rounds)
            fact["differ"] += first != second
            fact["groups"].update(group_of[neuron] for _, neuron, _ in first ^ second)
        result[task] = fact
    return result


def rounds_text(check):
    """Return the text of the result of `rounds_check`."""
    lines = []
    for task, fact in check.items():
        line = f"- **{TASK_NAMES[task]}.** {fact['runs']} runs, {fact['rounds']:,} rounds in all. "
        if not fact["differ"]:
            lines.append(line + "Each output of each neuron in each round is the same.")
            continue
        groups = ", ".join(
            f"`{name}` ({number:,} outputs)" for name, number in sorted(fact["groups"].items())
        )
        lines.append(
            f"{line}In {fact['differ']} of the runs, some outputs are not the same. They are "
            f"outputs of these groups: {groups}. Each other output of each neuron in each "
            f"round is the same."
        )
    return "\n".join(lines)


def overlap(size, searches, seed, puzzles=None):
    """Count the made-up problems of a training that are also problems of the comparison of
    `shared.py`, and the problems of its test that are also problems of the training.

    `size` has the sizes of the model of the comparison, and `searches` and `seed` are the
    numbers of `trained.train`. A set of the comparison that does not fit these sizes has a
    model with its own sizes, and this model has its own training (see `shared.compare`).
    `puzzles` has the clues of the puzzles of the comparison (puzzles, cells), or None: then
    the Sudoku is not counted.

    Return a dictionary for each task with the numbers of problems `training`, `test` and
    `comparison`, and with these counts: the training problems that are in the comparison
    (`shared`), the problems of the comparison that are equal to a training problem
    (`known`), of these the formulas with no clause (`empty`, for SAT), and the test problems
    that are training problems (`again`). Two formulas are equal if their texts for the model
    are equal, and two mazes if their grids for the model are equal.
    """
    first = {task: seed + 10 * number for number, task in enumerate(trained.TASKS)}
    few = max(1, searches // 5)

    def ours(task, sizes, name):
        if name == "training":
            return trained.problems(task, sizes, searches, first[task])
        return trained.problems(task, sizes, few, first[task] + 5)

    result = {}
    # The mazes. A set that does not fit the grid of the model has a model with its own grid.
    sets = collections.defaultdict(collections.Counter)
    for kind, rows, columns, count in maze.SETS:
        fits = rows <= size.rows and columns <= size.columns
        sizes = size if fits else dataclasses.replace(size, rows=rows, columns=columns)
        make = maze.corridor_mazes if kind == "corridors" else maze.random_mazes
        for grid in make(count, rows, columns, maze.SEED):
            sets[sizes][maze.fit(grid, sizes.rows, sizes.columns).tobytes()] += 1
    fact = collections.Counter()
    for sizes, theirs in sets.items():
        training = [np.asarray(grid).tobytes() for grid in ours("maze", sizes, "training")]
        test = [np.asarray(grid).tobytes() for grid in ours("maze", sizes, "test")]
        fact.update(_overlap(training, test, theirs))
    result["maze"] = dict(fact)
    # The formulas.
    sets = collections.defaultdict(collections.Counter)
    for kind, variables, least, most, count in sat.SETS:
        fits = variables <= size.variables and most <= size.clauses
        sizes = size if fits else dataclasses.replace(size, variables=variables, clauses=most)
        make = sat.mixed_formulas if kind == "mixed" else sat.random_formulas
        for formula in make(count, variables, least, most, sat.SEED):
            sets[sizes][shared.formula_text(formula)] += 1
    fact = collections.Counter()
    for sizes, theirs in sets.items():
        training = [shared.formula_text(one) for one in ours("sat", sizes, "training")]
        test = [shared.formula_text(one) for one in ours("sat", sizes, "test")]
        fact.update(_overlap(training, test, theirs))
        fact["empty"] += theirs[shared.formula_text([])] * (shared.formula_text([]) in training)
    result["sat"] = dict(fact)
    if puzzles is not None:
        puzzles = np.asarray(puzzles)
        theirs = collections.Counter(line.tobytes() for line in puzzles.astype(np.int8))
        made = {}
        for name in ("training", "test"):
            lines = np.asarray(ours("sudoku", size, name), dtype=np.int8)
            made[name] = [line.tobytes() for line in lines]
        result["sudoku"] = dict(_overlap(made["training"], made["test"], theirs))
    return result


def _overlap(training, test, theirs):
    """Return the counts of `overlap` for the problems of one model, each problem as bytes or
    as a text. `theirs` counts each problem of the comparison."""
    known = set(training)
    return collections.Counter(
        {
            "training": len(training),
            "test": len(test),
            "comparison": sum(theirs.values()),
            "shared": sum(one in theirs for one in training),
            "known": sum(theirs[one] for one in known if one in theirs),
            "again": sum(one in known for one in test),
        }
    )


def overlap_text(counts):
    """Return the text of the result of `overlap`."""
    names = {"sudoku": "puzzles", "maze": "mazes", "sat": "formulas"}
    lines = []
    for task in trained.TASKS:
        if task not in counts:
            lines.append(f"- **{TASK_NAMES[task]}.** Not counted: the notebook has no train.csv.")
            continue
        fact, name = collections.Counter(counts[task]), names[task]
        line = (
            f"- **{TASK_NAMES[task]}.** {fact['shared']:,} of the {fact['training']:,} made-up "
            f"{name} of the training are also {name} of the comparison. {fact['known']:,} of "
            f"the {fact['comparison']:,} {name} of the comparison are equal to one of them."
        )
        if fact["empty"]:
            line += f" {fact['empty']:,} of these are the empty formula, with no clause."
        line += (
            f" {fact['again']:,} of the {fact['test']:,} {name} of the test are also {name} of "
            f"the training."
        )
        lines.append(line)
    return "\n".join(lines)
