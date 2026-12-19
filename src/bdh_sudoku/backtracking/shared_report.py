"""The tables, the figures and the texts of the notebook of the model for three tasks.

A function returns Markdown text, or a figure with its caption. `bdh_sudoku.report.show` shows
them in the notebook.
"""

import textwrap

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from bdh_sudoku.backtracking import circuit, kernel, maze, maze_report, sat, sat_report, shared
from bdh_sudoku.backtracking import report as sudoku_report
from bdh_sudoku.backtracking.fast import FastKernel, reference_checksums
from bdh_sudoku.backtracking.fast import solve as solve_alone
from bdh_sudoku.backtracking.search import search

BLUE = "#1b6ca8"
GRAY = "#6b6b6b"

# One problem of each task. The notebook follows the model on them. `HARD` is a second Sudoku:
# the first one needs no guess.
SUDOKU = sudoku_report.grid(sudoku_report.EASY)
HARD = sudoku_report.grid(sudoku_report.HARD)
MAZE = maze.parse(maze_report.EXAMPLE)
FORMULA = sat_report.EXAMPLE

# The parts of the model. Each group of neurons is in one of them.
PARTS = ("the reading", "the search", "Sudoku", "the maze", "SAT")
TASK_PARTS = dict(zip(shared.TASKS, PARTS[2:], strict=True))


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _yes(value):
    return "yes" if value else "NO"


def texts():
    """Return the text of the example of each task."""
    return {
        "Sudoku": shared.sudoku_text(SUDOKU),
        "maze": shared.maze_text(MAZE),
        "SAT": shared.formula_text(FORMULA),
    }


def wrong_texts():
    """Return texts that are not one of the three kinds, each with a name."""
    sudoku, walk, formula = texts().values()
    return {
        "The Sudoku with no last symbol": sudoku[:-2],
        "The Sudoku with one more symbol": sudoku + " 5",
        "The Sudoku with a space at the end": sudoku + " ",
        "The Sudoku with the letter S in the last cell": sudoku[:-1] + "S",
        "The maze with no last symbol": walk[:-2],
        "The maze with no start cell": walk.replace("S", "."),
        "The formula with no word END": formula[:-4],
        "The formula with EN at the end": formula[:-1],
        "The formula with no letter B": formula[1:],
        "One symbol": "5",
        "No character": "",
    }


def unchecked_texts():
    """Return texts with an error that the model does not find: a task starts."""
    _, walk, formula = texts().values()
    return {
        "The word BEND": "BEND",
        "The formula after a symbol of a grid": ". " + formula,
        "A formula with a variable that the model does not have": "BEGIN x9 CLOSE END",
        "A formula with two spaces after a literal": "BEGIN x1  CLOSE END",
        "The maze with a second goal": walk[:-1] + "G",
    }


def part_of(name):
    """Return the part of the model that a group of neurons is in."""
    if name in shared.READING:
        return PARTS[0]
    if "." in name:
        return TASK_PARTS[name.split(".")[0]]
    return PARTS[1]


def _part_neurons(model):
    """Return the neurons of each part."""
    neurons = {part: [] for part in PARTS}
    for name, numbers in model.groups.items():
        neurons[part_of(name)].append(numbers.ravel())
    return {part: np.concatenate(numbers) for part, numbers in neurons.items()}


def _names(model):
    """Return the name of each neuron. The neuron of a character has the character."""
    names = model.names()
    for letter, neuron in zip(shared.CHARS, model.groups["char"], strict=True):
        names[neuron] = "char space" if letter == " " else f"char {letter}"
    return names


# ---- The texts and the model ----


def texts_text():
    """Return the three example texts."""
    parts = []
    for name, text in texts().items():
        wrapped = textwrap.fill(text, 90)
        parts.append(f"**{name}**, {len(text)} characters:\n\n```\n{wrapped}\n```")
    parts.append(
        "A text is one line. The lines of this page break it only to show it. The model gets "
        "nothing else: no name of the task, no number of cells and no place of a character."
    )
    return "\n\n".join(parts)


def size_text(model):
    """Return the sizes of the model."""
    size = shared.sizes(model)
    side = size.order**2
    return (
        f"The model is for a Sudoku of {side} by {side}, for a maze of {size.rows} by "
        f"{size.columns}, and for formulas with {size.variables} variables and {size.clauses} "
        f"clauses at most. It has **{model.count:,} neurons**. The graph gx has "
        f"{len(model.gx_weight):,} edges, the graph gy has {len(model.gy_weight):,} edges and "
        f"the graph gs has {len(model.gs_value):,} synapses. A full graph would have "
        f"{model.count * model.count:,} edges. The weights of gx are whole numbers from "
        f"{int(model.gx_weight.min())} to {int(model.gx_weight.max())}, and those of gy are "
        f"whole numbers from {int(model.gy_weight.min())} to {int(model.gy_weight.max())}.\n\n"
        f"The weights that read a character are apart from these graphs. The table of the "
        f"tokens has {len(model.token_emb)} lines, one for each ASCII code. The encoder has "
        f"{int((model.encoder != 0).sum())} weights that are not 0. Each of them is 1."
    )


def parts_table(models):
    """Return the number of neurons of each part, for some models (a name for each one)."""
    neurons = {label: _part_neurons(model) for label, model in models.items()}
    rows = [[part, *(f"{neurons[label][part].size:,}" for label in models)] for part in PARTS]
    rows.append(["**All**", *(f"**{model.count:,}**" for model in models.values())])
    return _table(("Part", *models), rows)


def alone_table(models):
    """Return the number of neurons of the model for each task alone, for the sizes of some
    models of the three tasks (a name for each one)."""
    rows = [[f"The model for {name} alone"] for name in ("Sudoku", "the maze", "SAT")]
    sums = []
    for model in models.values():
        size = shared.sizes(model)
        counts = (
            circuit.build(size.order).count,
            maze.build(size.rows, size.columns).count,
            sat.build(size.variables, size.clauses).count,
        )
        for row, count in zip(rows, counts, strict=True):
            row.append(f"{count:,}")
        sums.append(f"**{sum(counts):,}**")
    rows.append(["**Sum of the three models**", *sums])
    rows.append(["**The model for three tasks**", *(f"**{m.count:,}**" for m in models.values())])
    return _table(("Model", *models), rows)


def groups_table(model, parts=PARTS[:2]):
    """Return the groups of neurons of some parts of the model, with their roles."""
    rows = []
    for name, numbers in model.groups.items():
        if part_of(name) in parts:
            role = shared.role_of(model, name)
            rows.append((f"`{name}`", f"{numbers.size:,}", part_of(name), role))
    return _table(("Group", "Neurons", "Part", "Role"), rows)


# ---- The reading ----


def reading_table(model, text, first, last):
    """Return what the model does in the first rounds of a text, in the last ones and in the
    rounds after the text until the bias neuron fires."""
    names = _names(model)
    tokens = shared.tokens_of(text)
    length = len(tokens)
    state = kernel.sparse_start(model, tokens)
    rows = []
    for number in range(length + 4):
        state = kernel.sparse_step(model, state)
        if first <= number < length - last:
            if number == first:
                rows.append(("...", "...", "...", "..."))
            continue
        if number < length:
            letter = "space" if text[number] == " " else f"`{text[number]}`"
            encoded = np.flatnonzero(kernel.encode(model, tokens[number], 0))
        else:
            letter, encoded = "-", []
        outputs = []
        for neuron in np.flatnonzero(state.y):
            value = int(state.y[neuron])
            outputs.append(f"`{names[neuron]}`" + (f" ({value})" if value != 1 else ""))
        cells = (" ".join(f"`{names[neuron]}`" for neuron in encoded), " ".join(outputs))
        rows.append((number, letter, *(cell or "-" for cell in cells)))
    header = ("Round", "Character", "Neurons that the character makes active")
    return _table((*header, "Neurons with an output y"), rows)


def start_table(fast, lines):
    """Return how the model starts a task after each text of `lines` (a name for each text)."""
    groups = fast.model.groups
    watched = [int(groups[f"{task}.start"]) for task in shared.TASKS] + [int(groups["bias"])]
    rows = []
    for label, text in lines.items():
        runs = shared.run(fast, [text], [])
        rounds = int(runs.rounds[0])
        fired = fast.firings(shared.tokens_of(text), min(rounds, len(text) + 6), watched)
        starts = [f"`{shared.TASKS[neuron]}.start` in the round {number}"
                  for number, neuron, _ in fired.tolist() if neuron < len(shared.TASKS)]
        bias = [number for number, neuron, _ in fired.tolist() if neuron == len(shared.TASKS)]
        done, failed = (bool(value) for value in runs.active[0])
        end = "an answer" if done else "no answer: `failed`" if failed else "no task starts"
        cells = (", ".join(starts) or "none", bias[0] if bias else "-")
        rows.append((label, len(text), *cells, rounds, end))
    header = ("Text", "Characters", "Start neuron that fires", "First round of the bias")
    return _table((*header, "Rounds of the run", "End"), rows)


# ---- One search for three tasks ----


def silence_table(fast, lines):
    """Return the largest number of neurons of each part with an output in one round, for the
    run of each text of `lines`."""
    neurons = _part_neurons(fast.model)
    rows = []
    for label, text in lines.items():
        rounds = int(shared.run(fast, [text], []).rounds[0])
        _, counts = fast.record(shared.tokens_of(text), rounds, [], list(neurons.values()))
        rows.append((label, f"{rounds:,}", *(f"{count:,}" for count in counts.max(axis=0))))
    sizes = [f"{part} ({numbers.size:,} neurons)" for part, numbers in neurons.items()]
    return _table(("Text", "Rounds", *sizes), rows)


def search_table(fast, lines):
    """Return in how many rounds each group of the search has an output, for the run of each
    text of `lines`."""
    groups = fast.model.groups
    names = [name for name in groups if part_of(name) == PARTS[1]]
    rounds, counts = {}, {}
    for label, text in lines.items():
        rounds[label] = int(shared.run(fast, [text], []).rounds[0])
        members = [groups[name].ravel() for name in names]
        _, active = fast.record(shared.tokens_of(text), rounds[label], [], members)
        counts[label] = (active > 0).sum(axis=0)
    rows = []
    for number, name in enumerate(names):
        cells = (f"{counts[label][number]:,}" for label in lines)
        rows.append((f"`{name}`", f"{groups[name].size:,}", *cells))
    header = [f"{label}: rounds with an output, of {rounds[label]:,}" for label in lines]
    return _table(("Group", "Neurons", *header), rows)


def level_figure(fast, lines):
    """Return the figure of the level of the search in each round, for each text of `lines`."""
    figure = Figure(figsize=(9.0, 2.1 * len(lines)), layout="constrained")
    figure.set_label("shared_level")
    axes = figure.subplots(len(lines), 1, squeeze=False).ravel()
    at = fast.model.groups["at"]
    for axis, (label, text) in zip(axes, lines.items(), strict=True):
        rounds = int(shared.run(fast, [text], []).rounds[0])
        y, _ = fast.record(shared.tokens_of(text), rounds, at)
        level = y.argmax(axis=1).astype(float)
        level[y.sum(axis=1) == 0] = np.nan
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e3e3e3", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.step(np.arange(rounds), level, where="post", color=BLUE, linewidth=1.2)
        axis.axvline(len(text), color=GRAY, linewidth=0.8, linestyle=":")
        axis.set_xlim(0, rounds)
        # The line of the level 0 is above the axis, and each mark of the axis is a level.
        axis.set_ylim(-0.4, np.nanmax(level, initial=1.0) + 0.4)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.set_ylabel("Level")
        axis.set_title(label, loc="left", fontsize=10)
    axes[-1].set_xlabel("Round")
    caption = (
        "The level of the search in each round, for one run of the same model on each text. "
        "The level is the number of guesses, or of moves, that the search did not take back. "
        "The same neurons hold it for each task. The dotted line is the end of the text: "
        "before it, the model reads, and there is no level."
    )
    return figure, caption


def _words(events, forms, numbers_of):
    """Return the words of each event of a run. `numbers_of` gives the numbers for the form of
    an event.

    The readers of the events make the event ("error", number) for a round with an output that
    is not one guess and not one move. Its number is the round, counted from 1. The words have
    the round counted from 0, as the tables of the notebook. The number 0 is for a run of a
    maze whose first step is not on the start cell."""
    lines = []
    for kind, *numbers in events:
        if kind == "error" and numbers[0] == 0:
            lines.append("no first step on the start cell")
        elif kind == "error":
            lines.append(f"an output that is not one guess or one move (round {numbers[0] - 1})")
        else:
            lines.append(forms[kind].format(*numbers_of(*numbers)))
    return lines


def _sudoku_words(events):
    forms = {"guess": "guess {} in the cell ({}, {})", "back": "take {} in ({}, {}) back"}
    return _words(events, forms, lambda cell, digit: (digit + 1, cell // 9 + 1, cell % 9 + 1))


def _maze_words(events, columns):
    forms = {"move": "move to ({}, {})", "back": "step back from ({}, {})"}
    return _words(events, forms, lambda cell: (cell // columns + 1, cell % columns + 1))


def _sat_words(events):
    forms = {"guess": "guess that x{} is true", "back": "take the guess for x{} back"}
    return _words(events, forms, lambda variable: (variable + 1,))


def events_text(fast, shown=6):
    """Return the guesses and the moves of the model on the examples, and if they are those of
    the three programs."""
    size = shared.sizes(fast.model)
    runs = []
    expected = []
    solution, _, _ = search(HARD, events=expected)
    result = shared.solve(fast, HARD[None])
    got = shared.sudoku_events(fast, HARD, int(result.rounds[0]))
    right = bool(result.done[0]) and np.array_equal(result.digits[0], solution)
    runs.append(("The second Sudoku", "`search`", expected, got, right, _sudoku_words(got)))
    expected = []
    way = maze.escape(MAZE, expected)
    result = shared.walk(fast, MAZE[None])
    got = shared.maze_events(fast, MAZE, int(result.rounds[0]))
    right = bool(result.done[0]) and np.flatnonzero(result.path[0]).tolist() == sorted(way)
    runs.append(("The maze", "`escape`", expected, got, right, _maze_words(got, size.columns)))
    expected = []
    values = sat.dpll(FORMULA, size.variables, expected)
    result = shared.answer(fast, [FORMULA])
    got = shared.sat_events(fast, FORMULA, int(result.rounds[0]))
    right = sat.end_of(result, 0) == "solution" and result.values[0].tolist() == values
    runs.append(("The formula", "`dpll`", expected, got, right, _sat_words(got)))
    lines = []
    for label, program, expected, got, right, words in runs:
        backs = sum(event[0] == "back" for event in got)
        forward = sum(event[0] in ("guess", "move") for event in got)
        first = ", ".join(words[:shown]) + (", ..." if len(words) > shown else "")
        lines.append(
            f"- **{label}.** The model makes {forward} guesses or moves and takes "
            f"{backs} of them back. They are those of the program {program}, in the same "
            f"order: **{_yes(got == expected)}**. The answer is the answer of the program: "
            f"**{_yes(right)}**. The first ones: {first}."
        )
    return "\n".join(lines)


def alone_text(fast, count=50, seed=7):
    """Return the comparison of the runs of the model with the runs of the model for each task
    alone, on the examples and on some random problems."""
    size = shared.sizes(fast.model)
    cells = size.order**4
    late = shared.reading_rounds(cells)
    clues = np.stack([SUDOKU, HARD])
    result = shared.solve(fast, clues)
    other = solve_alone(FastKernel(circuit.build(size.order)), clues)
    names = ("digits", "done", "failed", "pushes", "pops")
    same = all(np.array_equal(getattr(result, name), getattr(other, name)) for name in names)
    lines = [
        f"- **Sudoku.** The two examples need {result.rounds[0]:,} and {result.rounds[1]:,} "
        f"rounds. The model for Sudoku alone needs {other.rounds[0]:,} and {other.rounds[1]:,}. "
        f"The difference is {late} rounds for each puzzle: "
        f"**{_yes(np.array_equal(result.rounds, other.rounds + late))}**. The answer and the "
        f"numbers of guesses are the same: **{_yes(same)}**."
    ]
    formulas = [FORMULA, *sat.mixed_formulas(count, size.variables, 0, size.clauses, seed)]
    result = shared.answer(fast, formulas)
    other = sat.solve(FastKernel(sat.build(size.variables, size.clauses)), formulas)
    letters = np.array([len(shared.formula_text(formula)) for formula in formulas])
    tokens = np.array([len(sat.tokens_of(formula, size.variables)) for formula in formulas])
    names = ("values", "done", "failed", "guesses", "backs")
    same = all(np.array_equal(getattr(result, name), getattr(other, name)) for name in names)
    after = np.array_equal(result.rounds - letters, other.rounds - tokens + 3)
    lines.append(
        f"- **SAT.** The example and {count} random formulas. The text of the example has "
        f"{letters[0]} characters, and the model for SAT alone reads it as {tokens[0]} tokens. "
        f"After the reading, each run is 3 rounds longer than the run of the model for SAT "
        f"alone: **{_yes(after)}**. The answer and the numbers of guesses are the same: "
        f"**{_yes(same)}**."
    )
    mazes = np.concatenate([MAZE[None], maze.random_mazes(count, size.rows, size.columns, seed)])
    result = shared.walk(fast, mazes)
    other = maze.walk(FastKernel(maze.build(size.rows, size.columns)), mazes)
    names = ("path", "done", "failed", "moves", "backs")
    same = all(np.array_equal(getattr(result, name), getattr(other, name)) for name in names)
    more = (result.rounds - other.rounds).mean()
    lines.append(
        f"- **The maze.** The example and {count} random mazes. The way and the numbers of "
        f"moves are those of the model for the maze alone: **{_yes(same)}**. The runs are "
        f"longer, by {more:,.0f} rounds as the mean. One cause is the text. The other cause is "
        f"the rest of the search: this model waits {shared.WINDOW} rounds with no write before "
        f"the next move, as Sudoku and SAT need. The model for the maze alone waits "
        f"{maze.WINDOW} rounds."
    )
    return "\n".join(lines)


def memory_text(fast, count=50, seed=9):
    """Return the result of the test that sets all outputs to 0 at each rest of the search."""
    size = shared.sizes(fast.model)
    lines = []
    clues = np.stack([SUDOKU, HARD])
    mazes = np.concatenate([MAZE[None], maze.random_mazes(count, size.rows, size.columns, seed)])
    formulas = [FORMULA, *sat.mixed_formulas(count, size.variables, 0, size.clauses, seed)]
    tests = (
        ("Sudoku", shared.solve, shared.sudoku_events, clues, "digits"),
        ("The maze", shared.walk, shared.maze_events, mazes, "path"),
        ("SAT", shared.answer, shared.sat_events, formulas, "values"),
    )
    for label, function, events_of, problems, name in tests:
        plain = function(fast, problems)
        wiped = function(fast, problems, wipe=True)
        # The answer and the end. The guesses and the moves are in the lists of the events.
        names = (name, "done", "failed")
        same = all(np.array_equal(getattr(plain, name), getattr(wiped, name)) for name in names)
        order = True
        for number, problem in enumerate(problems):
            events = events_of(fast, problem, int(plain.rounds[number]))
            other = events_of(fast, problem, int(wiped.rounds[number]), wipe=True)
            order &= events == other and not any(event[0] == "error" for event in events)
        lines.append(
            f"- **{label}.** {len(problems)} runs. The outputs become 0 for "
            f"{int(wiped.wipes.sum()):,} times in sum. Each run gives the same answer and the "
            f"same end as the run with no change: **{_yes(same)}**. Each run makes the same "
            f"guesses or moves and takes the same ones back, in the same order: "
            f"**{_yes(order)}**. A run needs {plain.rounds.mean():,.0f} rounds as the mean with "
            f"no change, and {wiped.rounds.mean():,.0f} rounds with the outputs set to 0."
        )
    return "\n".join(lines)


def checks_text(fast):
    """Return the comparison of the C kernel with the reference kernel on the examples."""
    lines = []
    for label, text in texts().items():
        tokens = shared.tokens_of(text)
        rounds = int(shared.run(fast, [text], []).rounds[0])
        sums = fast.checksums(tokens, rounds)
        same = np.array_equal(sums, reference_checksums(fast, tokens, rounds))
        lines.append(
            f"- {label}: {rounds:,} rounds. The checksums of x, y and the synapses after each "
            f"round are the same in the two kernels: **{_yes(same)}**."
        )
    return "\n".join(lines)


# ---- The results ----


def results_text(summary):
    """Return the main numbers of the comparison on all sets."""
    base, sudoku = summary["base"], summary["sudoku"]
    mazes, formulas = summary["mazes"]["sets"], summary["formulas"]["sets"]
    side = base["order"] ** 2
    late = shared.reading_rounds(side * side)

    def grid(part):
        return part["rows"], part["columns"]

    # A model with another grid for the maze is another graph, also with as many neurons. The
    # number `formula_variables` of a set is the number for which its formulas were made: a
    # formula can use fewer variables.
    own = [part for part in mazes if grid(part) != grid(base)]
    fewer = [part for part in formulas if part["formula_variables"] < part["variables"]]
    text = (
        f"The model of the comparison has **{base['neurons']:,} neurons**. It is for a Sudoku "
        f"of {side} by {side}, a maze of {base['rows']} by {base['columns']}, and formulas with "
        f"{base['variables']} variables and {base['clauses']} clauses at most.\n\n"
        f"- **Sudoku.** {sudoku['puzzles']:,} puzzles. The model stops by itself with the "
        f"correct solution on **{sudoku['solved']:,}** of them. On **{sudoku['same_as_alone']:,}** "
        f"puzzles the run is the run of the model for Sudoku alone, {late} rounds later: the "
        f"same answer and the same numbers of guesses. The {late} rounds are the "
        f"{side * side - 1} spaces of the text and {late - side * side + 1} rounds for the "
        f"start of the search. For {sudoku['compared_guesses']:,} puzzles, each guess was "
        f"compared with the normal program: the guesses are the same in the same order on "
        f"**{sudoku['same_guesses']:,}**.\n"
        f"- **Mazes.** {sum(part['mazes'] for part in mazes):,} mazes. The model makes the "
        f"moves of the normal program in the same order on "
        f"**{sum(part['same_moves'] for part in mazes):,}** of them."
    )
    if own:
        text += (
            f" {sum(part['mazes'] for part in own):,} of the mazes do not fit into the grid "
            f"of the model. A second model with another grid for the maze runs them."
        )
    text += (
        f"\n- **SAT.** {sum(part['formulas'] for part in formulas):,} formulas. The model makes "
        f"the guesses of the normal program in the same order on "
        f"**{sum(part['same_guesses'] for part in formulas):,}** of them."
    )
    if fewer:
        text += (
            f" {sum(part['formulas'] for part in fewer):,} of the formulas are from sets with "
            f"fewer variables than the model has. The program gets the variables of the model "
            f"for them too. A variable that is in no clause has no value. The model and this "
            f"program guess a value for it when the search comes to it."
        )
    return text


def sudoku_table(summary):
    """Return the numbers of the runs of the Sudoku puzzles."""
    part = summary["sudoku"]
    rows = [
        ("Puzzles", f"{part['puzzles']:,}"),
        ("The model stops by itself", f"{part['stopped']:,}"),
        ("It stops with the correct solution", f"{part['solved']:,}"),
        ("The run is the run of the model for Sudoku alone", f"{part['same_as_alone']:,}"),
        ("Puzzles with a comparison of each guess", f"{part['compared_guesses']:,}"),
        ("The same guesses in the same order", f"{part['same_guesses']:,}"),
        ("Mean rounds / most rounds", f"{part['rounds_mean']:,.0f} / {part['rounds_max']:,}"),
        ("Mean guesses / most guesses", f"{part['guesses_mean']:,.1f} / {part['guesses_max']:,}"),
    ]
    return _table(("Number", "Value"), rows)


def mazes_table(summary):
    """Return the table of the comparison of the model with the program on the sets of mazes."""
    rows = []
    for part in summary["mazes"]["sets"]:
        rows.append(
            (
                part["kind"],
                f"{part['maze_rows']} by {part['maze_columns']}",
                f"{part['rows']} by {part['columns']}",
                f"{part['neurons']:,}",
                f"{part['mazes']:,}",
                f"{part['mazes'] - part['way_out']:,}",
                f"{part['stopped']:,}",
                f"{part['same_answer']:,}",
                f"{part['same_moves']:,}",
                f"{part['rounds_mean']:,.0f} / {part['rounds_max']:,}",
            )
        )
    header = ("Kind of maze", "Maze", "Grid of the model", "Neurons", "Mazes", "With no way out")
    header += ("The model stops", "The same answer", "The same moves in the same order")
    return _table((*header, "Mean rounds / most rounds"), rows)


def formulas_table(summary):
    """Return the table of the comparison of the model with the program on the sets of
    formulas."""
    rows = []
    for part in summary["formulas"]["sets"]:
        rows.append(
            (
                part["kind"],
                part["formula_variables"],
                part["variables"],
                f"{part['least']} to {part['most']}",
                f"{part['neurons']:,}",
                f"{part['formulas']:,}",
                f"{part['formulas'] - part['solvable']:,}",
                f"{part['stopped']:,}",
                f"{part['same_answer']:,}",
                f"{part['same_guesses']:,}",
                f"{part['rounds_mean']:,.0f} / {part['rounds_max']:,}",
            )
        )
    header = ("Kind of formula", "Variables of the set", "Variables of the model")
    header += ("Clauses", "Neurons", "Formulas", "With no solution")
    header += ("The model stops", "The same answer", "The same guesses in the same order")
    return _table((*header, "Mean rounds / most rounds"), rows)


def activity_text(summary):
    """Return the text about the part of the neurons that are active."""
    part = summary["sudoku"]
    lines = [
        f"- Sudoku: x > 0 for {100 * part['x_active']:.1f}% of the neurons and y > 0 for "
        f"{100 * part['y_active']:.1f}%. The largest synapse is {part['max_sigma']:,}."
    ]
    for part in summary["mazes"]["sets"]:
        lines.append(
            f"- Mazes of {part['maze_rows']} by {part['maze_columns']}, {part['kind']}: x > 0 "
            f"for {100 * part['x_active']:.1f}% of the neurons and y > 0 for "
            f"{100 * part['y_active']:.1f}%. The largest synapse is {part['max_sigma']:,}."
        )
    for part in summary["formulas"]["sets"]:
        lines.append(
            f"- Formulas with {part['formula_variables']} variables, {part['kind']}: x > 0 for "
            f"{100 * part['x_active']:.1f}% of the neurons and y > 0 for "
            f"{100 * part['y_active']:.1f}%. The largest synapse is {part['max_sigma']:,}."
        )
    lines.append(
        "- A part is the mean of the problems of a set. The part of one problem is the mean of "
        "the rounds of its run. The largest synapse is the largest one of all runs of a set."
    )
    return "\n".join(lines)
