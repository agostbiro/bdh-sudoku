"""The tables, the figures and the texts of the maze notebook.

A function returns Markdown text, or a figure with its caption. `bdh_sudoku.report.show` shows
them in the notebook.
"""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from bdh_sudoku.backtracking import kernel, maze, parts
from bdh_sudoku.backtracking.fast import reference_checksums

BLUE = "#1b6ca8"
LIGHT = "#b9d3e6"
DARK = "#3d3d3d"
GRAY = "#6b6b6b"

# A small maze with two dead ends before the goal. The notebook follows the model on it.
EXAMPLE = """
.#...
.#.#.
S..#G
.#.#.
"""


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _place(cell, columns):
    """Return the row and the column of a cell as text. The two numbers count from 1."""
    return f"({cell // columns + 1}, {cell % columns + 1})"


def _cells(values, columns):
    """Return the places of the active cells of one group in one round."""
    return " ".join(_place(cell, columns) for cell in np.flatnonzero(values)) or "-"


# ---- The model ----


def size_text(model):
    """Return the sizes of the model."""
    pairs = model.count * model.count
    return (
        f"The model has **{model.count:,} neurons**. The graph gx has {len(model.gx_weight):,} "
        f"edges, the graph gy has {len(model.gy_weight):,} edges and the graph gs has "
        f"{len(model.gs_value):,} synapses. A full graph would have {pairs:,} edges. "
        f"All weights are whole numbers from {int(model.gx_weight.min())} to "
        f"{int(model.gx_weight.max())}.\n\n"
        f"The weights that read the maze are apart from these graphs. The vector of a token "
        f"has {model.encoder.shape[0]} numbers. The table `token_emb` has {len(model.token_emb)} "
        f"lines and the table `place_emb` has {len(model.place_emb)} lines. The encoder has "
        f"{int((model.encoder != 0).sum()):,} weights that are not 0, from "
        f"{int(model.encoder.min())} to {int(model.encoder.max())}."
    )


def groups_table(model):
    """Return the table of the groups of neurons, with the module that makes each group."""
    rows = []
    for name, numbers in model.groups.items():
        source = "the parts" if name in parts.ROLES else "the maze"
        rows.append((f"`{name}`", f"{numbers.size:,}", source, maze.ROLES[name]))
    return _table(("Group", "Neurons", "Made by", "Role"), rows)


def shared_text(model, sudoku):
    """Return how much of the maze model and of the Sudoku model comes from the parts."""
    lines = []
    for title, other in (("maze", model), ("Sudoku", sudoku)):
        shared = [name for name in other.groups if name in parts.ROLES]
        own = [name for name in other.groups if name not in parts.ROLES]
        neurons = sum(other.groups[name].size for name in shared)
        lines.append(
            f"- The {title} model has {len(other.groups)} groups of neurons. "
            f"{len(shared)} groups with {neurons:,} neurons come from the parts, and "
            f"{len(own)} groups with {other.count - neurons:,} neurons are its own."
        )
    both = [name for name in model.groups if name in sudoku.groups]
    lines.append(
        "- The groups of the parts are the same in the two models: "
        + ", ".join(f"`{name}`" for name in both)
        + ". The number of neurons of a group can be different, because the two models have "
        "different numbers of levels."
    )
    return "\n".join(lines)


def reading_table(model, grid, first=8, last=3):
    """Return what the model does in the rounds that read the tokens of one maze.

    The table has the first rounds, and the last rounds of the reading with the rounds after it.
    """
    grid = np.asarray(grid)
    columns = grid.shape[1]
    names = model.names()
    bias = int(model.groups["bias"])
    place = {(value, key): i for i, (value, key) in enumerate(zip(model.gs_value, model.gs_key))}
    facts = {
        name: [place[(int(neuron), bias)] for neuron in model.groups[name]]
        for name in ("wall", "origin", "goal")
    }
    start_synapse = place[(int(model.groups["start"]), bias)]
    state = kernel.sparse_start(model, grid)
    shown = [*range(1, first + 1), None, *range(model.places - last + 1, model.places + 4)]
    rows = []
    for number in range(1, model.places + 4):
        cell = number - 1
        if cell < model.places:
            token = int(state.tokens[cell])
            active = np.flatnonzero(kernel.encode(model, token, cell))
            line = [_place(cell, columns), f"{token} ({maze.SYMBOLS[token]})"]
            line.append(" ".join(f"`{names[neuron]}`" for neuron in active) or "-")
        else:
            line = ["-", "-", "-"]
        state = kernel.sparse_step(model, state)
        line += [int((state.sigma[facts[name]] > 0).sum()) for name in facts]
        line += [int(state.sigma[start_synapse]), int(state.y[bias]), int((state.y > 0).sum())]
        if number in shown:
            rows.append([number, *line])
        elif number == first + 1:
            rows.append(["..."] * 10)
    header = ("Round", "Cell", "Token", "Neurons that the token makes active")
    header += ("Wall synapses", "Start synapses", "Goal synapses")
    header += ("Synapse (`start`, `bias`)", "y of `bias`", "Neurons with y > 0")
    return _table(header, rows)


# ---- One search ----


def trace(fast, grid, names=None):
    """Return the output y of some groups of neurons in each round of the run of one maze.

    The result has the number of rounds and, for each group, an array (rounds, neurons). With
    no names, it has all groups. This is for a small model only: the result keeps a number for
    each neuron and each round.
    """
    model = fast.model
    grid = np.asarray(grid)
    names = list(model.groups) if names is None else [*names, "at"]
    groups = [model.groups[name].ravel() for name in names]
    rounds = int(maze.walk(fast, grid).rounds[0])
    y, _ = fast.record(grid.ravel(), rounds, np.concatenate(groups))
    result = {"rounds": rounds, "columns": grid.shape[1]}
    ends = np.cumsum([len(group) for group in groups])
    for name, part in zip(names, np.split(y, ends[:-1], axis=1), strict=True):
        result[name] = part
    level = result["at"].argmax(axis=1).astype(float)
    level[result["at"].sum(axis=1) == 0] = np.nan
    result["level"] = level
    return result


def walk_text(fast, grid):
    """Return the answer of the model for one maze and the size of its search."""
    grid = np.asarray(grid)
    result = maze.walk(fast, grid)
    text = (
        f"The model stops after {int(result.rounds[0]):,} rounds. It makes "
        f"{int(result.moves[0]):,} moves and takes {int(result.backs[0]):,} of them back."
    )
    if result.failed[0]:
        return text + " The neuron `failed` is active at the end: the maze has no way out."
    way = np.flatnonzero(result.path[0])
    text += f" The neuron `done` is active at the end, and {len(way)} `path` neurons are active:"
    return text + "\n\n```\n" + maze.draw(grid, way) + "\n```"


def events_text(fast, grid):
    """Return the moves of the model on one maze as text, and say if the program makes them."""
    grid = np.asarray(grid)
    columns = grid.shape[1]
    events = maze.model_events(fast, grid, int(maze.walk(fast, grid).rounds[0]))
    expected = []
    maze.escape(grid, expected)
    words = {"move": "to", "back": "back from"}
    text = ", ".join(f"{words[kind]} {_place(cell, columns)}" for kind, cell in events)
    same = "the same list" if events == expected else "A DIFFERENT LIST"
    return f"The moves of the model, in their order: {text}.\n\nThe program `escape` gives {same}."


def maze_figure(fast, grid):
    """Return the figure of one maze with the search of the model on it."""
    grid = np.asarray(grid)
    rows, columns = grid.shape
    result = maze.walk(fast, grid)
    events = maze.model_events(fast, grid, int(result.rounds[0]))
    kinds = np.zeros(grid.size, dtype=np.int64)  # 0 free, 1 wall, 2 left, 3 way
    kinds[grid.ravel() == maze.WALL] = 1
    kinds[[cell for kind, cell in events if kind == "back"]] = 2
    kinds[result.path[0]] = 3
    colors = np.array([[255, 255, 255], [61, 61, 61], [185, 211, 230], [27, 108, 168]])
    side = min(0.42, 9.0 / columns)
    figure = Figure(figsize=(max(side * columns, 6.5), side * rows + 0.5), layout="constrained")
    figure.set_label("maze_search")
    axis = figure.subplots()
    axis.imshow(colors[kinds].reshape(rows, columns, 3), interpolation="nearest")
    axis.set_xticks(np.arange(-0.5, columns), minor=True)
    axis.set_yticks(np.arange(-0.5, rows), minor=True)
    axis.grid(which="minor", color="#d0d0d0", linewidth=0.5)
    axis.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for token, letter in ((maze.START, "S"), (maze.GOAL, "G")):
        row, column = np.argwhere(grid == token)[0]
        color = "white" if kinds[row * columns + column] == 3 else "black"
        axis.text(column, row, letter, ha="center", va="center", color=color, fontsize=9)
    handles = [
        Patch(facecolor=DARK, label="Wall"),
        Patch(facecolor=BLUE, label="The way of the model"),
        Patch(facecolor=LIGHT, label="Entered and left again"),
        Patch(facecolor="white", edgecolor=GRAY, label="Free, not entered"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
    left = int((kinds == 2).sum())
    caption = (
        f"The search of the model on a maze of {rows} by {columns} cells. The model stops after "
        f"{int(result.rounds[0]):,} rounds with {int(result.moves[0])} moves, and it takes "
        f"{int(result.backs[0])} of them back. The way has {int((kinds == 3).sum())} cells. "
        f"The search entered {left} more cells and left them again. S is the start and G is "
        "the goal."
    )
    return figure, caption


def level_figure(run):
    """Return the figure of the level of the search in each round."""
    figure = Figure(figsize=(9.0, 2.6), layout="constrained")
    figure.set_label("maze_level")
    axis = figure.subplots()
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e3e3e3", linewidth=0.6)
    axis.set_axisbelow(True)
    rounds = np.arange(1, run["rounds"] + 1)
    axis.step(rounds, run["level"], where="post", color=BLUE, linewidth=1.2)
    axis.set_xlim(0, run["rounds"])
    axis.set_xlabel("Round")
    axis.set_ylabel("Level of the search")
    caption = (
        "The level of the search in each round of the run on the maze of the figure before. "
        "The level is the number of moves on the way from the start to the place of the "
        "search. A move makes it rise by 1, and a step back makes it fall by 1. The line "
        "starts after the rounds that read the tokens."
    )
    return figure, caption


def _close_up(run, first, last, pulses):
    columns = run["columns"]
    signals = ["quiet", "can_move", "arrived"]
    signals += [f"{pulses}[{i}]" for i in range(run[pulses].shape[1])]
    header = ("Round", *(f"`{name}`" for name in signals), "level (`at`)", "key (`depth`)")
    writers = ("visit", "step") if pulses == "push" else ("unstep", "left")
    header += tuple(f"`{name}`" for name in (*writers, "here"))
    header += ("`free` active", "`option` active")
    rows = []
    for number in range(first, last + 1):
        i = number - 1
        row = [number, *(int(run[name][i, 0]) for name in ("quiet", "can_move", "arrived"))]
        row += [int(value) for value in run[pulses][i]]
        row += [" ".join(map(str, np.flatnonzero(run[name][i]))) or "-" for name in ("at", "depth")]
        row += [_cells(run[name][i], columns) for name in (*writers, "here")]
        row += [int((run[name][i] > 0).sum()) for name in ("free", "option")]
        rows.append(row)
    return _table(header, rows)


def push_table(run):
    """Return the table of the rounds of the first move."""
    if not run["push"].any():
        return "The run has no move."
    start = int(np.flatnonzero(run["push"][:, 0])[0]) + 1
    return _close_up(run, start - 2, min(start + 8, run["rounds"]), "push")


def pop_table(run):
    """Return the table of the rounds in which the model takes a move back for the first time."""
    if not run["pop"].any():
        return "The run takes no move back."
    start = int(np.flatnonzero(run["pop"][:, 0])[0]) + 1
    return _close_up(run, start - 2, min(start + 8, run["rounds"]), "pop")


def stop_text(fast, run, grid):
    """Return the text about the end of the run of one maze."""
    grid = np.asarray(grid)
    rounds = run["rounds"]
    early = maze.walk(fast, grid, rounds - 1)
    if run["done"].any():
        done = int(np.flatnonzero(run["done"][:, 0])[0]) + 1
        path = int(np.flatnonzero(run["path"].any(axis=1))[0]) + 1
        first = (
            f"- The neuron `done` has its first output in the round {done}, and the `path` "
            f"neurons in the round {path}. Before that, no `path` neuron has an output.\n"
        )
    else:
        failed = int(np.flatnonzero(run["failed"][:, 0])[0]) + 1
        first = (
            f"- The neuron `failed` has its first output in the round {failed}. The neuron "
            "`done` and the `path` neurons have no output in the run.\n"
        )
    return (
        f"{first}"
        f"- The round {rounds} changes nothing: not an output and not a synapse. The run ends "
        "there. No program tells the model to stop.\n"
        f"- With a limit of {rounds - 1} rounds, the run does not end by itself: the result has "
        f"the round {int(early.rounds[0])}, which means no stop."
    )


# ---- The memory ----


def stack_table(model, grid):
    """Return the entries of the levels in the synapses at the end of the run of one maze."""
    grid = np.asarray(grid)
    columns = grid.shape[1]
    groups = model.groups
    place = {(value, key): i for i, (value, key) in enumerate(zip(model.gs_value, model.gs_key))}
    state = kernel.sparse_start(model, grid)
    while True:
        new = kernel.sparse_step(model, state)
        if kernel.stopped(state, new):
            break
        state = new

    def synapses(name, keys):
        table = [[place[(int(neuron), int(key))] for key in keys] for neuron in groups[name]]
        return state.sigma[np.array(table)]

    step, unstep = synapses("step", groups["depth"]), synapses("unstep", groups["depth"])
    rows = []
    for level in range(len(groups["depth"])):
        if not step[:, level].any():
            break
        written = _cells(step[:, level], columns)
        cancelled = _cells(unstep[:, level], columns)
        rows.append((level, written, cancelled, _cells(step[:, level] - unstep[:, level], columns)))
    header = ("Level", "Cells that `step` wrote", "Cells that `unstep` cancelled", "The difference")
    bias = [groups["bias"]]
    visit, left = synapses("visit", bias)[:, 0], synapses("left", bias)[:, 0]
    text = (
        f"\n\nOn the key `bias`, `visit` has an entry for {int((visit > 0).sum())} cells and "
        f"`left` has an entry for {int((left > 0).sum())} of them. The cells with `visit` and "
        f"with no `left` are the way: {_cells((visit > 0) & (left == 0), columns)}."
    )
    return _table(header, rows) + text


def memory_text(fast, grids):
    """Return the result of the test that sets all outputs to 0 at each rest."""
    plain = maze.walk(fast, grids)
    wiped = maze.walk(fast, grids, wipe=True)
    names = ("path", "done", "failed", "moves", "backs")
    same = all(np.array_equal(getattr(plain, name), getattr(wiped, name)) for name in names)
    rests = bool(np.array_equal(wiped.wipes, plain.moves + plain.backs + 1))
    order = all(
        maze.model_events(fast, grid, int(wiped.rounds[number]), wipe=True)
        == maze.model_events(fast, grid, int(plain.rounds[number]))
        for number, grid in enumerate(grids)
    )
    return (
        f"- The test has {len(plain.rounds):,} mazes. {int(plain.done.sum()):,} have a way out.\n"
        f"- The runs set all outputs to 0 for {int(wiped.wipes.sum()):,} times in sum. This is "
        f"one time before each move, before each step back and at the end: "
        f"{'yes' if rests else 'NO'}.\n"
        f"- Each run gives the same way, the same end and the same numbers of moves as the "
        f"run with no change: {'yes' if same else 'NO'}.\n"
        f"- Each run makes the same moves and takes the same moves back, in the same order: "
        f"{'yes' if order else 'NO'}.\n"
        f"- A run needs more rounds: {plain.rounds.mean():,.0f} rounds as the mean with no "
        f"change, and {wiped.rounds.mean():,.0f} rounds with the outputs set to 0."
    )


# ---- The checks ----


def checks_text(fast, grids):
    """Return the result of the comparison of the three forms of the round on some mazes."""
    import torch

    model = fast.model
    matrices = kernel.dense_matrices(model)
    rounds_sum = 0
    dense = sparse = True
    for grid in grids:
        tokens = np.asarray(grid).ravel()
        rounds = int(maze.walk(fast, grid).rounds[0])
        rounds_sum += rounds
        sums = fast.checksums(tokens, rounds)
        sparse &= bool(np.array_equal(sums, reference_checksums(fast, tokens, rounds)))
        state = kernel.sparse_start(model, tokens)
        y = torch.zeros(model.count, dtype=torch.float64)
        sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
        for number in range(rounds):
            state = kernel.sparse_step(model, state)
            token = (tokens[number], number) if number < model.places else None
            x, y, sigma = kernel.dense_step(matrices, y, sigma, token)
            dense &= bool(np.array_equal(x.numpy(), state.x) and np.array_equal(y.numpy(), state.y))
            dense &= bool(
                np.array_equal(sigma.numpy()[model.gs_value, model.gs_key], state.sigma)
            )
    return (
        f"- The check has {len(grids)} mazes and {rounds_sum:,} rounds in sum.\n"
        f"- The round with matrices and the round on lists of edges give the same x, y and "
        f"sigma in each round: {'yes' if dense else 'NO'}.\n"
        f"- The round in C gives the same checksums of x, y and sigma as the round on lists of "
        f"edges, in each round: {'yes' if sparse else 'NO'}."
    )


def smaller_text(fast, rows, columns, shapes, count, seed):
    """Return the result of the runs of a model on mazes that are smaller than its grid."""
    lines = []
    for small_rows, small_columns in shapes:
        grids = maze.random_mazes(count, small_rows, small_columns, seed)
        fitted = np.stack([maze.fit(grid, rows, columns) for grid in grids])
        result = maze.walk(fast, fitted)
        same = ways = 0
        for number, grid in enumerate(grids):
            events = []
            way = maze.escape(grid, events)
            in_large = [
                (kind, cell // small_columns * columns + cell % small_columns)
                for kind, cell in events
            ]
            rounds = int(result.rounds[number])
            same += bool(
                maze.model_events(fast, fitted[number], rounds) == in_large
                and result.done[number] == (way is not None)
                and result.failed[number] == (way is None)
            )
            ways += way is not None
        lines.append(
            f"| {small_rows} by {small_columns} | {count:,} | {ways:,} | {same:,} | "
            f"{result.rounds.mean():,.0f} |"
        )
    header = (
        "| Size of the mazes | Mazes | With a way out | The model makes the moves of the "
        "program | Mean rounds |\n|---|---|---|---|---|\n"
    )
    return header + "\n".join(lines)


# ---- The results on many mazes ----


def results_table(summary):
    """Return the table of the comparison of the model with the program on many mazes."""
    rows = []
    for part in summary["sets"]:
        rows.append(
            (
                f"{part['rows']} by {part['columns']}",
                part["kind"],
                f"{part['neurons']:,}",
                f"{part['mazes']:,}",
                f"{part['mazes'] - part['way_out']:,}",
                f"{part['stopped']:,}",
                f"{part['same_answer']:,}",
                f"{part['same_moves']:,}",
                f"{part['rounds_mean']:,.0f}",
                f"{part['rounds_max']:,}",
                f"{part['moves_max']:,} / {part['backs_max']:,}",
            )
        )
    header = ("Grid", "Kind of maze", "Neurons", "Mazes", "With no way out", "The model stops")
    header += ("The same answer", "The same moves in the same order", "Mean rounds")
    header += ("Most rounds", "Most moves / steps back")
    return _table(header, rows)


def results_text(summary):
    """Return the main numbers of the comparison on many mazes."""
    sets = summary["sets"]
    mazes = sum(part["mazes"] for part in sets)
    none = mazes - sum(part["way_out"] for part in sets)
    same = sum(part["same_moves"] for part in sets)
    answers = sum(part["same_answer"] for part in sets)
    stopped = sum(part["stopped"] for part in sets)
    return (
        f"The comparison has **{mazes:,} random mazes**. {none:,} of them have no way out. The "
        f"model stops by itself on {stopped:,} mazes. It gives the answer of the program on "
        f"**{answers:,}** mazes, and it makes the moves of the program in the same order on "
        f"**{same:,}** mazes."
    )


def activity_text(summary):
    """Return the text about the part of the neurons that are active."""
    lines = [
        f"- {part['rows']} by {part['columns']}, {part['kind']}: x > 0 for "
        f"{100 * part['x_active']:.1f}% of the neurons and y > 0 for "
        f"{100 * part['y_active']:.1f}%. The largest synapse is {part['max_sigma']}."
        for part in summary["sets"]
    ]
    lines.append(
        "- A part is the mean of the mazes of a set. The part of one maze is the mean of the "
        "rounds of its run."
    )
    return "\n".join(lines)
