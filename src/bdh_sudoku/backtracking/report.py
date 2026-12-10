"""The tables, the figures and the texts of the backtracking notebook.

A function returns Markdown text, or a figure with its caption. `bdh_sudoku.report.show` shows
them in the notebook.
"""

import numpy as np
from matplotlib.figure import Figure

from bdh_sudoku.backtracking import kernel
from bdh_sudoku.backtracking.circuit import ROLES
from bdh_sudoku.backtracking.fast import reference_checksums, solve
from bdh_sudoku.backtracking.graph import Builder
from bdh_sudoku.backtracking.search import search

BLUE = "#1b6ca8"
GRAY = "#6b6b6b"

# A trace keeps numbers for each round. Thus it is only for a run with at most this many rounds.
TRACE_LIMIT = 50_000

# A puzzle that the two rules solve with no guess, and a puzzle that needs many guesses (Arto
# Inkala, 2012).
EASY = "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
HARD = "800000000003600000070090200050007000000045700000100030001000068008500010090000400"
# A grid with 15 clues and many solutions. The search of the model is very long for it.
LONG = "000000089207400000300000004000000900000000000000000000000123000000004000000000456"


def grid(text):
    """Return the digits of a puzzle text as an array. The digit 0 is an empty cell."""
    return np.array([int(character) for character in text], dtype=np.uint8)


def grid_text(digits):
    """Return a grid as text with 9 lines."""
    digits = np.asarray(digits).reshape(9, 9)
    lines = ["".join(str(d) if d else "." for d in row) for row in digits]
    return "```\n" + "\n".join(lines) + "\n```"


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _figure(name, rows=1, height=2.6):
    figure = Figure(figsize=(9.0, height * rows), layout="constrained")
    figure.set_label(name)
    axes = figure.subplots(rows, 1, squeeze=False).ravel()
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e3e3e3", linewidth=0.6)
        axis.set_axisbelow(True)
    return figure, axes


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
        f"The weights that read the puzzle are apart from these graphs. The vector of a token "
        f"has {model.encoder.shape[0]} numbers. The table `token_emb` has {len(model.token_emb)} "
        f"lines and the table `place_emb` has {len(model.place_emb)} lines. The encoder has "
        f"{int((model.encoder != 0).sum()):,} weights that are not 0, from "
        f"{int(model.encoder.min())} to {int(model.encoder.max())}."
    )


# ---- The reading of the puzzle ----


def reading_table(model, clues, first=14, last=4):
    """Return the table of the rounds in which the model reads the tokens of a puzzle.

    The table has the first rounds, and the last rounds of the reading with the rounds after it.
    """
    names = model.names()
    side = model.vocab - 1
    bias, start, clue = (model.groups[name] for name in ("bias", "start", "clue"))
    place = {(value, key): i for i, (value, key) in enumerate(zip(model.gs_value, model.gs_key))}
    clue_synapses = [place[(neuron, int(bias))] for neuron in clue.ravel()]
    state = kernel.sparse_start(model, clues)
    shown = [*range(1, first + 1), None, *range(model.places - last + 1, model.places + 4)]
    rows = []
    for number in range(1, model.places + 4):
        cell = number - 1
        if cell < model.places:
            digit = int(state.tokens[cell])
            active = np.flatnonzero(kernel.encode(model, digit, cell))
            token = [f"{cell // side + 1}, {cell % side + 1}", digit]
            token.append(" ".join(f"`{names[neuron]}`" for neuron in active) or "-")
        else:
            token = ["-", "-", "-"]
        state = kernel.sparse_step(model, state)
        counts = [int((state.sigma[clue_synapses] > 0).sum())]
        counts += [int(state.sigma[place[(int(start), int(bias))]]), int(state.y[bias])]
        counts.append(int((state.y > 0).sum()))
        if number in shown:
            rows.append((number, *token, *counts))
    rows.insert(first, ("...",) * 8)
    header = ("Round", "Cell (row, column)", "Token", "Active from the encoder")
    header += ("Clue synapses", "Synapse (`start`, `bias`)", "y of `bias`", "Neurons with y > 0")
    return _table(header, rows)


def groups_table(model):
    """Return the table of the groups of neurons."""
    rows = [(f"`{name}`", f"{model.groups[name].size:,}", ROLES[name]) for name in model.groups]
    return _table(("Group", "Neurons", "Role"), rows)


# ---- A memory in the synapses ----


def memory_demo():
    """Return the table of a small model that writes, reads and cancels one entry.

    The small model has a delay line `tick`. `write` fires with `tick[1]` and `cancel` fires
    with `tick[6]`. `read` asks in each round if the entry is there.
    """
    import torch

    g = Builder(2, 1)
    bias, start = g.neurons("bias"), g.neurons("start")
    names = ("running", "write", "cancel", "read")
    running, write, cancel, read = (g.neurons(name) for name in names)
    tick = g.neurons("tick", 8)
    g.synapses([start, write, cancel], bias)
    g.gate([bias, running, write, *tick], start)
    g.excite(running, bias)
    g.excite(tick[0], bias)
    g.excite(tick[0], running, -1)
    g.excite(tick[1:], tick[:-1])
    g.excite(write, tick[1])
    g.excite(cancel, tick[6])
    g.excite(read, bias)
    for reader in (read, cancel):
        g.gate(reader, write)
        g.gate(reader, cancel, -1)
    # This small model reads one token. The token 1 makes the start neuron active.
    g.embed([[0], [1]], [[0]])
    g.encode(start, 0)
    model = g.model(bias)
    matrices = kernel.dense_matrices(model)
    y = torch.zeros(model.count, dtype=torch.float64)
    sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
    rows = []
    for number in range(1, 13):
        _, y, sigma = kernel.dense_step(matrices, y, sigma, (1, 0) if number == 1 else None)
        cells = [int(y[neuron]) for neuron in (write, cancel, read)]
        cells += [int(sigma[write, bias]), int(sigma[cancel, bias])]
        rows.append((number, *cells))
    header = ("Round", "y of `write`", "y of `cancel`", "y of `read`")
    return _table((*header, "synapse (write, bias)", "synapse (cancel, bias)"), rows)


# ---- One search ----


def loop_figure():
    """Return the figure of the loop of the search."""
    from matplotlib.patches import FancyBboxPatch

    figure = Figure(figsize=(9.0, 3.4), layout="constrained")
    figure.set_label("backtracking_loop")
    axis = figure.subplots()
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 4.2)
    axis.axis("off")
    boxes = {
        "rules": (0.2, 1.5, 2.7, "Rules\nfind singles and write\nthe removed candidates"),
        "rest": (3.7, 1.5, 2.2, "Rest\nno write for 5 rounds"),
        "push": (6.8, 3.0, 3.0, "Open cell: guess\nstore the guess, level + 1"),
        "stop": (6.8, 1.5, 3.0, "Full grid: stop\nthe answer neurons are active"),
        "pop": (6.8, 0.0, 3.0, "Conflict: take back\ncancel the trail, level - 1"),
    }
    height = 1.1
    for left, bottom, width, text in boxes.values():
        style = "round,pad=0.02,rounding_size=0.08"
        box = FancyBboxPatch((left, bottom), width, height, boxstyle=style)
        box.set(facecolor="#eef4f9", edgecolor=BLUE, linewidth=1.0)
        axis.add_patch(box)
        axis.text(left + width / 2, bottom + height / 2, text, ha="center", va="center", fontsize=9)

    def arrow(start, end, bend=0.0):
        style = {"arrowstyle": "->", "color": GRAY, "linewidth": 1.1}
        style["connectionstyle"] = f"arc3,rad={bend}"
        axis.annotate("", end, start, arrowprops=style)

    arrow((2.9, 2.05), (3.7, 2.05))
    arrow((5.9, 2.3), (6.8, 3.4))
    arrow((5.9, 2.05), (6.8, 2.05))
    arrow((5.9, 1.8), (6.8, 0.7))
    arrow((6.8, 3.9), (1.55, 2.6), bend=0.25)
    arrow((6.8, 0.2), (1.55, 1.5), bend=-0.25)
    caption = (
        "The loop of the search. The rules run until the model is at rest. Then one of three "
        "things starts. After a guess, and after the model takes a guess back, the rules run "
        "again."
    )
    return figure, caption


def trace(fast, clues):
    """Return what some groups of neurons do in each round of one puzzle.

    The result has the number of rounds, the y of the small groups (rounds, neurons) and the
    number of active neurons of the large groups (rounds,). A run with more than `TRACE_LIMIT`
    rounds is an error.
    """
    model = fast.model
    clues = kernel.checked_clues(model, clues)[0]
    rounds = int(fast.run(clues[None], TRACE_LIMIT).rounds[0])
    if rounds < 0:
        raise ValueError(f"A trace is only for a run with at most {TRACE_LIMIT:,} rounds.")
    small = ("at", "depth", "quiet", "sound", "can_branch", "push", "pop", "done", "failed")
    large = ("cand", "elim", "unelim", "decide", "undecide", "answer")
    groups = [model.groups[name].ravel() for name in small]
    y, counts = fast.record(clues, rounds, np.concatenate(groups), [model.groups[n] for n in large])
    result = {"rounds": rounds}
    ends = np.cumsum([len(group) for group in groups])
    for name, part in zip(small, np.split(y, ends[:-1], axis=1), strict=True):
        result[name] = part
    for name, column in zip(large, counts.T, strict=True):
        result[name] = column
    level = result["at"].argmax(axis=1).astype(float)
    level[result["at"].sum(axis=1) == 0] = np.nan
    result["level"] = level
    return result


def search_text(fast, clues):
    """Return the answer of the model for one puzzle and the size of its search."""
    result = solve(fast, clues)
    text = (
        f"The model stops after {int(result.rounds[0]):,} rounds. It makes "
        f"{int(result.pushes[0]):,} guesses and takes {int(result.pops[0]):,} of them back."
    )
    if result.failed[0]:
        return text + " The neuron `failed` is active at the end: the puzzle has no solution."
    return text + "\n\n" + grid_text(result.digits[0])


def search_figure(run):
    """Return the figure of the level and of the candidates in each round."""
    figure, axes = _figure("backtracking_search", rows=2)
    rounds = np.arange(1, run["rounds"] + 1)
    axes[0].step(rounds, run["level"], where="post", color=BLUE, linewidth=1.2)
    axes[0].set_ylabel("Level of the search")
    axes[1].step(rounds, run["cand"], where="post", color=BLUE, linewidth=1.2)
    axes[1].set_ylabel("Alive candidates")
    axes[1].set_xlabel("Round")
    for axis in axes:
        axis.set_xlim(0, run["rounds"])
    axes[1].axhline(81, color=GRAY, linewidth=0.8, linestyle=":")
    axes[1].set_ylim(0, 760)
    caption = (
        "The search of the model on the hard puzzle. Top: the level (the number of guesses that "
        "are active). Bottom: the number of alive candidates. A guess makes the number fall. "
        "When the model takes a guess back, the candidates of that level come back. The dotted "
        "line is 81: one candidate in each cell."
    )
    return figure, caption


def _close_up(run, first, last, pulses):
    columns = ["quiet", "sound", *(f"{pulses}[{i}]" for i in range(run[pulses].shape[1]))]
    header = ("Round", *(f"`{name}`" for name in columns), "level (`at`)", "key (`depth`)")
    counts = ("decide", "undecide", "elim", "unelim", "cand")
    header += tuple(f"`{name}` active" for name in counts)
    rows = []
    for number in range(first, last + 1):
        i = number - 1
        row = [number, int(run["quiet"][i, 0]), int(run["sound"][i, 0])]
        row += [int(value) for value in run[pulses][i]]
        row += [" ".join(map(str, np.flatnonzero(run[name][i]))) or "-" for name in ("at", "depth")]
        row += [int(run[name][i]) for name in counts]
        rows.append(row)
    return _table(header, rows)


def push_table(run):
    """Return the table of the rounds of the first guess."""
    start = int(np.flatnonzero(run["push"][:, 0])[0]) + 1
    return _close_up(run, start - 2, start + 8, "push")


def pop_table(run):
    """Return the table of the rounds in which the model takes a guess back for the first time."""
    start = int(np.flatnonzero(run["pop"][:, 0])[0]) + 1
    return _close_up(run, start - 2, start + 8, "pop")


def stop_text(fast, run, clues):
    """Return the text about the end of the run."""
    rounds = run["rounds"]
    clues = kernel.checked_clues(fast.model, clues)[0]
    sums = fast.checksums(clues, rounds + 1000)
    same = bool((sums[rounds - 1 :] == sums[rounds - 1]).all())
    lines = []
    for name, meaning in (("done", "the grid is full"), ("failed", "there is no solution")):
        active = np.flatnonzero(run[name][:, 0])
        if len(active):
            lines.append(
                f"- The neuron `{name}` is active for the first time in the round "
                f"{int(active[0]) + 1:,}: {meaning}."
            )
    answers = np.flatnonzero(run["answer"])
    if len(answers):
        lines.append(
            f"- The answer neurons are silent before the round {int(answers[0]) + 1:,}. From "
            f"then on, {int(run['answer'][-1])} answer neurons are active."
        )
    else:
        lines.append("- The answer neurons are silent in each round.")
    lines.append(
        f"- The model reads the last token in the round {fast.model.places}. The round "
        f"{rounds:,} is the first round after it that does not change the state."
    )
    lines.append(
        "- The next 1,000 rounds give the same x, the same y and the same synapses: "
        f"**{'yes' if same else 'no'}**."
    )
    return "\n".join(lines)


def resume_text(fast, clues):
    """Return the result of a run that sets the y of all neurons to 0 at each rest."""
    plain = solve(fast, clues)
    wiped = solve(fast, clues, wipe=True)
    same = (
        np.array_equal(plain.digits, wiped.digits)
        and (plain.pushes[0], plain.pops[0]) == (wiped.pushes[0], wiped.pops[0])
        and (plain.done[0], plain.failed[0]) == (wiped.done[0], wiped.failed[0])
    )
    return (
        f"- The normal run has {int(plain.rounds[0]):,} rounds.\n"
        f"- The second run sets the y of all neurons to 0 at each rest: "
        f"{int(wiped.wipes[0]):,} times. It has {int(wiped.rounds[0]):,} rounds, because the "
        f"model finds the rest again after each time.\n"
        f"- The two runs have the same number of guesses, the same number of guesses taken back "
        f"and the same answer: **{'yes' if same else 'no'}**."
    )


def long_text(fast, limit):
    """Return the result of the model for the grid `LONG`, which needs a very long search."""
    result = solve(fast, grid(LONG))
    return (
        "A grid with 15 clues and many solutions:\n\n"
        + grid_text(grid(LONG))
        + f"\n\nThe model stops after **{int(result.rounds[0]):,} rounds**, more than the limit "
        f"of {limit:,} rounds of the test in Question 7. It makes {int(result.pushes[0]):,} "
        f"guesses and takes {int(result.pops[0]):,} of them back. The largest synapse is "
        f"{int(result.max_sigma[0]):,}. The answer is a valid solution: "
        f"**{'yes' if _is_solution(grid(LONG), result.digits[0]) else 'no'}**.\n\n"
        + grid_text(result.digits[0])
    )


def _is_solution(clues, digits):
    """Return True if the digits are a full valid grid that has the clues."""
    from bdh_sudoku.backtracking.circuit import units

    full = all(sorted(digits[unit]) == list(range(1, 10)) for unit in units(3))
    return bool(full and (digits[clues > 0] == clues[clues > 0]).all())


# ---- The checks ----


def checks_text(small, normal, puzzles, rounds=1500):
    """Return the results of the checks of the kernels and of the search.

    `small` is the model for a grid of 4 by 4 cells and `normal` is the model for 9 by 9 cells.
    """
    import torch

    puzzles = kernel.checked_clues(normal.model, puzzles)
    model = small.model
    matrices = kernel.dense_matrices(model)
    state = kernel.sparse_start(model, np.zeros(model.places, dtype=np.uint8))
    y = torch.as_tensor(state.y)
    sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
    equal = True
    # The run of the empty grid stops long before this number of rounds.
    for count in range(1, 10_001):
        new = kernel.sparse_step(model, state)
        # Each token of the empty grid is the digit 0.
        token = (0, count - 1) if count <= model.places else None
        x, y, sigma = kernel.dense_step(matrices, y, sigma, token)
        equal &= np.array_equal(x.numpy(), new.x) and np.array_equal(y.numpy(), new.y)
        equal &= np.array_equal(sigma[model.gs_value, model.gs_key].numpy(), new.sigma)
        equal &= bool(sigma.sum() == new.sigma.sum())
        if kernel.stopped(state, new):
            break
        state = new
    same_sums = np.array_equal(
        normal.checksums(puzzles[0], rounds), reference_checksums(normal, puzzles[0], rounds)
    )
    result = solve(normal, puzzles)
    same_search = True
    for number, puzzle in enumerate(puzzles):
        solution, pushes, pops = search(puzzle)
        same_search &= (result.pushes[number], result.pops[number]) == (pushes, pops)
        # For a puzzle with no solution, the model gives no digit.
        expected = np.zeros_like(puzzle) if solution is None else solution
        same_search &= np.array_equal(result.digits[number], expected)
        same_search &= bool(result.failed[number]) == (solution is None)
    word = {True: "yes", False: "no"}
    return (
        f"- Small model ({model.count:,} neurons), empty grid, all {count} rounds: the round "
        f"with matrices and the round on lists of edges give the same x, y and synapses: "
        f"**{word[bool(equal)]}**.\n"
        f"- Normal model, hard puzzle, the first {rounds:,} rounds: the C kernel and the round "
        f"on lists of edges give the same checksums of x, y and the synapses: "
        f"**{word[same_sums]}**.\n"
        f"- Normal model, {len(puzzles)} puzzles: the model and the normal program give the "
        f"same solution, the same number of guesses and the same number of guesses taken back: "
        f"**{word[bool(same_search)]}**."
    )


# ---- The results on the training file ----


def _number(value):
    return f"{value:,.0f}"


def results_text(summary):
    """Return the main result on the training file."""
    everything = summary["all"]
    share = 100 * everything["solved"] / everything["puzzles"]
    digits = 0 if everything["solved"] == everything["puzzles"] else 4
    text = (
        f"**The model solves {everything['solved']:,} of {everything['puzzles']:,} puzzles "
        f"({share:.{digits}f}%).** {everything['no_stop']:,} runs did not stop before the limit "
        f"of {summary['rounds_limit']:,} rounds of this test."
    )
    if everything["rounds"]:
        text += (
            f" The longest run has {_number(everything['rounds']['quantiles']['1.0'])} rounds. "
            f"{everything['no_guess']:,} puzzles need no guess."
        )
    return text + f" The run of all puzzles took {summary['seconds'] / 60:.0f} minutes on the CPU."


def results_table(summary):
    """Return the table of the results for each source of the training file."""
    rows = []
    for name, part in [*summary["sources"].items(), ("**All**", summary["all"])]:
        rounds, guesses = part["rounds"], part["guesses"]
        row = [
            name if name.startswith("**") else f"`{name}`",
            f"{part['puzzles']:,}",
            f"{part['solved']:,}",
            f"{100 * part['no_guess'] / part['puzzles']:.1f}%",
        ]
        if rounds:
            row += [f"{guesses['mean']:.1f}", _number(guesses["quantiles"]["1.0"])]
            row += [_number(rounds["mean"])]
            row += [_number(rounds["quantiles"][key]) for key in ("0.99", "1.0")]
        else:
            # No run of this set stopped before the limit.
            row += ["-"] * 5
        rows.append(row)
    header = ("Source", "Puzzles", "Solved", "No guess", "Guesses, mean", "Guesses, largest")
    return _table((*header, "Rounds, mean", "Rounds, 99%", "Rounds, largest"), rows)


def rounds_figure(summary):
    """Return the figure of the number of rounds of the puzzles."""
    figure, axes = _figure("backtracking_rounds", height=3.0)
    histogram = summary["rounds_histogram"]
    counts = np.array(histogram["counts"], dtype=float)
    heights = np.where(counts > 0, counts, np.nan)
    axes[0].stairs(heights, histogram["edges"], color=BLUE, linewidth=1.6, baseline=None)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Rounds until the model stops")
    axes[0].set_ylabel("Puzzles")
    limit = summary["rounds_limit"]
    axes[0].axvline(limit, color=GRAY, linewidth=0.8, linestyle=":")
    axes[0].annotate(
        "limit of the test",
        (limit, axes[0].get_ylim()[1]),
        ha="right",
        va="top",
        xytext=(-4, -2),
        textcoords="offset points",
        color=GRAY,
        fontsize=8,
    )
    caption = (
        "The number of puzzles for each number of rounds until the model stops. The two axes "
        "have a logarithmic scale. Each step of the line is a quarter of a factor of 10."
    )
    return figure, caption


def activity_text(summary):
    """Return the text about the sparse activations and the size of the synapses."""
    x, y = summary["x_active"], summary["y_active"]
    text = (
        f"- In a round, {100 * x['mean']:.1f}% of the neurons have x > 0 and "
        f"{100 * y['mean']:.1f}% have y > 0 (the mean of the rounds of a puzzle, then the mean "
        f"of the puzzles). The largest means of one puzzle are "
        f"{100 * x['quantiles']['1.0']:.1f}% and {100 * y['quantiles']['1.0']:.1f}%.\n"
    )
    x, y = summary["x_active_search"], summary["y_active_search"]
    if x:
        text += (
            f"- These means have the {summary['reading_rounds']} rounds of the reading in them. "
            f"In these rounds only the "
            f"bias neuron has an input, and no neuron has an output of its own. In the rounds "
            f"after the reading, the means are {100 * x['mean']:.1f}% for x and "
            f"{100 * y['mean']:.1f}% for y. The largest means of one puzzle are "
            f"{100 * x['quantiles']['1.0']:.1f}% and {100 * y['quantiles']['1.0']:.1f}%.\n"
        )
    return text + (
        f"- The largest shares in one round are {100 * summary['x_peak']:.1f}% for x and "
        f"{100 * summary['y_peak']:.1f}% for y.\n"
        f"- The largest synapse of all runs is {summary['largest_synapse']:,}. The C program "
        f"checks each sum and each product for overflow of its 64-bit numbers. No run had one."
    )
