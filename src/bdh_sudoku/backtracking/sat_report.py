"""The tables, the figures and the texts of the SAT notebook.

A function returns Markdown text, or a figure with its caption. `bdh_sudoku.report.show` shows
them in the notebook.

In the texts, the variables of a formula are x1, x2 and so on, and the clauses are c1, c2 and so
on. The numbers in the names of the neurons count from 0: `clause[0]` is the clause c1, and
`seen[0]` and `seen[1]` are the literals x1 and "not x1".
"""

import numpy as np
from matplotlib.figure import Figure

from bdh_sudoku.backtracking import kernel, parts, sat
from bdh_sudoku.backtracking.fast import reference_checksums

BLUE = "#1b6ca8"

# A formula with 5 variables and 6 clauses. The notebook follows the model on it. The first
# guess of the search (x1 is true) leads to a conflict, and the search takes it back.
EXAMPLE = [[-1, 2], [-1, 3], [-2, -3, 4], [-4, -1], [1, 5], [-5, 2, 4]]
EXAMPLE_VARIABLES = 5

TOKEN_NAMES = {sat.BEGIN: "BEGIN", sat.CLOSE: "CLOSE", sat.END: "END"}

# The groups with one neuron for each literal, and the groups with one neuron for each clause.
LITERAL_GROUPS = ("literal", "seen", "literal_key", "false", "unfalse", "trail", "untrail")
LITERAL_GROUPS += ("alive", "force", "answer")
CLAUSE_GROUPS = ("clause", "shut", "clause_key", "tight", "empty")


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def literal_name(number):
    """Return the name of a literal from its number: x1 for 0, "not x1" for 1, x2 for 2."""
    return f"x{number // 2 + 1}" if number % 2 == 0 else f"not x{number // 2 + 1}"


def clause_text(clause):
    """Return a clause of a formula as text."""
    if not len(clause):
        return "(no literal)"
    return " or ".join(f"x{k}" if k > 0 else f"not x{-k}" for k in clause)


def formula_text(formula):
    """Return the clauses of a formula as a list, one clause in each line."""
    lines = [f"c{number + 1}: {clause_text(clause)}" for number, clause in enumerate(formula)]
    return "\n".join(lines) or "(no clause)"


def token_name(token):
    """Return the meaning of a token."""
    token = int(token)
    return TOKEN_NAMES[token] if token in TOKEN_NAMES else literal_name(token - sat.FIRST)


def _literals(values):
    """Return the names of the literals with a value that is not 0."""
    return ", ".join(literal_name(number) for number in np.flatnonzero(values)) or "-"


def _counted(values):
    """Return the names of the literals with a value that is not 0. A value that is not 1 is
    before its name: "2 × x1" is the literal x1 with the value 2."""
    names = [
        literal_name(number) if values[number] == 1 else f"{int(values[number])} × "
        + literal_name(number)
        for number in np.flatnonzero(values)
    ]
    return ", ".join(names) or "-"


def _clauses(values):
    """Return the clauses with a value that is not 0."""
    return " ".join(f"c{number + 1}" for number in np.flatnonzero(values)) or "-"


def _places(model):
    return {(value, key): i for i, (value, key) in enumerate(zip(model.gs_value, model.gs_key))}


def _synapses(model, state, values, keys):
    """Return the synapses (values, keys) of a state as a table."""
    place = _places(model)
    numbers = [[place[(int(value), int(key))] for key in keys] for value in values]
    return state.sigma[np.array(numbers)]


def _end_state(fast, formula):
    """Return the state of the model at the end of its run on one formula."""
    model = fast.model
    rounds = int(sat.solve(fast, [formula]).rounds[0])
    state = kernel.sparse_start(model, sat.tokens_of(formula, sat.sizes(model)[0]))
    for _ in range(rounds):
        state = kernel.sparse_step(model, state)
    return state


# ---- The model ----


def size_text(model):
    """Return the sizes of the model."""
    variables, clauses = sat.sizes(model)
    pairs = model.count * model.count
    return (
        f"The model is for formulas with {variables} variables and {clauses} clauses at most. "
        f"It has **{model.count:,} neurons**. The graph gx has {len(model.gx_weight):,} edges, "
        f"the graph gy has {len(model.gy_weight):,} edges and the graph gs has "
        f"{len(model.gs_value):,} synapses. A full graph would have {pairs:,} edges. "
        f"The weights of gx are whole numbers from {int(model.gx_weight.min())} to "
        f"{int(model.gx_weight.max())}, and the weights of gy are whole numbers from "
        f"{int(model.gy_weight.min())} to {int(model.gy_weight.max())}.\n\n"
        f"The weights that read the stream are apart from these graphs. There are "
        f"{len(model.token_emb)} tokens. The table `token_emb` has one line for each token, with "
        f"a 1 at the number of the token. The table `place_emb` has {len(model.place_emb)} line "
        f"with no number that is not 0. The encoder has {int((model.encoder != 0).sum()):,} "
        f"weights that are not 0: one for each token."
    )


def groups_table(model):
    """Return the table of the groups of neurons, with the module that makes each group."""
    rows = []
    for name, numbers in model.groups.items():
        source = "the parts" if name in parts.ROLES else "SAT"
        rows.append((f"`{name}`", f"{numbers.size:,}", source, sat.ROLES[name]))
    return _table(("Group", "Neurons", "Made by", "Role"), rows)


def shared_text(models):
    """Return how much of each model comes from the parts. `models` has a model for each title."""
    lines = []
    for title, model in models.items():
        shared = [name for name in model.groups if name in parts.ROLES]
        neurons = sum(model.groups[name].size for name in shared)
        lines.append(
            f"- The {title} model has {len(model.groups)} groups of neurons. "
            f"{len(shared)} groups with {neurons:,} neurons come from the parts, and "
            f"{len(model.groups) - len(shared)} groups with {model.count - neurons:,} neurons "
            "are its own."
        )
    groups = [set(model.groups) for model in models.values()]
    both = [name for name in parts.ROLES if all(name in names for names in groups)]
    lines.append(
        "- The groups of the parts are the same in these models: "
        + ", ".join(f"`{name}`" for name in both)
        + ". The number of neurons of a group can be different, because the models have "
        "different numbers of levels and different windows of the rest."
    )
    return "\n".join(lines)


def weights_text(model):
    """Return what the weights of the model say about a pair of a literal and a clause."""
    groups = model.groups
    literals = np.concatenate([groups[name] for name in LITERAL_GROUPS])
    clauses = np.concatenate([groups[name] for name in CLAUSE_GROUPS])
    gx = np.zeros((model.count, model.count), dtype=np.int64)
    gx[model.gx_target, model.gx_source] = model.gx_weight
    gy = np.zeros((model.count, model.count), dtype=np.int64)
    gy[model.gy_target, model.gy_value] = model.gy_weight
    to_clauses, to_literals = gx[np.ix_(clauses, literals)], gx[np.ix_(literals, clauses)]
    from_tokens = gx[np.ix_(clauses, groups["literal"])]
    # Each edge between the two kinds starts at the token neuron of a literal, and a clause
    # neuron has the same weight from each literal.
    only_tokens = (to_clauses != 0).sum() == (from_tokens != 0).sum() and not to_literals.any()
    even = bool((from_tokens == from_tokens[:, :1]).all())
    gates = int((gy[np.ix_(clauses, literals)] != 0).sum())
    gates += int((gy[np.ix_(literals, clauses)] != 0).sum())
    is_literal, is_clause = np.isin(model.gs_value, literals), np.isin(model.gs_value, clauses)
    pairs = (is_literal & np.isin(model.gs_key, clauses)).sum()
    pairs += (is_clause & np.isin(model.gs_key, literals)).sum()
    variables, count = sat.sizes(model)
    return (
        f"- gx has {int((to_clauses != 0).sum()):,} edges between a neuron of a literal and a "
        f"neuron of a clause. Each of them starts at the token neuron of a literal: "
        f"{'yes' if only_tokens else 'NO'}. A clause neuron has the same weight from each "
        f"literal: {'yes' if even else 'NO'}. These edges are the thresholds of the count: they "
        "say that the token of the round is a literal, and not which literal.\n"
        f"- gy has {gates} edges between a neuron of a literal and a neuron of a clause.\n"
        f"- gs has {int(pairs):,} synapses between them: one for each of the "
        f"{2 * variables * count:,} pairs of a literal and a clause, in each of the two "
        "directions. A run starts with each of them at 0.\n"
        "- Thus the weights are the same for each pair of a literal and a clause. No weight "
        "says that one literal is in one clause."
    )


# ---- The reading ----


def reading_table(model, formula, first=9, last=3):
    """Return what the model does in the rounds that read the token stream of one formula.

    The table has the first rounds, and the last rounds of the reading with two rounds after
    it.
    """
    variables, _ = sat.sizes(model)
    groups = model.groups
    names = model.names()
    tokens = sat.tokens_of(formula, variables)
    bias = [groups["bias"]]
    state = kernel.sparse_start(model, tokens)
    count = len(tokens)
    shown = [*range(1, first + 1), *range(count - last + 1, count + 3)]
    rows = []
    for number in range(1, count + 3):
        if number <= count:
            token = int(tokens[number - 1])
            owner = np.flatnonzero(kernel.encode(model, token, 0))
            line = [token, token_name(token), " ".join(f"`{names[neuron]}`" for neuron in owner)]
        else:
            line = ["-", "-", "-"]
        state = kernel.sparse_step(model, state)
        line.append(" ".join(f"`{names[neuron]}`" for neuron in np.flatnonzero(state.y)) or "-")
        pairs = _synapses(model, state, groups["clause"], groups["literal_key"])
        line += [int(pairs.sum()), int(_synapses(model, state, groups["shut"], bias).sum())]
        if number in shown:
            rows.append([number, *line])
        elif number == first + 1:
            rows.append(["..."] * 7)
    header = ("Round", "Token", "Meaning", "Neuron that the token makes active")
    header += ("Neurons with an output y", "Pairs of a clause and a literal in the synapses")
    header += ("Facts of closed clauses",)
    return _table(header, rows)


def formula_table(model, formula):
    """Return the formula as the synapses hold it after the reading, in the two directions."""
    variables, _ = sat.sizes(model)
    groups = model.groups
    tokens = sat.tokens_of(formula, variables)
    state = kernel.sparse_start(model, tokens)
    for _ in tokens:
        state = kernel.sparse_step(model, state)
    by_clause = _synapses(model, state, groups["clause"], groups["literal_key"])
    by_literal = _synapses(model, state, groups["seen"], groups["clause_key"])
    rows = []
    for number, clause in enumerate(formula):
        rows.append(
            (
                f"c{number + 1}",
                clause_text(clause),
                _counted(by_clause[number]),
                _counted(by_literal[:, number]),
            )
        )
    header = ("Clause", "In the formula", "Synapses of `clause[j]` on the keys `literal_key`")
    header += ("Synapses of the `seen` neurons on the key `clause_key[j]`",)
    same = np.array_equal(by_clause, by_literal.T)
    text = (
        f"\n\nThe two tables of synapses have the same numbers: {'yes' if same else 'NO'}. "
        f"The sum of the numbers of a table is {int(by_clause.sum())}: 1 for each literal token "
        "of the stream. A literal that is two times in a clause has the number 2."
    )
    return _table(header, rows) + text


# ---- One search ----


def trace(fast, formula, names=None):
    """Return the output y of some groups of neurons in each round of the run of one formula.

    The result has the number of rounds and, for each group, an array (rounds, neurons). With
    no names, it has all groups. This is for a small model only: the result keeps a number for
    each neuron and each round.
    """
    model = fast.model
    variables, _ = sat.sizes(model)
    names = list(model.groups) if names is None else [*names, "at"]
    groups = [model.groups[name].ravel() for name in names]
    rounds = int(sat.solve(fast, [formula]).rounds[0])
    y, _ = fast.record(sat.tokens_of(formula, variables), rounds, np.concatenate(groups))
    result = {"rounds": rounds}
    ends = np.cumsum([len(group) for group in groups])
    for name, part in zip(names, np.split(y, ends[:-1], axis=1), strict=True):
        result[name] = part
    level = result["at"].argmax(axis=1).astype(float)
    level[result["at"].sum(axis=1) == 0] = np.nan
    result["level"] = level
    return result


def solve_text(fast, formula):
    """Return the answer of the model for one formula and the size of its search."""
    result = sat.solve(fast, [formula])
    guesses = int(result.guesses[0])
    text = (
        f"The model stops after {int(result.rounds[0]):,} rounds. It makes {guesses:,} "
        f"{'guess' if guesses == 1 else 'guesses'} and takes {int(result.backs[0]):,} of them "
        "back."
    )
    end = sat.end_of(result, 0)
    if end == "no solution":
        return (
            text + " The neuron `failed` is active at the end and no answer neuron is active: "
            "the formula has no solution."
        )
    if end != "solution":
        return text + " THE END OF THE RUN IS NOT A VALID ANSWER."
    values = result.values[0]
    answer = ", ".join(
        f"x{number + 1} is {'true' if value else 'false'}" for number, value in enumerate(values)
    )
    good = "yes" if sat.satisfied(formula, values) else "NO"
    return (
        f"{text} The neuron `done` is active at the end. The answer neurons say: {answer}. "
        f"Each clause of the formula has a true literal with these values: {good}."
    )


def event_words(events):
    """Return the events of a search as words."""
    words = {"guess": "guess that x{} is true", "back": "take the guess for x{} back"}
    parts = [
        f"AN ERROR IN THE ROUND {number}" if kind == "error" else words[kind].format(number + 1)
        for kind, number in events
    ]
    return ", ".join(parts) or "none"


def events_text(fast, formula):
    """Return the guesses of the model on one formula, and say if the program makes them."""
    variables, _ = sat.sizes(fast.model)
    rounds = int(sat.solve(fast, [formula]).rounds[0])
    events = sat.model_events(fast, formula, rounds)
    expected = []
    sat.dpll(formula, variables, expected)
    same = "the same list" if events == expected else "A DIFFERENT LIST"
    return (
        f"The guesses of the model, in their order: {event_words(events)}.\n\n"
        f"The program `dpll` gives {same}."
    )


def level_figure(run):
    """Return the figure of the level of the search in each round."""
    figure = Figure(figsize=(9.0, 2.6), layout="constrained")
    figure.set_label("sat_level")
    axis = figure.subplots()
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e3e3e3", linewidth=0.6)
    axis.set_axisbelow(True)
    rounds = np.arange(1, run["rounds"] + 1)
    axis.step(rounds, run["level"], where="post", color=BLUE, linewidth=1.2)
    axis.set_xlim(0, run["rounds"])
    axis.set_ylim(bottom=0)
    axis.set_xlabel("Round")
    axis.set_ylabel("Level of the search")
    caption = (
        "The level of the search in each round of one run. The level is the number of guesses "
        "that the search did not take back. A guess makes it rise by 1, and a step back makes "
        "it fall by 1. The line starts after the rounds that read the tokens."
    )
    return figure, caption


def _close_up(run, first, last, pulses):
    signals = ["quiet", "sound", "can_branch"]
    signals += [f"{pulses}[{i}]" for i in range(run[pulses].shape[1])]
    header = ("Round", *(f"`{name}`" for name in signals), "level (`at`)", "key (`depth`)")
    marker, eraser = ("decide", None) if pulses == "push" else ("undecide", "unfalse")
    header += (f"`{marker}`", "`false` writes")
    if eraser:
        header += (f"`{eraser}` cancels",)
    header += ("Literals that are not alive", "`tight`", "`force`", "`empty`")
    rows = []
    for number in range(first, last + 1):
        i = number - 1
        row = [number, *(int(run[name][i, 0]) for name in ("quiet", "sound", "can_branch"))]
        row += [int(value) for value in run[pulses][i]]
        row += [" ".join(map(str, np.flatnonzero(run[name][i]))) or "-" for name in ("at", "depth")]
        guess = np.flatnonzero(run[marker][i])
        row += [" ".join(f"x{v + 1}" for v in guess) or "-", _literals(run["false"][i])]
        if eraser:
            row.append(_literals(run[eraser][i]))
        # `alive` has no output before the search starts. Then the table has no entry.
        dead = _literals(run["alive"][i] == 0) if run["alive"][i].any() else "-"
        tight = " ".join(
            f"c{j + 1}:{int(run['tight'][i, j])}" for j in np.flatnonzero(run["tight"][i])
        )
        row += [dead, tight or "-", _literals(run["force"][i]), _clauses(run["empty"][i])]
        rows.append(row)
    return _table(header, rows)


def _until_next(run, start):
    """Return the round of the first pulse or stop after the pulse of the round `start`."""
    later = [run[name][start:, 0] for name in ("push", "pop", "done", "failed")]
    hits = np.flatnonzero(np.any(later, axis=0))
    return start + int(hits[0]) + 1 if len(hits) else run["rounds"]


def push_table(run):
    """Return the table of the rounds from the first guess to the next rest."""
    if not run["push"].any():
        return "The run has no guess."
    start = int(np.flatnonzero(run["push"][:, 0])[0]) + 1
    return _close_up(run, start - 2, _until_next(run, start), "push")


def pop_table(run):
    """Return the table of the rounds from the first step back to the next rest."""
    if not run["pop"].any():
        return "The run takes no guess back."
    start = int(np.flatnonzero(run["pop"][:, 0])[0]) + 1
    return _close_up(run, start - 2, _until_next(run, start), "pop")


def stop_text(fast, run, formula):
    """Return the text about the end of the run of one formula."""
    rounds = run["rounds"]
    early = sat.solve(fast, [formula], rounds - 1)
    if run["done"].any():
        done = int(np.flatnonzero(run["done"][:, 0])[0]) + 1
        answer = int(np.flatnonzero(run["answer"].any(axis=1))[0]) + 1
        first = (
            f"- The neuron `done` has its first output in the round {done}, and the `answer` "
            f"neurons in the round {answer}. Before that, no `answer` neuron has an output.\n"
        )
    else:
        failed = int(np.flatnonzero(run["failed"][:, 0])[0]) + 1
        first = (
            f"- The neuron `failed` has its first output in the round {failed}. The neuron "
            "`done` and the `answer` neurons have no output in the run.\n"
        )
    return (
        f"{first}"
        f"- The round {rounds} changes nothing: not an output and not a synapse. The run ends "
        "there. No program tells the model to stop.\n"
        f"- With a limit of {rounds - 1} rounds, the run does not end by itself: the result has "
        f"the round {int(early.rounds[0])}, which means no stop."
    )


# ---- The memory ----


def stack_table(fast, formula):
    """Return the entries of the levels in the synapses at the end of the run of one formula.

    A number before a literal is the number in its synapse, if it is not 1.
    """
    model = fast.model
    groups = model.groups
    state = _end_state(fast, formula)

    def synapses(name, keys):
        return _synapses(model, state, groups[name], keys)

    depth, bias = groups["depth"], [groups["bias"]]
    guesses = synapses("decide", depth) - synapses("undecide", depth)
    written, cancelled = synapses("trail", depth), synapses("untrail", depth)
    level = synapses("rise", bias) + synapses("fall", bias) - synapses("leave", bias)
    current = int(np.flatnonzero(level[:, 0])[0])
    rows = []
    for number in range(len(depth)):
        if not written[:, number].any() and number > current:
            break
        guess = np.flatnonzero(guesses[:, number])
        rows.append(
            (
                number,
                " ".join(f"x{v + 1}" for v in guess) or "-",
                _counted(written[:, number]),
                _counted(cancelled[:, number]),
                _counted(written[:, number] - cancelled[:, number]),
            )
        )
    header = ("Level", "Guess (`decide` less `undecide`)", "Synapses of `trail`")
    header += ("Synapses of `untrail`", "The difference: false since this level")
    false = synapses("false", bias)[:, 0] - synapses("unfalse", bias)[:, 0]
    text = (
        f"\n\nThe current level in the synapses is {current}. On the key `bias`, the literals "
        f"with an entry of `false` that `unfalse` did not cancel are: {_literals(false)}."
    )
    return _table(header, rows) + text


def memory_text(fast, formulas):
    """Return the result of the test that sets all outputs to 0 at each rest."""
    variables, _ = sat.sizes(fast.model)
    plain = sat.solve(fast, formulas)
    wiped = sat.solve(fast, formulas, wipe=True)
    names = ("values", "done", "failed", "guesses", "backs")
    same = all(np.array_equal(getattr(plain, name), getattr(wiped, name)) for name in names)
    rests = bool(np.array_equal(wiped.wipes, plain.guesses + plain.backs + 1))
    order = True
    for number, formula in enumerate(formulas):
        # The list of the program is the reference for the two runs.
        expected = []
        sat.dpll(formula, variables, expected)
        for result, wipe in ((plain, False), (wiped, True)):
            rounds = int(result.rounds[number])
            order &= sat.model_events(fast, formula, rounds, wipe=wipe) == expected
    return (
        f"- The test has {len(formulas):,} formulas. {int(plain.done.sum()):,} have a "
        f"solution.\n"
        f"- The runs set all outputs to 0 for {int(wiped.wipes.sum()):,} times in sum. This is "
        f"one time before each guess, before each step back and at the end: "
        f"{'yes' if rests else 'NO'}.\n"
        f"- Each run gives the same answer, the same end and the same numbers of guesses as "
        f"the run with no change: {'yes' if same else 'NO'}.\n"
        f"- Each run of the two kinds makes the guesses of the program `dpll` and takes the "
        f"same guesses back, in the same order: {'yes' if order else 'NO'}.\n"
        f"- A run needs more rounds: {plain.rounds.mean():,.0f} rounds as the mean with no "
        f"change, and {wiped.rounds.mean():,.0f} rounds with the outputs set to 0."
    )


# ---- The checks ----


def checks_text(fast, formulas):
    """Return the result of the comparison of the three forms of the round on some formulas."""
    import torch

    model = fast.model
    variables, _ = sat.sizes(model)
    matrices = kernel.dense_matrices(model)
    rounds_sum = 0
    dense = sparse = True
    for formula in formulas:
        tokens = sat.tokens_of(formula, variables)
        rounds = int(sat.solve(fast, [formula]).rounds[0])
        rounds_sum += rounds
        sums = fast.checksums(tokens, rounds)
        sparse &= bool(np.array_equal(sums, reference_checksums(fast, tokens, rounds)))
        state = kernel.sparse_start(model, tokens)
        y = torch.zeros(model.count, dtype=torch.float64)
        sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
        for number in range(rounds):
            state = kernel.sparse_step(model, state)
            token = (tokens[number], 0) if number < len(tokens) else None
            x, y, sigma = kernel.dense_step(matrices, y, sigma, token)
            dense &= bool(np.array_equal(x.numpy(), state.x) and np.array_equal(y.numpy(), state.y))
            dense &= bool(
                np.array_equal(sigma.numpy()[model.gs_value, model.gs_key], state.sigma)
            )
    return (
        f"- The check has {len(formulas)} formulas and {rounds_sum:,} rounds in sum.\n"
        f"- The round with matrices and the round on lists of edges give the same x, y and "
        f"sigma in each round: {'yes' if dense else 'NO'}.\n"
        f"- The round in C gives the same checksums of x, y and sigma as the round on lists of "
        f"edges, in each round: {'yes' if sparse else 'NO'}."
    )


def smaller_text(fast, shapes, count, seed):
    """Return the result of the runs of a model on formulas that are smaller than its size.

    `shapes` has pairs: the number of variables of the formulas and their largest number of
    clauses. A formula has clauses of 3 literals.
    """
    variables, _ = sat.sizes(fast.model)
    rows = []
    for small_variables, most in shapes:
        formulas = sat.random_formulas(count, small_variables, most // 2, most, seed)
        result = sat.solve(fast, formulas)
        same = solvable = 0
        for number, formula in enumerate(formulas):
            events = []
            expected = sat.dpll(formula, variables, events)
            rounds = int(result.rounds[number])
            same += bool(
                sat.model_events(fast, formula, rounds) == events
                and result.done[number] == (expected is not None)
                and result.failed[number] == (expected is None)
                and (expected is None or result.values[number].tolist() == expected)
            )
            solvable += expected is not None
        lengths = [len(sat.tokens_of(formula, variables)) for formula in formulas]
        rows.append(
            (
                small_variables,
                f"{most // 2} to {most}",
                f"{min(lengths)} to {max(lengths)}",
                f"{count:,}",
                f"{solvable:,}",
                f"{same:,}",
                f"{result.rounds.mean():,.0f}",
            )
        )
    header = ("Variables in the formulas", "Clauses", "Tokens in a stream", "Formulas")
    header += ("With a solution", "The model makes the guesses of the program", "Mean rounds")
    return _table(header, rows)


# ---- The results on many formulas ----


def results_table(summary):
    """Return the table of the comparison of the model with the program on many formulas."""
    rows = []
    for part in summary["sets"]:
        rows.append(
            (
                part["kind"],
                part["variables"],
                f"{part['least']} to {part['most']}",
                f"{part['neurons']:,}",
                f"{part['formulas']:,}",
                f"{part['formulas'] - part['solvable']:,}",
                f"{part['stopped']:,}",
                f"{part['same_answer']:,}",
                f"{part['same_guesses']:,}",
                f"{part['rounds_mean']:,.0f}",
                f"{part['rounds_max']:,}",
                f"{part['guesses_max']:,} / {part['backs_max']:,}",
            )
        )
    header = ("Kind of formula", "Variables", "Clauses", "Neurons", "Formulas")
    header += ("With no solution", "The model stops", "The same answer")
    header += ("The same guesses in the same order", "Mean rounds", "Most rounds")
    header += ("Most guesses / taken back",)
    return _table(header, rows)


def results_text(summary):
    """Return the main numbers of the comparison on many formulas."""
    sets = summary["sets"]
    formulas = sum(part["formulas"] for part in sets)
    solvable = sum(part["solvable"] for part in sets)
    same = sum(part["same_guesses"] for part in sets)
    answers = sum(part["same_answer"] for part in sets)
    stopped = sum(part["stopped"] for part in sets)
    good = sum(part["satisfied"] for part in sets)
    return (
        f"The comparison has **{formulas:,} random formulas**. {formulas - solvable:,} of them "
        f"have no solution. The model stops by itself on {stopped:,} formulas. It gives the "
        f"answer of the program on **{answers:,}** formulas, and it makes the guesses of the "
        f"program in the same order on **{same:,}** formulas. For the {solvable:,} formulas "
        f"with a solution, {good:,} answers of the model give each clause a true literal."
    )


def activity_text(summary):
    """Return the text about the part of the neurons that are active."""
    lines = [
        f"- {part['variables']} variables, {part['kind']}: x > 0 for "
        f"{100 * part['x_active']:.1f}% of the neurons and y > 0 for "
        f"{100 * part['y_active']:.1f}%. The largest synapse is {part['max_sigma']:,}."
        for part in summary["sets"]
    ]
    lines.append(
        "- A part is the mean of the formulas of a set. The part of one formula is the mean of "
        "the rounds of its run. The largest synapse is the largest one of all runs of a set."
    )
    return "\n".join(lines)
