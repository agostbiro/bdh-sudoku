"""The tables, the figures and the texts of the notebook of the inner neurons.

A function returns Markdown text, or a figure with its caption. `bdh_sudoku.report.show` shows
them in the notebook.
"""

import collections

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from bdh_sudoku.backtracking import inner, trained
from bdh_sudoku.backtracking.trained_report import BLUE, GRAY, TASK_NAMES, _table

# What the inner neurons of each chain must find, and what its neurons with a target do.
CHAIN_TEXT = {
    ("sudoku", "writes"): (
        "The hidden singles: a digit with one place in a unit. `writes` removes candidates in "
        "the memory."
    ),
    ("sudoku", "conflict"): (
        "A cell with no candidate, and a unit with no place for a digit. `sound` tells the "
        "search that the state has no conflict."
    ),
    ("sudoku", "guess"): (
        "The number of candidates of a cell, the open cells, and the first of them. `branch` "
        "gives the guess to the search."
    ),
    ("maze", "moves"): (
        "The free neighbors of the place of the search, and the first of them. `can_move` "
        "tells the search that there is a move, and `enters` moves the place in the memory."
    ),
    ("sat", "values"): (
        "The variables with no value. `force` lets a clause give a value to such a variable, "
        "and `pick` gives the first of them to the search as the guess."
    ),
    ("sat", "conflict"): (
        "The clauses with no literal that can be true. `sound` tells the search that the "
        "state has no conflict."
    ),
}


def _in(task):
    """Return the name of a task for the middle of a sentence."""
    name = TASK_NAMES[task]
    return name if name.isupper() or task == "sudoku" else name[0].lower() + name[1:]


def _blocks(task):
    return {block.name: block for block in trained.BLOCKS[task]}


def _count(sizes, block):
    """Return the number of neurons of a block in the model."""
    return sum(sizes[name] for name in block.targets)


def parts_text(model):
    """Return how many rule neurons of each task of a model are in an inner block. These are
    the places of `inner.CHAINS`: a script can train a part of the chains only."""
    lines = []
    for task in trained.TASKS:
        sizes, blocks = inner.sizes_of(model, task), _blocks(task)
        every = sum(_count(sizes, block) for block in blocks.values())
        inside = [blocks[name] for chain in inner.CHAINS[task] for name in chain.inner]
        lines.append(
            f"- **{TASK_NAMES[task]}.** {every:,} rule neurons in {len(blocks)} blocks. "
            f"{sum(_count(sizes, block) for block in inside):,} of them are in "
            f"{len(inside)} inner blocks: they can learn with no target."
        )
    return "\n".join(lines)


def chains_table(model):
    """Return the table of the chains of each task, with the number of neurons of each inner
    block in a model."""
    rows = []
    for task in trained.TASKS:
        sizes, blocks = inner.sizes_of(model, task), _blocks(task)
        for chain in inner.CHAINS[task]:
            inside = ", ".join(
                f"`{name}` ({_count(sizes, blocks[name]):,})" for name in chain.inner
            )
            taught = ", ".join(f"`{name}`" for name in chain.taught)
            text = CHAIN_TEXT[task, chain.name]
            rows.append((TASK_NAMES[task], f"`{chain.name}`", inside, taught, text))
    header = ("Task", "Chain", "Inner blocks (neurons)", "Blocks with a target", "The rule")
    return _table(header, rows)


def examples_text(model, task, name):
    """Return what an example of a chain has: the groups of its input, and the blocks with a
    target."""
    chain = next(chain for chain in inner.CHAINS[task] if chain.name == name)
    sizes, blocks = inner.sizes_of(model, task), _blocks(task)
    layout = inner.Layout(task, chain, sizes)
    given = ", ".join(f"`{task}.{group}`" for group in layout.given)
    taught = ", ".join(f"`{block}`" for block in chain.taught)
    inside = ", ".join(f"`{block}`" for block in chain.inner)
    goals = sum(_count(sizes, blocks[block]) for block in chain.taught)
    return (
        f"An example of the chain `{name}` of {_in(task)} is one state. Its input is "
        f"the numbers of the neurons of {given}: "
        f"{sum(sizes[group] for group in layout.given):,} numbers. Its targets are the "
        f"numbers of the neurons of {taught}: "
        f"{goals:,} {'number' if goals == 1 else 'numbers'}. The chain "
        f"has {sum(_count(sizes, blocks[block]) for block in chain.inner):,} places for "
        f"inner neurons, in {inside}. No example says what the inner neuron of a place must "
        f"say."
    )


def _wrong(fact):
    """Return the number of wrong training examples of a training as text."""
    if "wrong_examples" not in fact:
        return "too many neurons"
    return f"{fact['wrong_examples']:,}"


def _use(fact):
    """Return the inner neurons in use and the places of a training as text."""
    return f"{sum(fact['in_use'].values()):,} of {sum(fact['places'].values()):,}"


def small_table(result):
    """Return the table of the experiment with a small model (`inner.small`): one line for
    each chain. A cell with some numbers has one number for each seed."""
    runs, rows = result["runs"], []
    for number, first in enumerate(runs[0]["chains"]):
        facts = [run["chains"][number] for run in runs]
        rows.append(
            (
                TASK_NAMES[first["task"]],
                f"`{first['chain']}`",
                f"`{first.get('method', 'descent')}`",
                f"{sum(fact['exact'] for fact in facts)} of {len(facts)}",
                "; ".join(_wrong(fact) for fact in facts),
                f"{first['examples']:,}",
                "; ".join(str(sum(fact["in_use"].values())) for fact in facts),
                f"{sum(first['places'].values()):,}",
                "; ".join(str(len(fact["rounds"]) - 1) for fact in facts),
            )
        )
    header = ("Task", "Chain", "Method", "Solved with", "Wrong training examples")
    header += ("of (first seed)", "Inner neurons in use", "Places", "Repair cycles")
    return _table(header, rows)


def descent_table(result):
    """Return the table of the comparison of the methods in the experiment with a small model:
    one line for each chain with the method `build` or `derive`, trained with gradient
    descent."""
    runs, rows = result["runs"], []
    for number, first in enumerate(runs[0]["descent"]):
        facts = [run["descent"][number] for run in runs]
        own = [
            fact
            for run in runs
            for fact in run["chains"]
            if (fact["task"], fact["chain"]) == (first["task"], first["chain"])
        ]
        rows.append(
            (
                TASK_NAMES[first["task"]],
                f"`{first['chain']}`",
                f"`{own[0]['method']}`",
                f"{sum(fact['exact'] for fact in own)} of {len(own)}",
                f"{sum(fact['exact'] for fact in facts)} of {len(facts)}",
                "; ".join(_wrong(fact) for fact in facts),
                "; ".join(str(sum(fact["in_use"].values())) for fact in facts),
                f"{sum(first['places'].values()):,}",
            )
        )
    header = ("Task", "Chain", "Method", "Solved with its method", "Solved with gradient descent")
    header += ("Wrong training examples with gradient descent", "Inner neurons in use", "Places")
    return _table(header, rows)


def _counter(sign, base):
    """Return a counter of a setting of `inner.derive` as text, for a group in which n inputs
    are 1."""
    if sign > 0:
        return "relu(n)" if base == 0 else f"relu(n {'+' if base > 0 else '-'} {abs(base)})"
    return f"relu({base} - n)"


def settings_text(sides):
    """Return how many settings of the counters and the kinds the method `derive` has, for
    groups with these numbers of inputs."""
    lines = []
    for side in sides:
        count = len(inner._settings(side))
        lines.append(f"- A group with {side} inputs: the list has {count} settings.")
    return "\n".join(lines)


def derive_text(fact, side):
    """Return what the method `derive` did in the training of a chain, from the facts of the
    training. `side` is the number of inputs of a group: the candidates of a cell."""
    if "failed" in fact:
        return f"**The method failed.** {fact['failed']}"
    setting = fact["setting"]
    counts, outputs = np.arange(side + 1), []
    for sign, base in setting["counters"]:
        outputs.append(np.maximum(sign * counts + base, 0))
    lines = []
    for name, (one, other) in zip(("first", "second"), setting["kinds"], strict=True):
        fires = np.flatnonzero(np.maximum(one * outputs[0] + other * outputs[1], 0) == 1)
        lines.append(
            f"The {name} kind reads the counters with the weights {one:+d} and {other:+d}: it "
            f"is 1 for n = {', '.join(map(str, fires.tolist()))}, and 0 for each other n."
        )
    counters = " and ".join(_counter(sign, base) for sign, base in setting["counters"])
    checks = fact["asked"] - fact["made"]
    return (
        f"- The method found {fact['groups']:,} groups of neurons with a target.\n"
        f"- It asked the teacher for the targets of {fact['asked']:,} states that it made "
        f"itself: {checks:,} states for the check of the conditions, and {fact['made']:,} "
        f"states with one group alone or with two groups alone. These {fact['made']:,} states "
        f"joined the {fact['examples']:,} examples.\n"
        f"- Settings of the counters and the kinds that passed the check and had a fit of "
        f"the pick blocks: {fact['settings']}. The settings come in the order of the size of "
        f"their numbers, and the search ends with the first fit that leaves no target.\n"
        f"- The setting of the result, for a group in which n inputs are 1: the counters are "
        f"{counters}. {' '.join(lines)}"
    )


def small_text(result):
    """Return the main numbers of the experiment with a small model."""
    runs = result["runs"]
    seeds, chains = len(runs), len(runs[0]["chains"])
    each, some, none, test = [], [], [], True
    for number, first in enumerate(runs[0]["chains"]):
        facts = [run["chains"][number] for run in runs]
        solved = sum(fact["exact"] for fact in facts)
        name = f"`{first['chain']}` of {_in(first['task'])}"
        (each if solved == seeds else some if solved else none).append(name)
        test = test and all(not fact["test_wrong_examples"] for fact in facts if fact["exact"])
    text = (
        f"The small model has {chains} chains, and the experiment trains each of them "
        f"{seeds} times, each time with another seed. **{len(each)} of the {chains} chains "
        f"are solved with each seed**: {', '.join(each)}."
    )
    if some:
        text += f" Solved with some seeds: {', '.join(some)}."
    if none:
        text += f" **Solved with no seed: {', '.join(none)}.**"
    text += (
        " A solved chain gives each of its test examples exactly too."
        if test
        else " **A solved chain does NOT give each of its test examples exactly.**"
    )
    # The trainings of the chains, and the second trainings of the chains of the methods
    # `build` and `derive` with gradient descent.
    facts = [fact for run in runs for fact in (*run["chains"], *run.get("descent", ()))]
    minutes = sum(fact["seconds"] for fact in facts) / 60
    text += f" The {len(facts)} trainings of the experiment need {minutes:.0f} minutes in all"
    more = len(facts) - seeds * chains
    if more:
        text += (
            f": the {seeds * chains} trainings of the chains, and {more} trainings of the "
            "comparison of the methods"
        )
    return text + "."


def learned_of(store, size):
    """Return the weights of a store for a model with these sizes, in the form of
    `inner.wire`: a dictionary from (task, name of the block) to a table."""
    return {
        (task, name): table
        for task in trained.TASKS
        for name, table in store.get(trained.key(task, size), {}).items()
    }


def _lines(table):
    return [tuple(line) for line in np.asarray(table).tolist()]


def _first_layer(task, name):
    """Return True if the block reads no inner block: the columns of its table have fixed
    neurons."""
    made = {
        target
        for chain in inner.CHAINS[task]
        for inside in chain.inner
        for target in _blocks(task)[inside].targets
    }
    return not made & set(_blocks(task)[name].sources)


def _mates(task, name):
    """Return the names of the inner blocks that learn as one block with an inner block, the
    block itself too (`inner.Layout`): a learned neuron can have a place in each of them."""
    for chain in inner.CHAINS[task]:
        if name in chain.inner:
            layout = inner.Layout(task, chain, collections.defaultdict(lambda: 1))
            for parts in layout.parts.values():
                if name in [part.name for part in parts]:
                    return [part.name for part in parts]
    return [name]


def working(written, task):
    """Return, for each inner block of a task, which of its hand-written neurons can fire: a
    neuron with a positive weight from a neuron of the state, or from an inner neuron that can
    fire. A neuron of the maze for a move out of the grid cannot fire."""
    blocks, silent, result = _blocks(task), set(), {}
    # The inner blocks of a chain are in the order of the rounds.
    for name in (name for chain in inner.CHAINS[task] for name in chain.inner):
        targets, sources = trained.neurons(written, task, blocks[name])
        hand = trained.hand(written, task, blocks[name])
        heard = ~np.isin(np.asarray(sources), sorted(silent))
        result[name] = ((hand > 0) & heard).any(axis=1)
        silent |= set(np.asarray(targets)[~result[name]].tolist())
    return result


def same_table(written, learned):
    """Return the table of the inner blocks of some learned weights next to the hand-written
    weights: how many hand-written neurons can fire (`working`), how many learned neurons have
    a weight, how many of these have the weights of a hand-written neuron, and how many of
    these are in the place of that neuron.

    A block that reads an inner block has no such numbers: the columns of its table are the
    places of inner neurons, and these have no fixed order. Blocks that learn as one block
    have one line: a learned neuron can have a place in each of them.
    """
    rows = []
    for task in trained.TASKS:
        inside = [name for chain in inner.CHAINS[task] for name in chain.inner]
        fires = working(written, task)
        for name in inside:
            mates = _mates(task, name)
            if (task, name) not in learned or name != mates[0]:
                continue
            new = np.concatenate([np.asarray(learned[task, mate]) for mate in mates])
            hand = np.concatenate(
                [trained.hand(written, task, _blocks(task)[mate]) for mate in mates]
            )
            used = [line for line in _lines(new) if any(line)]
            by_hand = {line for line in _lines(hand) if any(line)}
            count = sum(int(fires[mate].sum()) for mate in mates)
            label = " and ".join(f"`{mate}`" for mate in mates)
            row = [TASK_NAMES[task], label, f"{count:,}", f"{len(used):,}"]
            if _first_layer(task, name):
                same = sum(line in by_hand for line in used)
                place = int(((new == hand).all(axis=1) & new.any(axis=1)).sum())
                row += [f"{same:,}", f"{place:,}"]
            else:
                row += ["-", "-"]
            rows.append(row)
    header = ("Task", "Inner block", "Hand-written neurons that can fire", "Learned neurons")
    header += ("With the weights of a hand-written neuron", "Of these, in its place")
    return _table(header, rows)


def place_table(written, learned, task, name):
    """Return the table of the blocks of a chain next to the hand-written blocks, place by
    place: the learned neurons with a weight, the numbers of weights, and the learned neurons
    with each weight of the hand-written neuron of the same place.

    The last number says something only if the inner neurons have the order of the
    hand-written ones. The method `derive` gives the inner neurons of a group the same place
    in each block: there the number says if the learned rule is the hand-written one, weight
    by weight.
    """
    chain = next(chain for chain in inner.CHAINS[task] if chain.name == name)
    rows = []
    for block in (*chain.inner, *chain.taught):
        new = np.asarray(learned[task, block])
        hand = trained.hand(written, task, _blocks(task)[block])
        same = int(((new == hand).all(axis=1) & new.any(axis=1)).sum())
        row = (f"`{block}`", f"{len(new):,}", f"{int(new.any(axis=1).sum()):,}")
        row += (f"{np.count_nonzero(new):,}", f"{np.count_nonzero(hand):,}", f"{same:,}")
        rows.append(row)
    header = ("Block", "Neurons", "Learned neurons with a weight", "Learned weights")
    header += ("Hand-written weights", "With each weight of the hand-written neuron of its place")
    return _table(header, rows)


def neuron_text(model, task, name, weights, number):
    """Return the learned weights of the neuron in one place of a block, as a text with the
    names of its source neurons. The text calls it an inner neuron if its block is an inner
    block. A source that is an inner neuron has no name: the text gives its place. If a
    hand-written neuron of the block has these weights, the text says which one. So it does
    for a hand-written neuron of a block that learns as one block with it. A neuron with no
    weight is a place that is not in use."""
    inside = any(name in chain.inner for chain in inner.CHAINS[task])
    kind = "inner neuron" if inside else "neuron"
    if not np.asarray(weights[number]).any():
        return (
            f"The place {number} of the block `{name}` is not in use: the {kind} there "
            f"has no weight."
        )
    block = _blocks(task)[name]
    targets, sources = trained.neurons(model, task, block)
    names = model.names()
    # The last source of a block with a threshold is the neuron `on` of the task.
    labels = {source: f"`{names[source]}`" for source in sources}
    for chain in inner.CHAINS[task]:
        for other in chain.inner:
            places = trained.neurons(model, task, _blocks(task)[other])[0]
            for place, neuron in enumerate(places):
                if neuron in labels:
                    labels[neuron] = f"the place {place} of `{other}`"
    parts = {}
    for place in np.flatnonzero(weights[number]):
        parts.setdefault(int(weights[number, place]), []).append(labels[sources[place]])
    lines = [
        f"- weight {weight:+d} from {', '.join(group)}"
        for weight, group in sorted(parts.items(), reverse=True)
    ]
    text = (
        f"The {kind} in the place {number} of the block `{name}` can read "
        f"{weights.shape[1]:,} numbers. After the training, "
        f"{np.count_nonzero(weights[number])} of its weights are not 0:\n\n" + "\n".join(lines)
    )
    for mate in sorted(_mates(task, name), key=lambda mate: mate != name):
        hand = trained.hand(model, task, _blocks(task)[mate])
        same = np.flatnonzero((hand == weights[number]).all(axis=1))
        if len(same):
            neuron = trained.neurons(model, task, _blocks(task)[mate])[0][same[0]]
            where = "" if mate == name else f" of the block `{mate}`"
            return (
                f"{text}\n\nThese are the weights of the hand-written neuron "
                f"`{names[neuron]}`, which has the place {same[0]}{where}."
            )
    return text + "\n\nNo hand-written neuron of the block has these weights."


def entering_text(model, learned, cell):
    """Return the learned neurons of the maze for the moves that enter one cell: the inner
    neurons of `move` that the neuron of the cell in `enters` reads, and the inner neurons of
    `option` that these read."""
    option, move, enters = (learned["maze", name] for name in ("option", "move", "enters"))
    places = np.flatnonzero(enters[cell]).tolist()
    listed = ", ".join(f"the place {place}" for place in places)
    count = "1 inner neuron" if len(places) == 1 else f"{len(places)} inner neurons"
    texts = [f"The neuron of `enters` for the cell {cell} reads {count} of `move`: {listed}."]
    for place in places:
        texts.append(neuron_text(model, "maze", "move", move, place))
        for source in np.flatnonzero(move[place]).tolist():
            texts.append(neuron_text(model, "maze", "option", option, source))
    return "\n\n".join(texts)


def places_figure(written, learned, task, name):
    """Return the figure of the places of the learned neurons of an inner block: for each
    learned neuron with the weights of a hand-written neuron, its place and the place of that
    neuron. With blocks that learn as one block, the figure has the places of each of them,
    one block after the other."""
    mates = _mates(task, name)
    hand = np.concatenate([trained.hand(written, task, _blocks(task)[mate]) for mate in mates])
    new = np.concatenate([np.asarray(learned[task, mate]) for mate in mates])
    targets = [group for mate in mates for group in _blocks(task)[mate].targets]
    place = {line: number for number, line in enumerate(_lines(hand)) if any(line)}
    points = [(number, place[line]) for number, line in enumerate(_lines(new)) if line in place]
    figure = Figure(figsize=(5.2, 5.0), layout="constrained")
    figure.set_label(f"inner_places_{task}_{name}")
    axis = figure.subplots()
    if points:
        size = 4 if len(points) > 500 else 12
        axis.scatter(*zip(*points, strict=True), s=size, color=BLUE, linewidths=0)
    axis.plot([0, len(hand)], [0, len(hand)], color=GRAY, linewidth=0.8, linestyle="--")
    sizes = inner.sizes_of(written, task)
    ends = np.cumsum([sizes[group] for group in targets])
    for end in ends[:-1]:
        axis.axvline(end - 0.5, color=GRAY, linewidth=0.6)
        axis.axhline(end - 0.5, color=GRAY, linewidth=0.6)
    axis.set_xlim(-0.5, len(hand) - 0.5)
    axis.set_ylim(-0.5, len(hand) - 0.5)
    axis.set_aspect("equal")
    axis.set_xlabel("Place of the learned neuron")
    axis.set_ylabel("Place of the hand-written neuron with the same weights")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    axis.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    axis.tick_params(length=2, labelsize=8)
    for side in axis.spines.values():
        side.set_color(GRAY)
        side.set_linewidth(0.6)
    stay = sum(first == second for first, second in points)
    groups = ", ".join(f"`{group}`" for group in targets)
    listed = " and ".join(f"`{mate}`" for mate in mates)
    which = f"the block {listed}" if len(mates) == 1 else f"the blocks {listed}"
    caption = (
        f"The places of the neurons of {which}. A point is a learned neuron with "
        f"the weights of a hand-written neuron: {len(points):,} of the {len(new):,} neurons "
        f"of {which}. On the dashed line, the learned neuron is in the place of the "
        f"hand-written one: {stay:,} {'point is' if stay == 1 else 'points are'} there."
    )
    if len(targets) > 1:
        caption += (
            f" The thin lines are the ends of the groups of the hand-written model, in this "
            f"order: {groups}. A training with inner neurons does not know these groups."
        )
    return figure, caption


def _exact(summary):
    """Return True if the comparison of a summary finds no difference: each count of each set
    is the number of the problems of the set."""
    sudoku = summary["sudoku"]
    same = sudoku["puzzles"] == sudoku["stopped"] == sudoku["solved"] == sudoku["same_as_alone"]
    same = same and sudoku["compared_guesses"] == sudoku["same_guesses"]
    for part in summary["mazes"]["sets"]:
        same = same and part["mazes"] == part["stopped"] == part["same_answer"]
        same = same and part["mazes"] == part["same_moves"]
    for part in summary["formulas"]["sets"]:
        same = same and part["formulas"] == part["stopped"] == part["same_answer"]
        same = same and part["formulas"] == part["same_guesses"]
        same = same and part["satisfied"] == part["solvable"]
    return same


def sample_text(summary):
    """Return the main numbers of the comparison of the model with the programs, for a
    comparison on a random sample of the problems (`shared.compare` with `--sample`)."""
    whole, sudoku = summary["sample"], summary["sudoku"]
    mazes, formulas = summary["mazes"]["sets"], summary["formulas"]["sets"]
    stopped = sum(part["stopped"] for part in mazes + formulas)
    count = sum(part["mazes"] for part in mazes) + sum(part["formulas"] for part in formulas)
    longest = max(part["rounds_max"] for part in mazes + formulas)
    # A share below 1% keeps its digits: each set of the sample has 1 problem or more.
    share = f"{whole['share'] * 100:.4g}%"
    text = (
        f"- **The sample.** The comparison runs a random sample of the problems of the "
        f"comparison of the model with the hand-written weights: {share} of the "
        f"puzzles, and {share} of each set of mazes and of formulas.\n"
        f"- **Sudoku.** {sudoku['puzzles']:,} of the {whole['puzzles']:,} puzzles. The model "
        f"stops by itself with the correct solution on **{sudoku['solved']:,}** of them. On "
        f"**{sudoku['same_as_alone']:,}** the run ends as the run of the hand-written model "
        f"for Sudoku alone: the same answer, the same numbers of guesses and of guesses taken "
        f"back, and the same number of rounds after the reading. For "
        f"{sudoku['compared_guesses']:,} puzzles, each guess was compared with the normal "
        f"program: the same guesses in the same order on **{sudoku['same_guesses']:,}**.\n"
        f"- **Mazes.** {sum(part['mazes'] for part in mazes):,} of the "
        f"{sum(whole['mazes']):,} mazes. The model makes the moves of the normal program in "
        f"the same order on **{sum(part['same_moves'] for part in mazes):,}** of them.\n"
        f"- **SAT.** {sum(part['formulas'] for part in formulas):,} of the "
        f"{sum(whole['formulas']):,} formulas. The model makes the guesses of the normal "
        f"program in the same order on "
        f"**{sum(part['same_guesses'] for part in formulas):,}** of them.\n"
        f"- {stopped:,} of the {count:,} runs of a maze or of a formula stop by themselves. "
        f"The longest one has {longest:,} rounds.\n"
    )
    text += (
        "- The comparison finds no difference in the sample. It says nothing of a problem "
        "that is not in the sample."
        if _exact(summary)
        else "- **The comparison finds a difference: NOT each run is the run of the program.**"
    )
    return text


def sample_table(summary):
    """Return the table of the comparison with the normal programs on a random sample: for
    each set, the number of its problems, the number of them in the sample, and the counts
    of the runs of the sample."""
    whole, sudoku = summary["sample"], summary["sudoku"]
    rows = [("Sudoku", "puzzles of `train.csv`", f"{whole['puzzles']:,}")]
    for name, text in (
        ("puzzles", "puzzles of the sample"),
        ("solved", "the model stops with the correct solution"),
        ("same_as_alone", "the run ends as the run of the model for Sudoku alone"),
        ("compared_guesses", "puzzles with a comparison of each guess"),
        ("same_guesses", "of these: the guesses of the program in the same order"),
    ):
        rows.append(("", text, f"{sudoku[name]:,}"))
    for part, count in zip(summary["mazes"]["sets"], whole["mazes"], strict=True):
        label = f"Mazes of {part['maze_rows']} by {part['maze_columns']}, {part['kind']}"
        rows.append((label, "mazes of the set", f"{count:,}"))
        rows.append(("", "mazes of the sample", f"{part['mazes']:,}"))
        rows.append(("", "the moves of the program in the same order", f"{part['same_moves']:,}"))
    for part, count in zip(summary["formulas"]["sets"], whole["formulas"], strict=True):
        label = f"Formulas with {part['formula_variables']} variables, {part['kind']}"
        rows.append((label, "formulas of the set", f"{count:,}"))
        rows.append(("", "formulas of the sample", f"{part['formulas']:,}"))
        text = "the guesses of the program in the same order"
        rows.append(("", text, f"{part['same_guesses']:,}"))
    return _table(("Set", "Number", "Count"), rows)


def training_table(part):
    """Return the table of the chains of one model of the script: the facts of the trainings
    for one name of the weights file."""
    rows = []
    for fact in part["chains"]:
        test = "-"
        if "test_examples" in fact:
            test = f"{fact['test_wrong_examples']:,} of {fact['test_examples']:,}"
        rows.append(
            (
                f"`{fact['chain']}`",
                ", ".join(f"`{name}`" for name in fact["inner"]),
                f"`{fact.get('method', 'descent')}`",
                "yes" if fact["exact"] else "NO",
                f"{_wrong(fact)} of {fact['examples']:,}",
                test,
                _use(fact),
                len(fact["rounds"]) - 1,
                f"{fact['seconds'] / 60:.1f}",
            )
        )
    header = ("Chain", "Inner blocks", "Method", "Solved", "Wrong training examples")
    header += ("Wrong test examples", "Inner neurons in use", "Repair cycles", "Minutes")
    return _table(header, rows)


def training_text(training):
    """Return the main facts of the trainings of the script."""
    chains = [
        (name, fact) for name, part in training["weights"].items() for fact in part["chains"]
    ]
    solved = [(name, fact) for name, fact in chains if fact["exact"]]
    count = sum(sum(fact["in_use"].values()) for _, fact in solved)
    listed = ", ".join(
        f"`{fact['chain']}` of {_in(fact['task'])} "
        f"({sum(fact['in_use'].values()):,} inner neurons)"
        for _, fact in solved
    )
    text = (
        f"The script trained {len(chains)} chains for the model of the comparison. "
        f"**{len(solved)} of them are solved**: {listed}. They have {count:,} inner neurons "
        f"in all. Each of these neurons got its weights with no target of its own."
    )
    if len(solved) < len(chains):
        text += " **A chain of the script is NOT solved.**"
    test = all(not fact["test_wrong_examples"] for _, fact in solved)
    text += (
        " A solved chain gives each of its test examples exactly too."
        if test
        else " **A solved chain does NOT give each of its test examples exactly.**"
    )
    empty = [name for name, part in training["weights"].items() if not part["chains"]]
    if empty:
        names = ", ".join(f"`{name}`" for name in empty)
        text += f" The script trains no chain for the weights {names}."
    return text
