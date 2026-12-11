"""Rule neurons that learn with no target of their own: the inner neurons.

In `trained.py` each rule neuron has a target in each example: the teacher names the role of
each neuron. Here a part of the rule neurons gets no target. The rule neurons of a task are in
two sets:

- A hand-written part of the model reads the output of the neuron: the search, the memory or
  the answer. Such a neuron keeps its target, because this part needs a fixed meaning. These
  are the neurons that write to the memory, the neurons that tell the search of a conflict, of
  a guess or of a move, and the naked singles of Sudoku, which the answer neurons read.
- Only learned neurons read the output of the neuron, and the neuron has the plain gate of
  its task. It is an **inner neuron**. It has no target and no role: the training must find a
  use for it. The `force` neurons of SAT are no inner neurons: each of them has its own gate
  to the memory, so two of them cannot swap their places. They keep their target.

A **chain** is a set of blocks that learn together: one or more blocks of inner neurons, and
the blocks with a target that read them. No example has a number for an inner neuron: a
training has the targets of these blocks only. An example is a state, as in `trained.py`.
`CHAINS` has the chains of each task, and `obstacles` checks in a model that the neurons of an
inner block can be inner.

A chain has one of three methods (`Chain.method`):

- Gradient descent (`learn`). The error of a target goes back to the inner neurons through
  the weights between them (backpropagation).
- `build`. It makes one inner neuron after the other, each from an example that is still
  wrong. It uses no gradient.
- `derive`. It finds the groups of neurons with a target that one inner neuron can serve,
  and it gives each group its inner neurons. It asks the teacher for the targets of states
  that it makes itself.

The examples of a task are the states of the searches of made-up problems, the random states
of `trained.py`, and states with few causes (`sudoku_few`, `sat_few`). In most random states,
many causes decide a target at the same time. A state with few causes has fewer of them: more
often one neuron alone decides a target there, and the examples then tell the causes apart.
The method `derive` makes more such states itself (`_alone`).

What stays chosen by hand: which blocks are inner, the groups that a block can read
(`trained.BLOCKS`), the method of a chain, and the number of places for inner neurons in the
model: the sizes of the groups of the hand-written model. A training can find a rule that
needs fewer neurons.

The training of a chain with gradient descent (`learn`):

1. Start. Each inner block has `spare` times as many neurons as the model has places for it,
   and random weights.
2. Grow. Gradient descent (Adam) on the squared error of the targets, with a cost for the size
   of each weight. The cost makes the weights of a neuron 0 if the examples do not need the
   neuron. In each example, each inner neuron rests with a small probability: its output is
   0 there. A set of neurons that is right only together is then often wrong. An inner neuron
   with no output weight gets no signal. Thus, from time to time, each such neuron gets new
   random weights. The spare neurons and the resting neurons are settings from tries: no
   saved run compares them with other settings.
3. Calm. Some steps in which no neuron rests.
4. Harden. The model needs whole numbers. relu(a * u) * v is relu(u) * (a * v) for a positive
   a. Thus the input weights of an inner neuron can be divided by a positive number with no
   change of a sum: the unit of the neuron (`_units`). The unit makes the largest input weight
   1, 2, 3 or 4: the smallest of them with which each weight of the neuron is near a whole
   number (`_unit`). A neuron that cannot fire and a neuron with no output weight lose each
   weight. Then some steps pull each weight to the nearest whole number. Then each weight is
   rounded, and the inner neurons with the same input weights become one neuron (`_settle`).
5. Repair. If the whole numbers get an example wrong, the inner neurons that had a weight far
   from a whole number before the rounding get new random weights, and the steps 2 to 4 run
   again. This is a cycle.
6. The inner neurons in use go to the places of the model (`_narrow`). With more of them than
   places, the training of the chain failed.

The training of a chain with the method `build` (see the function for each step):

1. Each weight starts at 0. Each neuron with a target gets a threshold, and weights from the
   given groups, from the examples in which its target is above 0.
2. An example that is still wrong is the seed of a new inner neuron. The neuron fires in the
   seed, and its output weights take the error of the seed away.
3. The neuron gets conditions on its sources until it makes no right example wrong. Then it
   loses each condition that the examples do not need. A condition is a weight of 1 or -1.
4. This goes on until no example is wrong. Then each neuron leaves that the examples do not
   need.

The method is for a chain with one layer of inner neurons that have a threshold. The two
chains `conflict` have this form: a state has a conflict if one cause or more are there, and
an inner neuron is the detector of one cause. In the experiment with a small model (`small`),
gradient descent solves the chain of SAT and does not solve the chain of Sudoku. A likely
reason: a detector of a rare cause does not fire in most examples and gets no signal there,
and the cost of the size of its weights is larger than the error of the few examples that
need it.

The training of a chain with the method `derive` (see the function for each step):

1. Each neuron with a target gets conditions: the inputs that are 1, or 0, in each example
   in which the neuron has its target. The teacher checks each condition in small examples
   that the method makes.
2. Two neurons with conditions against each other are in one group: the same input must be 1
   for one and 0 for the other. The target of a group is the sum of the targets of its
   neurons. In the chain `guess`, a group is the neurons of one cell.
3. The method makes states with one group alone and with two groups alone, and the teacher
   gives their targets: they say which of two groups comes first.
4. The counters and the kinds get no weights of their own for each neuron. The method tries
   a small set of settings, the same for each group: a counter is a function of the number of
   inputs of its group that are 1, and a kind reads the two counters of its group.
5. For a setting, the neurons of the pick blocks learn the targets of the groups with
   gradient descent, one block after the other, each neuron alone (`_fit`). The first
   setting with which no target is left is the result.
6. A neuron with a target reads the pick neurons of its group, and it gets a weight for each
   of its conditions.

The method is for the form of the chain `guess` of Sudoku: four inner blocks in three
layers, and one block with a target. The counters read the candidates, the kinds read the
counters, and the two pick blocks read the kinds, side by side. Its rule is "the first cell
of the best kind": a cell with 2 candidates before a cell with more. Gradient descent on the
whole chain does not solve it in the experiment with a small model: it ends with no inner
neuron in use. The method takes the chain apart. The targets of the groups are targets for
the pick neurons that come from the targets of `branch`, and each fit is then for one neuron
alone.

The target of a `branch` neuron is the guess that the rule proposes for the candidates of a
state. The teacher gives it in each state: also in a state with a conflict, or with a
candidate to remove, in which the search does not take the guess. The method needs this: a
state with one cell alone has a conflict.

A chain is **solved** if its inner neurons in use fit into the places of the model, and its
whole numbers give each training example exactly. The weights of a solved chain have the form
of the weights of `trained.py`: a table for each block. `wire` puts them into the model. The
blocks of a chain that is not solved, and the blocks that are in no chain, keep the weights of
`trained.py`: `inner_model` builds the model from the two stores.

Two inner blocks with the same sources and the same readers learn as one block: `empty_cell`
and `no_place` of Sudoku. A learned neuron can then have a place in each of them (`Layout`).

Limits of the methods:

- The method `derive` is for one form of chain, and a person made it for the chain `guess` of
  Sudoku. It uses more than the examples: it asks the teacher for the targets of states that
  it makes. And it does not learn the weights of the counters and of the kinds one by one.
  It tries settings in which each group has the same weights, and in which a counter reads
  each input of its group with the same weight. This is an assumption about the rule.
- The chain `moves` of the maze is solved in the small model only. The script does not train
  it for the model of the comparison.
- An inner neuron whose largest input weight is more than `MOST` units has no whole numbers
  after `_units`.

Run the module as a script to train chains and to compare the model with the three normal
programs. The comparison is the one of `shared.py`, on a random sample of its problems: the
share `SAMPLE` of the puzzles, and of each set of mazes and of formulas (`shared.sample`):

    python -m bdh_sudoku.backtracking.inner

With `--sample 1`, the comparison runs each problem. This takes about 2.5 hours.

The script trains the chains of `SCRIPT`: the chains that the training solves for the model of
the comparison. `--all-chains` trains each chain of `CHAINS`. The script needs the weights file
of `trained.py` (`results/trained/weights.npz`). The training uses the GPU if there is one. The
script writes the weights of the solved chains to `results/inner/weights.npz`, the facts of
each training to `results/inner/training.json` and the counts of the comparison to
`results/inner/summary.json`. If the file with the facts has the chains of a model, the script
does not train them again. The numbers and the chains of the run must then be those of the
file: the script refuses a run with other ones, and it refuses a weights file that has no
file with the facts. `--train` trains each chain again: the new files get `.new` at the end
of their names until the comparison ends. Then they take the places of the old files, one
after the other.

With `--small`, the script does an experiment and no comparison. It trains each chain of
`CHAINS` for a small model, one time with each seed of `SMALL_SEEDS` (`small`). It trains each
chain of the methods `build` and `derive` a second time, with gradient descent on the same
examples. This is no comparison with equal means: `derive` also gets the answers of the
teacher to the states that it makes, and gradient descent does not. It writes the facts to
`results/inner/small.json`, and the weights of the solved chains of the first seed to
`results/inner/small.npz`.
"""

import dataclasses
import itertools
import json
import math
import time

import numpy as np

from bdh_sudoku.backtracking import graph, shared, trained
from bdh_sudoku.paths import REPO_DIR

WEIGHTS_FILE = "results/inner/weights.npz"
TRAINING_FILE = "results/inner/training.json"
SUMMARY_FILE = "results/inner/summary.json"
SMALL_FILE = "results/inner/small.json"
SMALL_WEIGHTS_FILE = "results/inner/small.npz"

# The numbers of the training of the script: the made-up problems, the random states and the
# states with few causes of a task, the factor of the spare neurons, and the seed. See
# `train`.
TRAINING = {"searches": 2000, "random": 300_000, "few": 600_000, "spare": 4, "seed": 0}

# The share of the problems of the comparison that the script runs: a random sample. The
# comparison of each problem takes about 2.5 hours.
SAMPLE = 0.05

# The chains that the script trains for the models of the comparison: the training solves
# them at this size. `--all-chains` trains each chain.
SCRIPT = {"sudoku": ("writes", "conflict", "guess"), "maze": (), "sat": ("values", "conflict")}

# The experiment with a small model (`small`): the sizes of the model, the numbers of a
# training, and the seeds.
SMALL_SIZES = shared.Sizes(2, 3, 4, 5, 8)
SMALL_TRAINING = {"searches": 2000, "random": 200_000, "few": 100_000, "spare": 4}
SMALL_SEEDS = (0, 1, 2)

# The cost of the size of a weight is small. A weight below this number counts as 0 in the
# training with fractions.
SMALL = 0.05
# An example whose sum is farther than this from its target is a mistake of the training with
# fractions. A half of each batch comes from the mistakes.
FAR = 0.3
# The method `derive`: the weight of an example with a target of 0 in the fit of a pick block
# that is not the last one (`_fit`), and the largest weight of a kind in a setting
# (`_settings`).
QUIET = 20.0
KIND_MOST = 2


# The methods of the training of a chain (see `Chain`).
METHODS = ("descent", "build", "derive")


@dataclasses.dataclass(frozen=True)
class Chain:
    """Blocks of a task that learn together. The names are those of `trained.BLOCKS`.

    `method` is the method of the training of the chain: "descent" is gradient descent
    (`learn`), "build" makes one inner neuron after the other from the wrong examples
    (`build`), and "derive" finds groups of neurons with a target and gives each group its
    inner neurons (`derive`). `cost` and `steps` are for "descent": the cost of the size of a
    weight and the number of steps of the part "grow" of the training of the chain in the
    script.
    """

    name: str
    inner: tuple[str, ...]  # The blocks with no target, in the order of the rounds.
    taught: tuple[str, ...]  # The blocks with a target that read them.
    cost: float = 1e-3
    steps: int = 10_000
    method: str = "descent"


# The chains of each task. Each block that only learned neurons read is the inner block of a
# chain. In Sudoku, the chain `writes` finds the hidden singles, the chain `conflict` finds the
# cells with no candidate and the units with no place for a digit, and the chain `guess` finds
# the count of the candidates of a cell, the cells that are open, and the first of them.
# Gradient descent solves the chain `guess` with no seed in the experiment with a small model:
# its method is `derive`.
CHAINS = {
    "sudoku": (
        Chain("writes", ("hidden",), ("writes",), cost=1e-4, steps=30_000),
        Chain("conflict", ("empty_cell", "no_place"), ("sound",), method="build"),
        Chain(
            "guess", ("counters", "kinds", "pick_pair", "pick_open"), ("branch",), method="derive"
        ),
    ),
    "maze": (Chain("moves", ("option", "move"), ("can_move", "enters")),),
    "sat": (
        Chain("values", ("free",), ("force", "pick"), cost=1e-4, steps=20_000),
        Chain("conflict", ("empty",), ("sound",), method="build"),
    ),
}


@dataclasses.dataclass(frozen=True)
class Sized(graph.Model):
    """A model that carries its sizes. `shared.sizes` reads the grid of the maze from the
    hand-written weights of the `option` neurons. Inner `option` neurons have other weights,
    and each has another place. Thus a model with inner neurons says its sizes itself."""

    sizes: shared.Sizes


def wire(model, learned, size):
    """Return the model with learned weights in the place of the hand-written ones (see
    `trained.wire`), as a model that carries the sizes `size`. They must be the sizes of the
    model: other sizes are a `ValueError`."""
    if shared.sizes(model) != size:
        raise ValueError(f"The model has the sizes {shared.sizes(model)}, and not {size}.")
    model = trained.wire(model, learned)
    fields = {field.name: getattr(model, field.name) for field in dataclasses.fields(model)}
    return Sized(**(fields | {"sizes": size}))


class Layout:
    """The blocks of a chain and the place of each group in their tables of weights.

    `sizes` has the number of neurons of each group in the model. `spare` is the factor for the
    groups of the inner blocks: the tables of the training have `spare` times as many neurons.

    A **pool** is a set of groups of one inner block that the same blocks read. The neurons of
    a pool can swap their places: an inner neuron has no role, and each reader has a weight
    for each place of the pool. `pools` has the pools of each inner block.

    Two inner blocks of the model with the same sources, that the same blocks read, are one
    block here, with the names of both and a `+` between them: `empty_cell+no_place`. The
    places of both are then one pool: a neuron that learns can go to each of them. `parts`
    has the blocks of the model of such a block, and `split` and `join` change tables between
    the blocks of the layout and the blocks of the model.
    """

    def __init__(self, task, chain, sizes, spare=1):
        by_name = {block.name: block for block in trained.BLOCKS[task]}
        self.task, self.chain, self.spare = task, chain, spare
        every = [by_name[name] for name in (*chain.inner, *chain.taught)]

        def read_by(block):
            """Return the blocks that read each group of a block, if they are the same."""
            sets = {frozenset(o.name for o in every if name in o.sources) for name in block.targets}
            return next(iter(sets)) if len(sets) == 1 else None

        # Inner blocks with the same sources that the same blocks read learn as one block: a
        # neuron can then have a place in each of them. `parts` has the blocks of the model.
        inside, self.parts = [], {}
        for block in (by_name[name] for name in chain.inner):
            form = (block.sources, block.bias, block.linear, read_by(block))
            for place, other in enumerate(inside):
                same = (other.sources, other.bias, other.linear, read_by(other)) == form
                if same and form[-1] is not None:
                    first = self.parts.pop(other.name, [other])
                    name = f"{other.name}+{block.name}"
                    targets = (*other.targets, *block.targets)
                    inside[place] = dataclasses.replace(other, name=name, targets=targets)
                    self.parts[name] = [*first, block]
                    break
            else:
                inside.append(block)
        self.blocks = [*inside, *(by_name[name] for name in chain.taught)]
        self.inner = frozenset(block.name for block in inside)
        made = [name for block in self.blocks if block.name in self.inner for name in block.targets]
        sources = [name for block in self.blocks for name in block.sources]
        self.made = frozenset(made)
        self.given = tuple(dict.fromkeys(name for name in sources if name not in made))
        names = dict.fromkeys(name for block in self.blocks for name in (*sources, *block.targets))
        self.slots = {name: int(sizes[name]) for name in names}
        self.width = {name: self.slots[name] * (spare if name in made else 1) for name in names}
        self.pools = {}
        for place, block in enumerate(self.blocks):
            earlier = {name for other in self.blocks[:place] for name in other.targets}
            late = [name for name in block.sources if name in made and name not in earlier]
            if late:
                raise ValueError(f"The block {block.name} reads {late[0]} before its round.")
            if block.name in self.inner:
                same = {}
                for name in block.targets:
                    readers = frozenset(o.name for o in self.blocks if name in o.sources)
                    same.setdefault(readers, []).append(name)
                self.pools[block.name] = [tuple(names) for names in same.values()]

    def narrow(self):
        """Return the layout with the number of neurons of the model."""
        return Layout(self.task, self.chain, self.slots)

    def split(self, tables):
        """Return the table of each block of the model for the tables of the blocks of the
        layout: a block of the layout can be some blocks of the model that learn as one."""
        result = {}
        for block in self.blocks:
            rows = self.rows(block)
            for part in self.parts.get(block.name, [block]):
                lines = np.concatenate([np.arange(*rows[name]) for name in part.targets])
                result[part.name] = np.asarray(tables[block.name])[lines]
        return result

    def join(self, tables):
        """Return the table of each block of the layout for the tables of the blocks of the
        model: the opposite of `split`."""
        return {
            block.name: np.concatenate(
                [np.asarray(tables[part.name]) for part in self.parts.get(block.name, [block])]
            )
            for block in self.blocks
        }

    def columns(self, block):
        """Return the first column and the end of each source group in the table of a block."""
        result, begin = {}, 0
        for name in block.sources:
            result[name] = (begin, begin + self.width[name])
            begin += self.width[name]
        return result

    def rows(self, block):
        """Return the first line and the end of each target group in the table of a block."""
        result, begin = {}, 0
        for name in block.targets:
            result[name] = (begin, begin + self.width[name])
            begin += self.width[name]
        return result

    def shape(self, block):
        """Return the form of the table of weights of a block."""
        rows = sum(self.width[name] for name in block.targets)
        return rows, sum(self.width[name] for name in block.sources) + block.bias

    def lines_of(self, block, pool):
        """Return the lines of the neurons of a pool in the table of its block."""
        rows = self.rows(block)
        return np.concatenate([np.arange(*rows[name]) for name in pool])

    def columns_of(self, reader, pool):
        """Return the columns of the neurons of a pool in the table of a block that reads the
        pool, in the order of `lines_of`. Return None if the block does not read the pool."""
        if pool[0] not in reader.sources:
            return None
        columns = self.columns(reader)
        return np.concatenate([np.arange(*columns[name]) for name in pool])

    def places(self, pool):
        """Return the number of places of a pool in the model."""
        return sum(self.slots[name] for name in pool)


def sizes_of(model, task):
    """Return the number of neurons of each group of a task in a model for three tasks."""
    first = f"{task}."
    return {
        name[len(first) :]: int(np.size(group))
        for name, group in model.groups.items()
        if name.startswith(first)
    }


def obstacles(model, task, chain):
    """Return why the neurons of the inner blocks of a chain cannot be inner in a model: a
    list of texts, empty if they can.

    An inner neuron can have no reader outside the chain: no edge of gx to a neuron that is no
    neuron of a block of the chain, no gate, and no place of a synapse. An edge of gx from it
    to a neuron of the chain must be an edge that the training learns: its target is a neuron
    of a block that reads the group of the inner neuron. Its inputs come from the sources of
    its block only: no other edge of gx, no constant input, and no input from the text. Its
    gate is the gate of a plain neuron of the task: the neuron `start` of the task with the
    weight 1. Then its output is its input in each round of the search, as in the training,
    and the neurons of a pool can swap their places.
    """
    layout = Layout(task, chain, sizes_of(model, task))
    mine = np.zeros(model.count, dtype=bool)
    for block in layout.blocks:
        mine[trained.neurons(model, task, block)[0]] = True
    plain = tuple((int(neuron), 1) for neuron in np.ravel(model.groups[f"{task}.start"]))
    result = []
    for block in layout.blocks:
        if block.name not in layout.inner:
            continue
        targets, sources = trained.neurons(model, task, block)
        inner = np.zeros(model.count, dtype=bool)
        inner[targets] = True
        if (inner[model.gx_source] & ~mine[model.gx_target]).any():
            result.append(f"A neuron outside the chain reads the block {block.name}.")
        for name in block.targets:
            group, reads = np.zeros(model.count, dtype=bool), np.zeros(model.count, dtype=bool)
            group[np.ravel(model.groups[f"{task}.{name}"])] = True
            for reader in layout.blocks:
                if name in reader.sources:
                    reads[trained.neurons(model, task, reader)[0]] = True
            if (group[model.gx_source] & mine[model.gx_target] & ~reads[model.gx_target]).any():
                text = f"A neuron of the chain reads the group {name} with an edge that"
                result.append(f"{text} the training does not learn.")
        if inner[model.gy_value].any() or inner[model.gs_key].any() or inner[model.gs_value].any():
            result.append(f"A gate or a synapse reads the block {block.name}.")
        if trained.other_inputs(model, task, block) or model.drive[targets].any():
            result.append(f"The block {block.name} has an input that is no source of it.")
        if model.encoder[:, targets].any():
            result.append(f"The block {block.name} has an input from the text.")
        for pool in layout.pools[block.name]:
            gates = set()
            for name in pool:
                for neuron in model.groups[f"{task}.{name}"].ravel():
                    to = model.gy_target == neuron
                    pairs = zip(model.gy_value[to].tolist(), model.gy_weight[to].tolist())
                    gates.add(tuple(sorted(pairs)))
            if gates != {plain}:
                text = f"The neurons of {'+'.join(pool)} do not have the gate of a plain"
                result.append(f"{text} neuron of the task.")
    return result


def sudoku_few(count, order, seed, most=0.3, part=50_000):
    """Return random states of a Sudoku with few candidates: `alive`, `recall` and `decide`
    (count, cells, side), as `trained.sudoku_random` gives them.

    Each state has its own share of candidates, from one candidate in the grid to `most`.
    Each size of the share is equally probable: a share from 1% to 2% is as probable as one
    from 10% to 20%. A rule of the removal of candidates has few causes at a time in a state
    with few candidates, and the examples then tell the causes apart. As in
    `trained.sudoku_random`, some states have random clues, and some have a random guess.
    """
    side = order * order
    cells = side * side
    digits = np.arange(side)
    parts = []
    for begin in range(0, count, part):
        size = min(part, count - begin)
        rng = np.random.default_rng([seed, begin, 1])
        least = min(most, 1 / (cells * side))
        share = np.exp(rng.uniform(np.log(least), np.log(most), size=(size, 1, 1)))
        alive = rng.random((size, cells, side)) < share
        recall = np.zeros_like(alive)
        some = np.flatnonzero(rng.random(size) < 0.1)
        digit = rng.integers(side, size=(len(some), cells))
        given = rng.random((len(some), cells)) < 0.3
        recall[some] = (digits == digit[:, :, None]) & given[:, :, None]
        decide = np.zeros_like(alive)
        some = np.flatnonzero(rng.random(size) < 0.3)
        decide[some, rng.integers(cells, size=len(some)), rng.integers(side, size=len(some))] = True
        parts.append({"alive": alive, "recall": recall, "decide": decide})
    return trained.joined(*parts)


def sat_few(count, variables, clauses, seed, most=0.3):
    """Return random states of SAT with few causes: the arguments of `trained.sat_roles`, as
    `trained.sat_random` gives them.

    Each state has its own share of variables with no value and its own share of clauses with
    no alive literal, from one of them to `most`. Each size of a share is equally probable, as
    in `sudoku_few`. A variable with a value has one false literal, and its other literal is
    alive or false at random. Thus a state often has one clause with no alive literal, or two
    variables with no value: the examples then tell the causes apart. The other parts of a
    state are those of `trained.sat_random`.
    """
    states = dict(trained.sat_random(count, variables, clauses, seed))
    rng = np.random.default_rng([seed, 1])

    def share(number):
        # With 3 of them or fewer, the share of one of them is above `most`.
        least = min(most, 1 / number)
        return np.exp(rng.uniform(np.log(least), np.log(most), size=(count, 1)))

    free = rng.random((count, variables)) < share(variables)
    false = rng.integers(2, size=(count, variables))
    other = rng.random((count, variables)) < 0.5
    pairs = np.stack([(false != 0) & other, (false != 1) & other], axis=2)
    states["alive"] = (pairs | free[:, :, None]).reshape(count, 2 * variables)
    none = rng.random((count, clauses)) < share(clauses)
    one = rng.random((count, clauses)) < rng.random((count, 1))
    states["tight"] = np.where(none, 2, one.astype(np.int64))
    return states


def _error(reader, total, goal):
    """Return the error of each sum of a block with a target (see `_errors`)."""
    import torch

    if reader.linear:
        return total - goal
    return torch.where(goal > 0, total - goal, torch.relu(total))


def _base(layout, tables, given, targets):
    """Set the weights that a block with a target has from given groups, and its threshold:
    the weights with the least squared error on the examples in which the target of the neuron
    is above 0. For a block with `linear`, each example counts.

    Thus a neuron with a target has its target where the target is above 0, as far as its
    given sources allow. Where the target is 0, its sum can be too large: the detectors of
    `build` then take it down. A sum of 0 or less is right there, so a detector can fire in
    each such example."""
    import torch

    for block in layout.blocks:
        if block.name in layout.inner:
            continue
        table = tables[block.name]
        columns, parts = [], []
        for name, (begin, end) in layout.columns(block).items():
            if name not in layout.made:
                columns += range(begin, end)
                parts.append(given[name].to(torch.float64))
        if block.bias:
            columns.append(table.shape[1] - 1)
            count = len(targets[block.name])
            parts.append(torch.ones((count, 1), dtype=torch.float64, device=table.device))
        if not columns:
            continue
        source, goal = torch.cat(parts, dim=1), targets[block.name].to(torch.float64)
        counts = torch.ones_like(goal) if block.linear else (goal > 0).to(torch.float64)
        # One system of equations for each neuron: (source' diag(counts) source) w = ...
        left = torch.einsum("ef,en,eg->nfg", source, counts, source)
        right = torch.einsum("ef,en->nf", source, counts * goal)
        left += 1e-6 * torch.eye(len(columns), dtype=torch.float64, device=table.device)
        found = torch.linalg.solve(left, right)
        table[:, torch.as_tensor(columns, device=table.device)] = found.to(table.dtype)


def _detect(
    layout, tables, block, given, targets, generator, report=None, part=65_536, sample=131_072
):
    """Make detectors of wrong examples of the neurons of an inner block that have no weight,
    and take the detectors away that the examples do not need. Return the number of detectors
    of the block. See `build`."""
    import torch

    table = tables[block.name]
    device, size = table.device, len(next(iter(given.values())))
    readers = _readers(layout, block)
    taught = {reader.name: reader for _, _, reader, _ in readers}
    # The sum of each neuron with a target in each example.
    sums = {name: [] for name in taught}
    for begin in range(0, size, part):
        values, _, ones = _batch(given, targets, slice(begin, begin + part), torch.float32)
        found = _forward(layout, tables, values, ones)[1]
        for name in taught:
            sums[name].append(found[name])
    sums = {name: torch.cat(parts) for name, parts in sums.items()}
    goals = {name: targets[name].to(torch.float32) for name in taught}

    def far(rows=slice(None), more=None):
        """Return which examples have a sum that is far from its target: a mistake. With
        `more`, the output weights of the new neuron times `more` go on top of the sums."""
        result = None
        for name, reader in taught.items():
            total = sums[name][rows]
            if more is not None:
                total = total + more[:, None] * out[name][None, :]
            here = ~(_error(reader, total, goals[name][rows]).abs() <= FAR).all(dim=1)
            result = here if result is None else result | here
        return result

    def harm(fires, rows=slice(None)):
        """Return which of some examples are right now and wrong with the new neuron."""
        return far(rows, fires[rows]) & ~far(rows)

    source = torch.cat([given[name].to(torch.float32) for name in block.sources], dim=1)
    column = {}
    for _, lines, reader, columns in readers:
        for line, place in zip(lines.tolist(), columns.tolist(), strict=True):
            column.setdefault(line, []).append((reader.name, place))

    def lighter():
        """Take the detectors away that the examples do not need: first the detector that
        fires in the fewest examples. Return their lines."""
        nonlocal out
        used = torch.nonzero(table.any(dim=1)).ravel()
        if not len(used):
            return []
        fired = torch.stack(
            [(source @ table[line, :-1] + table[line, -1] > 0).sum() for line in used]
        )
        free = []
        for line in used[torch.argsort(fired, stable=True)].tolist():
            fires = torch.relu(source @ table[line, :-1] + table[line, -1])
            out = {name: tables[name][:, place] for name, place in column[line]}
            rows = torch.nonzero(fires > 0).ravel()
            if bool(harm(-fires, rows).any()):
                continue
            for name, place in column[line]:
                sums[name] -= fires[:, None] * out[name][None, :]
                tables[name][:, place] = 0
            table[line] = 0
            free.append(line)
        return free

    count, told, wrong, out = 0, -1, far(), {}
    # An example with no detector that the examples allow is no seed a second time.
    fresh = torch.ones(size, dtype=torch.bool, device=device)
    lines = torch.nonzero(~table.any(dim=1)).ravel().tolist()
    while True:
        mistakes = torch.nonzero(wrong & fresh).ravel()
        if len(mistakes) and not lines:
            # No neuron is left.
            lines = lighter()
            if not lines:
                break
        if report is not None and count % 16 == 0 and count != told:
            report({"step": count, "part": "build", "loss": 0.0, "mistakes": int(wrong.sum())})
            told = count
        if not len(mistakes):
            break
        choice = torch.randint(len(mistakes), (1,), device=device, generator=generator)
        example = mistakes[choice[0]]
        first = source[example]
        out = {
            name: -_error(reader, sums[name][example], goals[name][example])
            for name, reader in taught.items()
        }

        def falls(rows, places=slice(None)):
            """Return how much the sum of the new neuron falls in some examples with the
            condition of some sources: the weight -1 for a source that is 0 in the seed, or
            the weight 1 and a higher threshold."""
            values, start = source[rows][:, places], first[places][None, :]
            return torch.where(start > 0, start - values, values)

        def left(rows):
            """Return in how many of some examples the neuron still fires with one more
            condition: one number for each source."""
            total = torch.zeros(len(first), device=device)
            for some in rows.split(part):
                total += ((own[some, None] - falls(some)) > 0).sum(dim=0)
            return total

        def share(good, bad):
            good = torch.as_tensor(good, dtype=torch.float32, device=device)
            return torch.log2((good + 1e-9) / (good + bad + 1e-9))

        # Grow. With no condition the neuron fires in each example: its sum is 1.
        own, kept = torch.ones(size, device=device), []
        while True:
            fires = torch.relu(own)
            harmed = harm(fires)
            if not bool(harmed.any()):
                break
            # The examples in which the neuron fires and does no harm, and those that it
            # makes wrong. The count of the first is from a sample if they are many.
            good = torch.nonzero((fires > 0) & ~harmed).ravel()
            bad = torch.nonzero(harmed).ravel()
            some, factor = good, 1.0
            if len(good) > sample:
                order = torch.randperm(len(good), device=device, generator=generator)
                some, factor = good[order[:sample]], len(good) / sample
            mended, broken = left(some) * factor, left(bad)
            gain = mended * (share(mended, broken) - share(len(good), len(bad)))
            gain[broken >= len(bad)] = -torch.inf
            if kept:
                gain[torch.as_tensor(kept, device=device)] = -torch.inf
            place = int(gain.argmax())
            if gain[place] == -torch.inf:
                break
            kept.append(place)
            own = own - falls(slice(None), [place])[:, 0]
        if bool(harmed.any()):
            fresh[example] = False
            continue
        # Prune: take the condition away without which the neuron fires in the most examples.
        while kept:
            back = falls(slice(None), torch.as_tensor(kept, device=device))
            wider = torch.relu(own[:, None] + back)
            changed = wider != fires[:, None]
            more = (changed & (fires[:, None] <= 0)).sum(dim=0)
            for number in torch.argsort(more, descending=True, stable=True).tolist():
                rows = torch.nonzero(changed[:, number]).ravel()
                if not len(rows) or not bool(harm(wider[:, number], rows).any()):
                    break
            else:
                break
            own = own + back[:, number]
            fires = torch.relu(own)
            kept.pop(number)
        line = lines.pop(0)
        for place in kept:
            table[line, place] = 1.0 if first[place] > 0 else -1.0
        table[line, -1] = 1 - sum(float(first[place]) for place in kept if first[place] > 0)
        for name in taught:
            sums[name] += fires[:, None] * out[name][None, :]
        for name, place in column[line]:
            tables[name][:, place] = out[name]
        count, wrong = count + 1, far()
    lighter()
    return int(table.any(dim=1).sum())


def build(layout, given, targets, seed=0, device=None, report=None):
    """Train a chain with a method that makes one inner neuron after the other from the
    examples that are still wrong. It uses no gradient. Return the tables, as `learn` does,
    and the facts: the number of detectors, the number of wrong examples at the end (the one
    number of `rounds`), and the inner neurons in use of each pool.

    The method is for a chain with one layer of inner neurons: each inner block reads only
    given groups, with a threshold, and only blocks with a target read it. It is a
    `ValueError` for another chain. Gradient descent fails for such a chain when few examples
    need an inner neuron: a neuron that does not fire gets no signal, and the cost of the size
    of a weight is larger than the error of the few examples.

    1. Each weight starts at 0. `_base` sets the threshold of each neuron with a target, and
       its weights from given groups.
    2. Take an example that the tables get wrong: the seed of a new inner neuron. The output
       weights of the neuron are the error of the seed with the other sign: where the neuron
       fires with 1, it takes this error away. With no input weight the neuron fires in each
       example, and it makes many right examples wrong.
    3. Grow. Give the neuron one condition after the other, until it makes no right example
       wrong. A condition is for one source: the weight -1 if the source is 0 in the seed,
       or the weight 1 and a higher threshold if it is above 0. The neuron keeps its sum of 1
       in the seed. Each time, the condition is the one with the largest gain: the number of
       examples in which the neuron still fires and does no harm, times the growth of the
       logarithm of their share among the examples in which the neuron fires (the gain of
       the rule learner FOIL).
    4. Prune. Without a condition, the neuron fires in more examples. As long as there is a
       condition without which no right example is wrong, take one such condition away:
       the one without which the neuron fires in the most examples.
    5. Go on with 2 until no example is wrong or no neuron is left.
    6. Take the neurons away that the examples do not need: without such a neuron, no right
       example is wrong. The neuron that fires in the fewest examples is the first.

    The result has whole numbers: a neuron fires in each example that the examples allow. The
    method needs no target of an inner neuron: it reads the errors of the neurons with a
    target only. It is a method for rules of the form "one cause is enough": the weights that
    stay are the cause, if the examples have a state for each weight that must stay.
    """
    import torch

    for block in layout.blocks:
        if block.name not in layout.inner:
            continue
        readers = [reader.name for _, _, reader, _ in _readers(layout, block)]
        if not block.bias or set(block.sources) & layout.made or set(readers) & layout.inner:
            raise ValueError(f"The block {block.name} is no block for the method `build`.")
    device = trained._device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    given = {name: torch.as_tensor(value, device=device) for name, value in given.items()}
    targets = {name: torch.as_tensor(value, device=device) for name, value in targets.items()}
    tables = {
        block.name: torch.zeros(layout.shape(block), device=device) for block in layout.blocks
    }
    facts = {"detectors": 0}
    with torch.no_grad():
        _base(layout, tables, given, targets)
        for block in layout.blocks:
            if block.name in layout.inner:
                found = _detect(layout, tables, block, given, targets, generator, report)
                facts["detectors"] += found
        # A neuron with no condition fires in each state: it goes to the thresholds.
        _settle(layout, tables)
        facts["rounds"] = [wrong(layout, tables, given, targets, device)]
    wide = {name: table.cpu().numpy().astype(np.int64) for name, table in tables.items()}
    narrow, facts["in_use"] = _narrow(layout, wide)
    return narrow, facts


def teacher(task, size, layout):
    """Return the teacher of a chain for the method `derive`: a function that gives the
    targets of the blocks with a target for made-up outputs of the given groups. It takes a
    dictionary from the name of a given group to a table (states, neurons), and it returns
    the targets as `examples` gives them.

    The teacher is the role function of the task, which gives the targets of each other
    example too. Only a chain of Sudoku whose one given group is `cand` has one: the
    candidates are the whole state of a Sudoku. Another chain is a `ValueError`.

    The role function gives a target for each table of candidates: also for one that is no
    state of a search, and for one with a conflict. The target of `branch` is the guess that
    the rule proposes there. The search takes a guess only in a state with no conflict.
    """
    if task != "sudoku" or layout.given != ("cand",):
        text = f"The chain {layout.chain.name} of {task} has no teacher"
        raise ValueError(f"{text} for made-up states.")
    side = size.order**2

    def ask(given):
        alive = np.asarray(given["cand"]).reshape(-1, side * side, side) > 0
        roles = trained.roles_of(task, {"alive": alive}, trained._sizes(task, size))
        return examples(layout, roles)[1]

    return ask


def _fit(inputs, goal, generator, quiet=False, steps=3000, tries=6, part=32_768):
    """Return whole-number weights (neurons, inputs) for neurons that read `inputs` (examples,
    inputs) and have the targets `goal` (examples, neurons), and the number of wrong examples
    of each neuron. Each neuron learns alone: a sum of its inputs, with no threshold.

    The fit is gradient descent (Adam) on the squared error, as in `trained.learn`. First
    `steps` steps with fractions and a cost for the size of a weight. Then steps with the
    rounded weights in the sums: the gradient goes to the fractions. A half of each batch
    comes from the wrong examples. There is a check after each 250 steps, and each neuron
    keeps the best whole numbers of the checks: the weights of a step are not the best ones
    for each neuron at the same time.

    A neuron is right in an example if its sum is its target, or if its target is 0 and the
    sum is not above 0. The fit ends when each neuron is right in each example, or after
    `tries` times `steps` steps with rounded weights.

    With `quiet`, a neuron may stay silent where its target is above 0, but it must not fire
    where the target is 0: an example with a target of 0 has the weight `QUIET` in the error,
    and an example is wrong only if the sum is above the target. The best weights of a neuron
    then have no wrong example, and the most examples in which the sum is the target. This
    fit has 2 times `steps` steps with rounded weights.
    """
    import torch

    device, size, count = inputs.device, len(inputs), goal.shape[1]
    weights = torch.zeros((count, inputs.shape[1]), device=device, requires_grad=True)
    best = torch.zeros((count, inputs.shape[1]), dtype=torch.int64, device=device)
    score = torch.full((count,), -math.inf, dtype=torch.float64, device=device)
    least = torch.full((count,), size, dtype=torch.int64, device=device)

    def check():
        """Keep the best weights of each neuron. Return the examples that a neuron gets wrong
        which is not ready."""
        whole = weights.detach().round()
        misses = torch.zeros(count, dtype=torch.int64, device=device)
        hits = torch.zeros(count, dtype=torch.int64, device=device)
        marks = []
        for begin in range(0, size, part):
            sums = inputs[begin : begin + part].float() @ whole.T
            aim = goal[begin : begin + part].float()
            bad = torch.where(aim > 0, sums > aim if quiet else sums != aim, sums > 0)
            misses += bad.sum(dim=0)
            hits += ((aim > 0) & (sums == aim)).sum(dim=0)
            marks.append(bad)
        now = torch.where(misses == 0, hits.double(), -misses.double() - 1)
        better = now > score
        best[better], score[better] = whole[better].to(torch.int64), now[better]
        least[better] = misses[better]
        late = misses > 0 if quiet else least > 0
        return torch.nonzero(torch.cat([bad[:, late].any(dim=1) for bad in marks])).ravel()

    with torch.no_grad():
        # The weights of 0 are the first ones that a neuron keeps. With `quiet` they have no
        # wrong example: a neuron with no better weights then stays silent.
        check()
    for whole in (False, True):
        optimizer = torch.optim.Adam([weights], lr=0.02)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
        mistakes = torch.zeros(0, dtype=torch.int64, device=device)
        for step in range((2 if quiet else tries) * steps if whole else steps):
            if step % 250 == 0 and (step or whole):
                with torch.no_grad():
                    mistakes = check()
                if whole and not quiet and not bool((least > 0).any()):
                    break
            index = torch.randint(size, (4096,), device=device, generator=generator)
            if len(mistakes):
                hard = torch.randint(len(mistakes), (2048,), device=device, generator=generator)
                index[:2048] = mistakes[hard]
            used = weights + (weights.round() - weights).detach() if whole else weights
            aim = goal[index].float()
            sums = inputs[index].float() @ used.T
            error = torch.where(aim > 0, sums - aim, torch.relu(sums))
            if quiet:
                error = error * torch.where(aim > 0, 1.0, QUIET**0.5)
            loss = (error**2).sum() / len(index)
            if not whole:
                loss = loss + 1e-4 * weights.abs().sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if not whole:
                schedule.step()
    with torch.no_grad():
        check()
    return best, least


def _always(inputs, goal, part=32_768):
    """Return, for each neuron and each input, the number of examples in which the neuron has
    its target and the input is 1 (neurons, inputs), and the number of examples in which each
    neuron has its target. An input that is 1 in each of them, or in none, is a condition."""
    import torch

    device = inputs.device
    hits = torch.zeros((goal.shape[1], inputs.shape[1]), dtype=torch.float64, device=device)
    total = torch.zeros(goal.shape[1], dtype=torch.float64, device=device)
    for begin in range(0, len(inputs), part):
        aim = goal[begin : begin + part].double()
        hits += aim.T @ inputs[begin : begin + part].double()
        total += aim.sum(dim=0)
    return hits, total


def _conditions(inputs, goal, answer, generator, samples):
    """Return the conditions of each neuron with a target of 0 or 1 (step 1 of `derive`): two
    tables (neurons, inputs), True where the input must be 1 and where it must be 0 for the
    target of the neuron, and which neurons have a target above 0 in an example.

    `answer` gives the targets of states: the teacher. A condition is true in each example
    in which the neuron has its target, and the neuron loses its target in each of its
    `samples` small examples when this one input changes.

    The check changes one input at a time. A small example is not the smallest one: an input
    stays if the neuron loses its target without this input alone. Thus a condition that is
    chance can stay, if each example of the neuron has it. For example: in each example of a
    neuron, a cell before its cell has the same 3 candidates. Without one of them, that cell
    has 2 candidates and gets the guess, so each of the 3 looks needed. `derive` takes a
    condition away that is false in a state of its step 3. A condition for an input of
    another group can make the groups wrong before that: `derive` then fails, and says so.
    This needs few examples of a neuron: with many, no such input is the same in each.
    """
    import torch

    device, neurons, width = inputs.device, goal.shape[1], inputs.shape[1]
    hits, total = _always(inputs, goal)
    live = total > 0
    ones, zeros = (hits == total[:, None]) & live[:, None], (hits == 0) & live[:, None]
    owners = torch.nonzero(live).ravel()
    if not len(owners):
        return ones, zeros, live
    seeds = torch.zeros((len(owners), samples), dtype=torch.int64, device=device)
    for line, neuron in enumerate(owners.tolist()):
        mine = torch.nonzero(goal[:, neuron]).ravel()
        order = torch.randperm(len(mine), device=device, generator=generator)[:samples]
        seeds[line] = mine[order][torch.arange(samples, device=device) % len(order)]
    # A small example: each input that is 1 goes to 0 if the neuron keeps its target. The
    # inputs of an example are tried in a random order.
    small = inputs[seeds.reshape(-1)].clone()
    owner = owners.repeat_interleave(samples)
    place = torch.arange(len(small), device=device)
    order = torch.rand(small.shape, device=device, generator=generator).argsort(dim=1)
    for step in range(width):
        column = order[:, step]
        rows = place[small[place, column] > 0]
        if len(rows):
            states, here = small[rows].clone(), torch.arange(len(rows), device=device)
            states[here, column[rows]] = 0
            keep = answer(states)[here, owner[rows]] > 0
            small[rows[keep], column[rows][keep]] = 0
    line_of = torch.zeros(neurons, dtype=torch.int64, device=device)
    line_of[owners] = torch.arange(len(owners), device=device)
    claimed = ones | zeros
    for number in range(samples):
        rows, columns = torch.nonzero(claimed, as_tuple=True)
        if not len(rows):
            break
        states = small[line_of[rows] * samples + number].clone()
        here = torch.arange(len(states), device=device)
        # A condition for a 1 is wrong if the small example has a 0 there.
        gone = (states[here, columns] > 0) != ones[rows, columns]
        states[here, columns] = 1 - states[here, columns]
        gone |= answer(states)[here, rows] > 0
        claimed[rows[gone], columns[gone]] = False
    return ones & claimed, zeros & claimed, live


def _groups(ones, zeros, live):
    """Return the groups of the neurons with conditions (step 2 of `derive`): a list of lists
    of neurons, or None if two neurons of a group have no conditions against each other."""
    clash = ((ones.double() @ zeros.double().T) > 0).cpu().numpy()
    share = clash | clash.T
    first = list(range(len(share)))

    def root(neuron):
        while first[neuron] != neuron:
            neuron = first[neuron]
        return neuron

    for one, other in zip(*np.nonzero(np.triu(share, 1)), strict=True):
        first[root(int(one))] = root(int(other))
    groups = {}
    for neuron in np.flatnonzero(live.cpu().numpy()).tolist():
        groups.setdefault(root(neuron), []).append(neuron)
    groups = sorted(groups.values())
    if all(share[a, b] for group in groups for a in group for b in group if a != b):
        return groups
    return None


def _alone(group_inputs, width, rng):
    """Return the states with few causes of `derive` (step 3), a table (states, inputs): one
    group alone, 2 states for each number of its inputs that are 1, and two groups alone, a
    state for each two such numbers. Which inputs of a group are 1 is random."""
    states = []
    for mine in group_inputs:
        for many in range(1, len(mine) + 1):
            for _ in range(2):
                state = np.zeros((1, width), dtype=np.int8)
                state[0, rng.choice(mine, size=many, replace=False)] = 1
                states.append(state)
    for place, mine in enumerate(group_inputs):
        for other in group_inputs[place + 1 :]:
            numbers = np.meshgrid(
                np.arange(1, len(mine) + 1), np.arange(1, len(other) + 1), indexing="ij"
            )
            part = np.zeros((numbers[0].size, width), dtype=np.int8)
            for inputs, many in zip((mine, other), numbers, strict=True):
                rank = rng.random((len(part), len(inputs))).argsort(axis=1).argsort(axis=1)
                part[:, inputs] = rank < many.reshape(-1, 1)
            states.append(part)
    return np.concatenate(states)


def _settings(side):
    """Return the settings of the counters and the kinds of `derive` (step 4) for groups with
    `side` inputs, those with the smallest numbers first. A setting is: the sum of the sizes
    of its numbers, the weight and the threshold of the two counters, the two weights of the
    two kinds, and the output of the two kinds for each number of inputs that are 1, from 0
    to `side`. Of the settings with the same outputs, only the one with the smallest numbers
    is there."""
    counts = np.arange(side + 1)
    hinges = [(sign, base) for sign in (1, -1) for base in range(-side, side + 1)]
    found = {}
    for first, second in itertools.combinations(hinges, 2):
        outputs = [np.maximum(sign * counts + base, 0) for sign, base in (first, second)]
        kinds = {}
        for one in range(-KIND_MOST, KIND_MOST + 1):
            for other in range(-KIND_MOST, KIND_MOST + 1):
                value = np.maximum(one * outputs[0] + other * outputs[1], 0)
                if value.max() == 1 and value.min() == 0:
                    key, entry = tuple(value.tolist()), (abs(one) + abs(other), (one, other))
                    kinds[key] = min(entry, kinds.get(key, entry))
        for (kind_a, (cost_a, read_a)), (kind_b, (cost_b, read_b)) in itertools.permutations(
            kinds.items(), 2
        ):
            cost = abs(first[1]) + abs(second[1]) + cost_a + cost_b
            entry = (cost, first, second, read_a, read_b)
            found[kind_a, kind_b] = min(entry, found.get((kind_a, kind_b), entry))
    return sorted((*entry, *kinds) for kinds, entry in found.items())


def _derive_form(layout):
    """Return the blocks of a chain for the method `derive`: the top, the pick blocks, the
    counters and the kinds. A chain with another form is a `ValueError`."""
    taught = [block for block in layout.blocks if block.name not in layout.inner]
    inside = [block for block in layout.blocks if block.name in layout.inner]
    upper = [block for block in inside if taught and set(block.targets) & set(taught[0].sources)]
    lower = [block for block in inside if block not in upper]
    fits = len(taught) == 1 and len(lower) == 2 and len(upper) > 0 and len(layout.given) == 1
    if fits:
        (top,), (counting, reading) = taught, lower
        picks = tuple(name for block in upper for name in block.targets)
        fits = (
            top.bias
            and not any(block.linear for block in layout.blocks)
            and set(top.sources) == {*layout.given, *picks}
            and all(len(block.targets) == 1 for block in upper)
            and all(set(block.sources) <= set(reading.targets) for block in upper)
            and counting.bias
            and counting.sources == layout.given
            and len(counting.targets) == 2
            and reading.sources == counting.targets
            and len(reading.targets) == 2
        )
    if not fits:
        text = f"The chain {layout.chain.name} of {layout.task} has no form for the method"
        raise ValueError(f"{text} `derive`.")
    return top, upper, counting, reading


def derive(layout, given, targets, ask, seed=0, device=None, report=None, steps=3000, samples=2):
    """Train a chain whose rule is "the first group of the best kind gets the target": the
    chain `guess` of Sudoku. Return the tables with the form of the model, and facts.

    The form of the chain: one block with a target (the top) reads the one given group and
    the pick blocks. The pick blocks are inner blocks side by side: each of them reads the
    groups of the kinds, and none reads another pick block. The kinds are an inner block
    that reads the two groups of the counters, and the counters are an inner block with a
    threshold that reads the given group. Each output and each target is 0 or 1. Another
    chain is a `ValueError`.

    The method needs no target of an inner neuron. It reads the given group and the targets
    of the top, and it asks the teacher `ask` (see `teacher`) for the targets of states that
    it makes itself. The steps:

    1. Conditions (`_conditions`). A neuron of the top has a condition for an input if the
       input has the same value, 1 or 0, in each example in which the neuron has its target.
       With few examples, such a value can be chance. Thus the teacher checks each condition.
       The method takes `samples` examples of the neuron and makes each of them small: each
       input that is 1 goes to 0 if the neuron keeps its target. A condition stays only if
       the neuron loses its target in each small example when this one input changes. It
       must be true in the states of step 3 too. The check changes one input at a time: see
       `_conditions` for a condition that is chance and stays.
    2. Groups (`_groups`). Two neurons of the top are in one group if a condition of one of
       them is against a condition of the other: the same input must be 1 for one and 0 for
       the other. The given group alone then tells the two apart, and one inner neuron can
       tell both that their group has the target. Each two neurons of a group must be so:
       if not, the method fails. The inputs of a group are the inputs of the conditions of
       its neurons. In the chain `guess`, a group is the neurons of one cell, and its inputs
       are the candidates of the cell: the method finds the cells from the examples. The
       target of a group is the sum of the targets of its neurons.
    3. States with few causes (`_alone`). The method makes states with one group alone and
       with two groups alone: some inputs of these groups are 1, and each other input is 0.
       The teacher gives their targets, and they join the examples. The examples of a
       training do not say for each two groups which of them comes first: these states do.
       The groups must still hold with the conditions that are true in these states, and no
       neuron may get its first target there: if not, the method fails.
    4. The counters and the kinds (`_settings`). Here the method learns no weight of its
       own for each neuron: it tries a small set of settings. This is an assumption about
       the rule: each group has two counters and two kinds, with the same weights in each
       group. A counter reads each input of its group with the same weight, 1 or -1, and has
       a threshold: its output depends on the number of inputs that are 1 only. A kind reads
       the two counters of its group with weights from -`KIND_MOST` to `KIND_MOST`, and its
       output is 0 or 1. The settings with the smallest numbers come first. A setting can
       work only if the kinds of the groups decide which group has the target, in each
       example: a test with no fit.
    5. The pick blocks, for a setting that passes the test (`_fit`). The neurons of the
       first pick block learn the targets of the groups. A neuron may stay silent where its
       target is 1, but it must not fire where it is 0. What a block leaves is the target of
       the next block, and the last block must give its targets exactly. This is the order
       of the fits only: in the model, no pick block reads another one. The first setting
       with which no target is left is the result.
    6. The top. A neuron fires if the pick neurons of its group give 1 and each of its
       conditions holds: weights of 1 and -1 and a threshold, with no fit.

    The steps 1, 2 and 6 use no gradient, as `build`. The inner neurons of a group have the
    same place in each of their groups: the method puts them there.

    The facts: `rounds` has the number of wrong examples, among the examples and the states
    of step 3. `groups`, `asked` (the states of which the teacher gave the targets), `made`
    (the states of step 3), `settings` (the settings with a fit) and `setting` (the numbers
    of the result) say more. If a step fails, or if the result gets an example or a state of
    step 3 wrong, each weight is 0 and `failed` says why.
    `report` gets the number of examples with a target that is left after the fits of a
    setting.
    """
    import torch

    layout = layout.narrow()
    top, upper, counting, reading = _derive_form(layout)
    device = trained._device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    rng, source = np.random.default_rng(seed), layout.given[0]

    def binary(values, part=65_536):
        """Return a table of 0 and 1 with small whole numbers. Another value is a
        `ValueError`: the change of the kind of the numbers would hide it."""
        values = np.asarray(values)
        for begin in range(0, len(values), part):
            piece = values[begin : begin + part]
            if not ((piece == 0) | (piece == 1)).all():
                raise ValueError("The method `derive` needs outputs and targets of 0 and 1.")
        return torch.as_tensor(values.astype(np.int8, copy=False), device=device)

    inputs, goal = binary(given[source]), binary(targets[top.name])
    facts = {"groups": 0, "asked": 0, "made": 0, "settings": 0}
    tables = {block.name: np.zeros(layout.shape(block), dtype=np.int64) for block in layout.blocks}

    def answer(states):
        """Return the targets of the top for some states: ask the teacher."""
        states = states.cpu().numpy() if torch.is_tensor(states) else states
        facts["asked"] += len(states)
        return binary(ask({source: states})[top.name])

    def end(failed=None):
        """Return the tables and the facts. Tables with a wrong example are a failure too."""
        for last in (False, True):
            if failed is not None:
                facts["failed"] = failed
                for table in tables.values():
                    table[:] = 0
            missed = wrong(layout, tables, {source: inputs}, {top.name: goal}, device)
            if failed is not None or missed == 0 or last:
                break
            failed = f"The weights get {missed} of the examples and the made states wrong."
        facts["rounds"] = [missed]
        narrow, facts["in_use"] = _narrow(layout, tables)
        return narrow, facts

    def inputs_of(groups):
        """Return the inputs of each group, or None if an input is in two groups or a group
        has no input."""
        either = (ones | zeros).cpu().numpy()
        found = [np.flatnonzero(either[group].any(axis=0)) for group in groups]
        every = np.concatenate(found)
        if len(np.unique(every)) < len(every) or not all(len(mine) for mine in found):
            return None
        return found

    # 1 and 2. The conditions of each neuron of the top, and the groups.
    ones, zeros, live = _conditions(inputs, goal, answer, generator, samples)
    groups = _groups(ones, zeros, live)
    if not groups:
        return end("No groups: no neuron has a target, or two neurons of a group can fire.")
    group_inputs = inputs_of(groups)
    if group_inputs is None:
        return end("An input is in two groups, or a group has no input.")
    names = (*counting.targets, *reading.targets, *(block.targets[0] for block in upper))
    if len(groups) > min(layout.width[name] for name in names):
        return end("There are more groups than places for the inner neurons of a kind.")
    facts["groups"] = count = len(groups)

    # 3. The states with one group alone and with two groups alone join the examples. A
    # condition must be true in them too: this takes away what was chance in the examples.
    states = torch.as_tensor(_alone(group_inputs, inputs.shape[1], rng), device=device)
    facts["made"] = len(states)
    inputs, goal = torch.cat([inputs, states]), torch.cat([goal, answer(states)])
    hits, times = _always(states, goal[-len(states) :])
    if bool((times > 0)[~live].any()):
        return end("A state of step 3 gives a target to a neuron with no target in an example.")
    ones, zeros = ones & (hits == times[:, None]), zeros & (hits == 0)
    # The groups were made with the conditions of step 1: they must hold with those that
    # are left.
    if _groups(ones, zeros, live) != groups:
        return end("The states of step 3 take away a condition that the groups need.")
    group_inputs = inputs_of(groups)
    if group_inputs is None:
        return end("An input is in two groups, or a group has no input.")
    total, part = len(inputs), 32_768
    parts = [slice(begin, begin + part) for begin in range(0, total, part)]
    left = torch.stack(
        [goal[:, torch.as_tensor(group, device=device)].sum(dim=1) for group in groups], dim=1
    )
    if int(left.max()) > 1 or int(left.sum(dim=1).max()) > 1:
        return end("Two neurons of a group, or two groups, have a target in one example.")
    left = left.to(torch.int8)
    label = torch.where(left.any(dim=1), left.argmax(dim=1) + 1, 0)
    number = torch.stack(
        [
            inputs[:, torch.as_tensor(mine, device=device)].sum(dim=1).to(torch.int16)
            for mine in group_inputs
        ],
        dim=1,
    )

    def decide(kinds):
        """Return if the kinds of the groups decide which group has the target, in each
        example. The kinds of an example are a row of numbers with 2 bits for each group."""
        code = torch.as_tensor(np.array(kinds[0]) * 2 + np.array(kinds[1]), device=device)
        words = []
        for begin in range(0, count, 31):
            shifts = 2 * torch.arange(min(31, count - begin), device=device)
            lines = [code[number[piece, begin : begin + 31].long()] << shifts for piece in parts]
            words.append(torch.cat([line.sum(dim=1) for line in lines]))
        _, which = torch.unique(torch.stack(words, dim=1), dim=0, return_inverse=True)
        low = torch.full((int(which.max()) + 1,), count + 1, dtype=torch.int64, device=device)
        high = torch.zeros_like(low)
        low.scatter_reduce_(0, which, label, reduce="amin")
        high.scatter_reduce_(0, which, label, reduce="amax")
        return bool((low == high).all())

    def picks(kinds):
        """Return the weights of the pick blocks for the outputs of the kinds, or None if
        they do not give the targets of the groups, and the number of examples in which a
        target is left."""
        outputs = {}
        for name, kind in zip(reading.targets, kinds, strict=True):
            kind = torch.as_tensor(kind, dtype=torch.int8, device=device)
            outputs[name] = torch.cat([kind[number[piece].long()] for piece in parts])
        rest, found = left, {}
        for block in upper:
            values = [outputs[name] for name in block.sources]
            if block.bias:
                values.append(torch.ones((total, 1), dtype=torch.int8, device=device))
            values = torch.cat(values, dim=1)
            quiet = block is not upper[-1]
            weights, _ = _fit(values, rest, generator, quiet=quiet, steps=steps)
            fires = [torch.relu(values[piece].double() @ weights.double().T) for piece in parts]
            # The check comes before the small numbers: a large output would wrap there.
            pieces = zip(fires, parts, strict=True)
            if any(bool((fire > rest[piece]).any()) for fire, piece in pieces):
                return None, total
            fires = torch.cat([fire.to(torch.int8) for fire in fires])
            rest, found[block.name] = rest - fires, weights.cpu().numpy()
        stay = int(rest.any(dim=1).sum())
        return (found if stay == 0 else None), stay

    # 4 and 5. The first setting of the counters and the kinds with which the pick blocks fit.
    side, chosen, tested = max(len(mine) for mine in group_inputs), None, {}
    for cost, first, second, read_a, read_b, kind_a, kind_b in _settings(side):
        if (kind_a, kind_b) not in tested:
            tested[kind_a, kind_b] = decide((kind_a, kind_b))
        if not tested[kind_a, kind_b]:
            continue
        facts["settings"] += 1
        found, stay = picks((kind_a, kind_b))
        if report is not None:
            fact = {"step": facts["settings"], "part": "derive", "loss": 0.0, "mistakes": stay}
            report(fact)
        if found is not None:
            chosen = [list(first), list(second)], [list(read_a), list(read_b)]
            facts["setting"] = {"cost": cost, "counters": chosen[0], "kinds": chosen[1]}
            break
    if chosen is None:
        return end("No setting of the counters and the kinds fits.")

    # The tables. The neurons of the group g are in the place g of each of their groups.
    line = np.arange(count)
    for (begin, _), (sign, base) in zip(layout.rows(counting).values(), chosen[0], strict=True):
        for place, mine in enumerate(group_inputs):
            tables[counting.name][begin + place, mine] = sign
            tables[counting.name][begin + place, -1] = base
    columns = layout.columns(reading)
    for (begin, _), weights in zip(layout.rows(reading).values(), chosen[1], strict=True):
        for (first, _), weight in zip(columns.values(), weights, strict=True):
            tables[reading.name][begin + line, first + line] = weight
    for block in upper:
        table, columns = tables[block.name], layout.columns(block)
        for place, name in enumerate(block.sources):
            first = columns[name][0]
            table[:count, first : first + count] = found[block.name][:, place * count :][:, :count]
        if block.bias:
            table[:count, -1] = found[block.name][:, -1]
    # 6. The top: the pick neurons of the group, and the conditions of the neuron.
    table, columns = tables[top.name], layout.columns(top)
    need, never = ones.cpu().numpy(), zeros.cpu().numpy()
    first = columns[source][0]
    for place, group in enumerate(groups):
        for neuron in group:
            table[neuron, first + np.flatnonzero(need[neuron])] = 1
            table[neuron, first + np.flatnonzero(never[neuron])] = -1
            for block in upper:
                table[neuron, columns[block.targets[0]][0] + place] = 1
            table[neuron, -1] = -int(need[neuron].sum())
    return end()


def states_of(task, size, searches, random, few, seed):
    """Return the roles of a task in the states of a training: the states of the searches of
    `searches` made-up problems, `random` random states of `trained.py`, and `few` states with
    few causes: those of `sudoku_few` for Sudoku and those of `sat_few` for SAT. The maze has
    no such states: the search is in one cell in each state."""
    states = trained.search_states(task, size, searches, seed)
    if random:
        states = trained.joined(states, trained.random_states(task, size, random, seed + 2))
    if few and task == "sudoku":
        states = trained.joined(states, sudoku_few(few, size.order, seed + 3))
    if few and task == "sat":
        more = sat_few(few, size.variables, size.clauses, seed + 3)
        states = trained.joined(states, more)
    return trained.roles_of(task, states, trained._sizes(task, size))


def examples(layout, roles):
    """Return the examples of a chain: the outputs of the given groups, and the targets of the
    blocks with a target. No role of an inner neuron goes into them."""
    given = {name: roles[name] for name in layout.given}
    targets = {}
    for block in layout.blocks:
        if block.name not in layout.inner:
            parts = [roles[block.value or name] for name in block.targets]
            targets[block.name] = np.concatenate(parts, axis=1)
    return given, targets


def _sums(layout, tables, values, ones, rest=0.0, generator=None):
    """Return the sum of each neuron with a target, for some examples. `values` has the outputs
    of the given groups. With `rest`, each inner neuron rests in an example with this
    probability: its output is 0 there."""
    import torch

    return _forward(layout, tables, values, ones, rest, generator)[1]


def _forward(layout, tables, values, ones, rest=0.0, generator=None):
    """Return the output of each group, the given ones and those of the inner neurons, and the
    sum of each neuron with a target (see `_sums`)."""
    import torch

    values, sums = dict(values), {}
    for block in layout.blocks:
        parts = [values[name] for name in block.sources]
        if block.bias:
            parts.append(ones)
        total = torch.cat(parts, dim=1) @ tables[block.name].T
        if block.name in layout.inner:
            output = torch.relu(total)
            if rest:
                awake = torch.rand(output.shape, device=output.device, generator=generator)
                output = output * (awake >= rest)
            for name, (begin, end) in layout.rows(block).items():
                values[name] = output[:, begin:end]
        else:
            sums[block.name] = total
    return values, sums


def _errors(layout, sums, targets):
    """Return the error of each sum. For a target of 0, only a sum above 0 is an error, as in
    `trained.learn`. A block with `linear` learns a sum with no relu."""
    import torch

    errors = []
    for block in layout.blocks:
        if block.name not in layout.inner:
            total, goal = sums[block.name], targets[block.name]
            if block.linear:
                errors.append(total - goal)
            else:
                errors.append(torch.where(goal > 0, total - goal, torch.relu(total)))
    return torch.cat(errors, dim=1)


def _batch(given, targets, index, kind):
    values = {name: value[index].to(kind) for name, value in given.items()}
    goals = {name: value[index].to(kind) for name, value in targets.items()}
    some = next(iter(values.values()))
    return values, goals, some.new_ones((len(some), 1))


def _mistakes(layout, tables, given, targets, limit, kind, part):
    """Return which examples have a sum with an error above `limit`. An error that is no
    number is a mistake too."""
    import torch

    count = len(next(iter(given.values())))
    if any(len(value) != count for value in (*given.values(), *targets.values())):
        raise ValueError("The tables of the examples do not have the same number of examples.")
    lines = []
    with torch.no_grad():
        used = {name: value.to(kind) for name, value in tables.items()}
        for begin in range(0, count, part):
            piece = slice(begin, begin + part)
            values, goals, ones = _batch(given, targets, piece, kind)
            errors = _errors(layout, _sums(layout, used, values, ones), goals)
            lines.append(~(errors.abs() <= limit).all(dim=1))
    if not lines:
        return torch.zeros(0, dtype=torch.bool, device=next(iter(tables.values())).device)
    return torch.cat(lines)


def _part(tables):
    """Return a number of examples that a check can take at one time."""
    return max(500, 100_000_000 // max(max(table.shape) for table in tables.values()))


def _bound(layout, tables, given):
    """Return a number that no sum of a neuron is above, for these tables and these given
    outputs. The bound of an inner neuron is the bound of its output, which the next blocks
    read: thus the bound goes through the chain."""
    import torch

    high = {name: float(value.max()) if value.numel() else 0.0 for name, value in given.items()}
    most = 0.0
    for block in layout.blocks:
        table = tables[block.name].double().abs()
        parts = [table.new_full((layout.width[name],), high[name]) for name in block.sources]
        if block.bias:
            parts.append(table.new_ones(1))
        sums = table @ torch.cat(parts)
        most = max(most, float(sums.max()) if sums.numel() else 0.0)
        if block.name in layout.inner:
            for name, (begin, end) in layout.rows(block).items():
                high[name] = float(sums[begin:end].max()) if end > begin else 0.0
    return most


def wrong(layout, tables, given, targets, device=None):
    """Return the number of examples that tables of whole numbers get wrong: one or more of
    the neurons with a target do not have their target. The sums are exact: float64 holds each
    whole number below 2**53, and `_bound` checks that no sum of the chain can be so large. A
    table with a weight that is no number is a `ValueError` too."""
    import torch

    device = trained._device(device)
    used = {name: torch.as_tensor(table, device=device) for name, table in tables.items()}
    given = {name: torch.as_tensor(value, device=device) for name, value in given.items()}
    if not all(bool(torch.isfinite(table.double()).all()) for table in used.values()):
        raise ValueError("A weight of the tables is no number.")
    if not _bound(layout, used, given) < 2**52:
        raise ValueError("The numbers are too large for an exact check.")
    targets = {name: torch.as_tensor(value, device=device) for name, value in targets.items()}
    far = _mistakes(layout, used, given, targets, 0.5, torch.float64, _part(tables) // 2)
    return int(far.sum())


def _start(layout, init, device, generator):
    """Return random tables for the training. The weights of a block with a target from a
    given group start at 0."""
    import torch

    tables = {}
    for block in layout.blocks:
        rows, columns = layout.shape(block)
        table = torch.zeros((rows, columns), device=device)
        if block.name in layout.inner:
            noise = torch.randn((rows, columns), device=device, generator=generator)
            table = noise * init / math.sqrt(columns)
        else:
            for name, (begin, end) in layout.columns(block).items():
                if name in layout.made:
                    noise = torch.randn((rows, end - begin), device=device, generator=generator)
                    table[:, begin:end] = noise * init / math.sqrt(end - begin)
        tables[block.name] = table.requires_grad_()
    return tables


def _readers(layout, block):
    """Return each use of a pool of an inner block: the pool, its lines, the block that reads
    it and its columns in the table of that block."""
    result = []
    for pool in layout.pools[block.name]:
        lines = layout.lines_of(block, pool)
        for reader in layout.blocks:
            columns = layout.columns_of(reader, pool)
            if columns is not None:
                result.append((pool, lines, reader, columns))
    return result


def _use(layout, tables, block):
    """Return the sum of the sizes of the output weights of each neuron of an inner block."""
    import torch

    table = tables[block.name]
    use = torch.zeros(len(table), device=table.device)
    for _, lines, reader, columns in _readers(layout, block):
        use[lines] += tables[reader.name][:, columns].abs().sum(dim=0)
    return use


def _clear(layout, tables, block, which):
    """Make each weight of some neurons of an inner block 0: the input weights and the output
    weights."""
    import torch

    table = tables[block.name]
    table[which] = 0
    for _, lines, reader, columns in _readers(layout, block):
        chosen = torch.as_tensor(columns, device=table.device)[which[lines]]
        tables[reader.name][:, chosen] = 0


def _flawed(layout, tables, near=0.1):
    """Return which inner neurons of each inner block have a weight that is not near a whole
    number: an input weight or an output weight."""
    import torch

    flawed = {}
    with torch.no_grad():
        for block in layout.blocks:
            if block.name not in layout.inner:
                continue
            table = tables[block.name]
            off = (table - table.round()).abs().amax(dim=1)
            for _, lines, reader, columns in _readers(layout, block):
                part = tables[reader.name][:, columns]
                lines = torch.as_tensor(lines, device=table.device)
                off[lines] = torch.maximum(off[lines], (part - part.round()).abs().amax(dim=0))
            flawed[block.name] = off > near
    return flawed


def _revive(layout, tables, init, generator, flawed=None):
    """Give each inner neuron with no output weight new random weights, and each neuron of
    `flawed`. Return their number."""
    import torch

    count = 0
    with torch.no_grad():
        for block in layout.blocks:
            if block.name not in layout.inner:
                continue
            table = tables[block.name]
            readers = _readers(layout, block)
            idle = _use(layout, tables, block) < SMALL
            if flawed is not None:
                idle |= flawed[block.name]
            count += int(idle.sum())
            shape = (int(idle.sum()), table.shape[1])
            noise = torch.randn(shape, device=table.device, generator=generator)
            table[idle] = noise * init / math.sqrt(table.shape[1])
            for _, lines, reader, columns in readers:
                chosen = torch.as_tensor(columns, device=table.device)[idle[lines]]
                shape = (len(tables[reader.name]), len(chosen))
                noise = torch.randn(shape, device=table.device, generator=generator)
                tables[reader.name][:, chosen] = noise * 0.01 * init / math.sqrt(len(columns))
    return count


# The largest whole number that the largest input weight of a neuron can be after `_scale`.
MOST = 4


def _unit(table, near=0.2):
    """Return the unit of each neuron of a table of input weights. The unit is the size of the
    largest weight divided by a whole number from 1 to `MOST`: the smallest one with which
    each weight of the neuron is nearer than `near` to a whole number of units. With no such
    number, the unit is the size of the largest weight.

    A neuron like relu(a + b + c - 2) needs it: its largest weight is 2 units."""
    import torch

    largest = table.abs().amax(dim=1)
    unit, found = largest.clone(), torch.zeros_like(largest, dtype=torch.bool)
    for number in range(1, MOST + 1):
        scaled = table * (number / largest.clamp(min=1e-12))[:, None]
        fits = ((scaled - scaled.round()).abs().amax(dim=1) < near) & ~found
        unit = torch.where(fits, largest / number, unit)
        found |= fits
    return unit


def _scale(layout, tables, block):
    """Divide the input weights of each neuron of an inner block by its unit (`_unit`), and
    multiply its output weights by it. No sum of a neuron with a target changes:
    relu(a * u) * v is relu(u) * (a * v) for a positive a.

    No input of a neuron is below 0. Thus a neuron with no input weight above 0 never fires:
    each weight of such a neuron becomes 0.

    A weight below `SMALL` counts as 0 here: the cost of the size of a weight keeps the weights
    of a neuron with no use near 0, and not at 0. Thus a neuron with no input weight above
    `SMALL` gets no unit and loses each weight. This is a choice of the training, and it can
    change a sum: the count of the wrong examples after the rounding shows if it did."""
    import torch

    with torch.no_grad():
        table = tables[block.name]
        small = table.abs().amax(dim=1) <= SMALL
        unit = torch.where(small, torch.ones_like(table[:, 0]), _unit(table))
        table /= unit[:, None]
        for _, lines, reader, columns in _readers(layout, block):
            tables[reader.name][:, columns] *= unit[lines][None, :]
        _clear(layout, tables, block, table.amax(dim=1) <= SMALL)


def _join(layout, tables, block, keys):
    """Make one neuron of the neurons of a pool of an inner block with the same line in
    `keys`: the output weights of the first of them become the sum of the output weights of
    all of them, and the others get output weights of 0. Return which neurons stay."""
    import torch

    table = tables[block.name]
    stay = torch.ones(len(table), dtype=torch.bool, device=table.device)
    same = {}
    for pool, lines, reader, columns in _readers(layout, block):
        lines = torch.as_tensor(lines, device=table.device)
        if pool not in same:
            _, group = torch.unique(keys[lines], dim=0, return_inverse=True)
            first = torch.full((int(group.max()) + 1,), len(lines), device=table.device)
            order = torch.arange(len(lines), device=table.device)
            first.scatter_reduce_(0, group, order, reduce="amin")
            same[pool] = (group, first)
            stay[lines] = False
            stay[lines[first]] = True
        group, first = same[pool]
        columns = torch.as_tensor(columns, device=table.device)
        part = tables[reader.name][:, columns]
        total = torch.zeros((len(part), len(first)), device=table.device)
        total.index_add_(1, group, part)
        part = torch.zeros_like(part)
        part[:, first] = total
        tables[reader.name][:, columns] = part
    return stay


def _join_near(layout, tables, block, near=0.2):
    """Make one neuron of the neurons of a pool of an inner block whose input weights are near
    the same whole numbers. Two such neurons can share one output weight as two halves, and
    the pull to whole numbers would make each half 0. The neurons that leave get weights of 0.
    A neuron with weights of 0 has no output and no gradient: it stays so."""
    import torch

    with torch.no_grad():
        table = tables[block.name]
        whole = table.round()
        fits = (table - whole).abs().amax(dim=1) < near
        # A neuron that is not near whole numbers gets a line of its own.
        own = torch.arange(len(table), device=table.device, dtype=table.dtype)
        own = torch.where(fits, torch.full_like(own, -1), own)
        stay = _join(layout, tables, block, torch.cat([whole, own[:, None]], dim=1))
        table[~stay] = 0


def _units(layout, tables):
    """Before the pull to whole numbers, for each inner block in the order of the rounds:
    give each neuron its unit (`_scale`), and make one neuron of the neurons that are near the
    same whole numbers (`_join_near`). The order is necessary. When neurons of a block become
    one, or when a neuron that never fires loses its weights, the input weights of the blocks
    that read them change, and thus their units.

    Then, against the order of the rounds: each weight of a neuron with no output weight
    becomes 0. Such a neuron changes no sum. Its input weights are output weights of the
    neurons that it reads: with them, a neuron of an earlier round could look in use, or look
    far from whole numbers."""
    import torch

    inside = [block for block in layout.blocks if block.name in layout.inner]
    for block in inside:
        _scale(layout, tables, block)
        _join_near(layout, tables, block)
    with torch.no_grad():
        for block in reversed(inside):
            _clear(layout, tables, block, _use(layout, tables, block) < SMALL)


def _settle(layout, tables):
    """Make whole numbers of the tables of the training. For each inner block, in the order of
    the rounds: round the input weights of each neuron, and make one neuron of the neurons of
    a pool with the same input weights (`_join`). An inner neuron with a threshold weight
    above 0 and no other input weight has the same output in each state: its output weights
    go to the threshold weights of its readers. At the end, round each other weight. Return
    the number of neurons that became one with another neuron."""
    import torch

    joined = 0
    with torch.no_grad():
        for block in layout.blocks:
            if block.name not in layout.inner:
                continue
            table = tables[block.name]
            table.round_()
            joined += int((~_join(layout, tables, block, table)).sum())
            if not block.bias:
                continue
            same = (table[:, :-1] == 0).all(dim=1) & (table[:, -1] > 0)
            for _, lines, reader, columns in _readers(layout, block):
                if reader.bias:
                    lines = torch.as_tensor(lines, device=table.device)
                    columns = torch.as_tensor(columns, device=table.device)[same[lines]]
                    value = table[lines, -1][same[lines]]
                    tables[reader.name][:, -1] += tables[reader.name][:, columns] @ value
                    tables[reader.name][:, columns] = 0
        for table in tables.values():
            table.round_()
    return joined


def _narrow(layout, tables):
    """Put the inner neurons that are in use into the places of the model. `tables` has whole
    numbers. An inner neuron is in use if it can fire, and if it has an output weight to a
    neuron with a target or to an inner neuron in use. It can fire if it has an input weight
    above 0 from a given neuron, from the threshold, or from an inner neuron that can fire: no
    input of a neuron is below 0. A neuron that is not in use changes no sum. Return the
    tables with the form of the model and the number of inner neurons in use of each pool.
    The tables are None if a pool has more neurons in use than places.

    The check of "can fire" reads the signs of the weights only. A neuron with a weight above
    0 and a threshold that no input gets over counts as in use. The number is then too
    large, and a pool can seem too small for weights that fit it: the error is to the safe
    side.
    """
    tables = {name: np.asarray(table) for name, table in tables.items()}
    able, heard = {}, {}
    for block in layout.blocks:
        if block.name in layout.inner:
            table = tables[block.name]
            able[block.name] = table[:, -1] > 0 if block.bias else np.zeros(len(table), bool)
            for name, (begin, end) in layout.columns(block).items():
                part = table[:, begin:end] > 0
                able[block.name] |= part[:, heard.get(name, slice(None))].any(axis=1)
            for name, (begin, end) in layout.rows(block).items():
                heard[name] = able[block.name][begin:end]
    kept, live, in_use = {}, {}, {}
    for block in reversed(layout.blocks):
        table = tables[block.name]
        live[block.name] = np.ones(len(table), dtype=bool)
        if block.name not in layout.inner:
            continue
        fires = able[block.name]
        live[block.name][:] = False
        for pool in layout.pools[block.name]:
            lines = layout.lines_of(block, pool)
            used = np.zeros(len(lines), dtype=bool)
            for reader in layout.blocks:
                columns = layout.columns_of(reader, pool)
                if columns is not None:
                    part = tables[reader.name][live[reader.name]][:, columns]
                    used |= np.abs(part).sum(axis=0) > 0
            used &= fires[lines]
            in_use["+".join(pool)] = int(used.sum())
            order = np.concatenate([np.flatnonzero(used), np.flatnonzero(~used)])
            kept[pool] = order[: layout.places(pool)], used
            live[block.name][lines] = used
    if any(in_use["+".join(pool)] > layout.places(pool) for pool in kept):
        return None, in_use
    narrow, result = layout.narrow(), {}
    for block in layout.blocks:
        old = tables[block.name]
        rows, columns = narrow.shape(block)
        # The old line of each new line and the old column of each new column, or -1.
        line, column = np.arange(rows), np.full(columns, -1)
        for name, (begin, end) in layout.columns(block).items():
            if name not in layout.made:
                column[slice(*narrow.columns(block)[name])] = np.arange(begin, end)
        if block.bias:
            column[-1] = old.shape[1] - 1
        for pool, (order, used) in kept.items():
            if narrow.columns_of(block, pool) is not None:
                here = layout.columns_of(block, pool)[order]
                column[narrow.columns_of(block, pool)] = np.where(used[order], here, -1)
            if pool in layout.pools.get(block.name, ()):
                here = layout.lines_of(block, pool)[order]
                line[narrow.lines_of(block, pool)] = np.where(used[order], here, -1)
        new = old[np.maximum(line, 0)][:, np.maximum(column, 0)]
        new = new * (line >= 0)[:, None] * (column >= 0)[None, :]
        result[block.name] = new.astype(np.int64)
    return result, in_use


def learn(
    layout,
    given,
    targets,
    steps=10_000,
    calm=2_000,
    harden=5_000,
    mend=None,
    cycles=4,
    batch=4096,
    rate=0.01,
    cost=1e-3,
    rest=0.1,
    again=1000,
    check=250,
    init=2.5,
    pull=1.0,
    seed=0,
    device=None,
    report=None,
):
    """Train the blocks of a chain. Return the tables of whole numbers in the form of the model
    (a dictionary from the name of a block to its table), and facts of the training.

    `layout` has the spare neurons of the training. `given` and `targets` come from `examples`.
    The training has these parts (see the module text):

    1. Grow: `steps` steps with the cost `cost` of the size of a weight. In each example, each
       inner neuron rests with the probability `rest`. Each `again` steps, in the first 70% of
       the steps, the inner neurons with no output weight get new random weights.
    2. Calm: `calm` steps with the cost, and no neuron rests.
    3. Harden: `harden` steps with a pull of each weight to the nearest whole number, and no
       cost. The pull grows from a ten-thousandth of `pull`, by the same factor in each
       step: the step after the last one would have `pull`. Then each weight is rounded
       (`_settle`).
    4. If the whole numbers get an example wrong: the inner neurons that had a weight far from
       a whole number before the rounding get new random weights, and the parts 1 to 3 run
       again, the part 1 with `mend` steps: a half of `steps` if `mend` is None. This is a
       cycle. There are `cycles` cycles at most.

    Each `check` steps the training finds its mistakes, and a half of each batch then comes
    from them.

    The tables are None if the inner neurons in use do not fit into the places of the model.
    The facts say how many examples the whole numbers get wrong after each rounding (`rounds`:
    the last number is for the tables of the result, before the neurons go to their places),
    how many inner neurons had the input weights of another neuron of their pool after a
    rounding (`joined`: this counts the spare neurons with no weight too, and not the neurons
    that `_join_near` joined before) and how many are in use in each pool (`in_use`).
    A training that gives a weight that is no number is a `ValueError`.
    """
    import torch

    device = trained._device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    given = {name: torch.as_tensor(value, device=device) for name, value in given.items()}
    targets = {name: torch.as_tensor(value, device=device) for name, value in targets.items()}
    count = len(next(iter(given.values())))
    tables = _start(layout, init, device, generator)
    state = {"step": 0, "mean": 0.0, "mistakes": torch.zeros(0, dtype=torch.int64, device=device)}

    def run(part, number, first, last):
        """Do `number` steps of a part. The rate goes from `first` to `last`."""
        if not number:
            return
        optimizer = torch.optim.Adam(list(tables.values()), lr=first)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, number, eta_min=last)
        for step in range(number):
            if part == "grow" and again and step and step % again == 0 and step <= 0.7 * number:
                _revive(layout, tables, init, generator)
            if state["step"] and state["step"] % check == 0:
                far = _mistakes(layout, tables, given, targets, FAR, torch.float32, _part(tables))
                state["mistakes"] = torch.nonzero(far).ravel()
                if report is not None:
                    fact = {"step": state["step"], "part": part, "loss": round(state["mean"], 4)}
                    report(fact | {"mistakes": len(state["mistakes"])})
            index = torch.randint(count, (batch,), device=device, generator=generator)
            if len(state["mistakes"]):
                size, most = (batch // 2,), len(state["mistakes"])
                hard = torch.randint(most, size, device=device, generator=generator)
                index[: batch // 2] = state["mistakes"][hard]
            values, goals, ones = _batch(given, targets, index, torch.float32)
            resting = rest if part == "grow" else 0.0
            sums = _sums(layout, tables, values, ones, resting, generator)
            error = (_errors(layout, sums, goals) ** 2).sum() / batch
            if part == "harden":
                # The cost of the size of a weight stops: it works against the pull, because
                # it makes the input weights of a neuron large and its output weights small.
                strength = pull * 1e-4 ** (1 - step / number)
                off = sum(((t - t.detach().round()) ** 2).sum() for t in tables.values())
                loss = error + strength * off
            else:
                loss = error + cost * sum(table.abs().sum() for table in tables.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            state["mean"] = 0.98 * state["mean"] + 0.02 * float(error.detach())
            state["step"] += 1

    facts = {"joined": 0, "rounds": []}
    run("grow", steps, rate, rate / 10)
    for cycle in range(cycles + 1):
        run("calm", calm, rate / 3, rate / 30)
        _units(layout, tables)
        run("harden", harden, rate / 3, 0.0)
        if not all(bool(torch.isfinite(table).all()) for table in tables.values()):
            raise ValueError("The training gave a weight that is no number.")
        flawed = _flawed(layout, tables)
        facts["joined"] += _settle(layout, tables)
        with torch.no_grad():
            facts["rounds"].append(wrong(layout, tables, given, targets, device))
        if not facts["rounds"][-1] or cycle == cycles:
            break
        _revive(layout, tables, init, generator, flawed)
        state["mistakes"] = state["mistakes"][:0]
        run("grow", steps // 2 if mend is None else mend, rate / 3, rate / 10)
    facts["loss"] = round(state["mean"], 4)
    wide = {name: table.detach().cpu().numpy().astype(np.int64) for name, table in tables.items()}
    del tables
    narrow, facts["in_use"] = _narrow(layout, wide)
    return narrow, facts


def train(
    size,
    model,
    tasks=trained.TASKS,
    chains=CHAINS,
    searches=2000,
    random=100_000,
    few=100_000,
    spare=4,
    seed=0,
    report=None,
    progress=None,
    **options,
):
    """Train the chains of the tasks for a model with the sizes `size`. `model` is the model of
    `shared.build` for these sizes: the training takes the number of neurons of each group from
    it, and checks that no hand-written part reads an inner neuron (`obstacles`).

    The examples are the states of `states_of`: the states of `searches` made-up problems,
    `random` random states of a task and, for Sudoku and SAT, `few` states with few causes. A
    second set, a fifth as large and with another seed, is the test.

    Return the weights, a dictionary from (task, name of the block) to a table of whole
    numbers, for each block of each chain that the training solved, and the facts of each
    chain: a list of dictionaries. A chain is solved (`exact`) if its inner neurons fit into
    the places of the model and its tables give each training example exactly. A chain trains
    with its method (see `Chain`). `options` goes to `learn`. With no `cost` and no `steps`
    in it, a chain has its own. Of `options`, `build` and `derive` take only `device`.
    `derive` uses no spare neurons: the fact `spare` of its chain is the number of the run.
    A chain whose method says that it failed (the fact `failed`) is not solved.
    `report` is a function that gets each dictionary when it is ready, and `progress` is one
    that gets the state of a training from time to time.
    """
    if searches < 1 or random < 0 or few < 0 or spare < 1:
        raise ValueError("A training needs 1 made-up problem or more, and 1 or more as `spare`.")
    tasks = tuple(tasks)
    for task in tasks:
        for chain in chains.get(task, ()):
            if chain.method not in METHODS:
                text = f"The chain {chain.name} of {task} has the method `{chain.method}`"
                raise ValueError(f"{text}: there is no such method.")
    learned, facts = {}, []
    for task in tasks:
        if not chains.get(task):
            # A task with no chain needs no example: the states of a task need much memory.
            continue
        number = trained.TASKS.index(task)
        for chain in chains.get(task, ()):
            found = obstacles(model, task, chain)
            if found:
                raise ValueError(f"The chain {chain.name} of {task} cannot be inner. {found[0]}")
        roles = states_of(task, size, searches, random, few, seed + 10 * number)
        fresh = states_of(
            task, size, max(1, searches // 5), random // 5, few // 5, seed + 10 * number + 5
        )
        sizes = sizes_of(model, task)
        for chain in chains.get(task, ()):
            start_time = time.monotonic()
            layout = Layout(task, chain, sizes, spare)
            given, targets = examples(layout, roles)
            fact = {"task": task, "chain": chain.name, "inner": list(chain.inner)}
            fact |= {"taught": list(chain.taught), "spare": spare, "method": chain.method}
            if chain.method == "build":
                device = options.get("device")
                tables, more = build(layout, given, targets, seed, device, progress)
            elif chain.method == "derive":
                ask, device = teacher(task, size, layout), options.get("device")
                tables, more = derive(layout, given, targets, ask, seed, device, progress)
            else:
                own = {"cost": chain.cost, "steps": chain.steps} | options
                tables, more = learn(layout, given, targets, seed=seed, report=progress, **own)
                fact |= {"cost": own["cost"], "steps": own["steps"]}
            fact |= {"examples": len(next(iter(given.values()))), **more}
            fact["places"] = {
                "+".join(pool): layout.places(pool)
                for pools in layout.pools.values()
                for pool in pools
            }
            fact["exact"] = False
            if tables is not None:
                narrow, device = layout.narrow(), options.get("device")
                fact["wrong_examples"] = wrong(narrow, tables, given, targets, device)
                given, targets = examples(layout, fresh)
                fact["test_examples"] = len(next(iter(given.values())))
                fact["test_wrong_examples"] = wrong(narrow, tables, given, targets, device)
                tables = narrow.split(tables)
                fact["weights"] = {name: int(np.count_nonzero(t)) for name, t in tables.items()}
                # A method that says that it failed has no solved chain: weights of 0 can
                # be right in each example.
                fact["exact"] = fact["wrong_examples"] == 0 and "failed" not in more
                if fact["exact"]:
                    learned |= {(task, name): table for name, table in tables.items()}
            fact["seconds"] = round(time.monotonic() - start_time, 1)
            facts.append(fact)
            if report is not None:
                report(fact)
    return learned, facts


# ---- The weights file and the script -----------------------------------------------------------


def inner_model(store, base, rows, columns, variables, clauses, order=3):
    """Return the model of `shared.build` for these sizes with learned weights in the place of
    the hand-written ones: the weights of the solved chains of `store`, and, for each other
    block, the weights of `base`, the store of `trained.py`.

    `store` is a store of `trained.save`. `trained.weights_of` checks that `base` has each
    block of each task for these sizes. A chain is in `store` with each of its blocks or with
    none of them: the table of a block that reads inner neurons fits only the places of the
    inner neurons of the same training. A part of a chain, and a block of no chain, are a
    `ValueError`.
    """
    size = shared.Sizes(order, rows, columns, variables, clauses)
    learned = trained.weights_of(base, size)
    for task in trained.TASKS:
        blocks = store.get(trained.key(task, size), {})
        known = set()
        for chain in CHAINS[task]:
            names = {*chain.inner, *chain.taught}
            known |= names
            if names & set(blocks) and not names <= set(blocks):
                raise ValueError(f"The store has only a part of the chain {chain.name} of {task}.")
        if set(blocks) - known:
            name = sorted(set(blocks) - known)[0]
            raise ValueError(f"The store has the block {name} of {task}, which is in no chain.")
        for block, table in blocks.items():
            learned[task, block] = table
    return wire(shared.build(rows, columns, variables, clauses, order), learned, size)


def solved(training, name):
    """Return the names of the blocks of the solved chains of the weights `name` in the facts
    of a training."""
    chains = training["weights"][name]["chains"]
    return {block for fact in chains if fact["exact"] for block in fact["inner"] + fact["taught"]}


def _line(fact):
    """Return the facts of the training of a chain as one line of text."""
    use = ", ".join(
        f"{count} of {fact['places'][pool]} {pool}" for pool, count in fact["in_use"].items()
    )
    start = f"{fact['task']} {fact['chain']}"
    start += f" ({fact['method']}): " if "method" in fact else ": "
    if "wrong_examples" not in fact:
        return f"{start}not solved, more inner neurons than places ({use}), {fact['seconds']} s"
    text = (
        f"{start}{'solved' if fact['exact'] else 'not solved'}, "
        f"{fact['wrong_examples']} of {fact['examples']} examples wrong, "
        f"{fact['test_wrong_examples']} of {fact['test_examples']} test examples wrong, "
        f"inner neurons in use: {use}, {len(fact['rounds']) - 1} repair cycles, "
        f"{fact['seconds']} s"
    )
    # A method that failed can have weights of 0 that are right in each example.
    return text + (f", the method failed: {fact['failed']}" if "failed" in fact else "")


def _show(fact):
    print(_line(fact), flush=True)


def _stored(weights_file, training_file):
    """Return the store of a weights file and the facts of its training, after a check. The
    facts of each model must have the chains of the options of the file, in their order, each
    with the method that the chain has in `CHAINS`. The store must have the blocks of the
    solved chains of the facts, and no other block. The facts of a solved chain must have the
    number of weights of each of its blocks, and each block must have this number. Files that
    do not fit are a `shared.WrongArgument`."""
    training = json.loads(training_file.read_text())
    store = trained.load(weights_file) if weights_file.exists() else {}
    chains = training.get("options", {}).get("chains", {})
    for name, part in training.get("weights", {}).items():
        if [fact["chain"] for fact in part["chains"]] != list(chains.get(name.split("-")[0], [])):
            text = f"The facts of the weights `{name}` do not have the chains of the options of"
            raise shared.WrongArgument(f"{text} the file. Train again with --train.")
        if set(store.get(name, {})) != solved(training, name):
            text = f"The weights `{name}` of the weights file are not the solved chains of the"
            raise shared.WrongArgument(f"{text} file with the facts. Train again with --train.")
        methods = {chain.name: chain.method for chain in CHAINS.get(name.split("-")[0], ())}
        for fact in part["chains"]:
            # A file of facts from before the methods has gradient descent for each chain.
            if fact.get("method", "descent") != methods.get(fact["chain"]):
                text = f"The chain {fact['chain']} of `{name}` has another method in the file"
                text += " with the facts than in the code."
                raise shared.WrongArgument(f"{text} Train again with --train.")
            counts = fact.get("weights", {}) if fact["exact"] else {}
            if fact["exact"] and set(counts) != {*fact["inner"], *fact["taught"]}:
                text = f"The facts of the chain {fact['chain']} of `{name}` do not have the"
                text += " number of weights of each block."
                raise shared.WrongArgument(f"{text} Train again with --train.")
            for block, count in counts.items():
                if np.count_nonzero(store[name][block]) != count:
                    text = f"The block {block} of `{name}` does not have the number of weights"
                    text += " of the file with the facts."
                    raise shared.WrongArgument(f"{text} Train again with --train.")
    if set(store) - set(training.get("weights", {})):
        text = "The weights file has weights that the file with the facts does not have."
        raise shared.WrongArgument(f"{text} Train again with --train.")
    return store, training


def small(seeds=SMALL_SEEDS, report=None, **options):
    """Train each chain of `CHAINS` for a small model, one time with each seed: a Sudoku of 16
    cells, a maze of 3 rows and 4 columns, and formulas with 5 variables (`SMALL_SIZES`).

    Return a store with the weights of the solved chains of the first seed, and a dictionary
    with the numbers of the trainings and the facts of each chain for each seed. `options`
    replaces numbers of `SMALL_TRAINING`, or goes to `learn`. `report` gets the seed and the
    facts of each chain when they are ready.

    A comparison of the methods is a part of the experiment: each chain with the method
    `build` or `derive` trains a second time with gradient descent, on the same examples. The
    facts of these trainings are in `descent` of each seed. Their weights are in no file.
    Gradient descent gets these examples only: `derive` also asks the teacher for the targets
    of states that it makes.
    """
    size = SMALL_SIZES
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    numbers, seeds = SMALL_TRAINING | options, list(seeds)
    others = {
        task: tuple(
            dataclasses.replace(chain, method="descent")
            for chain in CHAINS[task]
            if chain.method != "descent"
        )
        for task in trained.TASKS
    }
    store, runs = {}, []
    for number, seed in enumerate(seeds):
        tell = None if report is None else lambda fact, seed=seed: report(seed, fact)
        learned, facts = train(size, model, seed=seed, report=tell, **numbers)
        _, descent = train(size, model, chains=others, seed=seed, report=tell, **numbers)
        runs.append({"seed": seed, "chains": facts, "descent": descent})
        if number == 0:
            for (task, block), table in learned.items():
                store.setdefault(trained.key(task, size), {})[block] = table
    result = {"options": numbers, "sizes": dataclasses.asdict(size), "seeds": seeds}
    return store, result | {"runs": runs}


def _write(path, save):
    """Write a file in one step: `save` writes a second file, and this file then takes the
    place of the first one. A run that stops in the middle leaves the old file whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    save(part)
    part.replace(path)


def _write_json(path, value):
    _write(path, lambda part: part.write_text(json.dumps(value, indent=2) + "\n"))


def _run(arguments):
    """Do the work of the script with the arguments of `main`. A wrong argument is a
    `shared.WrongArgument`."""
    numbers = {name: getattr(arguments, name) for name in TRAINING}
    if numbers["searches"] < 1 or numbers["spare"] < 1:
        raise shared.WrongArgument("--searches and --spare must be 1 or more.")
    if min(numbers["random"], numbers["few"]) < 0:
        raise shared.WrongArgument("--random and --few must be 0 or more.")
    names = ("weights_file", "training_file", "summary_file", "base_file")
    names += ("small_file", "small_weights_file")
    paths = [(REPO_DIR / getattr(arguments, name)).resolve() for name in names]
    # The script writes a file with `.part` at the end of its name first. With --train, a
    # new file has `.new` at the end of its name until the comparison ends: it is written as
    # `.new.part` first.
    ends = ("", ".part", ".new", ".new.part")
    every = [path.with_name(path.name + end) for path in paths for end in ends]
    if len(set(every)) < len(every):
        text = "Two files of the script have the same name, or one has the name of another"
        raise shared.WrongArgument(f"{text} one with `.part` or `.new` at its end.")
    if arguments.small:
        store, result = small(report=lambda seed, fact: print(f"seed {seed}: {_line(fact)}"))
        _write(REPO_DIR / arguments.small_weights_file, lambda part: trained.save(part, store))
        _write_json(REPO_DIR / arguments.small_file, result)
        return
    chains = {
        task: tuple(c for c in CHAINS[task] if arguments.all_chains or c.name in SCRIPT[task])
        for task in trained.TASKS
    }
    names = {task: [chain.name for chain in chains[task]] for task in trained.TASKS}
    options = numbers | {"chains": names}
    base_file = REPO_DIR / arguments.base_file
    if not base_file.exists():
        text = "There is no weights file of the trained rules. Make it with"
        raise shared.WrongArgument(f"{text} `python -m bdh_sudoku.backtracking.trained`.")
    base = trained.load(base_file)
    files = (REPO_DIR / arguments.weights_file, REPO_DIR / arguments.training_file)
    store, training = {}, {"options": options, "weights": {}}
    if files[0].exists() and not files[1].exists() and not arguments.train:
        text = "There is a weights file and no file with the facts of its training. The script"
        text += " does not write over these weights: give another weights file, or train each"
        raise shared.WrongArgument(f"{text} chain again with --train.")
    if files[1].exists() and not arguments.train:
        store, training = _stored(*files)
        if training.get("options") != options:
            text = "The file with the facts has the chains of a training with other numbers or"
            text += " with other chains. Give these numbers and chains, or train each chain"
            raise shared.WrongArgument(f"{text} again with --train.")
    # With --train, the new weights go to other files first. They replace the files of the
    # script when the comparison ends: a run that does not end leaves the old files.
    written = files
    if arguments.train:
        written = tuple(path.with_name(path.name + ".new") for path in files)
        for stale in written:
            stale.unlink(missing_ok=True)

    def make(rows, columns, variables, clauses, order=3):
        """Return the model for these sizes. Train the chains that the facts do not have."""
        size = shared.Sizes(order, rows, columns, variables, clauses)
        model = shared.build(rows, columns, variables, clauses, order)
        for task in trained.TASKS:
            name = trained.key(task, size)
            if name in training["weights"]:
                continue
            start_time = time.monotonic()
            learned, facts = {}, []
            if chains[task]:
                learned, facts = train(size, model, (task,), chains, report=_show, **numbers)
            if learned:
                store[name] = {block: weights for (_, block), weights in learned.items()}
            seconds = round(time.monotonic() - start_time)
            training["weights"][name] = {"seconds": seconds, "chains": facts}
            # The weights file changes only with new weights, or if there is none yet.
            if learned or not written[0].exists():
                _write(written[0], lambda part: trained.save(part, store))
            _write_json(written[1], training)
        try:
            return inner_model(store, base, rows, columns, variables, clauses, order)
        except ValueError as error:
            raise shared.WrongArgument(str(error)) from error

    # A model with weights that are not exact can run with no end: each run has a limit.
    summary = shared.compare(arguments, make, shared.ROUNDS)
    summary_file = REPO_DIR / arguments.summary_file
    staged = summary_file.with_name(summary_file.name + ".new")
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text(json.dumps(summary, indent=2) + "\n")
    # Each new file is whole now. Only then do they take the places of the old files: a
    # summary that cannot be written leaves the old weights with the old summary. The files
    # change their names one after the other: a run that stops between two of them leaves
    # files of two runs.
    if arguments.train:
        for new, final in zip(written, files, strict=True):
            new.replace(final)
    staged.replace(summary_file)


def main():
    parser = shared.parser(__doc__.split("\n")[0], SUMMARY_FILE)
    parser.add_argument("--weights-file", default=WEIGHTS_FILE)
    parser.add_argument("--training-file", default=TRAINING_FILE)
    help_text = "The weights file of `trained.py`, for the blocks of no solved chain."
    parser.add_argument("--base-file", default=trained.WEIGHTS_FILE, help=help_text)
    help_text = "Train each chain again. The files then have only the chains of this run."
    parser.add_argument("--train", action="store_true", help=help_text)
    help_text = "Train each chain of each task, and not only the chains of `SCRIPT`."
    parser.add_argument("--all-chains", action="store_true", help=help_text)
    help_text = "Only do the experiment with a small model, with its own numbers and seeds."
    parser.add_argument("--small", action="store_true", help=help_text)
    parser.add_argument("--small-file", default=SMALL_FILE)
    parser.add_argument("--small-weights-file", default=SMALL_WEIGHTS_FILE)
    texts = {
        "searches": "The made-up problems of a task whose searches give states",
        "random": "The random states of a task",
        "few": "The states of a Sudoku and of SAT with few causes",
        "spare": "The factor of the spare neurons of an inner block",
        "seed": "The seed of the random numbers of the training",
    }
    for name, value in TRAINING.items():
        help_text = f"{texts[name]} ({value})."
        parser.add_argument(f"--{name}", type=int, default=value, help=help_text)
    parser.set_defaults(sample=SAMPLE)
    arguments = parser.parse_args()
    try:
        _run(arguments)
    except shared.WrongArgument as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
