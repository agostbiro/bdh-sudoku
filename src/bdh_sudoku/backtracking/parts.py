"""Parts of a circuit that searches with guesses.

A circuit is a graph of neurons whose weights a program writes by hand (see `graph.py`). The
models of this folder solve different tasks, but they search in the same way: they follow rules
until nothing changes, then they make a guess, and they take a guess back if it was wrong. They
build this search from the parts of this module:

- `Circuit` has the two neurons that start a run, neurons with an open gate, facts in the
  synapses and the readers of facts.
- `begin` gives pulses when the search starts.
- `Search` is the control of a depth-first search: the stack of levels, the detector of a rest
  and the three ends of a rest (a guess, a step back, a stop).
- `first_of` gives the weights that keep the first active neuron of a line.
- `read_grid` gives the weights that read an input with one token for each cell of a grid.

A part knows nothing about a task. A task gives its own facts and rules, and it tells `Search`
when to guess, when to go back and when the answer is there.

The memory of a circuit is in the synapses, and a synapse can only grow. Thus each kind of entry
that the search must remove has a twin that cancels it. A reader uses the difference of the two.

In the comments, "at t" is the round in which a neuron has its output y. A write at t is in the
synapse after the round t + 1, and a gate can read it from the round t + 2.
"""

import numpy as np

from bdh_sudoku.backtracking.graph import Builder

# A weight that is larger than each sum of other inputs. It makes a strong inhibition.
BIG = 1000

# The role of each group of neurons that a part makes.
ROLES = {
    "bias": "Gets the constant input 1. An edge from it is a threshold.",
    "start": "A token makes it active, one time. Its synapse opens the plain gates.",
    "running": "The bias, one round later.",
    "begin": "Three pulses, one after the other, when the search starts.",
    "activity": "A delay line: 1 if a write or a control pulse fired in the last rounds.",
    "quiet": "1 if the search is at rest.",
    "push": "Pulses that make a guess and go down one level.",
    "pop": "Pulses that take the last guess back and go up one level.",
    "done": "1 if the search is at rest with an answer.",
    "failed": "1 if the search is at rest at the level 0 with no way to go on: no answer.",
    "rise": "Writes that a guess opened a level (key: bias).",
    "fall": "Writes that the search came back to a level (key: bias).",
    "leave": "Writes that the search left a level (key: bias).",
    "at": "1 for the current level. It reads `rise`, `fall` and `leave`.",
    "depth": "`at`, one round later. The key of the entries of a level.",
}


def first_of(count):
    """Return the weights (count, count) that keep the first active neuron of a line.

    The neuron i of the result gets the weight 1 from the neuron i of the line and the weight -1
    from each neuron before it. If each active neuron of the line has the output 1, the result
    is 1 for the first active neuron and 0 for the others.
    """
    return np.eye(count, dtype=np.int64) - np.tri(count, k=-1, dtype=np.int64)


class Circuit:
    """A builder with the neurons that start a run, and with facts in the synapses.

    `g` is the `Builder`. `bias` is the neuron with the constant input 1. `start` is a neuron
    that a token makes active, one time in a run.
    """

    def __init__(self, vocab, places):
        self.g = Builder(vocab, places)
        self.bias = self.g.neurons("bias")
        self.start = self.g.neurons("start")
        # The start neuron gets its activity from a token. It writes one synapse, which stays 1
        # for the rest of the run. This synapse opens the gate of the bias neuron and the plain
        # gates. Before that, each gate is closed and no neuron has an output of its own.
        self.g.synapses(self.start, self.bias)
        self.g.gate(self.bias, self.start)

    def plain(self, name, *shape):
        """Make neurons whose gate is always open after the start. Their y is their x."""
        numbers = self.g.neurons(name, *shape)
        self.g.gate(numbers, self.start)
        return numbers

    def remember(self, writers, keys=None):
        """Let the Hebbian rule store each output of `writers`. This makes a fact.

        The synapse of a fact has the writer as its value neuron. The key neuron is the bias
        neuron, which is always active, or one of `keys`. A fact on another key can only be read
        while this key is active.
        """
        self.g.synapses(writers, self.bias if keys is None else keys)

    def open_if(self, readers, facts, cancels=None):
        """Open the gate of each reader if its fact is in the synapses.

        `facts` are the writers of the facts. `cancels` are writers of a second entry that
        cancels a fact: the gate reads the difference of the two.
        """
        self.g.gate(readers, facts)
        if cancels is not None:
            self.g.gate(readers, cancels, -1)

    def open_unless(self, readers, facts, cancels=None):
        """Open the gate of each reader if its fact is not in the synapses (see `open_if`)."""
        self.g.gate(readers, self.start)
        self.g.gate(readers, facts, -1)
        if cancels is not None:
            self.g.gate(readers, cancels)

    def all_of(self, target, yes, no=()):
        """Give `target` the input 1 if each neuron of `yes` is 1 and each neuron of `no` is 0.

        The neurons of `yes` must have the output 0 or 1. With no neuron in `yes`, the bias
        neuron gives the input 1.
        """
        if len(yes):
            self.g.excite(target, list(yes))
        if len(no):
            self.g.excite(target, list(no), -1)
        if len(yes) != 1:
            self.g.excite(target, self.bias, 1 - len(yes))

    def model(self):
        """Return the finished model."""
        return self.g.model(self.bias)


def begin(circuit, count=3, source=None):
    """Return `count` plain neurons that fire one after the other when the search starts.

    The first one fires in the round after the first output of `source`, one time. The source
    must then keep its output 1. With no source, it is the bias neuron: the search starts when
    the start neuron has opened the gates.
    """
    g = circuit.g
    source = circuit.bias if source is None else source
    running = circuit.plain("running")
    pulses = circuit.plain("begin", count)
    g.excite(running, source)
    g.excite(pulses[0], source)
    g.excite(pulses[0], running, -1)
    g.excite(pulses[1:], pulses[:-1])
    return pulses


class Search:
    """The control of a depth-first search.

    The search is at a level. A guess opens the next level, and a step back returns to the
    level before. The level 0 has no guess.

    The current level is in synapses on the key `bias`:

    - `rise[k]` writes that a guess opened the level k.
    - `fall[k]` writes that the search came back to the level k.
    - `leave[k]` writes that the search left the level k.

    `at[k]` reads the difference: it is 1 for the current level. `depth[k]` copies `at[k]` one
    round later. It is the key of the entries of the level k (see `keep`).

    The search is at rest if nothing wrote for `window` rounds. `activity` is a delay line
    that looks back for this number of rounds, and `quiet` is 1 at a rest. The window must be
    longer than the way from a write to the next write that it causes. A rest has three ends.
    The task says when each of them happens (`guess_if`, `back_if`, `done_if`):

    - A guess: `push` gives three pulses, one after the other.
    - A step back: `pop` gives four pulses. At the level 0 there is no way back. Then `failed`
      becomes 1 and the model stops changing.
    - A stop: `done` becomes 1 and the model stops changing.

    The times of a guess, if `push[0]` fires at t:

    - `rise[k + 1]` and `leave[k]` fire at t + 1.
    - `depth[k + 1]` is the active key from t + 4. A neuron that fires at t + 3 or later writes
      its entry on the key of the new level. `push[2]` fires at t + 2: a neuron with an input
      from it fires at t + 3.

    The times of a step back, if `pop[0]` fires at t:

    - `depth[k]` is the active key until t + 4. A reader that `pop[0]` excites reads the entries
      of the level k at t + 1. A reader that `pop[2]` excites reads them at t + 3, and its own
      output at t + 3 is still written on the key of the level k.
    - `fall[k - 1]` and `leave[k]` fire at t + 2. `depth[k - 1]` is the active key from t + 5.
    """

    def __init__(self, circuit, levels, begin, window):
        g, bias, plain = circuit.g, circuit.bias, circuit.plain
        self.circuit = circuit
        self.activity = activity = plain("activity", window)
        self.quiet = quiet = plain("quiet")
        self.push = push = plain("push", 3)
        self.pop = pop = plain("pop", 4)
        self.done = plain("done")
        self.failed = plain("failed")
        self.rise = rise = plain("rise", levels)
        self.fall = fall = plain("fall", levels)
        self.leave = leave = plain("leave", levels)
        self.at = at = g.neurons("at", levels)
        self.depth = depth = plain("depth", levels)

        # --- The stack of levels ---
        g.synapses([rise, fall, leave], bias)
        g.excite(at, bias)
        g.gate(at, rise)
        g.gate(at, fall)
        g.gate(at, leave, -1)
        g.excite(depth, at)
        # `rise[0]` opens the level 0 when the search starts. It does not fire if a level is
        # active already: `begin` fires again if all y become 0 during a run, and the level in
        # the synapses must stay as it is.
        g.excite(rise[0], begin[0])
        g.excite(rise[0], at, -BIG)
        # Push at t: `rise[k + 1]` and `leave[k]` fire at t + 1.
        g.excite(rise[1:], depth[:-1])
        g.excite(rise[1:], push[0])
        g.excite(rise[1:], bias, -1)
        # Pop at t: `fall[k - 1]` and `leave[k]` fire at t + 2.
        g.excite(fall[:-1], depth[1:])
        g.excite(fall[:-1], pop[1])
        g.excite(fall[:-1], bias, -1)
        g.excite(leave, depth)
        g.excite(leave, [[push[0]], [pop[1]]])
        g.excite(leave, bias, -1)

        # --- The rest ---
        # `activity[j]` is positive at t if a write neuron or a control pulse fired at
        # t - 1 - j. `writes` adds the write neurons of the task.
        g.excite(activity[0], [push[0], pop[0], begin[0]])
        g.excite(activity[1:], activity[:-1])
        # `quiet` is 1 if nothing fired in the last rounds. It needs a level: it is silent
        # before the search starts.
        g.excite(quiet, at)
        g.excite(quiet, activity, -1)
        g.excite(quiet, [push[0], pop[0]], -BIG)
        # `begin[0]` starts the delay line one round later. Thus it also holds `quiet` back
        # itself.
        g.excite(quiet, begin[0], -BIG)

        # --- The pulses ---
        # `push[0]` and `pop[0]` fire for one round: each one inhibits itself. The other
        # `push` and `pop` neurons fire one after the other in the next rounds.
        g.excite(push[0], push[0], -BIG)
        g.excite(pop[0], pop[0], -BIG)
        g.excite(push[1:], push[:-1])
        g.excite(pop[1:], pop[:-1])

    def writes(self, neurons):
        """Count each output of these neurons as activity: there is no rest while they fire."""
        self.circuit.g.excite(self.activity[0], neurons)

    def guess_if(self, yes=(), no=()):
        """Make a guess at a rest if each neuron of `yes` is 1 and each neuron of `no` is 0."""
        self.circuit.all_of(self.push[0], [self.quiet, *yes], no)

    def back_if(self, yes=(), no=()):
        """Go back one level at a rest with these conditions. At the level 0, fail."""
        self.circuit.all_of(self.pop[0], [self.quiet, *yes], [*no, self.depth[0]])
        self.circuit.all_of(self.failed, [self.quiet, self.depth[0], *yes], no)

    def done_if(self, yes=(), no=()):
        """Stop with an answer at a rest with these conditions."""
        self.circuit.all_of(self.done, [self.quiet, *yes], no)

    def keep(self, writers):
        """Let the Hebbian rule store each output of `writers` on the key of the current level.

        This makes an entry of the level. A reader gets it only while the search is at this
        level.
        """
        self.circuit.g.synapses(np.asarray(writers).reshape(-1, 1), self.depth)


def read_grid(circuit, facts, rows, columns):
    """Give the circuit the weights that read one token for each cell of a grid.

    `facts` has the neurons (cells, kinds). The token k + 1 of the cell c makes the neuron
    `facts[c, k]` active. The token 0 makes no neuron active. The token of the last cell also
    makes the start neuron active.

    The vector of a token has kinds + rows + columns + 1 numbers:

    - one for each kind of token from 1 to `kinds`. `token_emb` puts a 1 at the kind of the
      token. The token 0 has the vector 0.
    - one for each row and one for each column. `place_emb` puts a 1 at the row and a 1 at the
      column of the cell.
    - one that `place_emb` makes 1 for each cell. A negative weight from it is a threshold.

    The encoder gives a neuron of `facts` the weight 1 from its kind, from its row and from its
    column, and the weight -2 from the last number. With the ReLU, the neuron is 1 only for the
    token of its cell with its kind. In the same way, the start neuron is 1 only for the token
    of the last cell.
    """
    g = circuit.g
    cells, kinds = facts.shape
    if cells != rows * columns:
        raise ValueError("The facts need one line for each cell of the grid.")
    row, column = np.divmod(np.arange(cells), columns)
    kind_place = np.arange(kinds)
    row_place = kinds + np.arange(rows)
    column_place = kinds + rows + np.arange(columns)
    one_place = kinds + rows + columns
    token_emb = np.zeros((kinds + 1, one_place + 1), dtype=np.int64)
    token_emb[1 + np.arange(kinds), kind_place] = 1
    place_emb = np.zeros((cells, one_place + 1), dtype=np.int64)
    place_emb[np.arange(cells), row_place[row]] = 1
    place_emb[np.arange(cells), column_place[column]] = 1
    place_emb[:, one_place] = 1
    g.embed(token_emb, place_emb)
    g.encode(facts, kind_place[None, :])
    g.encode(facts, row_place[row][:, None])
    g.encode(facts, column_place[column][:, None])
    g.encode(facts, one_place, -2)
    g.encode(circuit.start, [row_place[-1], column_place[-1]])
    g.encode(circuit.start, one_place, -1)
