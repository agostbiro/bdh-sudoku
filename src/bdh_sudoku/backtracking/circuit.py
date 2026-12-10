"""The graph of a model that solves a Sudoku with a backtracking search.

`build` writes all weights by hand. The search is a depth-first search. At each level it removes
candidates with two rules (naked single and hidden single) until nothing changes. Then it does one
of three things. If a cell or a unit has no place for a digit, it goes back one level. If a cell
is open, it guesses a digit and goes down one level. If not, the grid is solved and the model
stops changing.

The model reads the puzzle as a sequence of tokens, one token in each round: the digit of each
cell, 0 for an empty cell. Two embedding tables and an encoder make neuron activity from a token
(see `reading`). A token with a digit makes one `clue` neuron active, and the Hebbian rule writes
it to a synapse. The token of the last cell also makes the `start` neuron active. Its synapse
opens the gate of the bias neuron, and the search starts. Before that, only the bias neuron has an
input and its gate is closed. Thus no neuron has an output of its own while the model reads.

The memory of the search is in the synapses. No neuron keeps itself active. Between two rounds,
the neurons pass only signals: the y of a round is the input of the next round, as from layer to
layer. At each rest of the search, the synapses alone hold the state of the search. A test shows
this: it sets the y of all neurons to 0 at each rest, and the model goes on. It gives the same
answer, with the same number of guesses and of guesses taken back. A candidate is a pair
(cell, digit).

- `clue` writes the clues on the key `bias`, each one in the round that reads its token.
- `elim` and `unelim` write on the key `bias`. The difference of the two synapses of a candidate
  is positive if the candidate is removed now.
- `trail` and `untrail` write on the key of the current level, `depth[k]`. They hold the
  candidates that level k removed. To go back, the model reads this list and cancels each entry.
- `decide` and `undecide` hold the guess that opened each level, also on the key `depth[k]`.
- `rise`, `fall` and `leave` hold the current level, on the key `bias`.

A synapse can only grow. Thus each kind of entry has a twin that cancels it. A reader uses the
difference of the two.

The control is a small set of neurons that fire for one round (`push`, `pop`) and delay lines.
The timing rules are in the comments of `build`. In the comments, "at t" is the round in which a
neuron has its output y. A write at t is in the synapse after the round t + 1, and a gate can read
it from the round t + 2.
"""

import numpy as np

from bdh_sudoku.backtracking.graph import Builder

# The role of each group of neurons, in the order of `build`.
ROLES = {
    "bias": "Gets the constant input 1. An edge from it is a threshold.",
    "start": "The token of the last cell makes it active. Its synapse opens the plain gates.",
    "running": "The bias, one round later.",
    "begin": "Three pulses, one after the other, when the search starts.",
    "clue": "A token with a digit makes the neuron of its cell and its digit active.",
    "recall": "Reads the clues from the synapses, one time.",
    "elim": "Writes that a candidate is removed (key: bias).",
    "unelim": "Cancels entries of `elim` when the search goes back.",
    "trail": "Writes the same as `elim`, on the key of the current level.",
    "untrail": "Cancels entries of `trail` when the search goes back.",
    "cand": "1 if the candidate is alive. It reads `elim` and `unelim`.",
    "naked": "1 if the candidate is the only one of its cell.",
    "hidden_row": "1 if the candidate is the only place of its digit in its row.",
    "hidden_column": "The same for the column.",
    "hidden_box": "The same for the box.",
    "empty_cell": "1 if a cell has no candidate.",
    "no_place": "1 if a unit has no place for a digit.",
    "sound": "1 if there is no conflict.",
    "two_up": "Positive if a cell has 2 or more candidates.",
    "three_up": "Positive if a cell has 3 or more candidates.",
    "pair": "1 if a cell has exactly 2 candidates.",
    "open": "1 if a cell has 2 or more candidates.",
    "pick_pair": "1 for the first cell with exactly 2 candidates.",
    "pick_open": "1 for the first open cell, if no cell has exactly 2 candidates.",
    "branch": "1 for the next guess: the smallest alive digit of the picked cell.",
    "can_branch": "1 if there is a next guess.",
    "activity": "A delay line: 1 if a write or a control pulse fired in the last rounds.",
    "quiet": "1 if the search is at rest.",
    "push": "Pulses that make a guess and go down one level.",
    "pop": "Pulses that take the last guess back and go up one level.",
    "done": "1 if the search is at rest with a full grid and no conflict.",
    "failed": "1 if the search is at rest with a conflict at the level 0: no solution.",
    "rise": "Writes that a guess opened a level (key: bias).",
    "fall": "Writes that the search came back to a level (key: bias).",
    "leave": "Writes that the search left a level (key: bias).",
    "at": "1 for the current level. It reads `rise`, `fall` and `leave`.",
    "depth": "`at`, one round later. The key of the entries of a level.",
    "decide": "Writes the guess that opens a level (key: the new level).",
    "undecide": "Reads and cancels the guess of a level when the search goes back.",
    "answer": "1 for the digit of each cell, only when `done` is 1.",
}

# A weight that is larger than each sum of other inputs. It makes a strong inhibition.
BIG = 1000

# The number of rounds for which the model looks back for a write. See `quiet` in `build`.
WINDOW = 5


def units(order):
    """Return the cells of each unit (3 * side, side): the rows, the columns, then the boxes."""
    side = order * order
    cells = np.arange(side * side).reshape(side, side)
    boxes = cells.reshape(order, order, order, order).swapaxes(1, 2).reshape(side, side)
    return np.concatenate([cells, cells.T, boxes])


def reading(g, clue, start):
    """Give the builder `g` the weights that read the puzzle.

    The vector of a token has 3 * side + 1 numbers:

    - one for each digit from 1 to side. `digit_emb` puts a 1 at the digit of the token. The
      digit 0 (an empty cell) has the vector 0.
    - one for each row and one for each column. `cell_emb` puts a 1 at the row and a 1 at the
      column of the cell.
    - one that `cell_emb` makes 1 for each cell. A negative weight from it is a threshold.

    The encoder gives a `clue` neuron the weight 1 from its digit, from its row and from its
    column, and the weight -2 from the last number. With the ReLU, the neuron is 1 only for the
    token of its cell with its digit. In the same way, `start` is 1 only for the token of the
    last cell.
    """
    side = clue.shape[1]
    rows, columns = np.divmod(np.arange(side * side), side)
    digit_place = np.arange(side)
    row_place = side + np.arange(side)
    column_place = 2 * side + np.arange(side)
    one_place = 3 * side
    digit_emb = np.zeros((side + 1, 3 * side + 1), dtype=np.int64)
    digit_emb[1 + np.arange(side), digit_place] = 1
    cell_emb = np.zeros((side * side, 3 * side + 1), dtype=np.int64)
    cell_emb[np.arange(side * side), row_place[rows]] = 1
    cell_emb[np.arange(side * side), column_place[columns]] = 1
    cell_emb[:, one_place] = 1
    g.embed(digit_emb, cell_emb)
    g.encode(clue, digit_place[None, :])
    g.encode(clue, row_place[rows][:, None])
    g.encode(clue, column_place[columns][:, None])
    g.encode(clue, one_place, -2)
    g.encode(start, [row_place[-1], column_place[-1]])
    g.encode(start, one_place, -1)


def build(order=3):
    """Return the model for a Sudoku whose boxes have the side `order`."""
    side = order * order
    cells = side * side
    levels = cells + 1
    unit_cells = units(order)
    # member[u, c] is 1 if the cell c is in the unit u.
    member = np.zeros((3 * side, cells), dtype=np.int64)
    member[np.arange(3 * side)[:, None], unit_cells] = 1
    # together[k][c, e] is 1 if the cells c and e are in the same row (k = 0), column or box.
    kinds = member.reshape(3, side, cells)
    together = [kinds[k].T @ kinds[k] for k in range(3)]
    peer = (sum(together) > 0).astype(np.int64) - np.eye(cells, dtype=np.int64)
    same_cell = np.eye(cells, dtype=np.int64)
    same_digit = np.eye(side, dtype=np.int64)
    other_digit = 1 - same_digit

    g = Builder(order)
    bias = g.neurons("bias")
    start = g.neurons("start")

    def plain(name, *shape):
        """Make neurons whose gate is always open. Their y is their x."""
        numbers = g.neurons(name, *shape)
        g.gate(numbers, start)
        return numbers

    # The start neuron is active only in the round that reads the token of the last cell. With
    # the bias as the key, it writes one synapse that stays 1. Its attention value is then 1 in
    # each round. It opens the plain gates. Before that, no neuron has an output of its own.
    g.synapses(start, bias)
    g.gate(bias, start)

    # --- The start of the run ---------------------------------------------------------------
    # `begin[0]` fires for one round, in the first round after the bias has an output. The other
    # `begin` neurons fire one after the other in the next rounds.
    running = plain("running")
    begin = plain("begin", 3)
    g.excite(running, bias)
    g.excite(begin[0], bias)
    g.excite(begin[0], running, -1)
    g.excite(begin[1:], begin[:-1])

    # A clue neuron is active only in the round that reads the token of its cell, if the token
    # has its digit. Each clue becomes a synapse on the bias key. `recall` reads the clues one
    # time, when the level 0 is ready.
    clue = g.neurons("clue", cells, side)
    recall = g.neurons("recall", cells, side)
    reading(g, clue, start)
    g.synapses(clue, bias)
    g.excite(recall, begin[2])
    g.gate(recall, clue)

    # --- The candidates ---------------------------------------------------------------------
    elim = g.neurons("elim", cells, side)
    unelim = g.neurons("unelim", cells, side)
    trail = g.neurons("trail", cells, side)
    untrail = g.neurons("untrail", cells, side)
    cand = g.neurons("cand", cells, side)
    g.synapses(elim, bias)
    g.synapses(unelim, bias)

    # A candidate is alive if no entry removes it. `cand` asks this question in each round.
    g.excite(cand, bias)
    for reader in (cand, elim, trail):
        g.gate(reader, start)
        g.gate(reader, elim, -1)
        g.gate(reader, unelim)

    # The rules. Each one is 1 if its candidate is alive and it is the only one of its group.
    naked = plain("naked", cells, side)
    g.excite_matrix(naked, cand, np.kron(same_cell, same_digit - other_digit))
    hidden = []
    for k, name in enumerate(("hidden_row", "hidden_column", "hidden_box")):
        rule = plain(name, cells, side)
        g.excite_matrix(rule, cand, np.kron(2 * same_cell - together[k], same_digit))
        hidden.append(rule)

    # --- The conflicts ----------------------------------------------------------------------
    empty_cell = plain("empty_cell", cells)
    g.excite(empty_cell, bias)
    g.excite(empty_cell[:, None], cand, -1)
    no_place = plain("no_place", 3 * side, side)
    g.excite(no_place, bias)
    g.excite_matrix(no_place, cand, -np.kron(member, same_digit))
    sound = plain("sound")
    g.excite(sound, bias)
    g.excite(sound, empty_cell, -1)
    g.excite(sound, no_place, -1)

    # --- The choice of the next guess -------------------------------------------------------
    # `two_up` is positive if a cell has 2 or more candidates, `three_up` if it has 3 or more.
    two_up = plain("two_up", cells)
    three_up = plain("three_up", cells)
    for counter, least in ((two_up, 2), (three_up, 3)):
        g.excite(counter[:, None], cand)
        g.excite(counter, bias, 1 - least)
    pair = plain("pair", cells)  # The cell has exactly 2 candidates.
    opened = plain("open", cells)  # The cell has 2 or more candidates.
    g.excite(pair, two_up)
    g.excite(pair, three_up, -side)
    g.excite(opened, two_up)
    g.excite(opened, three_up, -1)
    # The first cell with 2 candidates wins. If there is none, the first open cell wins. A cell
    # with a smaller number inhibits each later cell.
    first = np.eye(cells, dtype=np.int64) - np.tri(cells, k=-1, dtype=np.int64)
    pick_pair = plain("pick_pair", cells)
    pick_open = plain("pick_open", cells)
    g.excite_matrix(pick_pair, pair, first)
    g.excite_matrix(pick_open, opened, first)
    g.excite(pick_open[:, None], pair[None, :], -1)
    # The guess is the smallest alive digit of the cell that won.
    branch = plain("branch", cells, side)
    lowest = np.eye(side, dtype=np.int64) - np.tri(side, k=-1, dtype=np.int64)
    g.excite_matrix(branch, cand, np.kron(same_cell, lowest))
    g.excite(branch, pick_pair[:, None])
    g.excite(branch, pick_open[:, None])
    g.excite(branch, bias, -1)
    can_branch = plain("can_branch")
    g.excite(can_branch, branch)

    # --- The control ------------------------------------------------------------------------
    activity = plain("activity", WINDOW)
    quiet = plain("quiet")
    push = plain("push", 3)
    pop = plain("pop", 4)
    done = plain("done")
    failed = plain("failed")

    # The level of the search is in synapses on the bias key. `rise[k]` writes when a guess opens
    # the level k, `fall[k]` when the search comes back to the level k, and `leave[k]` when the
    # search leaves it. `at[k]` reads the difference. It is 1 for the current level only.
    # `depth[k]` copies `at[k]` one round later. It is the key of the entries of the level k.
    rise = plain("rise", levels)
    fall = plain("fall", levels)
    leave = plain("leave", levels)
    at = g.neurons("at", levels)
    depth = plain("depth", levels)
    g.synapses([rise, fall, leave], bias)
    g.excite(at, bias)
    g.gate(at, rise)
    g.gate(at, fall)
    g.gate(at, leave, -1)
    g.excite(depth, at)
    # `rise[0]` opens the level 0 when the run starts. It does not fire if a level is active
    # already: `begin` fires again if all y become 0 during a run, and the level in the synapses
    # must stay as it is.
    g.excite(rise[0], begin[0])
    g.excite(rise[0], at, -BIG)
    # Push at t: `rise[k + 1]` and `leave[k]` fire at t + 1. `depth[k + 1]` is the key from t + 4.
    g.excite(rise[1:], depth[:-1])
    g.excite(rise[1:], push[0])
    g.excite(rise[1:], bias, -1)
    # Pop at t: `fall[k - 1]` and `leave[k]` fire at t + 2. `depth[k - 1]` is the key from t + 5.
    g.excite(fall[:-1], depth[1:])
    g.excite(fall[:-1], pop[1])
    g.excite(fall[:-1], bias, -1)
    g.excite(leave, depth)
    g.excite(leave, [[push[0]], [pop[1]]])
    g.excite(leave, bias, -1)

    # `activity[j]` is positive at t if a write neuron or a control pulse fired at t - 1 - j.
    g.excite(activity[0], elim)
    g.excite(activity[0], [push[0], pop[0], begin[0]])
    g.excite(activity[1:], activity[:-1])
    # `quiet` is 1 if nothing fired in the last WINDOW rounds. The search is then at rest: the
    # candidates, the conflicts and the guess are final.
    g.excite(quiet, at)
    g.excite(quiet, activity, -1)
    g.excite(quiet, [push[0], pop[0]], -BIG)
    # `begin[0]` starts the delay line one round later. Thus it also holds `quiet` back itself.
    g.excite(quiet, begin[0], -BIG)

    # The three ends of a rest. `push[0]` and `pop[0]` fire for one round. The other `push` and
    # `pop` neurons fire one after the other in the next rounds.
    g.excite(push[0], [quiet, can_branch, sound])
    g.excite(push[0], bias, -2)
    g.excite(push[0], push[0], -BIG)
    g.excite(pop[0], quiet)
    g.excite(pop[0], [sound, depth[0]], -1)
    g.excite(pop[0], pop[0], -BIG)
    g.excite(done, [quiet, sound])
    g.excite(done, [can_branch, bias], -1)
    g.excite(failed, [quiet, depth[0]])
    g.excite(failed, [sound, bias], -1)
    g.excite(push[1:], push[:-1])
    g.excite(pop[1:], pop[:-1])

    # --- The guesses in memory --------------------------------------------------------------
    decide = plain("decide", cells, side)
    undecide = g.neurons("undecide", cells, side)
    g.synapses(decide.reshape(-1, 1), depth)
    g.synapses(undecide.reshape(-1, 1), depth)
    g.synapses(trail.reshape(-1, 1), depth)
    g.synapses(untrail.reshape(-1, 1), depth)
    # Push at t: `decide` fires at t + 3 for the guess. Its entry goes to the new level, which
    # is the key from t + 4. The writers remove the other digits of the cell at t + 4.
    g.excite(decide, branch)
    g.excite(decide, push[2])
    g.excite(decide, bias, -1)
    # Pop at t: `unelim` and `untrail` fire at t + 1 for each entry of the trail of the level.
    # Their y is the number in the trail. Thus one round cancels each entry exactly.
    for eraser in (unelim, untrail):
        g.excite(eraser, pop[0])
        g.gate(eraser, trail)
        g.gate(eraser, untrail, -1)
    # `undecide` fires at t + 3 for the guess of the level. It cancels the guess.
    g.excite(undecide, pop[2])
    g.gate(undecide, decide)
    g.gate(undecide, undecide, -1)

    # --- The writes -------------------------------------------------------------------------
    # `elim` and `trail` have the same inputs. Thus they write the same number, one on the bias
    # key and one on the level key. A cause of a write is:
    # - a rule that puts the digit in a peer cell,
    # - a hidden single that puts a different digit in the same cell,
    # - a clue or a guess of a different digit in the same cell,
    # - a guess that failed for this candidate (`undecide`).
    to_peers = np.kron(peer, same_digit)
    to_cell = np.kron(same_cell, other_digit)
    for writer in (elim, trail):
        g.excite_matrix(writer, naked, to_peers)
        for rule in hidden:
            g.excite_matrix(writer, rule, to_peers + to_cell)
        g.excite_matrix(writer, recall, to_cell)
        g.excite_matrix(writer, decide, to_cell)
        # A write needs an alive candidate. This keeps the x of the writers sparse.
        g.excite(writer, cand, BIG)
        g.excite(writer, bias, -BIG)
        # Pop at t: the old entries leave memory at t + 2 and `cand` is correct again at t + 3.
        # The rules are correct at t + 4. Thus the writers must not use the rules at t + 3 and
        # t + 4. Only the failed guess is written, at t + 4, on the level below (key from t + 5).
        g.excite(writer, pop[2], -BIG)
        g.excite(writer, pop[3], -BIG)
        g.excite(writer, undecide, BIG + 1)

    # --- The answer -------------------------------------------------------------------------
    answer = plain("answer", cells, side)
    g.excite(answer, naked)
    g.excite(answer, done)
    g.excite(answer, bias, -1)

    return g.model(bias)
