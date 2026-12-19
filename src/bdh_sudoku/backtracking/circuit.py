"""The graph of a model that solves a Sudoku with a backtracking search.

`build` writes all weights by hand. The parts of `parts.py` give the start of the run, the
facts in the synapses and the control of the search. The rules of Sudoku and the choice of a
guess are in this module, in `rules`. A model that reads the puzzle in another way can use
`rules` too. The search is a depth-first search. At each level it removes
candidates with two rules (naked single and hidden single) until nothing changes. Then it does one
of three things. If a cell or a unit has no place for a digit, it goes back one level. If a cell
is open, it guesses a digit and goes down one level. If not, the grid is solved and the model
stops changing.

The guess is the smallest digit of the first cell with 2 candidates, or of the first open cell
if no cell has 2. With an order of the classes of `choice.py`, `build` gives a second form of
the model: the neurons of `choice.wire` choose the guess, with a rule that reads the four causes
of each candidate. With a score of `scored.py`, the neurons of `scored.wire` choose the guess:
the first candidate of the best class of a learned cost. With a rule of `relayed.py`, the
neurons of `relayed.wire` choose it: the layout of that net comes from the graph of the causes.
With a form of `relayed.py`, the model has the neurons of that net with no score: a training
then gives it weights, and no neuron (`trained.wire`).
The search and its memory are the same, but for the rounds that the search waits for a rest.

The model reads the puzzle as a sequence of tokens, one token in each round: the digit of each
cell, 0 for an empty cell. Two embedding tables and an encoder make neuron activity from a token
(see `parts.read_grid`). A token with a digit makes one `clue` neuron active, and the Hebbian
rule writes it to a synapse. The token of the last cell also makes the `start` neuron active. Its
synapse opens the gate of the bias neuron, and the search starts. Before that, only the bias
neuron has an input and its gate is closed. Thus no neuron has an output of its own while the
model reads.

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
The timing rules are in `parts.Search` and in the comments of `build`. In the comments, "at t"
is the round in which a neuron has its output y. A write at t is in the synapse after the round
t + 1, and a gate can read it from the round t + 2.
"""

import numpy as np

from bdh_sudoku.backtracking import parts
from bdh_sudoku.backtracking.parts import BIG, Circuit

# The role of each group of neurons.
ROLES = parts.ROLES | {
    "start": "The token of the last cell makes it active. Its synapse opens the plain gates.",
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
    "done": "1 if the search is at rest with a full grid and no conflict.",
    "failed": "1 if the search is at rest with a conflict at the level 0: no solution.",
    "decide": "Writes the guess that opens a level (key: the new level).",
    "undecide": "Reads and cancels the guess of a level when the search goes back.",
    "answer": "1 for the digit of each cell, only when `done` is 1.",
}

# The number of rounds for which the model looks back for a write. See `parts.Search`.
WINDOW = 5


def units(order):
    """Return the cells of each unit (3 * side, side): the rows, the columns, then the boxes."""
    side = order * order
    cells = np.arange(side * side).reshape(side, side)
    boxes = cells.reshape(order, order, order, order).swapaxes(1, 2).reshape(side, side)
    return np.concatenate([cells, cells.T, boxes])


def build(order=3, classes=None, score=None, form=None):
    """Return the model for a Sudoku whose boxes have the side `order`. With `classes`, an
    order of the classes of `choice.py`, the model chooses its guess with the four causes of
    a candidate. With `score`, a `scored.Score` or a `relayed.Rule`, it chooses the guess
    with a learned cost of each candidate. With `form`, a `relayed.Form`, it has the neurons
    of the net of `relayed.py` for this form (`rules`)."""
    side = order * order
    cells = side * side
    c = Circuit(side + 1, cells)
    # The start neuron is active only in the round that reads the token of the last cell. Then
    # the bias neuron has an output, and `begin` gives three pulses, one after the other.
    begin = parts.begin(c, 3)
    clue = rules(c, begin, order, classes=classes, score=score, form=form)
    # A clue neuron is active only in the round that reads the token of its cell, if the token
    # has its digit.
    parts.read_grid(c, clue, side, side)
    return c.model()


def rules(c, begin, order=3, search=None, classes=None, score=None, form=None):
    """Give a circuit the rules of Sudoku and the search. Return the `clue` neurons.

    `c` is a `parts.Circuit` or a `parts.Task`, and `begin` has its three pulses of
    `parts.begin`. The caller must make the neuron `clue[cell, digit - 1]` active for one round
    for each clue of the puzzle, before the start neuron of `c` is active. With `search`, the
    task uses this search of a circuit with more than one task, and makes no search of its own.
    With `classes`, an order of the classes of `choice.py`, the neurons of `choice.wire` choose
    the guess, and the circuit has no group `pair`, `open`, `pick_pair` and `pick_open`.
    With `score`, a `scored.Score`, the neurons of `scored.wire` choose it, and the circuit
    has no group `two_up` and `three_up` either. With a `relayed.Rule` as `score`, the neurons
    of `relayed.wire` choose it, and the search waits `relayed.MORE` rounds longer for a rest:
    a search that some tasks share must wait as long (`parts.Search.window`), and a shorter
    one is a `ValueError`. So is a rule whose graph does not have the causes of the Sudoku of
    this order, in the order of the candidates of the model. A circuit has one rule of the
    guess: `classes` and `score` together are a `ValueError`.

    With `form`, a `relayed.Form`, the circuit has the neurons of the net of `relayed.py`
    for this form, and not only those that a score needs. With no score, its weights are
    those of the rule with no weight for the causes of the Sudoku (`relayed.flat`,
    `answers.known_causes`): the guess is the first open candidate. A form with `classes`,
    or with a score that is no `relayed.Rule`, is a `ValueError`.
    """
    if classes is not None and score is not None:
        raise ValueError("A model has an order of the classes or a score, and not both.")
    window, graph_rule = WINDOW, False
    if score is not None or form is not None:
        # `scored` and `relayed` read this module.
        from bdh_sudoku.backtracking import relayed, scored

        graph_rule = score is None or isinstance(score, relayed.Rule)
        if form is not None and (classes is not None or not graph_rule):
            raise ValueError("A form is for a model with the net of `relayed.py`.")
        if graph_rule and search is not None and search.window < WINDOW + relayed.MORE:
            raise ValueError("A rule of `relayed.py` needs a search that waits longer.")
        if graph_rule:
            # The search reads `can_branch` as "a cell has 2 or more candidates": that is
            # an open candidate only with the causes of the Sudoku of this model.
            from bdh_sudoku.backtracking import answers  # `answers` reads this module.

            known = answers.known_causes(order)
            if score is None:
                score = relayed.flat(relayed.Graph(known, (order * order) ** 3))
            # Each cause one time: a graph with a cause two times has more neurons.
            mine = sorted(sorted(cause) for cause in score.graph.found)
            if mine != sorted(sorted(cause) for cause in known):
                raise ValueError("A rule of `relayed.py` needs the causes of this Sudoku.")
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

    g, one, plain = c.g, c.one, c.plain

    # --- The clues --------------------------------------------------------------------------
    # Each clue becomes a synapse on the bias key. `recall` reads the clues one time, when the
    # level 0 is ready.
    clue = g.neurons("clue", cells, side)
    recall = g.neurons("recall", cells, side)
    c.remember(clue)
    g.excite(recall, begin[2])
    c.open_if(recall, clue)

    # --- The candidates ---------------------------------------------------------------------
    elim = g.neurons("elim", cells, side)
    unelim = g.neurons("unelim", cells, side)
    trail = g.neurons("trail", cells, side)
    untrail = g.neurons("untrail", cells, side)
    cand = g.neurons("cand", cells, side)
    c.remember(elim)
    c.remember(unelim)

    # A candidate is alive if no entry removes it. `cand` asks this question in each round.
    g.excite(cand, one)
    for reader in (cand, elim, trail):
        c.open_unless(reader, elim, unelim)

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
    g.excite(empty_cell, one)
    g.excite(empty_cell[:, None], cand, -1)
    no_place = plain("no_place", 3 * side, side)
    g.excite(no_place, one)
    g.excite_matrix(no_place, cand, -np.kron(member, same_digit))
    sound = plain("sound")
    g.excite(sound, one)
    g.excite(sound, empty_cell, -1)
    g.excite(sound, no_place, -1)

    # --- The choice of the next guess -------------------------------------------------------
    if graph_rule:
        branch, can_branch = relayed.wire(c, cand, score, form)
        window += relayed.MORE
    elif score is not None:
        branch, can_branch = scored.wire(c, cand, order, score)
    elif classes is not None:
        from bdh_sudoku.backtracking import choice  # `choice` reads this module.

        branch, can_branch = choice.wire(c, cand, order, classes)
    else:
        # `two_up` is positive if a cell has 2 or more candidates, `three_up` if it has 3 or more.
        two_up = plain("two_up", cells)
        three_up = plain("three_up", cells)
        for counter, least in ((two_up, 2), (three_up, 3)):
            g.excite(counter[:, None], cand)
            g.excite(counter, one, 1 - least)
        pair = plain("pair", cells)  # The cell has exactly 2 candidates.
        opened = plain("open", cells)  # The cell has 2 or more candidates.
        g.excite(pair, two_up)
        g.excite(pair, three_up, -side)
        g.excite(opened, two_up)
        g.excite(opened, three_up, -1)
        # The first cell with 2 candidates wins. If there is none, the first open cell wins. A cell
        # with a smaller number inhibits each later cell.
        pick_pair = plain("pick_pair", cells)
        pick_open = plain("pick_open", cells)
        g.excite_matrix(pick_pair, pair, parts.first_of(cells))
        g.excite_matrix(pick_open, opened, parts.first_of(cells))
        g.excite(pick_open[:, None], pair[None, :], -1)
        # The guess is the smallest alive digit of the cell that won.
        branch = plain("branch", cells, side)
        g.excite_matrix(branch, cand, np.kron(same_cell, parts.first_of(side)))
        g.excite(branch, pick_pair[:, None])
        g.excite(branch, pick_open[:, None])
        g.excite(branch, one, -1)
        can_branch = plain("can_branch")
        g.excite(can_branch, branch)

    # --- The control ------------------------------------------------------------------------
    # `parts.Search` has the stack of levels and the detector of a rest. A write of `elim` is
    # activity: the search is at rest when the rules give no new write. The candidates, the
    # conflicts and the guess are then final. A rest has three ends:
    # - a guess, if the grid has no conflict and a cell is open,
    # - a step back, if the grid has a conflict,
    # - a stop, if the grid has no conflict and no open cell.
    search = parts.search_for(c, levels, begin, window, search)
    search.writes(elim)
    search.guess_if(yes=[can_branch, sound])
    search.back_if(no=[sound])
    search.done_if(yes=[sound], no=[can_branch])
    push, pop = search.push, search.pop

    # --- The guesses in memory --------------------------------------------------------------
    # `decide` and `undecide` hold the guess that opened a level. `trail` and `untrail` hold the
    # candidates that a level removed. All four are entries of a level.
    decide = plain("decide", cells, side)
    undecide = g.neurons("undecide", cells, side)
    for entry in (decide, undecide, trail, untrail):
        search.keep(entry)
    # Push at t: `decide` fires at t + 3 for the guess. Its entry goes to the new level, which
    # is the key from t + 4. The writers remove the other digits of the cell at t + 4.
    g.excite(decide, branch)
    g.excite(decide, push[2])
    g.excite(decide, one, -1)
    # Pop at t: `unelim` and `untrail` fire at t + 1 for each entry of the trail of the level.
    # Their y is the number in the trail. Thus one round cancels each entry exactly.
    for eraser in (unelim, untrail):
        g.excite(eraser, pop[0])
        c.open_if(eraser, trail, untrail)
    # `undecide` fires at t + 3 for the guess of the level. It cancels the guess.
    g.excite(undecide, pop[2])
    c.open_if(undecide, decide, undecide)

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
        g.excite(writer, one, -BIG)
        # Pop at t: the old entries leave memory at t + 2 and `cand` is correct again at t + 3.
        # The rules are correct at t + 4. Thus the writers must not use the rules at t + 3 and
        # t + 4. Only the failed guess is written, at t + 4, on the level below (key from t + 5).
        g.excite(writer, pop[2], -BIG)
        g.excite(writer, pop[3], -BIG)
        g.excite(writer, undecide, BIG + 1)

    # --- The answer -------------------------------------------------------------------------
    answer = plain("answer", cells, side)
    g.excite(answer, naked)
    g.excite(answer, search.done)
    g.excite(answer, one, -1)

    return clue
