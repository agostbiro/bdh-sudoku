"""A model that solves a SAT problem with a backtracking search.

A SAT problem is a formula with variables that are true or false. The formula is a list of
clauses. A clause is a list of literals: a literal is a variable or its opposite ("not"). An
assignment gives each variable a value. It satisfies the formula if each clause has one or more
true literals. The model finds such an assignment, or it finds that there is none.

The search is the search of the model for Sudoku, made of the same parts (`parts.py`):

- A literal is false if a fact in the synapses says so. If not, it is alive.
- The rule: if a clause has exactly one alive literal, this literal must be true. Thus its
  opposite becomes false.
- The conflict: a clause has no alive literal.
- At a rest with no conflict, the search guesses that the first variable with no value is true.
  The guess opens a level of the stack. If a guess leads to a conflict, the search takes it
  back, and the variable becomes false at the level below.
- The search stops if each variable has a value and there is no conflict, or if there is a
  conflict at the level 0: then the formula has no solution.

The input is new. The model reads the formula as a stream of tokens, one token in each round:
BEGIN, then the literals of each clause with a CLOSE token after each clause, then END. A token
has no place: the table `place_emb` has one line, and a stream can have any length. Thus the
model must keep count itself. `clause[j]` is 1 while the model reads the clause j, and a CLOSE
token moves the count to the next clause.

The relation of the rules is also new. In the models for Sudoku and for the maze, the relation
between the cells is in the weights of the graph. Here the weights know nothing about the
formula: where an edge of `gx` goes from a literal to a neuron of a clause, this neuron has the
same edge from each literal. The formula is in the synapses. In the round after a literal
token, the Hebbian rule writes two synapses for the pair of the literal and its clause, one in
each direction:

- (`clause[j]`, `literal_key[l]`): the attention with the alive literals as keys gives each
  clause the number of its alive literals.
- (`seen[l]`, `clause_key[j]`): the attention with the clauses that have one alive literal
  or none as keys gives each literal the number of such clauses that it is in.

The model expects a correct stream: BEGIN first, a CLOSE token after each clause, END last, and
not more clauses than the model has. `tokens_of` and `streams` make such streams.

`dpll` is a normal program with the same search. The tests compare the two: the model makes the
same guesses and takes the same guesses back, in the same order.

As a script, the module compares the model with the program on many random formulas and writes
the counts to `results/sat/summary.json`.
"""

import argparse
import dataclasses
import json
import time

import numpy as np

from bdh_sudoku.backtracking import parts
from bdh_sudoku.backtracking.fast import FastKernel
from bdh_sudoku.backtracking.parts import BIG, Circuit
from bdh_sudoku.paths import REPO_DIR

SUMMARY_FILE = "results/sat/summary.json"

# The seed of the random formulas of the script, and its sets of formulas: the kind, the number
# of variables, the smallest and the largest number of clauses, and the number of formulas.
SEED = 20261210
# A formula of the kind "3 literals" has about 3 to 5.5 clauses for each variable: with fewer
# clauses most formulas have a solution, and with more clauses most have none.
SETS = (
    ("3 literals", 10, 30, 55, 100_000),
    ("3 literals", 20, 60, 110, 50_000),
    ("3 literals", 30, 100, 150, 10_000),
    ("3 literals", 50, 170, 240, 2_000),
    ("mixed", 12, 0, 40, 100_000),
)

# The tokens. The literal l has the token FIRST + l.
BEGIN, CLOSE, END, FIRST = 0, 1, 2, 3

# The number of rounds for which the model looks back for a write. See `parts.Search`. If a
# write of `false` is at the round s, `alive` has the new facts at s + 2, `tight` and `free` at
# s + 3 and `force` at s + 4. A write that follows from them is at s + 5. The delay line holds
# `quiet` at 0 from s + 2 to s + WINDOW + 1, and the next write holds it at 0 from s + 7. Thus
# the window is 5: with a shorter one, `quiet` is 1 at s + 6 and the search guesses too early.
# The conflict needs no longer window: `empty` has the new facts at s + 4 and `sound` at s + 5.
WINDOW = 5

# The largest table of tokens of one call of the kernel, as a number of tokens (see `_groups`).
TABLE_TOKENS = 1 << 26

# The role of each group of neurons.
ROLES = parts.ROLES | {
    "start": "The token END makes it active. Its synapse opens the plain gates.",
    "begin": "A pulse when the search starts.",
    "wake": "The token BEGIN makes it active. Its synapse opens the gates of the reading.",
    "literal": "The token of a literal makes its neuron active.",
    "close": "The token CLOSE makes it active.",
    "awake": "1 in each round with a token after BEGIN.",
    "seen": "The literal of the token of this round, as an output.",
    "clause": "1 for the clause of the token of this round: the count of the clauses.",
    "shut": "1 if the token of this round closes the clause. Writes that the clause is there.",
    "literal_key": "A key. Reading: the literal of the token before. Search: the alive literals.",
    "clause_key": "A key. Reading: the clause of the token before. Search: the tight clauses.",
    "false": "Writes that a literal is false (key: bias).",
    "unfalse": "Cancels entries of `false` when the search goes back.",
    "trail": "Writes the same as `false`, on the key of the current level.",
    "untrail": "Cancels entries of `trail` when the search goes back.",
    "alive": "1 if the literal is not false. It reads `false` and `unfalse`.",
    "tight": "2 if a clause has no alive literal, 1 if it has one, 0 if it has more.",
    "empty": "1 if a clause has no alive literal: a conflict.",
    "sound": "1 if there is no conflict.",
    "free": "1 if a variable has no value: its two literals are alive.",
    "force": "Positive if the literal is the last alive literal of a clause.",
    "pick": "1 for the first variable with no value: the next guess.",
    "can_branch": "1 if there is a next guess.",
    "done": "1 if the search is at rest with a value for each variable and no conflict.",
    "failed": "1 if the search is at rest with a conflict at the level 0: no solution.",
    "decide": "Writes the variable of the guess that opens a level (key: the new level).",
    "undecide": "Reads and cancels the guess of a level when the search goes back.",
    "answer": "1 for each true literal, only when `done` is 1.",
}


def build(variables, clauses):
    """Return the model for formulas with up to `variables` variables and `clauses` clauses."""
    if variables < 1 or clauses < 1 or FIRST + 2 * variables > 256:
        raise ValueError("A model needs from 1 to 126 variables and 1 or more clauses.")
    c = Circuit(FIRST + 2 * variables, 1)
    rules(c, *read_tokens(c, variables, clauses))
    return c.model()


def read_tokens(c, variables, clauses):
    """Give a circuit the reading of a formula from a stream of tokens. Return the neurons
    `seen`, `clause` and `shut` (see `rules`)."""
    literals = 2 * variables
    vocab = FIRST + literals
    g = c.g

    # --- The tokens -------------------------------------------------------------------------
    # The vector of a token has a 1 at the number of the token. The encoder gives each token
    # its own neuron. The token END makes the start neuron active.
    wake = g.neurons("wake")
    literal = g.neurons("literal", literals)
    close = g.neurons("close")
    g.embed(np.eye(vocab, dtype=np.int64), np.zeros((1, vocab), dtype=np.int64))
    g.encode(wake, BEGIN)
    g.encode(close, CLOSE)
    g.encode(c.start, END)
    g.encode(literal, FIRST + np.arange(literals))

    # --- The reading ------------------------------------------------------------------------
    # The synapse of `wake` opens the gates of the neurons of the reading from the round 2 on.
    # The bias neuron has no output before END. Thus a threshold of the reading is the sum of
    # the token neurons: exactly one of them is active in each round with a token.
    c.remember(wake)

    def reader(name, *shape):
        numbers = g.neurons(name, *shape)
        c.open_if(numbers, wake)
        return numbers

    tokens = np.concatenate([literal, [close, c.start]])
    awake = reader("awake")
    g.excite(awake, tokens)
    seen = reader("seen", literals)
    g.excite(seen, literal)
    # `clause[j]` at t: the token of the round t is in the clause j. `shut[j]` at t: the token
    # of the round t is the CLOSE token of the clause j. The clause of a token is the clause of
    # the token before, or the next clause if the token before was a CLOSE token.
    clause = reader("clause", clauses)
    shut = reader("shut", clauses)
    for current in (clause, shut):
        g.excite(current, clause)
        g.excite(current[1:], shut[:-1])
        g.excite(current, shut, -BIG)
        # The clause 0 is the clause of the first token after BEGIN. No neuron has an output
        # in the round before. Thus the clause 0 gets an input from each token, and `awake`
        # takes it away from the round 3 on.
        g.excite(current[0], tokens)
        g.excite(current[0], awake, -1)
    # The token END ends the count.
    g.excite(clause, c.start, -BIG)
    # `shut` needs a CLOSE token too. The sum of the token neurons is its threshold.
    g.excite(shut, close)
    g.excite(shut[:, None], tokens[None, :], -1)
    return seen, clause, shut


def rules(c, seen, clause, shut, search=None):
    """Give a circuit the formula in the synapses, the rule of SAT and the search.

    `c` is a `parts.Circuit` or a `parts.Task`. The caller gives the neurons of the reading and
    makes them active before the start neuron of `c` is active:

    - `seen[l]` has the output 1 for one round for each literal l of the formula, in the order
      of the formula. The literal 2 * v is the variable v, and 2 * v + 1 is its opposite.
    - `clause[j]` has the output 1 in the same round, if the literal is in the clause j.
    - `shut[j]` has the output 1 for one round if the formula has the clause j.

    With `search`, the task uses this search of a circuit with more than one task, and makes
    no search of its own.
    """
    literals, clauses = len(seen), len(clause)
    variables = literals // 2
    levels = variables + 1
    # The literal 2 * v is the variable v, and the literal 2 * v + 1 is its opposite.
    opposite = np.arange(literals) ^ 1
    variable = np.arange(literals) // 2
    g, one, plain = c.g, c.one, c.plain

    # A closed clause is a fact.
    c.remember(shut)

    # The formula in the synapses. In the round after a literal token, `seen[l]` and
    # `clause[j]` are in the input y of the round, and the two key neurons have an x.
    literal_key = g.neurons("literal_key", literals)
    clause_key = g.neurons("clause_key", clauses)
    g.excite(literal_key, seen)
    g.excite(clause_key, clause)
    g.synapses(clause[:, None], literal_key[None, :])
    g.synapses(seen[:, None], clause_key[None, :])

    # --- The start of the search ------------------------------------------------------------
    begin = parts.begin(c, 1)

    # --- The literals -----------------------------------------------------------------------
    false = g.neurons("false", literals)
    unfalse = g.neurons("unfalse", literals)
    trail = g.neurons("trail", literals)
    untrail = g.neurons("untrail", literals)
    alive = g.neurons("alive", literals)
    c.remember(false)
    c.remember(unfalse)
    # A literal is alive if no entry makes it false. `alive` asks this question in each round.
    # The two writers have the same gate: they do not write a literal that is false already.
    g.excite(alive, one)
    for neurons in (alive, false, trail):
        c.open_unless(neurons, false, unfalse)

    # --- The rule ---------------------------------------------------------------------------
    # The alive literals are the keys. The attention gives the value neuron `clause[j]` the
    # number of the alive literals of the clause j. The gate of `tight[j]` is 2 less this
    # number: the fact of `shut[j]` gives the 2, thus a clause that is not in the formula has a
    # closed gate. `tight[j]` is 1 for a clause with one alive literal and 2 for a clause with
    # none. It is silent for a clause with more alive literals.
    #
    # The input of `tight` is the neuron `running`, which is the bias one round later. `alive`
    # has its first output in the same round as `running`. Thus `tight` is silent in the round
    # in which no literal is a key yet: at the start, and after a test set each y to 0.
    g.excite(literal_key, alive)
    tight = g.neurons("tight", clauses)
    g.excite(tight, g.groups["running"])
    g.gate(tight, shut, 2)
    g.gate(tight, clause, -1)
    # The tight clauses are the keys. The attention gives the value neuron `seen[l]` the
    # number of these clauses that have the literal l. `force` reads it for a variable with no
    # value. Such a variable is not in a clause with no alive literal. Thus the clause has one
    # alive literal, and it is the literal l.
    g.excite(clause_key, tight)
    free = plain("free", variables)
    g.excite(free[:, None], alive.reshape(variables, 2))
    g.excite(free, one, -1)
    force = g.neurons("force", literals)
    g.excite(force, free[variable])
    g.gate(force, seen)

    # --- The conflict -----------------------------------------------------------------------
    empty = plain("empty", clauses)
    g.excite(empty, tight)
    g.excite(empty, one, -1)
    sound = plain("sound")
    g.excite(sound, one)
    g.excite(sound, empty, -1)

    # --- The choice of the next guess -------------------------------------------------------
    pick = plain("pick", variables)
    g.excite_matrix(pick, free, parts.first_of(variables))
    can_branch = plain("can_branch")
    g.excite(can_branch, pick)

    # --- The control ------------------------------------------------------------------------
    # A write of `false` is activity: the search is at rest when the rule gives no new write.
    # A rest has three ends:
    # - a guess, if there is no conflict and a variable has no value,
    # - a step back, if there is a conflict,
    # - a stop, if there is no conflict and each variable has a value.
    search = parts.search_for(c, levels, begin, WINDOW, search)
    search.writes(false)
    search.guess_if(yes=[can_branch, sound])
    search.back_if(no=[sound])
    search.done_if(yes=[sound], no=[can_branch])
    push, pop = search.push, search.pop

    # --- The guesses in memory --------------------------------------------------------------
    decide = plain("decide", variables)
    undecide = g.neurons("undecide", variables)
    for entry in (decide, undecide, trail, untrail):
        search.keep(entry)
    # Push at t: `decide` fires at t + 3 for the variable of the guess. Its entry goes to the
    # new level, which is the key from t + 4.
    g.excite(decide, pick)
    g.excite(decide, push[2])
    g.excite(decide, one, -1)
    # Pop at t: `unfalse` and `untrail` fire at t + 1 for each entry of the trail of the level.
    # Their y is the number in the trail. Thus one round cancels each entry exactly.
    for eraser in (unfalse, untrail):
        g.excite(eraser, pop[0])
        c.open_if(eraser, trail, untrail)
    # `undecide` fires at t + 3 for the guess of the level. It cancels the guess.
    g.excite(undecide, pop[2])
    c.open_if(undecide, decide, undecide)

    # --- The writes -------------------------------------------------------------------------
    # `false` and `trail` have the same inputs. Thus they write the same number, one on the
    # bias key and one on the level key. A literal becomes false if:
    # - the rule makes its opposite true (`force`),
    # - a guess makes its variable true: this is for the opposite of the variable (`decide`),
    # - a guess for its variable failed: this is for the variable itself (`undecide`). It
    #   fires at t + 3 after a pop at t, and the write at t + 4 goes to the level below, which
    #   is the key from t + 5.
    for writer in (false, trail):
        g.excite(writer, force[opposite])
        g.excite(writer[1::2], decide)
        g.excite(writer[0::2], undecide)

    # --- The answer -------------------------------------------------------------------------
    # A literal is true if its opposite is false.
    answer = plain("answer", literals)
    g.excite(answer, search.done)
    g.excite(answer, alive[opposite], -1)


def literals_of(formula, variables):
    """Return the clauses of a formula as tuples of literal numbers, after a check.

    A formula is a list of clauses. A clause is a list of whole numbers that are not 0: the
    number k is the variable k, and -k is its opposite. The variables have the numbers from 1
    to `variables`. The literal number of k is 2 * (k - 1), and that of -k is 2 * (k - 1) + 1.
    """
    clauses = []
    for clause in formula:
        numbers = []
        for literal in clause:
            if isinstance(literal, bool) or not isinstance(literal, int | np.integer):
                raise ValueError("A literal must be a whole number.")
            # A small type of numpy cannot hold the opposite of its least number. A number of
            # Python can.
            literal = int(literal)
            if literal == 0 or abs(literal) > variables:
                raise ValueError(f"A literal must be from 1 to {variables}, or from -1 down.")
            numbers.append(2 * (abs(literal) - 1) + (literal < 0))
        clauses.append(tuple(numbers))
    return clauses


def tokens_of(formula, variables):
    """Return the token stream of a formula: BEGIN, each clause with a CLOSE token, END."""
    tokens = [BEGIN]
    for clause in literals_of(formula, variables):
        tokens += [FIRST + number for number in clause]
        tokens.append(CLOSE)
    tokens.append(END)
    return np.array(tokens, dtype=np.uint8)


def dpll(formula, variables, events=None):
    """Return an assignment that satisfies the formula as a list of values, or None.

    This is the search of the model as a normal program. If `events` is a list, the search adds
    each guess to it as ("guess", variable) and each guess that it takes back as
    ("back", variable), in their order. The variables of the events count from 0.

    A literal that is more than one time in a clause counts each time. Thus the rule does not
    see that such a literal is the last one of its clause. The answer is right all the same:
    the search then guesses the variable.
    """
    clauses = literals_of(formula, variables)
    value = [None] * variables
    order = []  # The variables with a value, in the order in which they got it.
    guesses = []  # For each guess: the variable and the length of `order` before it.

    def assign(literal):
        value[literal // 2] = literal % 2 == 0
        order.append(literal // 2)

    def is_false(literal):
        known = value[literal // 2]
        return known is not None and known != (literal % 2 == 0)

    def propagate():
        changed = True
        while changed:
            changed = False
            for clause in clauses:
                alive = [literal for literal in clause if not is_false(literal)]
                if not alive:
                    return False
                if len(alive) == 1 and value[alive[0] // 2] is None:
                    assign(alive[0])
                    changed = True
        return True

    while True:
        if propagate():
            if None not in value:
                return value
            variable = value.index(None)
            guesses.append((variable, len(order)))
            if events is not None:
                events.append(("guess", variable))
            assign(2 * variable)
        else:
            if not guesses:
                return None
            variable, length = guesses.pop()
            for other in order[length:]:
                value[other] = None
            del order[length:]
            if events is not None:
                events.append(("back", variable))
            assign(2 * variable + 1)


@dataclasses.dataclass(frozen=True)
class Answers:
    """The result of the model for some formulas. The arrays have one line for each formula."""

    values: np.ndarray  # (n, variables), True for each variable that the answer makes true.
    complete: np.ndarray  # True if the answer has exactly one true literal for each variable.
    silent: np.ndarray  # True if no answer neuron is active at the end.
    rounds: np.ndarray  # The round in which the model stopped changing, or -1 for none.
    done: np.ndarray  # True if the neuron `done` is active at the end.
    failed: np.ndarray  # True if the neuron `failed` is active at the end.
    guesses: np.ndarray  # The number of guesses.
    backs: np.ndarray  # The number of guesses that the model took back.
    x_active: np.ndarray  # The mean part of the neurons with x > 0 in a round.
    y_active: np.ndarray  # The same for y.
    max_sigma: np.ndarray  # The largest synapse.
    x_peak: np.ndarray  # The largest part of the neurons with x > 0 in one round.
    y_peak: np.ndarray  # The same for y.
    wipes: np.ndarray  # The number of times that the run set each y to 0 (see `solve`).


def sizes(model):
    """Return the numbers of variables and of clauses of a model of `build`."""
    return len(model.groups["free"]), len(model.groups["clause"])


def _lines(model, formulas):
    """Return the token stream of each formula, after a check of the number of clauses."""
    variables, clauses = sizes(model)
    lines = []
    for formula in formulas:
        if len(formula) > clauses:
            raise ValueError(f"A formula must have {clauses} clauses at most.")
        lines.append(tokens_of(formula, variables))
    return lines


def _table(lines):
    """Return some token streams as a table (streams, width) and their lengths."""
    lengths = np.array([len(line) for line in lines], dtype=np.int64)
    table = np.zeros((len(lines), int(lengths.max(initial=1))), dtype=np.uint8)
    for line, tokens in zip(table, lines, strict=True):
        line[: len(tokens)] = tokens
    return table, lengths


def streams(model, formulas):
    """Return the token streams of some formulas as a table (formulas, width) and their lengths.

    A formula with more clauses than the model has is an error.
    """
    return _table(_lines(model, formulas))


def _groups(lengths, limit):
    """Return the numbers of some streams in groups, the streams in the order of their lengths.

    The table of a group has a line for each stream, as wide as the longest stream of the
    group. A group ends before its table would have more than `limit` tokens. Thus one long
    stream does not make the table of all streams large.
    """
    order = np.argsort(lengths, kind="stable")
    groups = []
    start = 0
    for stop in range(1, len(order) + 1):
        if stop == len(order) or (stop + 1 - start) * int(lengths[order[stop]]) > limit:
            groups.append(order[start:stop])
            start = stop
    return groups or [order]


def solve(fast, formulas, max_rounds=None, threads=None, wipe=False):
    """Run the model on each formula and return its `Answers`.

    `fast` is the `FastKernel` of a model of `build`. The model gets only the token stream of
    a formula. `max_rounds` is a limit of rounds for each formula. With None, there is no
    limit: each run goes on until a round with no token changes nothing. With `wipe`, the run
    sets the y of all neurons to 0 at each rest of the search. The model must then go on from
    the synapses alone.

    Each number of a run is a whole number of 64 bits. A run in which a number does not fit
    raises an OverflowError.
    """
    model = fast.model
    groups = model.groups
    variables, _ = sizes(model)
    lines = _lines(model, formulas)
    watch = [groups["push"][0], groups["pop"][0]]
    read = np.concatenate([groups["answer"], [groups["done"], groups["failed"]]])
    wipe = groups["quiet"] if wipe else None
    runs = run_streams(fast, lines, max_rounds, watch, read, threads, wipe)
    return answers(runs, variables, model.count, max_rounds)


def run_streams(fast, lines, max_rounds=None, watch=(), read=(), threads=None, wipe=None):
    """Run a model that reads streams of any length on each stream of tokens of `lines`.

    The result has the `Runs` of `FastKernel.run`, in the order of the streams. The runs are in
    groups of streams of similar lengths (see `_groups`).
    """
    parts = _groups([len(line) for line in lines], TABLE_TOKENS)
    results = []
    for part in parts:
        table, lengths = _table([lines[number] for number in part])
        results.append(
            fast.run(table, max_rounds, watch, read, threads, wipe=wipe, lengths=lengths)
        )
    # The results go back to the order of the streams.
    order = np.concatenate(parts)
    fields = {}
    for field in dataclasses.fields(results[0]):
        joined = np.concatenate([getattr(result, field.name) for result in results])
        fields[field.name] = np.empty_like(joined)
        fields[field.name][order] = joined
    return type(results[0])(**fields)


def answers(runs, variables, count, max_rounds=None):
    """Return the `Answers` of some runs of a model with `count` neurons.

    The runs watch the first `push` neuron and the first `pop` neuron. They read the answer
    neurons, then `done` and `failed`.
    """
    true = runs.active[:, :-2].reshape(len(runs.rounds), variables, 2)
    # A run that the limit ended has no round without a change. It did `max_rounds` rounds.
    rounds = np.where(runs.rounds < 0, max_rounds or 0, runs.rounds)
    return Answers(
        true[:, :, 0],
        (true.sum(axis=2) == 1).all(axis=1),
        ~true.any(axis=(1, 2)),
        runs.rounds,
        runs.active[:, -2],
        runs.active[:, -1],
        runs.watched[:, 0],
        runs.watched[:, 1],
        runs.x_active / rounds / count,
        runs.y_active / rounds / count,
        runs.max_sigma,
        runs.x_peak / count,
        runs.y_peak / count,
        runs.wipes,
    )


def model_events(fast, formula, rounds, wipe=False):
    """Return the guesses of the model and the guesses that it takes back, in their order.

    The form is the form of the list `events` of `dpll`. A guess is a round in which a `decide`
    neuron fires. The model takes a guess back when an `undecide` neuron fires.

    An event is one neuron with the output 1 in a round. A round with two of these neurons, or
    with another output, gives the event ("error", round). Such a list is not equal to a list
    of `dpll`. With `wipe`, the run sets the y of all neurons to 0 at each rest of the search,
    as in `solve`.
    """
    model = fast.model
    variables, _ = sizes(model)
    tokens = _lines(model, [formula])[0]
    numbers = [model.groups[name] for name in ("decide", "undecide")]
    wipe = model.groups["quiet"] if wipe else None
    # The list of the outputs that are not 0 is short. A table with the y of each round is
    # large for a long run.
    lines = fast.firings(tokens, rounds, np.concatenate(numbers), wipe=wipe)
    return firing_events(variables, lines)


def read_events(model, y):
    """Return the events of `model_events` from the outputs y (rounds, 2 * variables) of the
    `decide` neurons and the `undecide` neurons in each round of a run."""
    variables, _ = sizes(model)
    y = np.asarray(y)
    if y.ndim != 2 or y.shape[1] != 2 * variables:
        raise ValueError(f"The outputs must have {2 * variables} neurons in each round.")
    rounds, neurons = np.nonzero(y)
    return firing_events(variables, np.stack([rounds, neurons, y[rounds, neurons]], axis=1))


def firing_events(variables, lines):
    """Return the events from the outputs that are not 0 of the `decide` neurons and the
    `undecide` neurons: a line (round from 0, neuron, y) for each, in the order of the rounds."""
    events = []
    if not len(lines):
        return events
    rounds = lines[:, 0]
    # The first line of each round with an output.
    starts = np.flatnonzero(np.r_[True, rounds[1:] != rounds[:-1]])
    for start, stop in zip(starts, [*starts[1:], len(lines)], strict=True):
        number, neuron, value = lines[start]
        if stop - start != 1 or value != 1:
            events.append(("error", int(number) + 1))
            continue
        kind = "guess" if neuron < variables else "back"
        events.append((kind, int(neuron) % variables))
    return events


def end_of(result, number):
    """Return how the run `number` of a result of `solve` ended.

    - "solution": the run stopped, `done` is active and `failed` is not, and exactly one
      answer neuron is active for each variable.
    - "no solution": the run stopped, `failed` is active and `done` is not, and no answer
      neuron is active.
    - "no stop": the limit of rounds ended the run.
    - "error": the run stopped with another state of these neurons.
    """
    if result.rounds[number] <= 0:
        return "no stop"
    done, failed = bool(result.done[number]), bool(result.failed[number])
    if done and not failed and result.complete[number]:
        return "solution"
    if failed and not done and result.silent[number]:
        return "no solution"
    return "error"


def satisfied(formula, values):
    """Return True if the assignment `values` gives each clause of the formula a true literal."""
    clauses = literals_of(formula, len(values))
    return all(any(bool(values[n // 2]) == (n % 2 == 0) for n in clause) for clause in clauses)


def random_formulas(count, variables, least, most, seed, width=3):
    """Return random formulas. Each clause has `width` different variables, each one as it is
    or as its opposite. The number of clauses of a formula is random, from `least` to `most`.

    With 3 literals in a clause and about 4.3 clauses for each variable, about a half of the
    formulas have a solution. Formulas with less clauses mostly have one, and formulas with
    more clauses mostly have none.
    """
    if not 0 < width <= variables or not 0 <= least <= most:
        raise ValueError("The sizes of the formulas are not possible.")
    rng = np.random.default_rng(seed)
    formulas = []
    for _ in range(count):
        formula = []
        for _ in range(int(rng.integers(least, most + 1))):
            chosen = rng.choice(variables, size=width, replace=False) + 1
            signs = rng.choice((-1, 1), size=width)
            formula.append([int(k) for k in chosen * signs])
        formulas.append(formula)
    return formulas


def mixed_formulas(count, variables, least, most, seed):
    """Return random formulas with clauses of 1 to 4 literals, and some clauses with none.

    The literals of a clause are random with no rule. Thus a clause can have a literal two
    times, or a variable and its opposite. One formula of 20 has a clause with no literal: such
    a formula has no solution.
    """
    if variables < 1 or not 0 <= least <= most:
        raise ValueError("The sizes of the formulas are not possible.")
    rng = np.random.default_rng(seed)
    formulas = []
    for _ in range(count):
        formula = []
        for _ in range(int(rng.integers(least, most + 1))):
            size = int(rng.choice((1, 2, 2, 2, 3, 3, 3, 3, 4, 4)))
            chosen = rng.integers(1, variables + 1, size=size) * rng.choice((-1, 1), size=size)
            formula.append([int(k) for k in chosen])
        if formula and rng.random() < 0.05:
            formula[int(rng.integers(len(formula)))] = []
        formulas.append(formula)
    return formulas


def compare(fast, formulas, max_rounds=None, threads=None):
    """Run the model and the program `dpll` on each formula. Return counts of their agreement
    (see `agreement`)."""
    variables, _ = sizes(fast.model)
    result = solve(fast, formulas, max_rounds, threads)

    def events_of(number):
        return model_events(fast, formulas[number], int(result.rounds[number]))

    return agreement(formulas, variables, result, events_of, max_rounds)


def agreement(formulas, variables, result, events_of, max_rounds=None):
    """Return counts of the agreement of some runs of a model with the program `dpll`.

    `result` has the `Answers` of the model for the formulas, and `max_rounds` is the limit of
    rounds of its runs. `events_of(number)` gives the guesses of the run of the formula
    `number`, in the form of the events of `dpll`. The result is a dictionary:

    - `formulas`: the number of formulas, and `solvable`: how many have a solution for the
      program.
    - `stopped`: the runs of the model that stopped by themselves.
    - `same_answer`: the formulas where the model gives the answer of the program: the same
      value for each variable, or no solution. The end of the run must be a valid one for this
      answer (see `end_of`).
    - `satisfied`: the answers of the model that satisfy their formula. This check does not use
      the program: it looks for a true literal in each clause.
    - `same_guesses`: the formulas where the model makes the guesses of the program and takes
      back the same guesses, in the same order.
    - numbers of the runs of the model: the rounds, the guesses, the guesses taken back, the
      largest synapse and the parts of the neurons with x > 0 and with y > 0. A run that the
      limit ended counts with the rounds of the limit. A part is the mean of the formulas, and
      the part of a formula is the mean of the rounds of its run.
    """
    rounds = np.where(result.rounds < 0, max_rounds or 0, result.rounds)
    solvable = same_answer = good = same_guesses = 0
    for number, formula in enumerate(formulas):
        events = []
        expected = dpll(formula, variables, events)
        stopped = result.rounds[number] > 0
        solvable += expected is not None
        end = end_of(result, number)
        good += end == "solution" and satisfied(formula, result.values[number])
        if expected is None:
            same_answer += end == "no solution"
        else:
            same_answer += end == "solution" and result.values[number].tolist() == expected
        if stopped:
            same_guesses += events_of(number) == events
    return {
        "formulas": len(formulas),
        "solvable": int(solvable),
        "stopped": int((result.rounds > 0).sum()),
        "same_answer": int(same_answer),
        "satisfied": int(good),
        "same_guesses": int(same_guesses),
        "rounds_mean": float(rounds.mean()) if len(rounds) else 0.0,
        "rounds_max": int(rounds.max(initial=0)),
        "guesses_max": int(result.guesses.max(initial=0)),
        "backs_max": int(result.backs.max(initial=0)),
        "max_sigma": int(result.max_sigma.max(initial=0)),
        "x_active": float(result.x_active.mean()) if len(rounds) else 0.0,
        "y_active": float(result.y_active.mean()) if len(rounds) else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    help_text = "Use at most this number of formulas in a set."
    parser.add_argument("--formulas", type=int, help=help_text)
    parser.add_argument("--summary-file", default=SUMMARY_FILE)
    arguments = parser.parse_args()
    if arguments.formulas is not None and arguments.formulas < 1:
        parser.error("--formulas must be 1 or more.")
    sets = []
    for kind, variables, least, most, count in SETS:
        count = count if arguments.formulas is None else min(count, arguments.formulas)
        start_time = time.monotonic()
        model = build(variables, most)
        if kind == "mixed":
            formulas = mixed_formulas(count, variables, least, most, SEED)
        else:
            formulas = random_formulas(count, variables, least, most, SEED)
        counts = compare(FastKernel(model), formulas)
        facts = {"kind": kind, "variables": variables, "least": least, "most": most}
        facts |= {"neurons": model.count, "gx_edges": len(model.gx_weight)}
        facts |= {"gy_edges": len(model.gy_weight), "gs_synapses": len(model.gs_value)}
        sets.append(facts | counts | {"seconds": round(time.monotonic() - start_time)})
        print(
            f"{variables} variables, {kind}: the same guesses on {counts['same_guesses']} of "
            f"{counts['formulas']} formulas.",
            flush=True,
        )
    summary_file = REPO_DIR / arguments.summary_file
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps({"seed": SEED, "sets": sets}, indent=2) + "\n")


if __name__ == "__main__":
    main()
