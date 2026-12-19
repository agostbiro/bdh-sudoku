"""Formulas of SAT and their answers as the source of a training, with no teacher.

A **formula** is a list of clauses, a **clause** is a list of literals, and a **literal** is
a variable or its opposite (`sat.py`). An **answer** gives each variable a value so that
each clause has a true literal. In `trained.py` and in most trainings of `inner.py`, the
teacher gives the target of each example: the rule function of a normal search program
(`trained.sat_roles`), which knows which two literals are one variable, and what the count
of a clause says. The functions here make examples from formulas and their answers, and no
function here calls that rule function.

- `planted` makes formulas with an answer each. The answer comes first, and each clause is
  drawn until the answer has a true literal in it. No program solves a formula.
- `true_literals` gives the answers as a table: the literals that are true in each.
- `causes` reads this table and returns the **causes**: the sets of literals of which each
  answer has exactly one. These are the two literals of each variable. The search is the
  one of the answers of Sudoku (`answers.causes_of`), and it is not told what a variable is.
- `states` makes states from the formulas and their answers, of two kinds, and says of each
  state if it is **sound**. A state with an answer of its formula inside is sound. A state
  that gives each variable a value is sound if these values are an answer, and only then.
  The second is what an answer of a formula is: no rule of a search says it. No state of
  another kind has such a mark, so the states are of these two kinds only.
- `cause_roles` gives the roles of the other rule neurons in a state from the causes. The
  answers give which literals are one variable. The sums of `cause_roles` are written by
  hand.

What a state has of its formula comes from the hand-written attention of the model, as in
each other training: the count of each clause (`tight`) and the number of the clauses that
force a literal (`force`). No training learns these (`trained.sat_state`). `force` counts
for a literal only while each literal of its cause is alive. The causes of the answers say
which literals share a cause, and that the count is for such a literal only is written by
hand in `states`: it is the rule that the blocks `free` and `force` of the model learn.

`inner.py` uses these functions for a chain of SAT whose `Chain.source` is "answers".
"""

import numpy as np

from bdh_sudoku.backtracking import answers, sat, trained

# The share of the states of `states` with one guess, and with one guess that is taken back:
# the shares of `trained.sat_random`.
MARKS = 0.3
# The numbers of the variables that change in a state of `states` near an answer.
FLIPS = (1, 1, 1, 2, 2, 3, 5)
# The share of the states with a value for each variable that are near an answer. The
# others have random values.
NEAR = 0.7


def planted(count, size, seed):
    """Return `count` made-up formulas with an answer each, and the answers (count,
    variables of the model): True is a variable that is true.

    The answer of a formula is random, and it comes first. Each clause is then drawn until
    the answer has a true literal in it. So no program solves a formula. A formula can have
    more answers than this one.

    The formulas have the sizes of those of the teacher (`trained.problems`): a random
    number of the variables of the model, and 6 clauses for each variable at most, but no
    more clauses than the model has. Each second formula has clauses of 3 different
    variables if it has 3 variables or more: with the 5 variables of the small model these
    are 3 of 10 formulas, and not a half. Such a formula has 2 clauses for each variable or
    more, or as many as the model has if these are fewer. Each other formula has clauses of
    1 to 4 literals with no rule: a clause can have a literal two times, or a variable and
    its opposite. No formula has a clause with no literal: such a formula has no answer. A
    formula need not have each of its variables in a clause. A variable that the formula
    does not have has a random value in the answer.
    """
    rng = np.random.default_rng(seed)
    formulas = []
    values = rng.integers(2, size=(count, size.variables)).astype(bool)
    for number in range(count):
        variables = int(rng.integers(1, size.variables + 1))
        most = min(size.clauses, 6 * variables)
        three = bool(number % 2) and variables >= 3
        least = min(most, 2 * variables) if three else 0
        formula = []
        for _ in range(int(rng.integers(least, most + 1))):
            while True:
                if three:
                    chosen = rng.choice(variables, size=3, replace=False) + 1
                else:
                    width = int(rng.choice((1, 2, 2, 2, 3, 3, 3, 3, 4, 4)))
                    chosen = rng.integers(1, variables + 1, size=width)
                clause = [int(k) for k in chosen * rng.choice((-1, 1), size=len(chosen))]
                if any(bool(values[number, abs(k) - 1]) == (k > 0) for k in clause):
                    break
            formula.append(clause)
        formulas.append(formula)
    return formulas, values


def true_literals(values):
    """Return the literals that are true for some values of the variables (answers,
    variables): a table (answers, literals). The literal 2 * v is the variable v, and
    2 * v + 1 is its opposite."""
    values = np.asarray(values, dtype=bool)
    return np.stack([values, ~values], axis=2).reshape(len(values), 2 * values.shape[1])


def causes(values):
    """Return the causes that the answers give, and facts of the search: the sets of
    literals of which each answer has exactly one (`answers.causes_of`). With answers
    enough, they are the two literals of each variable. With few answers, a set can have one
    literal in each of them by chance, and the search returns other sets:
    `known_causes` gives the pairs for a check. An `answers.TooFew` is as for the answers
    of Sudoku."""
    return answers.causes_of(true_literals(values))


def known_causes(variables):
    """Return the causes of the formulas, from the rules: the two literals of each variable.
    No training reads it. It is for the checks."""
    return [[2 * variable, 2 * variable + 1] for variable in range(variables)]


def misfits(values, found):
    """Return the number of pairs of an answer and a cause in which the answer does not have
    exactly one literal of the cause. With answers that the search did not get, this is a
    check of the causes: it must be 0."""
    used = true_literals(values)
    return sum(int((used[:, cause].sum(axis=1) != 1).sum()) for cause in found)


def counts_of(formula, variables):
    """Return how many times each literal is in each clause of a formula: a table (clauses
    of the formula, literals of the model)."""
    lines = sat.literals_of(formula, variables)
    counts = np.zeros((len(lines), 2 * variables), dtype=np.int64)
    for number, line in enumerate(lines):
        np.add.at(counts[number], list(line), 1)
    return counts


def states(formulas, values, size, count, seed, found=None):
    """Return `count` states made from the formulas and their answers, and for each state
    if it is sound (count,).

    The states are the arguments of `trained.sat_roles`, as `trained.sat_random` gives
    them: `alive`, `tight`, `force`, `decide` and `undecide`. A formula has the same number
    of states as each other one, or one more. There are two kinds, a half of the states of
    a formula each:

    0. The answer inside: each literal that is true in the answer is alive, and each other
       literal is alive at random. The share of these differs from state to state, from
       none to all. Such a state is sound.
    1. A value for each variable: one literal of each variable is alive. `NEAR` of these
       states are near the answer: some of the variables up to the largest one of the
       formula have the other value (`FLIPS`). One of them can be a variable that no
       clause of the formula has: its value changes no clause. In the others, each
       variable up to the largest one of the formula has a random value. A formula with
       no clause counts as one with the variable 1. Such a state is sound if its values
       are an answer of the formula: each clause has a true literal (`sat.satisfied`).

    A formula with an odd number of states has one state more of one kind: of the kind 0
    for the formulas 0, 1, 4, 5 and so on, and of the kind 1 for the others. So a lesson
    with one state for each formula has both kinds too.

    So `sound` says what an answer is, and no rule of a search. The function knows the
    variables, as the answers do: an answer is a value for each variable, and a state of
    the kind 1 is too. `tight` and `force` come from the formula and from `alive`, as the
    attention of the model gives them (`trained.sat_state`). `tight` is the count of a
    clause. `force` is the number of the tight clauses with a literal, and only for a
    literal whose cause is open: each literal of the cause is alive. `found` has the
    causes, as `causes` returns them. With None they are the two literals of each
    variable (`known_causes`). A lesson gives the causes of its answers here (`inner`),
    so the pairs of the literals in `force` come from the answers too. That `force` counts
    for an open cause only is the rule that the blocks `free` and `force` of the model
    learn, and it is written by hand here. A state has one guess with the share `MARKS`,
    and one guess that is taken back with the same share: random variables, as in
    `trained.sat_random`.
    """
    variables, clauses = size.variables, size.clauses
    values = np.asarray(values, dtype=bool)
    parts = {name: [] for name in ("alive", "tight", "force", "sound")}
    if count <= 0 or not len(formulas):
        empty = {
            "alive": np.zeros((0, 2 * variables), dtype=bool),
            "tight": np.zeros((0, clauses), dtype=np.int64),
            "force": np.zeros((0, 2 * variables), dtype=np.int64),
            "decide": np.zeros((0, variables), dtype=bool),
            "undecide": np.zeros((0, variables), dtype=bool),
        }
        return empty, np.zeros(0, dtype=bool)
    found = known_causes(variables) if found is None else found
    members = np.zeros((len(found), 2 * variables), dtype=np.float32)
    for place, cause in enumerate(found):
        members[place, sorted(cause)] = 1
    each, more = divmod(count, len(formulas))
    for number, formula in enumerate(formulas):
        own = each + (number < more)
        if not own:
            continue
        rng = np.random.default_rng([seed, number])
        counts = counts_of(formula, variables)
        used = max((abs(k) for clause in formula for k in clause), default=1)
        true = true_literals(values[number][None])[0]
        inside = true | (rng.random((own, 2 * variables)) < rng.random((own, 1)))
        # A value for each variable: near the answer, or random for the variables of the
        # formula.
        order = rng.random((own, used)).argsort(axis=1)
        flips = np.minimum(rng.choice(FLIPS, size=(own, 1)), used)
        change = np.zeros((own, variables), dtype=bool)
        change[:, :used] = order < flips
        near = rng.random((own, 1)) < NEAR
        other = rng.integers(2, size=(own, variables)).astype(bool)
        other[:, used:] = values[number, used:]
        full = true_literals(np.where(near, values[number] ^ change, other))
        # With an odd number of states, the formulas take turns in pairs for the kind of
        # the one state more.
        kind = (np.arange(own) + (number // 2 if own % 2 else 0)) % 2
        alive = np.where((kind == 0)[:, None], inside, full)
        seen = alive.astype(np.int64) @ counts.T
        # For a value of each variable, the alive literals are the true ones: the values
        # are an answer if each clause has one.
        sound = (kind == 0) | (seen > 0).all(axis=1)
        tight = np.zeros((own, clauses), dtype=np.int64)
        tight[:, : len(counts)] = np.maximum(2 - seen, 0)
        # A literal of an open cause: each literal of its cause is alive.
        whole = (alive.astype(np.float32) @ members.T) == members.sum(axis=1)
        free = (whole.astype(np.float32) @ members) > 0
        force = free * (tight[:, : len(counts)] @ counts)
        for name, value in zip(parts, (alive, tight, force, sound), strict=True):
            parts[name].append(value)
    result = {name: np.concatenate(value) for name, value in parts.items()}
    sound = result.pop("sound")
    rng = np.random.default_rng([seed, len(formulas)])
    guess = np.zeros((2, count, variables), dtype=bool)
    for kind in range(2):
        some = np.flatnonzero(rng.random(count) < MARKS)
        guess[kind, some, rng.integers(variables, size=len(some))] = True
    return result | {"decide": guess[0], "undecide": guess[1]}, sound


def cause_form(found, literals):
    """Return None if the causes have the form that `cause_roles` needs, and else the reason:
    each literal is a whole number from 0 to `literals` - 1, each literal is in exactly one
    cause, and a cause has 2 literals or more. With too few answers, the search for the
    causes can return other sets. The first check is for causes of another search than
    `causes`: a table would read the literal -1 as the last one, with no error."""
    for cause in found:
        for literal in cause:
            whole = isinstance(literal, (int, np.integer)) and not isinstance(literal, bool)
            if not whole or not 0 <= literal < literals:
                return "A literal of a cause is no whole number of a literal of the model."
    members = np.zeros(literals, dtype=np.int64)
    for cause in found:
        np.add.at(members, list(cause), 1)
    if not (members == 1).all():
        return "A literal is in no cause or in more than one cause."
    if any(len(cause) < 2 for cause in found):
        return "A cause has one literal."
    return None


def cause_roles(alive, force, decide, undecide, found):
    """Return roles of the rule neurons of SAT in some states, from the causes of the
    answers. The function does not call the teacher, and it has no variable: the causes say
    which literals belong together. It is not free of the rules of the search: the sums
    below are the hand-written rule of `trained.sat_roles`, with the causes of the answers
    in the place of the variables. The causes must have the form of `cause_form`, and there
    must be as many as `decide` has neurons: a `ValueError` if not.

    `alive` and `force` are tables (states, literals), and `decide` and `undecide` (states,
    causes): the cause number n, in the order of the smallest literal of each cause, has
    the guess neuron number n. A cause is **open** if each of its literals is alive: its
    variable has no value.

    - `force_input`: the cause of the literal is open.
    - `pick`: the first open cause. `can_branch`: there is one.
    - `falsify`: the number of causes that make the literal false. For each other literal
      of its cause: the number of clauses that force that literal (`force`). For the first
      literal of a cause: 1 more if the guess of the cause is taken back. For each other
      literal of it: 1 more if the cause is the guess.

    The answers give which literals share a cause. That a guess makes the first literal of
    its cause true is the rule of the search of the program, as the order of the guesses is.
    """
    alive, force = np.asarray(alive, dtype=np.float32), np.asarray(force, dtype=np.float32)
    decide = np.asarray(decide, dtype=np.float32)
    undecide = np.asarray(undecide, dtype=np.float32)
    literals = alive.shape[1]
    reason = cause_form(found, literals)
    if reason is not None:
        raise ValueError(reason)
    found = sorted(sorted(cause) for cause in found)
    if len(found) != decide.shape[1]:
        raise ValueError("There are not as many causes as neurons of a guess.")
    members = np.zeros((len(found), literals), dtype=np.float32)
    first = np.zeros_like(members)
    for number, cause in enumerate(found):
        members[number, cause] = 1
        first[number, cause[0]] = 1
    whole = (alive @ members.T) == members.sum(axis=1)
    pick = whole & (np.cumsum(whole, axis=1) == 1)
    share = members.T @ members - np.eye(literals, dtype=np.float32)
    falsify = force @ share + undecide @ first + decide @ (members - first)
    return {
        "force_input": (whole.astype(np.float32) @ members).astype(np.int64),
        "pick": pick.astype(np.int64),
        "can_branch": pick.any(axis=1, keepdims=True).astype(np.int64),
        "falsify": falsify.astype(np.int64),
    }
