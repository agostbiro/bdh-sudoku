"""A score of a candidate that gradient descent learns from the cost of a search, in turns.

`scored.py` has the rule of a guess with a score: a small net gives each candidate a cost,
and the guess is the first candidate of the best class. This module makes the score. It
reads puzzles and their answers, and no teacher: the rule function of the normal search
program. No class of candidates is given, and no cap of a number.

A **candidate** is a digit in a cell. A **cause** is a set of candidates of which the answer
has exactly one (`answers.causes`). The **pattern** of a candidate has the number of the
candidates of each of its four causes (`patterns.Form` with the side as its cap): it is what
the net reads. The **cost** of a first guess in a state is the number of the guesses of a
search that starts at the state with this guess, and ends with an answer or with no guess
left to take back.

`learned_score` runs **turns**. In the first turn, each later guess of such a search is
random. In each later turn, the later guesses are those of the score of the turn before, and
the states are those of searches with this score. So a score is fitted to the cost of a
guess before the guesses of a rule like its own. A turn:

1. A search runs for each puzzle, and the states in which it makes a guess are kept.
2. In some of these states, candidates of each pattern are the first guess of a search. A
   state gives each of its patterns a **target**: the logarithm of the mean of these costs
   (`targets_of`). The sum of the guesses of a search is what a rule is measured by, so the
   mean of the costs counts, and not the mean of their logarithms.
3. Each pattern gets a **value** (`values_of`): the least squares answer of target = number
   of the state + value of the pattern. A state has a number of its own, which says how
   hard it is: a value says how much a pattern costs against the other patterns of the
   same states.
4. Gradient descent fits the weights of the net to the values (`fit`). A pattern has a
   **weight** in the loss (`weights_of`): the number of its states. With `near` above 0, a
   state in which the pattern is near the best one of the state counts more. In the runs
   of `experiments/guess_learned` at 81 cells this gave no better score: on the puzzles of
   `searches_full_near.log`, each of three trainings with `near` at 50 takes back more
   guesses. So `near` is 0.
5. The weights become whole numbers (`whole`): first those of the marks, then those of the
   cost, which are the least squares answer for these marks. A mark that is the same for
   each pattern is left out.
6. The levels cut the cost into classes (`levels_of`). A rule with a class for each cost
   needs a level for each: too many neurons. The levels are those that lose least against
   it, for a number of classes.

What is given by hand: the form of a cause, the form of the net (counters of the four
causes with no cap, marks, a sum), the plain search, the order of the candidates in a class,
the form of the loss and of the levels, and the numbers of `NUMBERS`. The measurements are
in `experiments/guess_learned`.
"""

import numpy as np

from bdh_sudoku.backtracking import answers, patterns, scored

# The numbers of `learned_score`: those of `answers.CHOICE`, and
# - `turns`: the number of the turns,
# - `marks`: the number of the marks of the net before the fit,
# - `steps`: the number of the steps of the gradient descent of a turn,
# - `near`: how much more a state counts in the weight of a pattern that is near the best
#   one of the state (0: each state counts the same),
# - `width`: a pattern is near the best one of a state if its value is no more than this
#   above the best value,
# - `scale`: the largest weight of a mark as a whole number,
# - `fine`: the whole number that stands for a cost of 1,
# - `classes`: the most classes of the rule.
NUMBERS = answers.CHOICE | {"turns": 3, "marks": 48, "steps": 64000, "near": 0.0}
NUMBERS |= {"width": 0.05, "scale": 256, "fine": 2**20, "classes": 16}

# The rate of the gradient descent at its first step. It falls to 0 with a cosine.
RATE = 0.01
# The pull of `whole` to the weights of the fit, as a share of the mean square of a mark.
PULL = 1e-6


def counts_of(form, codes):
    """Return the numbers of the candidates of the causes of patterns (codes, 1 + most): the
    cell, and the other causes in rising order. A cause that the name of a pattern leaves
    out has 1 candidate."""
    table = np.ones((len(codes), 1 + form.most), dtype=np.int64)
    for row, code in zip(table, codes, strict=True):
        cell, _, others = form.name(code).partition(":")
        row[0] = int(cell)
        if others:
            row[-len(others) :] = [int(sign) for sign in others]
    return table


def targets_of(costs):
    """Return what the costs of `patterns.costs_of` give each pattern in each state: the
    codes of the patterns in rising order, and the targets (states, patterns), with `nan`
    where a state has no candidate of a pattern. A target is the logarithm of the mean of
    the costs of the first guesses of the pattern in the state."""
    codes = sorted({code for state in costs for code, _ in state})
    column = {code: place for place, code in enumerate(codes)}
    targets = np.full((len(costs), len(codes)), np.nan)
    for place, state in enumerate(costs):
        for code, mine in state:
            targets[place, column[code]] = np.log(np.mean(mine))
    return codes, targets


def values_of(targets):
    """Return the value of each pattern (patterns,) from the targets of the states: the
    least squares answer of target = number of the state + value of the pattern, with the
    mean of the values at 0. Return None if the targets do not say it: states with both do
    not join each two patterns (`patterns._joined`), so one number more for some patterns
    fits as well."""
    there = ~np.isnan(targets)
    if not there.any() or not patterns._joined(there):
        return None
    filled = np.where(there, targets, 0.0)
    sizes = np.maximum(there.sum(axis=1, keepdims=True), 1)
    centred = (filled - filled.sum(axis=1, keepdims=True) / sizes) * there
    matrix = np.diag(there.sum(axis=0).astype(float)) - there.T @ (there / sizes)
    values = np.linalg.lstsq(matrix, centred.sum(axis=0), rcond=None)[0]
    return values - values.mean()


def weights_of(targets, values, width, near):
    """Return the weight of each pattern in the loss of the fit: the number of its states.
    With `near` above 0, a state in which the value of the pattern is no more than `width`
    above the best value of a pattern of the state counts `near` more."""
    there = ~np.isnan(targets)
    weights = there.sum(axis=0).astype(float)
    if near > 0:
        best = np.where(there, values, np.inf).min(axis=1, keepdims=True)
        weights += near * (there & (values <= best + width)).sum(axis=0)
    return weights


def square(values, weights):
    """Return the loss of a fit as a square form of the costs that a net gives the patterns.

    With `costs` (patterns,), the loss is (base - 2 * line @ costs + costs @ matrix @ costs)
    / rows: the mean, with the weights, of the square of value less cost, after both have
    lost their mean with the weights. A net may give each pattern one number more: only the
    differences of the costs of two patterns count. The form is (matrix, line, base, rows).
    """
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    total = float(weights.sum())
    if total <= 0:
        zero = np.zeros(len(values))
        return np.zeros((len(values),) * 2), zero, 0.0, 0.0
    matrix = np.diag(weights) - np.outer(weights, weights) / total
    centred = values - weights @ values / total
    return matrix, matrix @ values, float(weights @ centred**2), total


def loss_of(values, form):
    """Return the loss of the values of the patterns for the square form of a turn."""
    matrix, line, base, rows = form
    values = np.asarray(values, dtype=float)
    if rows <= 0:
        return 0.0
    return float(base - 2 * line @ values + values @ matrix @ values) / rows


def slopes_of(code, form, weights):
    """Return the slope of the loss of a net for each of its weights: for those of the marks
    (marks, inputs), for the bias of each mark, and for the weight of each mark in the cost.
    `code` and `form` are those of `fit`, and `weights` has the three tables of the net."""
    matrix, line, _, rows = form
    hidden = np.maximum(code @ weights[0].T + weights[1], 0)
    slope = 2 * (matrix @ (hidden @ weights[2]) - line) / max(rows, 1e-12)
    back = slope[:, None] * weights[2] * (hidden > 0)
    return [back.T @ code, back.sum(axis=0), hidden.T @ slope]


def fit(code, form, marks, steps, seed):
    """Fit a net to the square form of a loss with gradient descent, and return its weights:
    those of the marks (marks, inputs), the bias of each mark, and the weight of each mark
    in the cost.

    `code` (patterns, inputs) has what the marks of each pattern read (`scored.inputs`). The
    cost of a pattern is relu(code @ weights.T + bias) @ out. The weights start as random
    numbers of `seed`. Each step moves each weight against the slope of the loss
    (`slopes_of`), with the rule of Adam: a mean of the last slopes, divided by the root of
    a mean of their squares.
    """
    rng = np.random.default_rng(seed)
    size = code.shape[1]
    weights = [
        rng.normal(0, 1 / np.sqrt(size), size=(marks, size)),
        rng.normal(0, 0.5, size=marks),
        rng.normal(0, 1 / np.sqrt(max(marks, 1)), size=marks),
    ]
    first = [np.zeros_like(one) for one in weights]
    second = [np.zeros_like(one) for one in weights]
    for step in range(1, steps + 1):
        slopes = slopes_of(code, form, weights)
        rate = RATE * 0.5 * (1 + np.cos(np.pi * (step - 1) / steps))
        for number, one in enumerate(slopes):
            first[number] = 0.9 * first[number] + 0.1 * one
            second[number] = 0.999 * second[number] + 0.001 * one**2
            near = first[number] / (1 - 0.9**step)
            wide = second[number] / (1 - 0.999**step)
            weights[number] -= rate * near / (np.sqrt(wide) + 1e-8)
    return weights


def _rounded(numbers):
    """Return numbers rounded to 64-bit whole numbers. A number that is no number, or that
    a score cannot have (`scored.LARGEST`), is an error."""
    numbers = np.rint(np.asarray(numbers, dtype=float))
    if not np.isfinite(numbers).all() or (np.abs(numbers) > scored.LARGEST).any():
        raise ValueError("A weight of the net is too large for a whole number of a score.")
    return numbers.astype(np.int64)


def whole(weights, code, form, scale, fine):
    """Return the weights of a net as whole numbers: those of the marks, the bias of each
    mark, and the weight of each mark in the cost.

    Each mark is multiplied by a number of its own, so that its largest weight is `scale`,
    and its weights and its bias are rounded. A mark that is the same for each pattern says
    nothing about the difference of two costs: it is left out, and so a mark that is 0 for
    each pattern. The weights of the cost are then fitted again for the marks that are
    left: the least squares answer of the square form, with a small pull (`PULL`) to the
    weights of the fit, which holds a weight that the patterns of the form say little
    about. They are multiplied by `fine` and rounded: a cost of the result is about `fine`
    times a cost of the fit, and not exactly, because the marks are rounded too. A mark
    whose weight in the cost is rounded to 0 is left out too.
    """
    matrix, line, _, _ = form
    most = np.abs(weights[0]).max(axis=1) if len(weights[1]) else np.zeros(0)
    keep = most > 1e-9
    marks = _rounded(weights[0][keep] * (scale / most[keep])[:, None])
    bias = _rounded(weights[1][keep] * scale / most[keep])
    before = weights[2][keep] * most[keep] / scale
    hidden = np.maximum(code @ marks.T + bias, 0)
    alive = (hidden != hidden[:1]).any(axis=0)
    marks, bias, hidden, before = marks[alive], bias[alive], hidden[:, alive], before[alive]
    if not len(bias):
        return marks, bias, np.zeros(0, dtype=np.int64)
    left = hidden.T @ matrix @ hidden
    pull = PULL * np.trace(left) / len(left) + 1e-300
    out = np.linalg.solve(left + pull * np.eye(len(left)), hidden.T @ line + pull * before)
    out = _rounded(out * fine)
    return marks[out != 0], bias[out != 0], out[out != 0]


def levels_of(targets, costs, classes):
    """Return the levels of the rule with `classes` classes at most that loses least against
    the rule with a class for each cost, and what it loses for a state: rising whole numbers.

    `costs` (patterns,) has the cost that the score gives each pattern, and `targets`
    (states, patterns) says with `nan` which patterns a state does not have. The rule with a
    class for each cost guesses with the cheapest pattern of a state. A rule with fewer
    classes guesses with the first candidate of the best class: one of the patterns of the
    state in the class of its cheapest one. What the rule **loses** in a state is the mean
    of the costs of these patterns less the cost of the cheapest one. The function tries
    each way to cut the costs into classes (a dynamic programme) and returns the levels with
    the smallest sum of the losses. A level is the largest cost of its class.

    A cost is a whole number of a score, `scored.LARGEST` at most in size. A loss is a sum
    of what the costs of a state have above its cheapest one, so the same number more for
    each cost gives the same levels, that number more, and the same loss.
    """
    costs = np.asarray(costs, dtype=np.int64)
    largest = int(np.abs(costs).max()) if costs.size else 0
    if largest > scored.LARGEST or 2 * largest * len(costs) >= 2**63:
        raise ValueError("The costs are too large for the sums of the levels.")
    distinct, rank = np.unique(costs, return_inverse=True)
    count, there = len(distinct), ~np.isnan(targets)
    if not there.any():
        return np.zeros(0, dtype=np.int64), 0.0
    classes = max(min(classes, count), 1)
    # lost[first, last]: the sum, over the states whose cheapest cost is the cost `first`,
    # of what a class that ends with the cost `last` loses.
    lost, ends = np.zeros((count, count)), np.arange(count)
    for state in there:
        mine = np.sort(rank[state])
        if len(mine):
            over = np.cumsum(distinct[mine] - distinct[mine[0]])
            means = over / np.arange(1, len(mine) + 1)
            last = np.searchsorted(mine, ends[mine[0] :], side="right") - 1
            lost[mine[0], mine[0] :] += means[last]
    # of[first, last]: the loss of a class from the cost `first` to the cost `last`.
    below = np.cumsum(lost, axis=0)
    of = below[ends, ends][None, :] - np.concatenate([np.zeros((1, count)), below[:-1]])
    of[np.tril_indices(count, -1)] = np.inf
    # least[last]: the smallest loss of the classes so far, if they end with the cost
    # `last`. firsts[...][last]: the first cost of the last one of these classes.
    least, firsts = of[0].copy(), []
    for _ in range(1, classes):
        more = np.concatenate([[np.inf], least[:-1]])[:, None] + of
        firsts.append(np.argmin(more, axis=0))
        least = more.min(axis=0)
    levels, last = [], count - 1
    for table in reversed(firsts):
        last = int(table[last]) - 1
        levels.append(int(distinct[last]))
    return np.array(levels[::-1], dtype=np.int64), float(least[-1]) / len(targets)


def learned_score(quiz, grids, found, order, seed, workers=1, **numbers):
    """Learn a score of a candidate from the cost of a first guess, in turns, and return the
    score of the last turn and facts. Return None for the score if a turn says nothing.

    A turn (`turns` of them):

    1. A search runs for each of `puzzles` puzzles of `quiz` at most, chosen at random: the
       same puzzles in each turn. In the first turn its guesses are random. In a later turn
       they are those of the score of the turn before (`patterns.rule_search`). Each state
       in which a search makes a guess, and which has candidates of 2 or more patterns, is
       kept.
    2. If the first turn keeps fewer than `least` states, the puzzles need too few guesses.
       The turns then run for puzzles with few clues, made from the answers `grids`
       (`answers.few_clues`).
    3. For each of `states` kept states at most, chosen at random, `tried` candidates of
       each pattern at most are the first guess of a search, chosen at random. The later
       guesses of the search are as in step 1.
    4. The costs give each pattern a value (`targets_of`, `values_of`) and a weight
       (`weights_of`, with `width` and `near`). Gradient descent fits a net with `marks`
       marks to the values (`square`, `fit`), in `steps` steps. The weights become whole
       numbers (`whole`, with `scale` and `fine`), and the levels cut the cost into
       `classes` classes at most (`levels_of`).

    A turn says nothing with fewer than `least` kept states, or if its targets give no
    values. The training reads the puzzles and the causes `found`: the causes are the rules
    of its searches, and they give the patterns. In step 2 it reads the answers in the place
    of the puzzles. Its searches are plain searches that are written by hand. It reads no
    teacher. `numbers` replaces numbers of `NUMBERS`. Each puzzle and each state has random
    numbers of its own: the counts do not depend on `workers`, the number of the processes.
    The name of a pattern has one sign for a number, so the training is for a side of 9 at
    most: 16 or 81 cells.

    The facts: `few_clues`, and `turns`, which has for each turn `puzzles`, `guesses` and
    `capped_puzzles` (the searches of step 1, their guesses, and those that ended at the
    limit), `kept` and `states`, `first_guesses` and `capped` (the searches of step 3, and
    those that ended at the limit), `patterns` (the number of the patterns of the states),
    `loss` (of a net that gives each pattern the same cost, of the fit, and of the whole
    numbers), `classes` (the number of the classes that a pattern of the states has), `lost`
    (what the classes lose for a state against a class for each cost, as a logarithm of a
    cost) and `score` (the lists of `scored.Score.lists`). With puzzles of few clues, the
    first turn also has `guesses_before` and `capped_before`: the guesses of the searches of
    the puzzles themselves, and those of them that ended at the limit.
    """
    unknown = set(numbers) - set(NUMBERS)
    if unknown:
        raise ValueError(f"The training of a score has no number `{sorted(unknown)[0]}`.")
    numbers = NUMBERS | numbers
    side = order * order
    if side > 9:
        raise ValueError("The training of a score is for 16 or for 81 cells.")
    for name in ("turns", "marks", "steps", "scale", "fine", "classes"):
        if numbers[name] != int(numbers[name]) or numbers[name] < 1:
            raise ValueError(f"The number `{name}` of a training is a whole number above 0.")
    form = patterns.Form(found, side, side)
    tables, limit = answers.search_tables(found, order), numbers["limit"]
    rng = np.random.default_rng([seed, 41])
    chosen = rng.permutation(len(quiz))[: numbers["puzzles"]]
    puzzles = np.asarray(quiz)[chosen]
    facts = {"few_clues": False, "turns": []}
    score = None
    for turn in range(numbers["turns"]):
        start = (tables, form, limit, None if score is None else score.classes(form))
        fact, kept = patterns.states_of(puzzles, start, [seed, 41, turn, 1], workers)
        if turn == 0 and len(kept) < numbers["least"]:
            before = {"guesses_before": fact["guesses"]}
            before |= {"capped_before": fact["capped_puzzles"]}
            puzzles = answers.few_clues(np.asarray(grids)[chosen], rng, *numbers["clues"])
            facts["few_clues"] = True
            fact, kept = patterns.states_of(puzzles, start, [seed, 41, turn, 2], workers)
            fact |= before
        fact = {"turn": turn} | fact | {"kept": len(kept)}
        if len(kept) < numbers["least"]:
            facts["turns"].append(fact | {"score": None})
            return None, facts
        costs = patterns.costs_of(kept, start, [seed, 41, turn, 3], numbers, workers)
        tried = [cost for state in costs for _, mine in state for cost in mine]
        fact |= {"states": len(costs), "first_guesses": len(tried)}
        fact |= {"capped": sum(cost >= limit for cost in tried)}
        codes, targets = targets_of(costs)
        values = values_of(targets)
        fact |= {"patterns": len(codes)}
        if values is None:
            facts["turns"].append(fact | {"score": None})
            return None, facts
        shape = square(values, weights_of(targets, values, numbers["width"], numbers["near"]))
        counts = counts_of(form, codes)
        code = scored.inputs(counts[:, 0], counts[:, 1:], side).astype(float)
        weights = fit(code, shape, numbers["marks"], numbers["steps"], [seed, 41, turn, 4])
        fitted = np.maximum(code @ weights[0].T + weights[1], 0) @ weights[2]
        marks, bias, out = whole(weights, code, shape, numbers["scale"], numbers["fine"])
        mine = scored.Score(side, marks, bias, out, []).costs(counts[:, 0], counts[:, 1:])
        levels, lost = levels_of(targets, mine, numbers["classes"])
        score = scored.Score(side, marks, bias, out, levels)
        losses = {"none": loss_of(np.zeros(len(codes)), shape), "fit": loss_of(fitted, shape)}
        losses["whole"] = loss_of(mine / numbers["fine"], shape)
        fact |= {"loss": {name: round(max(loss, 0.0), 5) for name, loss in losses.items()}}
        fact["classes"] = len(set(score.classes_of(counts[:, 0], counts[:, 1:]).tolist()))
        fact["lost"] = round(lost / numbers["fine"], 5)
        facts["turns"].append(fact | {"score": score.lists()})
    return score, facts
