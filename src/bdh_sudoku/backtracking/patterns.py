"""Classes of the candidates of a guess from a count of the cost of a search, in turns.

`choice.py` has four classes of candidates. They are chosen by hand, and a count gives their
order (`answers.choice_costs`). Here a count makes the classes too. It reads puzzles and
their answers, and no teacher: the rule function of the normal search program.

A **candidate** is a digit in a cell. A **cause** is a set of candidates of which the answer
has exactly one (`answers.causes`): the candidates of a cell, and for the rules of Sudoku the
places of a digit in a row, a column or a box. The **pattern** of a candidate says how many
candidates each of its causes has: the number for its cell, and the numbers for its other
causes in rising order. A number above the **cap** counts as the cap. The name of a pattern
is "2:234" for a cell with 2 candidates and three other causes with 2, 3 and 4 candidates:
with the cap 4, the 4 stands for 4 or more. A candidate has a pattern if it is alive and its
cell has 2 or more candidates. Another cause in which it is the last candidate is left out of
the name: a state in which a search makes a guess has no such cause, because the rules of
the search take the other candidates of the cell away first.

A **rule** of the guess is a list of **classes**, the best first. A class is a list of
patterns, and a pattern in no class is in the last one. The guess is the first candidate of
the best class that a candidate of the state has: the first in the order of the cells, and
then of the digits (`rule_search`).

The **cost** of a first guess in a state is the number of the guesses of a search that
starts at the state with this guess, and ends with an answer or with no guess left to take
back. `counted_classes` counts it in **turns**. In the first turn each later guess of such
a search is random, as in `answers.choice_costs`. In each later turn the later guesses are
those of the rule of the turn before, and the states are those of searches with this rule.
A turn gives each pattern a value from the costs, puts the patterns in the order of their
values, and starts a new class where the count is sure that a pattern costs more than a
pattern of the class before it.

In the runs of `experiments/guess_turns` at 81 cells, the rule of the first turn alone takes
back more guesses than the rules of the later turns. A likely cause, which no run there tests
alone: a first guess that is cheap before random guesses is not the cheapest before the
guesses of a good rule.
The measurements are in `experiments/guess_turns`. What is given by hand: the form of a
cause, the form of a pattern and the cap, the plain search, the order of the candidates in a
class, and the numbers of the count. No model has these classes: `circuit.build` keeps the
classes of `choice.py`.
"""

import itertools
import multiprocessing

import numpy as np

from bdh_sudoku.backtracking import answers

# The numbers of `counted_classes`: those of `answers.CHOICE`, the cap of a pattern, and the
# number of the turns.
NUMBERS = answers.CHOICE | {"cap": 4, "turns": 4}


class Form:
    """The form of the patterns of a count: the causes that are not the candidates of one
    cell (`others`, a table (causes, candidates) of 0 and 1), the side, and the cap.

    A pattern has a **code**, a whole number from 0 to `size` - 1: `codes` gives the code of
    each candidate of a state, `name` the name of a code, and `code` the code of a name.
    """

    def __init__(self, found, side, cap):
        # A name has one sign for each number, so the cap is 9 at most.
        if not 2 <= cap <= min(side, 9):
            raise ValueError(f"The cap of a pattern is from 2 to {min(side, 9)}.")
        self.side, self.cap = side, cap
        self.others = answers.other_causes(found, side)
        # The most other causes that a candidate has: 3 for the rules of Sudoku.
        self.most = int(self.others.sum(axis=0).max()) if len(self.others) else 0
        self.levels = list(range(2, cap + 1))
        self.size = (cap + 1) * (self.most + 1) ** len(self.levels)
        # A code is the sum of the numbers of a pattern (`table`) times these numbers.
        steps = (cap + 1) * (self.most + 1) ** np.arange(len(self.levels), dtype=np.int64)
        self.radix = np.concatenate([[1], steps])
        # The other causes of each candidate (candidates, most). A candidate with fewer of
        # them has the number of a cause that is not there, which has no candidate.
        self.mine = np.full((side**3, self.most), len(self.others), dtype=np.int64)
        for cause, candidate in zip(*np.nonzero(self.others), strict=True):
            self.mine[candidate, np.argmax(self.mine[candidate] == len(self.others))] = cause
        # The candidates of each of these causes, if each cause has as many of them.
        sizes = set(self.others.sum(axis=1).tolist())
        self.lists = None
        if len(sizes) == 1:
            self.lists = np.nonzero(self.others)[1].reshape(len(self.others), -1)

    def table(self, state):
        """Return the pattern of each candidate of a state (candidates, cap): the number of
        the candidates of its cell, and for each number from 2 to the cap how many of its
        other causes have this number of candidates. A cause with one candidate is in none of
        these numbers. A candidate with no pattern has -1."""
        state = np.asarray(state, dtype=bool)
        counts = np.repeat(state.reshape(-1, self.side).sum(axis=1), self.side)
        if self.lists is None:
            places = self.others @ state.astype(np.int32)
        else:
            places = state[self.lists].sum(axis=1)
        places = np.append(np.minimum(places, self.cap), 0)[self.mine]
        columns = [np.minimum(counts, self.cap)]
        columns += [(places == level).sum(axis=1) for level in self.levels]
        table = np.stack(columns, axis=1)
        table[~(state & (counts >= 2))] = -1
        return table

    def codes(self, state):
        """Return the code of the pattern of each candidate of a state (candidates,), or -1."""
        table = self.table(state)
        code = table @ self.radix
        return np.where(table[:, 0] >= 0, code, -1)

    def name(self, code):
        """Return the name of a code: "2:234" for a cell with 2 candidates and other causes
        with 2, 3 and 4 candidates."""
        code, cell = divmod(int(code), self.cap + 1)
        text = ""
        for level in self.levels:
            code, count = divmod(code, self.most + 1)
            text += str(level) * count
        return f"{cell}:{text}"

    def code(self, name):
        """Return the code of a name. A name that is no pattern of this form is a
        `ValueError`."""
        cell, colon, text = str(name).partition(":")
        fine = bool(colon) and cell.isascii() and cell.isdigit() and cell == str(int(cell))
        fine = fine and (not text or (text.isascii() and text.isdigit()))
        numbers = [int(sign) for sign in text] if fine else []
        fine = fine and all(level in self.levels for level in [int(cell), *numbers])
        if not fine or numbers != sorted(numbers) or len(numbers) > self.most:
            raise ValueError(f"`{name}` is no pattern with the cap {self.cap}.")
        code = 0
        for level in reversed(self.levels):
            code = code * (self.most + 1) + numbers.count(level)
        return code * (self.cap + 1) + int(cell)

    def names(self, fewer=False):
        """Return the name of each pattern of a candidate with `most` other causes. With
        `fewer`, the patterns with fewer other causes come after them: a state that is not
        at rest has candidates that are the last one of a cause."""
        counts = range(self.most, -1 if fewer else self.most - 1, -1)
        return [
            f"{cell}:{''.join(str(level) for level in others)}"
            for count in counts
            for cell in self.levels
            for others in itertools.combinations_with_replacement(self.levels, count)
        ]

    def ranks(self, classes):
        """Return the rank of each code (size,) for a rule: the place of its class, the best
        class 0. A pattern in no class has the rank of the last class. A pattern in two
        classes is a `ValueError`."""
        names = [name for group in classes for name in group]
        if len(set(names)) != len(names):
            raise ValueError("A pattern is in two classes of the rule.")
        if not classes:
            raise ValueError("A rule has one class or more.")
        ranks = np.full(self.size, len(classes) - 1, dtype=np.int64)
        for place, group in enumerate(classes):
            ranks[[self.code(name) for name in group]] = place
        return ranks


def _needs_three(form):
    """Refuse a form with the cap 2 for a rule that is given: each candidate of a state at
    rest then has the same pattern."""
    if form.cap < 3:
        raise ValueError(f"The rule needs patterns with numbers up to 3 or more, not {form.cap}.")


def hand_classes(form):
    """Return the rule of `choice.py` with the order of `choice.CLASSES` as classes of
    patterns: "both", "cell", "place" and "open". The rule needs patterns that say if a
    cause has 2 candidates or more than 2: a form with the cap 2 is a `ValueError`."""
    _needs_three(form)
    groups = [[], [], [], []]
    for name in form.names(fewer=True):
        pairs = name.partition(":")[2].count("2")
        if name.startswith("2:"):
            groups[{0: 1, 1: 0}.get(pairs, 2)].append(name)
        else:
            groups[2 if pairs else 3].append(name)
    return groups


def present_classes(form):
    """Return the rule of the present model as classes of patterns: a candidate of a cell
    with 2 candidates, and each other one. A form with the cap 2 is a `ValueError`."""
    _needs_three(form)
    names = form.names(fewer=True)
    return [
        [name for name in names if name.startswith("2:")],
        [name for name in names if not name.startswith("2:")],
    ]


def rule_search(state, tables, form, ranks, limit, first=None, seen=None, events=None):
    """Run a plain search with a rule of the guess from a state. Return the number of its
    guesses, the number of the guesses that it took back, and if it ended with one candidate
    in each cell.

    The search is that of `answers.random_search`, but for its guess: the first candidate
    with the best rank, the smallest number of `ranks` (`Form.ranks`).

    With `first`, the first guess is this candidate. `seen` is a list that gets a copy of
    each state in which the search makes a guess. `events` is a list that gets each guess
    and each guess taken back, in their order, as ("guess" or "back", cell, digit). The
    search ends after `limit` guesses too.
    """
    side = form.side
    flat = np.array(state, dtype=bool)
    stack, guesses, backs = [], 0, 0
    fine = answers.settle(flat, tables)
    while True:
        if not fine:
            if not stack:
                return guesses, backs, False
            flat, guess = stack.pop()
            flat[guess] = False
            backs += 1
            if events is not None:
                events.append(("back", *divmod(guess, side)))
        else:
            full = int(flat.sum()) == side * side
            if full or guesses >= limit:
                return guesses, backs, full
            if seen is not None:
                seen.append(flat.copy())
            guess = first
            if guesses or first is None:
                codes = form.codes(flat)
                can = np.flatnonzero(codes >= 0)
                guess = int(can[np.argmin(ranks[codes[can]])])
            guesses += 1
            if events is not None:
                events.append(("guess", *divmod(guess, side)))
            stack.append((flat.copy(), guess))
            cell = guess // side
            flat[cell * side : (cell + 1) * side] = False
            flat[guess] = True
        fine = answers.settle(flat, tables)


# ---- The processes of a count ------------------------------------------------------------------

_RUN = {}


def _begin(tables, form, limit, classes):
    """Give a process the tables of its searches, and the ranks of a rule if it has one."""
    ranks = None if classes is None else form.ranks(classes)
    _RUN.update(tables=tables, form=form, limit=limit, ranks=ranks)


def _kept(seen):
    """Return the states with candidates of 2 or more patterns."""
    kept = []
    for state in seen:
        codes = _RUN["form"].codes(state)
        if len(np.unique(codes[codes >= 0])) > 1:
            kept.append(state)
    return kept


def _states(job):
    """Run a search for a puzzle: with the rule of the process, or with random guesses if it
    has none. Return the number of its guesses, and each state in which it makes a guess and
    which has candidates of 2 or more patterns."""
    clues, seeds = job
    tables, form, limit, ranks = (_RUN[name] for name in ("tables", "form", "limit", "ranks"))
    state, seen = answers.clue_state(clues, form.side), []
    if ranks is None:
        rng = np.random.default_rng(seeds)
        guesses = answers.random_search(state, tables, form.side, rng, limit, seen=seen)
    else:
        guesses = rule_search(state, tables, form, ranks, limit, seen=seen)[0]
    return guesses, _kept(seen)


def _costs(job):
    """Return the costs of first guesses in a state: for each pattern of a candidate of the
    state, its code and the costs of `tried` of its candidates at most, chosen at random.
    The later guesses of a search are those of the rule of the process, or random ones."""
    state, tried, seeds = job
    tables, form, limit, ranks = (_RUN[name] for name in ("tables", "form", "limit", "ranks"))
    rng = np.random.default_rng(seeds)
    codes = form.codes(state)
    result = []
    for code in np.unique(codes[codes >= 0]).tolist():
        costs = []
        for one in rng.permutation(np.flatnonzero(codes == code))[:tried].tolist():
            if ranks is None:
                cost = answers.random_search(state, tables, form.side, rng, limit, first=one)
            else:
                cost = rule_search(state, tables, form, ranks, limit, first=one)[0]
            costs.append(cost)
        result.append((code, costs))
    return result


def _search(clues):
    """Run a search with the rule of the process for a puzzle (`rule_search`)."""
    tables, form, limit, ranks = (_RUN[name] for name in ("tables", "form", "limit", "ranks"))
    return rule_search(answers.clue_state(clues, form.side), tables, form, ranks, limit)


def _mapped(function, jobs, start, workers):
    """Return the results of a function for each job, in the order of the jobs. With more
    than one worker, processes run the jobs: the results are the same. This process begins
    too: a rule that is no rule is an error here, and not in each process of a pool, which
    would start new processes with no end."""
    _begin(*start)
    if workers <= 1:
        return [function(job) for job in jobs]
    context = multiprocessing.get_context("forkserver")
    with context.Pool(workers, _begin, start) as pool:
        return pool.map(function, jobs, chunksize=4)


# ---- The classes of a turn ---------------------------------------------------------------------


def _fit(means):
    """Return the value of each pattern (patterns,) from the means of the states (states,
    patterns), with `nan` where a state has no candidate of a pattern: the least squares
    answer of mean = number of the state + value of the pattern. The mean of the values is
    0.

    The function takes steps: the number of each state from the values, then the value of
    each pattern from these numbers. If few states join two groups of patterns, the steps
    come to rest too slowly. After 10,000 steps the function solves the equations of the
    least squares answer themselves."""
    value = np.zeros(means.shape[1])
    for _ in range(10_000):
        state = np.nanmean(means - value, axis=1, keepdims=True)
        new = np.nanmean(means - state, axis=0)
        new -= new.mean()
        change, value = np.abs(new - value).max(), new
        if change < 1e-12:
            return value
    there = ~np.isnan(means)
    filled = np.where(there, means, 0.0)
    sizes = np.maximum(there.sum(axis=1, keepdims=True), 1)
    centred = (filled - filled.sum(axis=1, keepdims=True) / sizes) * there
    matrix = np.diag(there.sum(axis=0).astype(float)) - there.T @ (there / sizes)
    value = np.linalg.lstsq(matrix, centred.sum(axis=0), rcond=None)[0]
    return value - value.mean()


def _joined(there):
    """Return if each two patterns are joined by states with both: `there` (states, patterns)
    is True where a state has a pattern."""
    near = (there.T.astype(np.int64) @ there.astype(np.int64)) > 0
    reached = np.zeros(there.shape[1], dtype=bool)
    reached[0] = True
    while True:
        new = reached | near[reached].any(axis=0)
        if (new == reached).all():
            return bool(reached.all())
        reached = new


def classes_of(means, names, least, clear):
    """Return the classes that the means of a turn give, the cheapest first, and facts about
    each pattern. Return None for the classes if the count says nothing.

    `means` (states, patterns) has the mean of the logarithm of the cost of the first
    guesses of a pattern in a state, and `nan` where the state has no candidate of it.

    1. A pattern that fewer than `least` states have is **rare**: it gets no value, and it
       is in no class, so the rule has it in its last class. A state with fewer than 2 of
       the other patterns counts no more. A comparison needs 2 states: a `least` below 2
       counts as 2.
    2. The **value** of a pattern says how much a first guess with it costs against the
       other patterns of the same states (`_fit`). The patterns are in the order of their
       values, the cheapest first.
    3. The first pattern starts a class. Each next pattern is compared with each pattern
       of the last class, in the states that have both: the **gap** is the mean of the
       differences of their two means. The count is **sure** of a comparison with `least`
       such states or more if the gap says that the pattern of the class is cheaper, by
       more than `clear` times its error and by more than `answers.TIE`. The next pattern
       starts a new class if the count is sure of one of its comparisons. Else it is in
       the last class. So a pattern with few states, whose value says little, does not
       decide alone where its class ends.

    The count says nothing with fewer than 2 patterns that are not rare, or if states with
    both do not join each two of them. The facts of a pattern: `states`, its `value` and its
    `class` (None for a rare pattern), and of the comparison that is the nearest to sure:
    the other pattern (`with`), the `gap`, the `error` and the states with `both`.
    """
    means = np.asarray(means, dtype=float)
    there = ~np.isnan(means)
    floor = max(2, least)
    facts = {name: {"states": int(count)} for name, count in zip(names, there.sum(axis=0))}
    for fact in facts.values():
        fact |= {"value": None, "class": None}
    keep, rows = np.ones(len(names), dtype=bool), np.ones(len(means), dtype=bool)
    while True:
        rows = (there & keep).sum(axis=1) >= 2
        new = keep & ((there & rows[:, None]).sum(axis=0) >= floor)
        if (new == keep).all():
            break
        keep = new
    if keep.sum() < 2 or not _joined(there[rows][:, keep]):
        return None, facts
    table = np.where(there, means, np.nan)[rows][:, keep]
    kept = [name for name, fine in zip(names, keep) if fine]
    value = _fit(table)
    order = sorted(range(len(kept)), key=lambda number: (value[number], kept[number]))
    classes, last = [], []
    for number in order:
        fact = facts[kept[number]]
        fact["value"] = round(float(value[number]), 4)
        # `margin` is above 0 if the count is sure of a comparison.
        margin = -np.inf
        for other in last:
            both = ~np.isnan(table[:, other]) & ~np.isnan(table[:, number])
            if both.sum() < floor:
                continue
            gaps = table[both, other] - table[both, number]
            gap, error = float(gaps.mean()), float(gaps.std(ddof=1) / np.sqrt(len(gaps)))
            if -gap - max(clear * error, answers.TIE) > margin:
                margin = -gap - max(clear * error, answers.TIE)
                fact |= {"with": kept[other], "gap": round(gap, 4), "error": round(error, 4)}
                fact["both"] = int(both.sum())
        if not last or margin > 0:
            classes.append([])
            last = []
        classes[-1].append(kept[number])
        last.append(number)
        fact["class"] = len(classes) - 1
    return classes, facts


# ---- The count ---------------------------------------------------------------------------------


def searches(puzzles, found, order, classes, cap, limit=answers.CHOICE["limit"], workers=1):
    """Run a plain search with a rule for each puzzle, and return facts: the number of the
    `puzzles`, of the `guesses`, of the guesses taken back (`backs`), of the searches that
    ended with one candidate in each cell (`solved`), and of those that ended at the limit
    of the guesses (`capped`)."""
    form = Form(found, order * order, cap)
    start = (answers.search_tables(found, order), form, limit, classes)
    results = _mapped(_search, list(np.asarray(puzzles)), start, workers)
    facts = {"puzzles": len(results), "guesses": sum(one[0] for one in results)}
    facts |= {"backs": sum(one[1] for one in results)}
    facts |= {"solved": sum(bool(one[2]) for one in results)}
    return facts | {"capped": sum(one[0] >= limit for one in results)}


def states_of(puzzles, start, seeds, workers=1):
    """Run a search for each puzzle, and return facts and the kept states: each state in
    which a search makes a guess and which has candidates of 2 or more patterns.

    `start` has the tables of the searches, the form of the patterns, the limit of the
    guesses of a search, and the classes of the rule of the guesses (`answers.search_tables`,
    `Form`), or None for random guesses: a puzzle then has the random numbers of `seeds` and
    of its place. The facts: the `puzzles`, the `guesses` of their searches, and the searches
    that ended at the limit (`capped_puzzles`)."""
    jobs = [(clues, [*seeds, place]) for place, clues in enumerate(np.asarray(puzzles))]
    results = _mapped(_states, jobs, start, workers)
    fact = {"puzzles": len(jobs), "guesses": sum(guesses for guesses, _ in results)}
    fact |= {"capped_puzzles": sum(guesses >= start[2] for guesses, _ in results)}
    return fact, [state for _, states in results for state in states]


def costs_of(kept, start, seeds, numbers, workers=1):
    """Return the costs of first guesses in `states` of the kept states at most, chosen at
    random with `seeds`: for each state a list of pairs of the code of a pattern and the costs
    of `tried` of its candidates at most, chosen at random. The later guesses of a search
    are those of the rule of `start` (`states_of`), or random ones."""
    drawn = np.random.default_rng([*seeds, 0]).permutation(len(kept))
    jobs = [
        (kept[number], numbers["tried"], [*seeds, 1, place])
        for place, number in enumerate(drawn[: numbers["states"]].tolist())
    ]
    return _mapped(_costs, jobs, start, workers)


def means_of(costs):
    """Return what the costs of `costs_of` give each pattern in each state: the codes of the
    patterns in rising order, the means of the logarithms of the costs (states, patterns),
    with `nan` where a state has no candidate of a pattern, and the number of the first
    guesses of each pattern."""
    codes = sorted({code for state in costs for code, _ in state})
    column = {code: place for place, code in enumerate(codes)}
    means = np.full((len(costs), len(codes)), np.nan)
    firsts = np.zeros(len(codes), dtype=np.int64)
    for place, state in enumerate(costs):
        for code, mine in state:
            means[place, column[code]] = np.mean(np.log(mine))
            firsts[column[code]] += len(mine)
    return codes, means, firsts


def counted_classes(quiz, grids, found, order, seed, workers=1, **numbers):
    """Count the cost of a first guess for each pattern of a candidate, in turns, and return
    the classes of the last turn, the cheapest first, and facts. Return None for the classes
    if a turn says nothing.

    A turn (`turns` of them):

    1. A search runs for each of `puzzles` puzzles of `quiz` at most, chosen at random: the
       same puzzles in each turn. In the first turn its guesses are random. In a later turn
       they are those of the rule of the turn before (`rule_search`). Each state in which a
       search makes a guess, and which has candidates of 2 or more patterns, is kept.
    2. If the first turn keeps fewer than `least` states, the puzzles need too few guesses.
       The count then runs for puzzles with few clues, made from the answers `grids`
       (`answers.few_clues`), in each turn.
    3. For each of `states` kept states at most, chosen at random, `tried` candidates of
       each pattern at most are the first guess of a search, chosen at random. The later
       guesses of the search are as in step 1. A state gives each of its patterns the mean
       of the logarithm of these costs (`means_of`).
    4. The means give the classes of the turn (`classes_of`), which are the rule of the
       next turn.

    The count reads the puzzles and the causes `found`: the causes are the rules of its
    searches, and they give the patterns. In step 2 it reads the answers in the place of
    the puzzles. Its searches are plain searches that are written by hand. It reads no
    teacher: the rule function of the normal search program. `numbers` replaces numbers of
    `NUMBERS`. Each puzzle and each state has random numbers of its own: the result does
    not depend on `workers`, the number of the processes.

    The facts: `cap`, `few_clues`, and `turns`, which has for each turn `puzzles`, `guesses`
    and `capped_puzzles` (the searches of step 1, their guesses, and those that ended at
    the limit), `kept` and `states`, `first_guesses` and `capped` (the searches of step 3,
    and those that ended at the limit), `patterns` (the facts of `classes_of`, with the
    number of the `first_guesses` of each pattern) and `classes`. With puzzles of few clues,
    the first turn also has `guesses_before` and `capped_before`: the guesses of the
    searches of the puzzles themselves, and those of them that ended at the limit.
    """
    unknown = set(numbers) - set(NUMBERS)
    if unknown:
        raise ValueError(f"The count of the classes has no number `{sorted(unknown)[0]}`.")
    numbers = NUMBERS | numbers
    if numbers["least"] < 2:
        raise ValueError("The count needs a `least` of 2 or more: a comparison needs 2 states.")
    form = Form(found, order * order, numbers["cap"])
    tables, limit = answers.search_tables(found, order), numbers["limit"]
    rng = np.random.default_rng([seed, 19])
    chosen = rng.permutation(len(quiz))[: numbers["puzzles"]]
    puzzles = np.asarray(quiz)[chosen]
    facts = {"cap": numbers["cap"], "few_clues": False, "turns": []}
    classes = None
    for turn in range(numbers["turns"]):
        start = (tables, form, limit, classes)
        fact, kept = states_of(puzzles, start, [seed, 19, turn, 1], workers)
        if turn == 0 and len(kept) < numbers["least"]:
            before = {"guesses_before": fact["guesses"]}
            before |= {"capped_before": fact["capped_puzzles"]}
            puzzles = answers.few_clues(np.asarray(grids)[chosen], rng, *numbers["clues"])
            facts["few_clues"] = True
            fact, kept = states_of(puzzles, start, [seed, 19, turn, 2], workers)
            fact |= before
        costs = costs_of(kept, start, [seed, 19, turn, 3], numbers, workers)
        codes, means, firsts = means_of(costs)
        names = [form.name(code) for code in codes]
        classes, patterns = classes_of(means, names, numbers["least"], numbers["clear"])
        for name, count in zip(names, firsts.tolist(), strict=True):
            patterns[name]["first_guesses"] = count
        capped = sum(cost >= limit for state in costs for _, mine in state for cost in mine)
        fact = {"turn": turn} | fact | {"kept": len(kept), "states": len(costs)}
        fact |= {"first_guesses": int(firsts.sum()), "capped": int(capped)}
        facts["turns"].append(fact | {"patterns": patterns, "classes": classes})
        if classes is None:
            break
    return classes, facts
