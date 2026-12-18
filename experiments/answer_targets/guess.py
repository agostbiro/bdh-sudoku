"""Measure what puzzles and their answers say about a guess of the search, and what the
cost of a search says.

    python guess.py size=full seeds=0,1,2
    python guess.py seeds=0

The chain `guess` of the module learns the guess of the teacher: the first cell with two
candidates, or the first cell with more than one if there is none, and its smallest digit.
This script asks if puzzles and their answers can give a guess with no teacher. It trains
no neuron, and it does not run the model. It runs a plain search with other rules of the
guess, and it counts the guesses that the search takes back. So a count is one of a rule in
a plain program: it does not say that a chain of the model can learn the rule. The script
runs on the processor.

The search has the two rules of the model, from the causes that `answers.causes` finds in
the answers of the puzzles of the training. A cause is a set of candidates of which each
answer has exactly one. A candidate that is the last of a cause takes away each candidate
that shares a cause with it, and a cause with no candidate is a conflict. With no conflict
and nothing to take away, the search makes a guess. At a conflict it takes its last guess
back. With the rule of the teacher, it makes the guesses of `search.search`.

A state **fits the answer** if each digit of the answer is a candidate in it. A guess is
**right** if its state fits the answer and it is the digit of the answer: the search of a
puzzle with one answer does not take such a guess back. The **features** of a candidate are
the numbers of the candidates of its four causes: that of its cell, then those of the three
others, in rising order. The script makes three tables with a row for each list of features
that 20 or more candidates have, from the searches of the puzzles of the training:

- `answers`: the share of the candidates that are the digit of the answer, in the states
  that fit the answer and in which the search with the rule of the teacher makes a guess.
  Only the candidates of a cell with more than one count.
- `costs`: the cost of a guess. In random states in which that search makes a guess, each
  of some random candidates is the first guess of a search of its own, which starts at the
  state and ends with an answer or with no guess left to take back. Each later guess is
  that of the teacher. The cost is the number of the guesses of this search. The value of a
  row is the mean of the logarithm of this cost over the cost with the guess of the teacher
  as the first guess. Below 0 is cheaper than the guess of the teacher. The count asks no
  teacher for a target, and it does not read the answer of the puzzle of the state. The
  rules of its searches are the causes, which come from the answers of the puzzles of the
  training. The rule of the teacher is still in the table, in three places: it makes the
  guesses of the searches that give the states, each later guess, and the guess that a cost
  is compared with.
- `costs_random`: the same table with the rule `random` in these three places. No rule of
  the teacher is in it.

The rules of the guess (`RULES`):

- `teacher`: the rule of the teacher. `column` and `shuffled`: this rule with the cells in
  another order, column by column and in a random order that does not change.
- `random`: a random candidate among the candidates of the cells with more than one. The
  bits of the state give its number, so a state has one guess.
- `fewest`: the first cell with the fewest candidates, 2 or more, and its smallest digit.
- `cause`: the first cause with the fewest candidates, 2 or more, and its first candidate.
  The causes of the cells come first.
- `removes`: among the candidates that have a cause with the fewest candidates, 2 or more,
  the one that shares a cause with the most candidates: it takes away the most. The first
  of them.
- `answers`: the candidate with the largest share of the table `answers`, the first of them.
  `answers_if_fits`: this rule in a state that fits the answer, and the rule of the teacher
  in each other state. No model can run this rule: it reads the answer. It shows where the
  rule `answers` loses. `answers_digit`: the cell of the rule of the teacher, and the
  candidate of this cell with the largest share of the table, the first of them.
- `cost`: the candidate with the smallest value of the table `costs`, the first of them.
  `cost_random`: the same with the table `costs_random`.

A line has the numbers of one seed. The seed gives the puzzles and the random draws.

- `causes`: the number of the causes. `puzzles`: the number of the puzzles of the training,
  and of the check.
- `training`: the searches of the puzzles of the training with the rule of the teacher.
  `guesses`, and how many of them were taken back (`backs`). `fits`: the guesses in a state
  that fits the answer, and `right`: how many of these were right. `solved`: the puzzles
  with the answer. `stopped`: the searches with more than 200,000 guesses.
- `cell`: for each number of candidates of a cell, in the states of the table `answers`:
  the candidates that are the digit of the answer (`right`) and all `candidates` of such
  cells, the number of the `cells`, and in how many of them the `smallest` candidate is the
  digit of the answer. Such a cell has one candidate that is the digit of the answer, so
  `right` is the number of the cells.
- `answers`, `costs` and `costs_random`: the tables. `rows` is the number of the rows, and
  `best` has the 8 best rows that 200 or more candidates have: the features, the value, and
  the number of the candidates. `answers` has the number of the `candidates`. A table of
  costs has the number of the `states` and of the `guesses` that it tried, and `cell`: the
  mean value and the number of the guesses for each number of candidates of the cell.
- `random`: the searches of the puzzles of the training with the rule `random`, as
  `training`. The states of the table `costs_random` are states of these searches.
- `check`: the searches of the puzzles of the check with each rule, as `training`. The
  tables are those of the puzzles of the training.

A seed whose answers do not give the causes of the rules of Sudoku has no counts: its line
has `failed`.

The arguments are key=value: `size` (small or full), `seeds`, `puzzles` (2,000 at 81 cells
and 200 at 16), `states` and `tried` (the states of a table of costs, about 8,000 and 500,
and the 24 candidates of each), and `workers` (the processes). For 81 cells the puzzles are
those of `data/train.csv`: the first half for the training and the second for the check. For
16 cells they are made up, and no puzzle of the log needs a guess: the search then has no
guess to count, and each table is empty. With more than one process, the script stops if
the processes do not start in 5 minutes.
"""

import collections
import dataclasses
import json
import multiprocessing
import os
import sys
import zlib

import numpy as np

from bdh_sudoku.backtracking import answers

RULES = ("teacher", "column", "shuffled", "random", "fewest", "cause", "removes")
RULES += ("answers", "answers_if_fits", "answers_digit", "cost", "cost_random")
# The value of a list of features that a table does not have: such a candidate is the last
# choice of a rule with a table.
MISSING = -9.0
# The smallest number of candidates of a row of a table, and of a row of `best`.
LEAST, SHOWN = 20, 200
# The seconds that the processes of a pool have to start.
START = 300


@dataclasses.dataclass(frozen=True)
class Rules:
    """What the search knows of a Sudoku, from the causes of the answers."""

    side: int
    causes: np.ndarray  # (causes, side): the candidates of each cause, the cells first.
    of: np.ndarray  # (candidates, 4): the causes of each candidate, that of its cell first.
    near: np.ndarray  # (candidates, candidates): the two share a cause.
    orders: dict  # The order of the cells of each rule that has one.


def rules_of(found, order, seed=0):
    """Return the `Rules` for the causes that the answers give. The numbers of the
    candidates say which causes are cells (`answers.cause_roles`). `seed` gives the order of
    the cells of the rule `shuffled`."""
    side = order * order
    cells = [len({candidate // side for candidate in cause}) == 1 for cause in found]
    ordered = [cause for cause, cell in zip(found, cells, strict=True) if cell]
    ordered += [cause for cause, cell in zip(found, cells, strict=True) if not cell]
    if {len(cause) for cause in ordered} != {side}:
        raise ValueError("A cause has another number of candidates than a cell has digits.")
    causes = np.array(ordered)
    of = [[] for _ in range(side**3)]
    for number, cause in enumerate(ordered):
        for candidate in cause:
            of[candidate].append(number)
    if {len(mine) for mine in of} != {4} or sum(cells) != side * side:
        raise ValueError("A candidate is not in the cause of a cell and in 3 other causes.")
    member = np.zeros((len(causes), side**3), dtype=np.int32)
    member[np.arange(len(causes))[:, None], causes] = 1
    near = ((member.T @ member) > 0) & ~np.eye(side**3, dtype=bool)
    plain = np.arange(side * side)
    orders = {
        "teacher": plain,
        "column": plain.reshape(side, side).T.reshape(-1),
        "shuffled": np.random.default_rng([seed, 11]).permutation(side * side),
    }
    return Rules(side, causes, np.array(of), near, orders)


def propagate(flat, rules):
    """Take candidates away with the two rules until nothing changes. Return False at a
    conflict. `flat` (candidates,) changes in place."""
    while True:
        counts = flat[rules.causes].sum(axis=1)
        if not counts.all():
            return False
        last = rules.causes[counts == 1]
        placed = np.zeros_like(flat)
        placed[last[flat[last]]] = True
        gone = flat & rules.near[placed].any(axis=0)
        if not gone.any():
            return True
        flat &= ~gone


def features(flat, rules):
    """Return the features of each candidate (candidates, 4): the numbers of the candidates
    of its four causes, that of its cell first and the three others in rising order."""
    mine = flat[rules.causes].sum(axis=1)[rules.of]
    return np.concatenate([mine[:, :1], np.sort(mine[:, 1:], axis=1)], axis=1)


def can_be(flat, rules):
    """Return the candidates that can be a guess: those of a cell with more than one."""
    counts = flat.reshape(-1, rules.side).sum(axis=1)
    return flat & np.repeat(counts > 1, rules.side)


def choose(rule, flat, rules, table=None, fits=False):
    """Return the guess of a rule in a state with a cell that has more than one candidate:
    the number of a candidate. `table` is the table of a rule that has one, and `fits` says
    if the state fits the answer."""
    side = rules.side
    alive = flat.reshape(-1, side)
    counts = alive.sum(axis=1)
    if rule == "answers_if_fits":
        rule = "answers" if fits else "teacher"
    if rule in rules.orders or rule == "answers_digit":
        order = rules.orders.get(rule, rules.orders["teacher"])
        some = counts[order]
        pairs = np.flatnonzero(some == 2)
        cell = int(order[pairs[0] if len(pairs) else np.flatnonzero(some > 1)[0]])
        if rule != "answers_digit":
            return cell * side + int(alive[cell].argmax())
        # The cell of the teacher, and its candidate with the largest share of the table.
        mine = features(flat, rules)[cell * side : (cell + 1) * side].tolist()
        score = [table.get(tuple(row), MISSING) for row in mine]
        return cell * side + int(np.where(alive[cell], score, 2 * MISSING).argmax())
    if rule == "random":
        # A random candidate for a state: the bits of the state give the number.
        can = np.flatnonzero(can_be(flat, rules))
        return int(can[zlib.crc32(np.packbits(flat).tobytes()) % len(can)])
    if rule == "fewest":
        cell = int(np.where(counts > 1, counts, side + 1).argmin())
        return cell * side + int(alive[cell].argmax())
    every = flat[rules.causes].sum(axis=1)
    every = np.where(every > 1, every, side + 1)
    if rule == "cause":
        cause = rules.causes[int(every.argmin())]
        return int(cause[flat[cause]][0])
    can = can_be(flat, rules)
    if rule == "removes":
        least = every[rules.of].min(axis=1)
        can &= least == least[can].min()
        return int(np.where(can, (rules.near & flat).sum(axis=1), -1).argmax())
    if rule not in ("answers", "cost", "cost_random"):
        raise ValueError(f"There is no rule `{rule}`.")
    sign = 1.0 if rule == "answers" else -1.0
    score = np.full(len(flat), 2 * MISSING)
    rows = features(flat, rules)[can].tolist()
    for candidate, mine in zip(np.flatnonzero(can).tolist(), rows, strict=True):
        value = table.get(tuple(mine))
        score[candidate] = MISSING if value is None else sign * value
    return int(score.argmax())


def first_state(clues, rules):
    """Return the first state of a puzzle (candidates,): the clue of a cell is its one
    candidate."""
    side = rules.side
    clues = np.asarray(clues).reshape(-1)
    alive = np.ones((len(clues), side), dtype=bool)
    given = np.flatnonzero(clues)
    alive[given] = False
    alive[given, clues[given] - 1] = True
    return alive.reshape(-1)


def search(
    clues,
    answer,
    rules,
    rule,
    table=None,
    keep=0.0,
    seed=0,
    seen=None,
    limit=200_000,
    events=None,
):
    """Run the search on a puzzle with a rule of the guess. Return its facts (see the text
    of the script) and the states that it kept.

    With `keep`, the search keeps this share of the states in which it makes a guess, at
    random. If `seen` is a counter, the search adds what it sees in the states that fit the
    answer in which it makes a guess (`count`). If `events` is a list, the search adds each
    guess and each guess that it takes back, as `search.search` does.
    """
    side = rules.side
    flat = first_state(clues, rules)
    hot = answers.one_hot(np.asarray(answer).reshape(1, -1), side).reshape(-1)
    rng = np.random.default_rng(seed)
    facts = dict.fromkeys(("guesses", "backs", "fits", "right", "solved", "stopped"), 0)
    stack, kept = [], []
    fine = propagate(flat, rules)
    while True:
        if not fine:
            if not stack:
                return facts, kept
            flat, guess = stack.pop()
            facts["backs"] += 1
            if events is not None:
                events.append(("back", *divmod(guess, side)))
            flat[guess] = False
        else:
            if flat.sum() == len(flat) // side:
                facts["solved"] = int((flat == hot).all())
                return facts, kept
            if facts["guesses"] >= limit:
                facts["stopped"] = 1
                return facts, kept
            fits = bool(flat[hot].all())
            guess = choose(rule, flat, rules, table, fits)
            facts["guesses"] += 1
            if events is not None:
                events.append(("guess", *divmod(guess, side)))
            if fits:
                facts["fits"] += 1
                facts["right"] += int(hot[guess])
                if seen is not None:
                    count(flat, hot, rules, seen)
            if keep and rng.random() < keep:
                kept.append(flat.copy())
            stack.append((flat.copy(), guess))
            cell = guess // side
            flat[cell * side : (cell + 1) * side] = False
            flat[guess] = True
        fine = propagate(flat, rules)


def count(flat, hot, rules, seen):
    """Add a state that fits the answer to a counter. For each candidate of a cell with more
    than one: the pair of its features and of True if it is right. For each such cell: the
    pair of the number of its candidates and of True if its smallest candidate is right."""
    can = can_be(flat, rules)
    rows = zip(features(flat, rules)[can].tolist(), hot[can].tolist(), strict=True)
    seen.update((tuple(mine), right) for mine, right in rows)
    alive = flat.reshape(-1, rules.side)
    numbers = alive.sum(axis=1)
    smallest = alive.argmax(axis=1) == hot.reshape(-1, rules.side).argmax(axis=1)
    cells = zip(numbers[numbers > 1].tolist(), smallest[numbers > 1].tolist(), strict=True)
    seen.update(cells)


def cost_of(state, first, rules, later="teacher", limit=20_000):
    """Return the cost of a first guess in a state: the number of the guesses of a search
    that starts at the state with this guess and ends with an answer or with no guess left
    to take back. Each later guess is that of the rule `later`, which has no table. More
    than `limit` guesses count as `limit`."""
    side = rules.side
    flat = state.copy()
    stack, guesses, fine = [], 0, True
    while True:
        if not fine:
            if not stack:
                return guesses
            flat, guess = stack.pop()
            flat[guess] = False
        else:
            if flat.sum() == len(flat) // side or guesses >= limit:
                return guesses
            guess = first if guesses == 0 else choose(later, flat, rules)
            guesses += 1
            stack.append((flat.copy(), guess))
            cell = guess // side
            flat[cell * side : (cell + 1) * side] = False
            flat[guess] = True
        fine = propagate(flat, rules)


def costs_of(state, rules, tried, seed, later="teacher"):
    """Return the costs of some random first guesses of a state: for each of `tried`
    candidates at most, its features and the logarithm of its cost over the cost of the
    guess of the rule `later`. This rule also makes each later guess."""
    rng = np.random.default_rng(seed)
    base = cost_of(state, choose(later, state, rules), rules, later)
    mine = features(state, rules)
    rows = []
    for candidate in rng.permutation(np.flatnonzero(can_be(state, rules)))[:tried].tolist():
        cost = cost_of(state, candidate, rules, later)
        rows.append((tuple(mine[candidate].tolist()), float(np.log(cost / base))))
    return rows


# The rules of the search of a process of the pool (`_start`).
_RULES = None


def _start(rules):
    global _RULES
    _RULES = rules


def _search(job):
    clues, answer, rule, table, keep, seed, collect = job
    seen = collections.Counter() if collect else None
    facts, kept = search(clues, answer, _RULES, rule, table, keep, seed, seen)
    return facts, kept, seen


def _costs(job):
    state, tried, seed, later = job
    return costs_of(state, _RULES, tried, seed, later)


def _map(pool, function, jobs, rules):
    """Run a function on each job: in the processes of the pool, or here with no pool."""
    if pool is None:
        _start(rules)
        return [function(job) for job in jobs]
    return pool.map(function, jobs, chunksize=4)


def run(pool, rules, puzzles, grids, rule, table=None, keep=0.0, seed=0, collect=False):
    """Run the search on each puzzle. Return the sums of the facts, the states that the
    searches kept and the counter of the candidates (see `search`)."""
    jobs = [
        (clues, answer, rule, table, keep, [seed, 3, number], collect)
        for number, (clues, answer) in enumerate(zip(puzzles, grids, strict=True))
    ]
    total, kept, seen = collections.Counter(), [], collections.Counter()
    for facts, states, counted in _map(pool, _search, jobs, rules):
        total.update(facts)
        kept += states
        seen.update(counted or {})
    names = ("guesses", "backs", "fits", "right", "solved", "stopped")
    return {name: int(total[name]) for name in names}, kept, seen


def best(table, numbers, largest):
    """Return the 8 best rows of a table among those with `SHOWN` or more candidates: the
    features, the value and the number of the candidates."""
    rows = [(mine, value) for mine, value in table.items() if numbers[mine] >= SHOWN]
    rows.sort(key=lambda row: (-row[1] if largest else row[1], row[0]))
    return [[list(mine), round(value, 4), int(numbers[mine])] for mine, value in rows[:8]]


def answer_table(seen):
    """Return the table `answers`, the counts for each number of candidates of a cell, and
    the facts of the table, from the counter of the searches (`count`)."""
    right, every = collections.Counter(), collections.Counter()
    cell = collections.defaultdict(collections.Counter)
    for (mine, hit), number in seen.items():
        if type(mine) is tuple:
            # A candidate with these features: `hit` says if it is right.
            every[mine] += number
            right[mine] += number * hit
            cell[mine[0]].update({"right": number * hit, "candidates": number})
        else:
            # A cell with this number of candidates: `hit` says if its smallest one is right.
            cell[mine].update({"smallest": number * hit, "cells": number})
    table = {mine: right[mine] / every[mine] for mine in every if every[mine] >= LEAST}
    names = ("right", "candidates", "smallest", "cells")
    cell = {str(mine): {name: int(cell[mine][name]) for name in names} for mine in sorted(cell)}
    facts = {"rows": len(table), "candidates": int(sum(every.values()))}
    return table, cell, facts | {"best": best(table, every, largest=True)}


def cost_table(pool, rules, states, tried, seed, later="teacher"):
    """Return a table of costs and its facts, for some states of the searches with the rule
    `later`: `costs` for the rule of the teacher, and `costs_random` for the rule `random`."""
    draw = 4 if later == "teacher" else 5
    jobs = [(state, tried, [seed, draw, number], later) for number, state in enumerate(states)]
    sums, numbers = collections.Counter(), collections.Counter()
    for rows in _map(pool, _costs, jobs, rules):
        for mine, value in rows:
            sums[mine] += value
            numbers[mine] += 1
    table = {mine: sums[mine] / numbers[mine] for mine in numbers if numbers[mine] >= LEAST}
    cell = {}
    for mine in sorted(numbers):
        value, both = cell.get(str(mine[0]), (0.0, 0))
        cell[str(mine[0])] = [value + sums[mine], both + int(numbers[mine])]
    cell = {count: [round(value / both, 4), both] for count, (value, both) in cell.items()}
    facts = {"states": len(states), "guesses": int(sum(numbers.values())), "rows": len(table)}
    return table, facts | {"cell": cell, "best": best(table, numbers, largest=False)}


def measure(order, puzzles, states, tried, seed, workers=1):
    """Return the line of a seed (see the text of the script), with the searches in
    `workers` processes."""
    mine, grids = answers.puzzles_of(order, puzzles, seed)
    fresh, fresh_grids = answers.puzzles_of(order, puzzles, seed, fresh=True)
    try:
        found, _ = answers.causes(grids, order)
    except answers.TooFew as error:
        return {"seed": seed, "failed": str(error)}
    if found != answers.known_causes(order):
        text = "The causes are not those of the rules of Sudoku: the search needs more answers."
        return {"seed": seed, "failed": text}
    rules = rules_of(found, order, seed)
    if workers == 1:
        return _measure(None, rules, (mine, grids), (fresh, fresh_grids), states, tried, seed)
    # New processes from a server with one thread: a copy of this process could stop for
    # ever at a lock that another thread of it holds.
    with multiprocessing.get_context("forkserver").Pool(workers, _start, (rules,)) as pool:
        try:
            # A process that cannot load this script ends at once, and the pool starts
            # another one for ever: without this check, the first work would wait for ever.
            pool.apply_async(os.getpid).get(timeout=START)
        except multiprocessing.TimeoutError:
            raise SystemExit(f"The processes did not start in {START} seconds.") from None
        return _measure(pool, rules, (mine, grids), (fresh, fresh_grids), states, tried, seed)


def _measure(pool, rules, training, check, states, tried, seed):
    line = {"seed": seed, "causes": len(rules.causes), "puzzles": len(training[0])}
    line["training"], _, seen = run(pool, rules, *training, "teacher", collect=True)
    by_answers, line["cell"], line["answers"] = answer_table(seen)
    keep = min(1.0, states / max(1, line["training"]["guesses"]))
    _, kept, _ = run(pool, rules, *training, "teacher", keep=keep, seed=seed)
    by_cost, line["costs"] = cost_table(pool, rules, kept, tried, seed)
    # The same table with no rule of the teacher: the rule `random` makes the states, each
    # later guess, and the guess that a cost is compared with.
    line["random"], _, _ = run(pool, rules, *training, "random")
    keep = min(1.0, states / max(1, line["random"]["guesses"]))
    _, kept, _ = run(pool, rules, *training, "random", keep=keep, seed=seed)
    by_random, line["costs_random"] = cost_table(pool, rules, kept, tried, seed, "random")
    tables = {"answers": by_answers, "answers_if_fits": by_answers, "cost": by_cost}
    tables |= {"answers_digit": by_answers, "cost_random": by_random}
    line["check"] = {
        rule: run(pool, rules, *check, rule, tables.get(rule))[0] for rule in RULES
    }
    return line


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    numbers = {"puzzles": 2000, "states": 8000} if full else {"puzzles": 200, "states": 500}
    numbers |= {"tried": 24, "workers": min(40, os.cpu_count() or 1)}
    numbers = {name: int(options.pop(name, value)) for name, value in numbers.items()}
    if options:
        raise SystemExit(f"There is no key `{sorted(options)[0]}`.")
    if len(set(seeds)) < len(seeds):
        raise SystemExit("A seed is there twice.")
    if min(numbers.values()) < 1:
        raise SystemExit("Each number is 1 or more.")
    shown = {name: value for name, value in numbers.items() if name != "workers"}
    print(f"{'full' if full else 'small'} size, {shown}", flush=True)
    for seed in seeds:
        print(json.dumps(measure(3 if full else 2, seed=seed, **numbers)), flush=True)


if __name__ == "__main__":
    main()
