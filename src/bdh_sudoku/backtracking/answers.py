"""Puzzles of Sudoku and their answers as the source of a training, with no teacher.

In `trained.py` and in most trainings of `inner.py`, the teacher gives the target of each
example: the rule function of a normal search program (`trained.sudoku_roles`), which knows
the rows, the columns and the boxes. The functions here make examples from puzzles and their
answers, and no function here calls that rule function.

- `causes` reads a list of answers and returns the **causes** of a conflict: the sets of
  candidates of which each answer has exactly one. For Sudoku these are the candidates of a
  cell, and those of a digit in a row, a column or a box. The search is told this form of a
  cause. It is not told what a row or a box is.
- `random_states` makes random states from puzzles and their answers. A state says which
  digits are still candidates of each cell.
- `cause_roles` gives the roles of rule neurons in a state from the causes: `sound` is 0 if
  each candidate of a cause is 0, and the neurons that remove candidates count the causes
  in which another candidate is the last one. The answers give which candidates share a
  cause. The sums of `cause_roles` are written by hand.
- `guess_costs` counts the cost of a first guess: the number of guesses of a plain search
  that has the causes as its rules and starts with this guess. It says in which of two
  classes of cells a guess costs less: a cell with 2 candidates, or a cell with more. The
  two classes are chosen by hand. `guess_roles` gives the roles of a guess for an order
  of the two classes.
- `choice_costs` counts the same cost for the four classes of a candidate of `choice.py`,
  which read each of the four causes of a candidate. It gives the order of the classes,
  the cheapest first, or no order. The model of `circuit.build` with this order chooses
  its guess with it. The four classes are chosen by hand.
- `choice_states` makes random states for the choice of the cell of a guess: random
  numbers of candidates, with no puzzle. They are made by hand for the rule of a guess,
  and `trained.py` has the function that makes them. They are for a control: a lesson of
  the module has none.

For 16 cells the puzzles are made up (`unique_puzzles`). For 81 cells they are puzzles of
`data/train.csv`, which have one answer each (`dataset_puzzles`). No function reads
`data/test.csv`. `inner.py` uses these functions for a chain whose `Chain.source` is
"answers", and the scripts of `experiments/answer_targets` use them for their tries.
"""

import itertools
import multiprocessing

import numpy as np

from bdh_sudoku import data
from bdh_sudoku.backtracking import choice, trained
from bdh_sudoku.paths import REPO_DIR

TRAIN_FILE = REPO_DIR / "data" / "train.csv"


class TooFew(ValueError):
    """The search for the causes needs more answers than it got."""


def solutions(puzzle, order, limit=2):
    """Return the number of grids that fit a puzzle, and `limit` at most. This is a plain
    search with the rules of Sudoku. It makes the puzzles of the training: a puzzle with one
    answer. It gives no target."""
    side = order * order
    grid = [int(value) for value in puzzle]
    rows, columns, boxes = [0] * side, [0] * side, [0] * side

    def places(cell):
        row, column = divmod(cell, side)
        return row, column, (row // order) * order + column // order

    for cell, value in enumerate(grid):
        if value:
            row, column, box = places(cell)
            bit = 1 << (value - 1)
            if (rows[row] | columns[column] | boxes[box]) & bit:
                return 0
            rows[row] |= bit
            columns[column] |= bit
            boxes[box] |= bit
    whole = (1 << side) - 1

    def walk():
        best, free, fewest = None, 0, side + 1
        for cell, value in enumerate(grid):
            if not value:
                row, column, box = places(cell)
                options = whole & ~(rows[row] | columns[column] | boxes[box])
                number = bin(options).count("1")
                if number == 0:
                    return 0
                if number < fewest:
                    best, free, fewest = cell, options, number
        if best is None:
            return 1
        row, column, box = places(best)
        total = 0
        for digit in range(side):
            bit = 1 << digit
            if free & bit:
                grid[best] = digit + 1
                rows[row] |= bit
                columns[column] |= bit
                boxes[box] |= bit
                total += walk()
                grid[best] = 0
                rows[row] &= ~bit
                columns[column] &= ~bit
                boxes[box] &= ~bit
                if total >= limit:
                    break
        return total

    return min(limit, walk())


def unique_puzzles(count, order, seed, least=0.25, most=0.7):
    """Return `count` made-up puzzles with one answer each, and their answers: the puzzles
    of `trained.sudoku_puzzles` that have one answer and two or more cells with no clue."""
    puzzles, grids, batch = [], [], 0
    while len(puzzles) < count:
        some, answers = trained.sudoku_puzzles(2 * count, order, [seed, batch], least, most)
        for puzzle, answer in zip(some, answers, strict=True):
            if (puzzle == 0).sum() >= 2 and solutions(puzzle, order) == 1:
                puzzles.append(puzzle)
                grids.append(answer)
        batch += 1
        if batch > 200:
            raise ValueError("Too few made-up puzzles have one answer.")
    return np.stack(puzzles[:count]), np.stack(grids[:count])


def dataset_lines(count, seed, begin, end):
    """Return the numbers of `count` puzzles of `data/train.csv`, in rising order: chosen at
    random among the puzzles from `begin` to `end` of the file, where the first puzzle has
    the number 0 and `end` is the first number that is not among them. The function does
    not read the file."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(np.arange(begin, end), count, replace=False))


def dataset_puzzles(count, seed, begin=0, end=None):
    """Return `count` puzzles of `data/train.csv` and their answers, chosen at random among
    the puzzles from `begin` to `end` of the file (`dataset_lines`). A puzzle of this file
    has one answer."""
    puzzles = data.load_train(TRAIN_FILE)
    clues, answers = np.asarray(puzzles.clues), np.asarray(puzzles.solutions)
    chosen = dataset_lines(count, seed, begin, len(clues) if end is None else end)
    return clues[chosen].reshape(count, -1), answers[chosen].reshape(count, -1)


def puzzles_of(order, count, seed, fresh=False):
    """Return puzzles with one answer for a training (or, with `fresh`, puzzles for a check),
    and their answers. For 81 cells they are puzzles of `data/train.csv`: the first half of
    the file for a training, the second for a check. For 16 cells they are made up, and
    those for a check are made with another seed: a puzzle of the training can come again
    there, and the answers of both are among the few grids that `trained.sudoku_puzzles`
    makes (96 in 2,000 answers)."""
    if order == 2:
        return unique_puzzles(count, order, seed + (5 if fresh else 0))
    if order == 3:
        half = most_puzzles(order)
        if fresh:
            return dataset_puzzles(count, seed, half, None)
        return dataset_puzzles(count, seed, 0, half)
    raise ValueError("The puzzles are for a Sudoku of 16 or of 81 cells.")


def most_puzzles(order):
    """Return the largest number of puzzles that `puzzles_of` has for a training: the
    first half of `data/train.csv` for 81 cells. None says that there is no such number:
    the puzzles of 16 cells are made up."""
    return data.TRAIN_PUZZLES // 2 if order == 3 else None


def one_hot(grids, side):
    """Return the grids as states (grids, cells, side): the digit of a cell is its one
    candidate."""
    grids = np.asarray(grids)
    return grids[:, :, None] == np.arange(1, side + 1)[None, None, :]


def random_states(puzzles, grids, order, count, seed, crowd=0.0, part=50_000):
    """Return `count` random states made from the puzzles and their answers: the states
    (count, cells, side) and the number of the puzzle of each state.

    There are three kinds, a third of the states each:

    0. The answer with random more candidates: in a half of them in each cell, and in the
       other half only in the cells with no clue. Such a state fits the answer.
    1. A state inside the puzzle in which one or more cells with no clue lack the digit of
       the answer. Each other candidate of the puzzle is there at random. In a half of
       these states, each such cell has one other digit for sure, as after a wrong guess.
    2. An end inside the puzzle that is not the answer: one or more cells with no clue have
       another digit or no candidate, and each other cell has the digit of the answer.

    The share of the random candidates differs from state to state, from none to all. In the
    states of the kind 1 it is `crowd` or more. With few candidates, such a state mostly
    shows that it is dead: a cell is empty, or a digit has no place in a unit. With many, it
    mostly does not.
    """
    side = order * order
    cells = side * side
    puzzles, grids = np.asarray(puzzles), np.asarray(grids)
    if count <= 0:
        return np.zeros((0, cells, side), dtype=bool), np.zeros(0, dtype=np.int64)
    states, owners = [], []
    for begin in range(0, count, part):
        rng = np.random.default_rng([seed, begin])
        number = min(part, count - begin)
        owner = rng.integers(len(puzzles), size=number)
        hot = one_hot(grids[owner], side)
        clue = puzzles[owner] > 0
        within = np.where(clue[:, :, None], hot, True)
        kind = (begin + np.arange(number)) % 3
        noise = rng.random((number, cells, side)) < rng.random((number, 1, 1)) ** 2
        everywhere = rng.random((number, 1, 1)) < 0.5
        more = hot | (noise & (within | everywhere))
        # The cells that change: one cell with no clue, and more of them at random.
        forced = (rng.random((number, cells)) * ~clue).argmax(axis=1)
        change = (rng.random((number, cells)) < 0.3 * rng.random((number, 1))) & ~clue
        change[np.arange(number), forced] = True
        # Another digit than the answer for each cell.
        shift = rng.integers(1, side, size=(number, cells))
        other = one_hot((grids[owner] - 1 + shift) % side + 1, side)
        thick = crowd + (1 - crowd) * rng.random((number, 1, 1)) ** 2
        crowded = rng.random((number, cells, side)) < thick
        guess = change & (rng.random((number, 1)) < 0.5)
        lacks = (hot & ~change[:, :, None]) | (crowded & within & ~hot)
        lacks |= other & guess[:, :, None]
        # In an end, a cell that changes has this other digit or no candidate.
        empty = rng.random((number, cells)) < 0.5
        ends = np.where(change[:, :, None], other & ~empty[:, :, None], hot)
        state = np.where((kind == 0)[:, None, None], more, lacks)
        state = np.where((kind == 2)[:, None, None], ends, state)
        states.append(state)
        owners.append(owner)
    return np.concatenate(states), np.concatenate(owners)


def causes(grids, order, limit=100_000):
    """Return the causes of a conflict that the answers give, and facts of the search.

    A **cause** is a set of candidates of which each answer has exactly one. If each of them
    is 0 in a state, no answer of the search fits the state: a conflict. The search reads
    the answers only. It knows no row, no column and no box.

    The search goes through the answers. It takes the answer with the fewest candidates
    that it can still choose, among the answers with no chosen candidate. A cause has
    exactly one candidate of this answer, so the search tries each of them in turn. A
    chosen candidate takes away each answer that has it, and each candidate that is in one
    answer with it: a cause does not have two candidates of one answer. When no answer is
    left, the chosen candidates are a cause. When an answer has no candidate left, the
    search goes back. This is a search for each exact cover of the answers. Each cause
    comes once, because the order of the answers gives the order of its candidates.

    With few answers, a set can have one candidate in each of them by chance, and the
    search returns more sets than the puzzle has causes. `known_causes` gives the causes
    of Sudoku for a check. More than `limit` sets are a `TooFew`, which is a
    `ValueError`: the answers are too few. So is a candidate that no answer has.

    The causes are lists of the numbers of their candidates (cell * side + digit), in the
    order of their candidates. The facts: `answers` and `distinct` (the number of answers,
    and of different ones), `pairs_apart` (the pairs of candidates that no answer has
    both), `steps` (the candidates that the search tried), `causes` and `sizes` (the
    number of causes, and their sizes). The search does not prove that a cause holds for
    an answer that it did not get.
    """
    side = order * order
    return causes_of(one_hot(grids, side).reshape(len(grids), -1), limit)


def causes_of(used, limit=100_000):
    """Return the causes that a table of answers gives, and facts of the search: the search
    of `causes`, for the answers of each task. `used` (answers, candidates) is True for a
    candidate that the answer has. A cause is a list of the numbers of its candidates:
    the columns of the table. `sat_answers.causes` calls it with the answers of formulas:
    a candidate is then a literal that is true in the answer."""
    used = np.asarray(used, dtype=bool)
    if not used.any(axis=0).all():
        raise TooFew("A candidate is in no answer: the search needs more answers.")
    numbers = used.astype(np.float32)
    together = (numbers.T @ numbers) > 0
    found, facts = [], {"answers": len(used), "distinct": len(np.unique(used, axis=0))}
    facts |= {"pairs_apart": int((~together).sum()) // 2, "steps": 0}

    def walk(chosen, left, free):
        if not len(left):
            found.append(sorted(chosen))
            if len(found) > limit:
                raise TooFew(f"More than {limit} sets: the search needs more answers.")
            return
        choices = numbers[left] @ free.astype(np.float32)
        if not choices.min():
            return
        answer = left[int(choices.argmin())]
        for candidate in np.flatnonzero(used[answer] & free).tolist():
            facts["steps"] += 1
            walk(chosen + [candidate], left[~used[left, candidate]], free & ~together[candidate])

    walk([], np.arange(len(used)), np.ones(used.shape[1], dtype=bool))
    found.sort()
    facts |= {"causes": len(found), "sizes": sorted({len(cause) for cause in found})}
    return found, facts


def known_causes(order):
    """Return the causes of a conflict of Sudoku, from the rules of the puzzle: the
    candidates of a cell, and those of a digit in the cells of a row, of a column and of a
    box. No training and no plain search reads it. It is for the checks, and for a model
    whose Sudoku has the net of `relayed.py` and no score yet (`circuit.rules` with a form):
    the net of such a model has the graph of these causes until a training gives its blocks
    the graph of the causes that it found, which must be the same causes."""
    side = order * order
    units = [[row * side + column for column in range(side)] for row in range(side)]
    units += [[row * side + column for row in range(side)] for column in range(side)]
    for box in range(side):
        top, left = order * (box // order), order * (box % order)
        units.append([(top + i) * side + left + j for i in range(order) for j in range(order)])
    known = [[cell * side + digit for digit in range(side)] for cell in range(side * side)]
    for unit in units:
        known += [sorted(cell * side + digit for cell in unit) for digit in range(side)]
    return sorted(known)


def misfits(grids, found, order):
    """Return the number of pairs of an answer and a cause in which the answer does not have
    exactly one candidate of the cause. With answers that the search did not get, this is a
    check of the causes: it must be 0."""
    used = one_hot(grids, order * order).reshape(len(grids), -1)
    return sum(int((used[:, cause].sum(axis=1) != 1).sum()) for cause in found)


def cause_off(states, found, part=100_000):
    """Return for each state if a cause is 0 in it: each candidate of the cause is 0."""
    states = np.asarray(states)
    flat = states.reshape(len(states), -1)
    members = np.zeros((len(found), flat.shape[1]), dtype=np.float32)
    for number, cause in enumerate(found):
        members[number, cause] = 1
    off = np.zeros(len(flat), dtype=bool)
    for begin in range(0, len(flat), part):
        ones = flat[begin : begin + part].astype(np.float32) @ members.T
        off[begin : begin + part] = (ones == 0).any(axis=1)
    return off


def alone_states(found, width):
    """Return the states with one cause alone, as `inner._cause_sites` makes them: for each
    cause, the state with each candidate of the cause at 0 and each other candidate at 1,
    and this state with one candidate of the cause at 1. Return also if a cause is 0 in
    each of them: in the first state of each cause only."""
    members = np.array(found)
    alone = np.ones((len(members), 1 + members.shape[1], width), dtype=bool)
    alone[np.arange(len(members))[:, None], :, members] = False
    one = np.arange(members.shape[1])
    alone[np.arange(len(members))[:, None], 1 + one[None, :], members] = True
    off = np.zeros((len(members), 1 + members.shape[1]), dtype=bool)
    off[:, 0] = True
    return alone.reshape(-1, width), off.reshape(-1)


def cause_roles(cand, recall, decide, found, order, part=20_000):
    """Return roles of the rule neurons of Sudoku in some states, from the causes of the
    answers. The function does not call the teacher, and it has no row, no column and no
    box: the causes say which candidates belong together. It is not free of the rules of
    Sudoku: the sums below are the hand-written rule of the removal of candidates, and the
    numbers of the candidates say which causes are cells. `cand`, `recall` and `decide` are
    tables (states, candidates): the candidates that are alive, the clues, and the guess
    (see `trained.sudoku_roles`).

    A candidate is **single** in a cause if it is alive and no other candidate of the
    cause is. A cause of a cell has the candidates of one cell: the numbers of the
    candidates say which they are (cell * side + digit). The roles:

    - `sound`: no cause has each of its candidates at 0.
    - `naked`: the candidate is single in the cause of its cell.
    - `hidden`: the number of the other causes in which the candidate is single. For the
      teacher, this is the sum of `hidden_row`, `hidden_column` and `hidden_box`: the
      answers do not say which cause is a row.
    - `causes`: the number of the causes that remove the candidate. For each other
      candidate that shares a cause of no cell with it: the number of the causes in which
      that candidate is single. For each other candidate of its cell: the number of the
      causes of no cell in which that candidate is single, and 1 more if it is a clue, and
      1 more if it is the guess.

    The answers give which candidates share a cause. The sums are written by hand: they are
    the rule of `trained.sudoku_roles`, with the causes of the answers in the place of the
    rows, the columns and the boxes. A cell counts in another way than the other causes
    there, and so it does here.
    """
    side = order * order
    members = np.zeros((len(found), side**3), dtype=np.float32)
    for number, cause in enumerate(found):
        members[number, cause] = 1
    cells = np.array([len({candidate // side for candidate in cause}) == 1 for cause in found])
    eye = np.eye(side**3, dtype=np.float32)
    near = ((members[~cells].T @ members[~cells]) > 0).astype(np.float32) * (1 - eye)
    same_cell = ((members[cells].T @ members[cells]) > 0).astype(np.float32) * (1 - eye)
    parts = {"sound": [], "naked": [], "hidden": [], "causes": []}
    for begin in range(0, len(cand), part):
        alive = np.asarray(cand[begin : begin + part], dtype=np.float32)
        # A cause with one alive candidate: this candidate is single in it.
        alone = ((alive @ members.T) == 1).astype(np.float32)
        naked = alive * (alone[:, cells] @ members[cells])
        hidden = alive * (alone[:, ~cells] @ members[~cells])
        own = hidden + np.asarray(recall[begin : begin + part], dtype=np.float32)
        own = own + np.asarray(decide[begin : begin + part], dtype=np.float32)
        parts["sound"].append(((alive @ members.T) > 0).all(axis=1, keepdims=True))
        parts["naked"].append(naked)
        parts["hidden"].append(hidden)
        parts["causes"].append((naked + hidden) @ near + own @ same_cell)
    return {name: np.concatenate(values).astype(np.int64) for name, values in parts.items()}


def marks(count, order, seed):
    """Return random clues and a random guess for `count` states: two tables (count, cells,
    side). A tenth of the states have clues: a random digit in 3 of 10 cells. In 3 of 10
    states one random candidate is the guess. These are the shares of the random states of
    the module (`trained.sudoku_random`). The marks do not depend on the candidates."""
    side = order * order
    cells = side * side
    rng = np.random.default_rng([seed, 7])
    digits = np.arange(side)
    recall = np.zeros((count, cells, side), dtype=bool)
    some = np.flatnonzero(rng.random(count) < 0.1)
    digit = rng.integers(side, size=(len(some), cells))
    given = rng.random((len(some), cells)) < 0.3
    recall[some] = (digits == digit[:, :, None]) & given[:, :, None]
    decide = np.zeros_like(recall)
    some = np.flatnonzero(rng.random(count) < 0.3)
    decide[some, rng.integers(cells, size=len(some)), rng.integers(side, size=len(some))] = True
    return recall, decide


# ---- The guess: a plain search, and the cost of a first guess ---------------------------------

# The numbers of `guess_costs`: the most puzzles whose searches give the states, the most
# states, the first guesses of a class in a state, the most guesses of a search, the fewest
# states that a result needs, and how many times its error the difference of the two classes
# must be. `clues` is for a puzzle with few clues: each cell keeps its digit with a chance,
# which is random for a puzzle, from the first number to the second.
GUESS = {"puzzles": 200, "states": 400, "tried": 6, "limit": 20_000, "least": 30, "clear": 3.0}
GUESS |= {"clues": (0.1, 0.3)}
# A mean of the gaps of the count that is this near 0 is 0 (`guess_costs`).
TIE = 1e-9
# The classes of the cells of a guess: a cell with 2 candidates, and a cell with more.
CLASSES = ("pair", "more")


def search_tables(found, order):
    """Return what a plain search reads from the causes: the causes as a table (causes,
    side), and for each candidate the candidates that share a cause with it (candidates,
    candidates). A cause with another number of candidates than a cell has digits is a
    `ValueError`."""
    side = order * order
    if {len(cause) for cause in found} != {side}:
        raise ValueError("A cause has another number of candidates than a cell has digits.")
    causes = np.array(found)
    members = np.zeros((len(causes), side**3), dtype=np.int32)
    members[np.arange(len(causes))[:, None], causes] = 1
    near = ((members.T @ members) > 0) & ~np.eye(side**3, dtype=bool)
    return causes, near


def settle(flat, tables):
    """Take candidates away from a state until nothing changes: a candidate that is the last
    one of a cause takes away each candidate that shares a cause with it. Return False if a
    cause has no candidate left: a conflict. `flat` (candidates,) changes in place. These
    are the two rules of the model: the removal of candidates, and the conflict."""
    causes, near = tables
    while True:
        counts = flat[causes].sum(axis=1)
        if not counts.all():
            return False
        last = causes[counts == 1]
        placed = np.zeros_like(flat)
        placed[last[flat[last]]] = True
        gone = flat & near[placed].any(axis=0)
        if not gone.any():
            return True
        flat &= ~gone


def clue_state(clues, side):
    """Return the first state of a puzzle (candidates,): a cell with a clue has this digit
    only, and each other cell has each digit."""
    clues = np.asarray(clues).reshape(-1)
    flat = np.ones((len(clues), side), dtype=bool)
    given = np.flatnonzero(clues)
    flat[given] = False
    flat[given, clues[given] - 1] = True
    return flat.reshape(-1)


def random_search(state, tables, side, rng, limit, first=None, seen=None):
    """Run a plain search with random guesses from a state, and return the number of its
    guesses.

    The search takes candidates away (`settle`). At a conflict it takes its last guess back:
    the state before the guess comes again, without the candidate of the guess. With no
    conflict it makes a guess: a random candidate of a cell with more than one, which then
    is the only candidate of its cell. It ends with one candidate in each cell, with no
    guess left to take back, or after `limit` guesses.

    With `first`, the first guess is this candidate. `seen` is a list that gets a copy of
    each state in which the search makes a guess. No answer and no teacher is read: the
    causes are the rules of the search.
    """
    flat = np.array(state, dtype=bool)
    stack, guesses, fine = [], 0, settle(flat, tables)
    while True:
        if not fine:
            if not stack:
                return guesses
            flat, guess = stack.pop()
            flat[guess] = False
        else:
            if flat.sum() == side * side or guesses >= limit:
                return guesses
            if seen is not None:
                seen.append(flat.copy())
            guess = first
            if guesses or first is None:
                counts = flat.reshape(-1, side).sum(axis=1)
                guess = int(rng.choice(np.flatnonzero(flat & np.repeat(counts > 1, side))))
            guesses += 1
            stack.append((flat.copy(), guess))
            cell = guess // side
            flat[cell * side : (cell + 1) * side] = False
            flat[guess] = True
        fine = settle(flat, tables)


def few_clues(grids, rng, least, most):
    """Return a puzzle with few clues for each answer. A puzzle has a chance of its own,
    random from `least` to `most`, and each cell of its answer keeps its digit with this
    chance: the number of the clues is random too. Such a puzzle can have more than one
    answer."""
    grids = np.asarray(grids)
    share = rng.uniform(least, most, size=(len(grids), 1))
    return grids * (rng.random(grids.shape) < share)


def _classes(state, side):
    """Return for each candidate of a state if its cell is of each class of `CLASSES`."""
    counts = np.repeat(np.asarray(state).reshape(-1, side).sum(axis=1), side)
    return {"pair": counts == 2, "more": counts > 2}


def guess_costs(quiz, grids, found, order, seed, **numbers):
    """Count what a first guess costs in a cell with 2 candidates and in a cell with more.
    Return the class in which it costs less (a name of `CLASSES`), or None if the count does
    not say, and facts.

    The **cost** of a first guess in a state is the number of the guesses of a search that
    starts at the state with this guess, makes each later guess at random, and ends with an
    answer or with no guess left to take back (`random_search`). The count:

    1. A search with random guesses runs for each of `puzzles` puzzles of `quiz` at most,
       chosen at random. Each state in which a search makes a guess, and which has cells of
       both classes, is kept.
    2. If fewer than `least` states are kept, the puzzles need too few guesses. The same
       count then runs for puzzles with few clues, made from the answers `grids`
       (`few_clues`): a puzzle of 16 cells with one answer needs no guess.
    3. For each of `states` kept states at most, chosen at random, `tried` candidates of
       each class at most are the first guess of a search, chosen at random. The **gap**
       of a state is the mean of the logarithm of the cost in its cells with 2 candidates,
       less that in its cells with more.
    4. The result is "pair" if the mean of the gaps is below 0 by more than `clear` times
       its error, and "more" if it is above 0 by as much. Else, and with fewer than `least`
       states, it is None. A mean of the gaps within `TIE` of 0 is 0: the means of equal
       costs can differ by the rounding of their sums.

    The count reads the puzzles and the causes `found`: the causes are the rules of its
    searches. In step 2 it reads the answers in the place of the puzzles: the puzzles with
    few clues are made from them. It reads no teacher. The two classes are chosen by hand:
    they are what the chain `guess` of the module tells apart. `numbers` replaces numbers
    of `GUESS`.

    The facts: `puzzles` and `guesses` (the puzzles of the searches and their guesses),
    `few_clues` (the puzzles are those of step 2; `guesses_before` is then the number of the
    guesses of step 1), `kept` and `states` (the kept states, and those of step 3),
    `first_guesses` and `capped` (the searches of step 3, and those that ended at `limit`),
    `pair` and `more` (the mean of the logarithm of the cost of a first guess of each
    class), `gap` and `error` (the mean of the gaps and its error), and `first`, the result.
    """
    unknown = set(numbers) - set(GUESS)
    if unknown:
        raise ValueError(f"The count of the cost of a guess has no number `{sorted(unknown)[0]}`.")
    numbers = GUESS | numbers
    side, limit = order * order, numbers["limit"]
    tables = search_tables(found, order)
    rng = np.random.default_rng([seed, 13])

    def searches(some):
        chosen = rng.permutation(len(some))[: numbers["puzzles"]]
        seen, guesses = [], 0
        for clues in np.asarray(some)[chosen]:
            guesses += random_search(clue_state(clues, side), tables, side, rng, limit, seen=seen)
        both = []
        for state in seen:
            classes = _classes(state, side)
            if all((state & mine).any() for mine in classes.values()):
                both.append(state)
        return len(chosen), guesses, both

    count, guesses, kept = searches(quiz)
    facts = {"puzzles": count, "guesses": guesses, "few_clues": False}
    if len(kept) < numbers["least"]:
        loose = few_clues(grids, rng, *numbers["clues"])
        before = guesses
        count, guesses, kept = searches(loose)
        facts = {"puzzles": count, "guesses": guesses, "few_clues": True}
        facts |= {"guesses_before": before}
    chosen = rng.permutation(len(kept))[: numbers["states"]]
    gaps, logs, capped = [], {name: [] for name in CLASSES}, 0
    for number in chosen.tolist():
        state, means = kept[number], []
        for name, mine in _classes(state, side).items():
            can = rng.permutation(np.flatnonzero(state & mine))[: numbers["tried"]]
            costs = [
                random_search(state, tables, side, rng, limit, first=int(candidate))
                for candidate in can
            ]
            capped += sum(cost >= limit for cost in costs)
            logs[name] += np.log(costs).tolist()
            means.append(float(np.mean(np.log(costs))))
        gaps.append(means[0] - means[1])
    facts |= {"kept": len(kept), "states": len(gaps)}
    facts |= {"first_guesses": sum(len(mine) for mine in logs.values()), "capped": int(capped)}
    first = None
    if len(gaps) >= max(2, numbers["least"]):
        gap = float(np.mean(gaps))
        error = float(np.std(gaps, ddof=1) / np.sqrt(len(gaps)))
        facts |= {name: round(float(np.mean(mine)), 4) for name, mine in logs.items()}
        facts |= {"gap": round(gap, 4), "error": round(error, 4)}
        if abs(gap) > max(numbers["clear"] * error, TIE):
            first = CLASSES[0] if gap < 0 else CLASSES[1]
    return first, facts | {"first": first}


# ---- The guess: the cost of a first guess in the four classes of a candidate -------------------

# The numbers of `choice_costs`: those of `GUESS`, with more puzzles and more states. Two of
# the four classes cost nearly the same, and few states say nothing of them.
CHOICE = GUESS | {"puzzles": 1000, "states": 8000}


def other_causes(found, side):
    """Return which candidates each cause has, as a table (causes, candidates) of 0 and 1,
    for the causes that are not the candidates of one cell. With these causes, the class of
    a candidate (`choice.CLASSES`) needs no table of the rows, the columns and the boxes."""
    others = [cause for cause in found if len({candidate // side for candidate in cause}) > 1]
    member = np.zeros((len(others), side**3), dtype=np.int32)
    if others:
        member[np.arange(len(others))[:, None], np.array(others)] = 1
    return member


def cause_classes(state, others, side):
    """Return the class of each candidate of a state (candidates,): the place of its class in
    `choice.CLASSES`, or -1. The cell of a candidate is in the order of the candidates, and
    its other causes are those of `others` (`other_causes`) that have it. With the causes of
    the rules of Sudoku, the classes are those of `choice.classes_of`."""
    state = np.asarray(state, dtype=bool)
    counts = np.repeat(state.reshape(-1, side).sum(axis=1), side)
    pairs = ((others @ state.astype(np.int32)) == 2).astype(np.int32) @ others
    return choice.class_table(state, counts, pairs)


_COUNT = {}


def _count_start(tables, others, side, limit):
    """Give a process of `choice_costs` the tables of its searches."""
    _COUNT.update(tables=tables, others=others, side=side, limit=limit)


def _count_states(job):
    """Run a search with random guesses for a puzzle. Return the number of its guesses, and
    each state in which it makes a guess and which has candidates of 2 or more classes."""
    clues, seeds = job
    tables, side = _COUNT["tables"], _COUNT["side"]
    rng, seen = np.random.default_rng(seeds), []
    guesses = random_search(clue_state(clues, side), tables, side, rng, _COUNT["limit"], seen=seen)
    kept = []
    for state in seen:
        classes = cause_classes(state, _COUNT["others"], side)
        if len(np.unique(classes[classes >= 0])) > 1:
            kept.append(state)
    return guesses, kept


def _count_costs(job):
    """Return the costs of first guesses in a state: for each class of `choice.CLASSES`, the
    costs of `tried` of its candidates at most, chosen at random."""
    state, tried, seeds = job
    tables, side, limit = _COUNT["tables"], _COUNT["side"], _COUNT["limit"]
    rng = np.random.default_rng(seeds)
    classes = cause_classes(state, _COUNT["others"], side)
    costs = []
    for number in range(len(choice.CLASSES)):
        can = rng.permutation(np.flatnonzero(classes == number))[:tried]
        costs.append(
            [random_search(state, tables, side, rng, limit, first=int(one)) for one in can]
        )
    return costs


def _mapped(function, jobs, start, workers):
    """Return the results of a function for each job, in the order of the jobs. With more
    than one worker, processes run the jobs: the results are the same."""
    if workers <= 1:
        _count_start(*start)
        return [function(job) for job in jobs]
    context = multiprocessing.get_context("forkserver")
    with context.Pool(workers, _count_start, start) as pool:
        return pool.map(function, jobs, chunksize=4)


def class_order(cheaper):
    """Return the order of the classes of `choice.CLASSES` that the answers for each two of
    them give, the cheapest first, or None. `cheaper` has the cheaper class of each two
    classes, or None where a count does not say. The answers are an order if each two
    classes have one, and the classes are cheaper than 3, 2, 1 and 0 others: three classes
    in a circle are no order."""
    wins = dict.fromkeys(choice.CLASSES, 0)
    for first in cheaper:
        if first is not None:
            wins[first] += 1
    pairs = len(wins) * (len(wins) - 1) // 2
    if len(cheaper) != pairs or sorted(wins.values()) != list(range(len(wins))):
        return None
    return sorted(wins, key=lambda name: -wins[name])


def choice_costs(quiz, grids, found, order, seed, workers=1, **numbers):
    """Count what a first guess costs in each of the four classes of a candidate
    (`choice.CLASSES`). Return the order of the classes, the cheapest first, or None if the
    count does not say, and facts.

    The cost of a first guess is that of `guess_costs`: the number of the guesses of a search
    that starts at a state with this guess and makes each later guess at random. The count:

    1. A search with random guesses runs for each of `puzzles` puzzles of `quiz` at most,
       chosen at random. Each state in which a search makes a guess, and which has candidates
       of 2 or more classes, is kept.
    2. If fewer than `least` states are kept, the same count runs for puzzles with few
       clues, made from the answers `grids` (`few_clues`).
    3. For each of `states` kept states at most, chosen at random, `tried` candidates of
       each class at most are the first guess of a search, chosen at random. A state gives
       each of its classes the mean of the logarithm of these costs.
    4. For each two classes, the **gap** of a state that has both is the difference of
       their two means. The first class is the cheaper one if the mean of the gaps is below
       0 by more than `clear` times its error, and the second one if it is above 0 by as
       much. With fewer than `least` such states, or a mean within `TIE` of 0, the count
       says nothing of the two.
    5. The result is the order of the four classes if the count says which is cheaper for
       each two of them, and these 6 answers are one order (`class_order`). Else it is None.

    The count reads the puzzles and the causes `found`: the causes are the rules of its
    searches, and they give the classes (`cause_classes`). In step 2 it reads the answers in
    the place of the puzzles. Its searches are plain searches that are written by hand
    (`random_search`). It reads no teacher: the rule function of the normal search program,
    which knows the rows, the columns and the boxes. The four classes are chosen by hand.
    `numbers` replaces numbers of `CHOICE`. Each puzzle and each state has random numbers of
    its own: the result does not depend on `workers`, the number of the processes.

    The facts: `puzzles`, `guesses`, `few_clues` and `guesses_before`, `kept` and `states`,
    `first_guesses` and `capped`, as in `guess_costs`; `capped_puzzles`, the number of the
    searches for the puzzles that reached the limit: those of step 1, or, with `few_clues`,
    those of step 2, and `capped_before` then has the number of step 1; `classes`, which has
    for each class
    the mean of the logarithm of the cost of its first guesses (`cost`), their number
    (`first_guesses`), and the number of the states with the class (`states`); `gaps`,
    which has for each two classes the mean of the gaps and its error (`gap`, `error`), the
    number of the states with both (`states`), and the cheaper one (`first`, or None); and
    `order`, the result.
    """
    unknown = set(numbers) - set(CHOICE)
    if unknown:
        raise ValueError(f"The count of the cost of a guess has no number `{sorted(unknown)[0]}`.")
    numbers = CHOICE | numbers
    side, names = order * order, choice.CLASSES
    start = (search_tables(found, order), other_causes(found, side), side, numbers["limit"])
    rng = np.random.default_rng([seed, 17])

    def searches(some, part):
        chosen = rng.permutation(len(some))[: numbers["puzzles"]]
        jobs = [(np.asarray(some)[number], [seed, 17, part, int(number)]) for number in chosen]
        results = _mapped(_count_states, jobs, start, workers)
        kept = [state for _, states in results for state in states]
        long = sum(guesses >= numbers["limit"] for guesses, _ in results)
        facts = {"puzzles": len(chosen), "guesses": sum(guesses for guesses, _ in results)}
        return facts | {"capped_puzzles": int(long)}, kept

    facts, kept = searches(quiz, 1)
    facts |= {"few_clues": False}
    if len(kept) < numbers["least"]:
        loose = few_clues(grids, rng, *numbers["clues"])
        before = facts
        facts, kept = searches(loose, 2)
        facts |= {"few_clues": True, "guesses_before": before["guesses"]}
        facts |= {"capped_before": before["capped_puzzles"]}
    chosen = rng.permutation(len(kept))[: numbers["states"]]
    jobs = [
        (kept[number], numbers["tried"], [seed, 17, 3, place])
        for place, number in enumerate(chosen.tolist())
    ]
    costs = _mapped(_count_costs, jobs, start, workers)
    means = np.full((len(costs), len(names)), np.nan)
    logs = [[] for _ in names]
    for place, state in enumerate(costs):
        for number, mine in enumerate(state):
            if mine:
                means[place, number] = np.mean(np.log(mine))
                logs[number] += np.log(mine).tolist()
    capped = sum(cost >= numbers["limit"] for state in costs for mine in state for cost in mine)
    facts |= {"kept": len(kept), "states": len(costs)}
    facts |= {"first_guesses": sum(len(mine) for mine in logs), "capped": int(capped)}
    facts["classes"] = {
        name: {
            "cost": round(float(np.mean(mine)), 4) if mine else None,
            "first_guesses": len(mine),
            "states": int((~np.isnan(means[:, number])).sum()),
        }
        for number, (name, mine) in enumerate(zip(names, logs, strict=True))
    }
    facts["gaps"] = {}
    for one, two in itertools.combinations(range(len(names)), 2):
        both = ~np.isnan(means[:, one]) & ~np.isnan(means[:, two])
        fact, first = {"states": int(both.sum()), "first": None}, None
        if both.sum() >= max(2, numbers["least"]):
            gaps = means[both, one] - means[both, two]
            gap, error = float(gaps.mean()), float(gaps.std(ddof=1) / np.sqrt(len(gaps)))
            fact |= {"gap": round(gap, 4), "error": round(error, 4)}
            if abs(gap) > max(numbers["clear"] * error, TIE):
                first = names[one] if gap < 0 else names[two]
        facts["gaps"][f"{names[one]}-{names[two]}"] = fact | {"first": first}
    result = class_order([fact["first"] for fact in facts["gaps"].values()])
    return result, facts | {"order": result}


def _first(table, axis=1):
    """Return a table with the first True of each line along `axis` only."""
    return table & (np.cumsum(table, axis=axis, dtype=np.int16) == 1)


def guess_digit(alive, pick):
    """Return the guess (states, cells, side) for the picked cells `pick` (states, cells):
    the smallest candidate of each of them in `alive` (states, cells, side)."""
    return pick[:, :, None] & _first(alive, axis=2)


def guess_roles(cand, order, first, part=100_000):
    """Return the roles of the guess in some states, for the class of cells `first` in which
    a guess costs less (`guess_costs`). `cand` is a table (states, candidates).

    - `pick` (states, cells): the cell of the guess. It is the first cell of the class
      `first`, and the first cell of the other class if there is none of `first`. The
      classes are those of `CLASSES`: a cell with 2 candidates, and a cell with more.
    - `branch` (states, candidates): the guess, the smallest candidate of this cell.

    The count of the cost gives the order of the two classes. The order of the cells in a
    class and the smallest digit are chosen by hand: they are those of the search of the
    program. The function does not call the teacher.
    """
    if first not in CLASSES:
        raise ValueError(f"A guess has no class of cells `{first}`.")
    side = order * order
    picks, guesses = [], []
    for begin in range(0, len(cand), part):
        alive = np.asarray(cand[begin : begin + part])
        alive = alive.reshape(len(alive), -1, side) > 0
        count = alive.sum(axis=2)
        classes = {"pair": count == 2, "more": count > 2}
        one, two = classes[first], classes[CLASSES[1 - CLASSES.index(first)]]
        pick = _first(one) | (_first(two) & ~one.any(axis=1, keepdims=True))
        picks.append(pick)
        guesses.append(guess_digit(alive, pick).reshape(len(alive), -1))
    if not picks:
        return {"pick": np.zeros((0, side * side), bool), "branch": np.zeros((0, side**3), bool)}
    return {"pick": np.concatenate(picks), "branch": np.concatenate(guesses)}


def choice_states(count, order, seed, part=50_000):
    """Return `count` random states for the choice of the cell of a guess (count, cells,
    side): those of `trained.choice_states`, in parts of `part` states.

    The rule of a guess reads the number of the candidates of each cell, and the order of
    the cells. The random states of a lesson seldom show some of its cases: the only cell
    with 2 candidates is seldom one of the last cells, with many cells with more candidates
    before it. In these states the two cells of a choice are random cells, so each cell is
    the cell of the guess in many states: the first cells more often than the last ones,
    as the first of two random cells is the cell of the guess more often. The teacher's
    training of the chain has such states too (the kind 3 of `trained.sudoku_random`).

    A state is random numbers of candidates: no puzzle, no answer, no rule of Sudoku and no
    teacher makes it. The states are chosen by hand for the rule of a guess. Their targets
    come from `guess_roles`, as those of each other state. A lesson of the module has none
    of these states (`inner.GUESS_CHOICE` is 0): they are for a control.
    """
    side = order * order
    parts = [
        trained.choice_states(
            min(part, count - begin), order, np.random.default_rng([seed, begin, 3])
        )
        for begin in range(0, count, part)
    ]
    if not parts:
        return np.zeros((0, side * side, side), dtype=bool)
    return np.concatenate(parts)
