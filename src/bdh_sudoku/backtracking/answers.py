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

For 16 cells the puzzles are made up (`unique_puzzles`). For 81 cells they are puzzles of
`data/train.csv`, which have one answer each (`dataset_puzzles`). No function reads
`data/test.csv`. `inner.py` uses these functions for a chain whose `Chain.source` is
"answers", and the scripts of `experiments/answer_targets` use them for their tries.
"""

import numpy as np

from bdh_sudoku import data
from bdh_sudoku.backtracking import trained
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
    used = one_hot(grids, side).reshape(len(grids), -1)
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
    box. This is for the checks only: no training and no search reads it."""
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
