"""States of a Sudoku with a target that comes from a puzzle and its answer.

The chain `conflict` of Sudoku says if a state of a search has a conflict. A state says which
digits are still candidates of each cell. In the trainings of `inner.py`, the teacher gives the
target of each state: the rule of the normal program (a cell with no candidate, or a row, a
column or a box with no place for a digit). The targets here use no such rule. They need a
puzzle that has one answer, and the answer:

- A state **fits** the answer if the digit of the answer is a candidate in each cell. The
  answer is then still there: the state has no conflict, and the target of `sound` is 1.
- A state is **inside** the puzzle if each of its candidates is a candidate of the puzzle: a
  cell with a clue has its clue only. A state inside the puzzle that does not fit the answer
  is **dead**: a grid that fits it would be a second answer of the puzzle. The target of
  `sound` is 0.
- A state that is not inside the puzzle and does not fit the answer has no target: another
  grid can fit it.

A dead state does not always show that it is dead. With the candidates 3 and 7 in a cell and
the answer 7, the state with 3 alone is dead, and each cell still has a candidate. So the
dead states are of two kinds:

- An **end** is a state in which no cell has two or more candidates: the search can make no
  guess there. A dead end always shows that it is dead: it has a cell with no candidate, or
  it is a full grid that is not the answer, and such a grid has a digit twice in a row, a
  column or a box, because the puzzle has one answer. The target of a dead end is a normal
  target.
- Each other dead state is a **soft** example (`inner.SOFT`): the training wants its target
  and does not need it.

The states come from two places: random states made from the answer (`random_states`), and
the states of the searches of the normal program (`search_states`). The normal program runs
the search there, with its rules of Sudoku: it gives these states, and no target. The model
with the present rules makes the same states. A training with no state of a search gets
nothing from the normal program.

The answers also give the causes of a conflict (`causes`): the sets of candidates of which
each answer has exactly one. With them, a state has a second target that needs no puzzle:
`sound` is 0 if a cause is 0 in the state, and 1 else (`cause_examples`).

For 16 cells the puzzles are made up (`unique_puzzles`). For 81 cells they are puzzles of
`data/train.csv`, which have one answer each (`dataset_puzzles`). No function reads
`data/test.csv`.
"""

import math
import pathlib

import numpy as np

from bdh_sudoku import data
from bdh_sudoku.backtracking import inner, trained

TRAIN_FILE = pathlib.Path(__file__).resolve().parents[2] / "data" / "train.csv"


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


def dataset_puzzles(count, seed, begin=0, end=None):
    """Return `count` puzzles of `data/train.csv` and their answers, chosen at random among
    the puzzles from `begin` to `end` of the file. A puzzle of this file has one answer."""
    puzzles = data.load_train(TRAIN_FILE)
    clues, answers = np.asarray(puzzles.clues), np.asarray(puzzles.solutions)
    end = len(clues) if end is None else end
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(np.arange(begin, end), count, replace=False))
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
        half = data.TRAIN_PUZZLES // 2
        if fresh:
            return dataset_puzzles(count, seed, half, None)
        return dataset_puzzles(count, seed, 0, half)
    raise ValueError("The puzzles are for a Sudoku of 16 or of 81 cells.")


def one_hot(grids, side):
    """Return the grids as states (grids, cells, side): the digit of a cell is its one
    candidate."""
    grids = np.asarray(grids)
    return grids[:, :, None] == np.arange(1, side + 1)[None, None, :]


def candidates(puzzles, grids, side):
    """Return the candidates of each puzzle (puzzles, cells, side): the clue of a cell with a
    clue, and each digit of each other cell."""
    clue = np.asarray(puzzles) > 0
    return np.where(clue[:, :, None], one_hot(grids, side), True)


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


def search_states(puzzles, grids, order, seed, keep=48):
    """Return states of the searches of the normal program for the puzzles, and the number
    of the puzzle of each state. A search gives `keep` of its states at most, at random, as
    in `trained.search_states`. The program must find the answer of each puzzle."""
    rng = np.random.default_rng(seed)
    states, owners = [], []
    for number, (puzzle, grid) in enumerate(zip(puzzles, grids, strict=True)):
        found, steps = trained.sudoku_steps(puzzle, order)
        if found is None or not np.array_equal(found, grid):
            raise ValueError("The search did not find the answer of a puzzle with one answer.")
        alive = steps["alive"]
        if len(alive) > keep:
            alive = alive[np.sort(rng.choice(len(alive), size=keep, replace=False))]
        states.append(alive)
        owners.append(np.full(len(alive), number))
    return np.concatenate(states), np.concatenate(owners)


def labels(states, owners, puzzles, grids, order):
    """Return what the answer says of each state: `fits`, `inside` and `end` (see the module
    text), each one a table (states,) of True and False."""
    side = order * order
    states = np.asarray(states, dtype=bool)
    fits = np.zeros(len(states), dtype=bool)
    inside = np.zeros(len(states), dtype=bool)
    for begin in range(0, len(states), 100_000):
        piece = slice(begin, begin + 100_000)
        answer, puzzle = np.asarray(grids)[owners[piece]], np.asarray(puzzles)[owners[piece]]
        hot, within = one_hot(answer, side), candidates(puzzle, answer, side)
        fits[piece] = (states[piece] & hot).any(axis=2).all(axis=1)
        inside[piece] = (~states[piece] | within).all(axis=(1, 2))
    end = (states.sum(axis=2) <= 1).all(axis=1)
    return {"fits": fits, "inside": inside, "end": end}


def kinds(facts):
    """Return the kind of each state: "alive" (it fits the answer), "end" (a dead end),
    "soft" (another dead state) or "none" (no target)."""
    kind = np.full(len(facts["fits"]), "none", dtype=object)
    dead = ~facts["fits"] & facts["inside"]
    kind[dead] = "soft"
    kind[dead & facts["end"]] = "end"
    kind[facts["fits"]] = "alive"
    return kind


def examples(states, facts, soft):
    """Return the examples of the chain `conflict` of Sudoku with the targets of the answer:
    the given outputs (the candidates) and the targets (`sound`, and the factor of each
    example under `inner.SOFT`). `soft` is the weight of the squared error of a soft example,
    from 0 to 1: with 0, the examples have no soft example, and with 1 each soft example
    is a normal example. A weight below 1 whose factor is 1 in the numbers of a training
    (float32) is a `ValueError`: the checks could not tell its examples from normal ones. A
    state with no target is no example."""
    if not 0 <= soft <= 1:
        raise ValueError("The weight of a soft example is from 0 to 1.")
    if soft < 1 and np.float32(math.sqrt(soft)) == 1:
        raise ValueError("The weight of a soft example is too near to 1.")
    kind = kinds(facts)
    keep = kind != "none"
    if not soft:
        keep &= kind != "soft"
    factor = np.where(kind == "soft", math.sqrt(soft), 1.0)
    states = np.asarray(states)[keep]
    given = {"cand": states.reshape(len(states), -1).astype(np.float32)}
    targets = {
        "sound": facts["fits"][keep, None].astype(np.float32),
        inner.SOFT: factor[keep, None].astype(np.float32),
    }
    return given, targets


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
    of Sudoku for a check. More than `limit` sets are a `ValueError`: the answers are too
    few. So is a candidate that no answer has.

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
        raise ValueError("A candidate is in no answer: the search needs more answers.")
    numbers = used.astype(np.float32)
    together = (numbers.T @ numbers) > 0
    found, facts = [], {"answers": len(used), "distinct": len(np.unique(used, axis=0))}
    facts |= {"pairs_apart": int((~together).sum()) // 2, "steps": 0}

    def walk(chosen, left, free):
        if not len(left):
            found.append(sorted(chosen))
            if len(found) > limit:
                raise ValueError(f"More than {limit} sets: the search needs more answers.")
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


def cause_sites(source, found, width):
    """Return the sites of a chain whose sites are causes, in the form of
    `inner._cause_sites`: the number of a site is the number of its cause, and the kind of a
    given neuron in a site is its number among the neurons of the cause. `source` is the
    name of the given group, with `width` neurons. Causes of more than one size, and a
    neuron in no cause, are a `ValueError`: the sites would not fit the model."""
    if len({len(cause) for cause in found}) != 1:
        raise ValueError("The causes do not have the same number of neurons.")
    members = np.array(found)
    if len(np.unique(members)) < width:
        raise ValueError("A given neuron is in no cause.")
    most = int(np.bincount(members.ravel(), minlength=width).max())
    site = np.full((width, most), -1, dtype=np.int64)
    kind = np.full((width, most), -1, dtype=np.int64)
    filled = np.zeros(width, dtype=np.int64)
    for number, cause in enumerate(members):
        site[cause, filled[cause]] = number
        kind[cause, filled[cause]] = np.arange(len(cause))
        filled[cause] += 1
    return inner.Sites(np.arange(len(members))[:, None], {source: site}, {source: kind})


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


def cause_examples(states, found, order):
    """Return the examples of the chain `conflict` of Sudoku with the targets of the causes:
    the target of `sound` is 0 if a cause is 0 in the state, and 1 else. Each state is an
    example, and the states of `alone_states` come after them. No example is soft."""
    side = order * order
    states = np.asarray(states).reshape(len(states), -1)
    alone, off = alone_states(found, side * side * side)
    states = np.concatenate([states.astype(bool), alone])
    sound = ~np.concatenate([cause_off(states[: len(states) - len(alone)], found), off])
    given = {"cand": states.astype(np.float32)}
    return given, {"sound": sound[:, None].astype(np.float32)}


def cause_roles(cand, recall, decide, found, order, part=20_000):
    """Return roles of the rule neurons of Sudoku in some states, from the causes of the
    answers and with no rule of Sudoku. `cand`, `recall` and `decide` are tables (states,
    candidates): the candidates that are alive, the clues, and the guess (see
    `trained.sudoku_roles`).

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


def write_states(puzzles, grids, order, random, few, seed):
    """Return states for a training of the chain `writes` with no teacher: `alive`, `recall`
    and `decide` (states, cells, side), as `trained.sudoku_random` gives them.

    `random` states are those of `random_states`, made from the puzzles and their answers,
    with the clues and the guess of `marks`. `few` states are those of `inner.sudoku_few`:
    random candidates, few of them, with random clues and guesses. No state comes from a
    search, and no rule of Sudoku makes one."""
    alive, _ = random_states(puzzles, grids, order, random, seed)
    recall, decide = marks(len(alive), order, seed + 1)
    sets = [{"alive": alive, "recall": recall, "decide": decide}]
    if few:
        sets.append(inner.sudoku_few(few, order, seed + 2))
    return trained.joined(*sets)


def write_roles(states, found, order):
    """Return the roles that a training of the chain `writes` reads, from the causes of the
    answers: the given groups `cand`, `recall` and `decide` of the states, the given group
    `naked` and the targets `causes` of `cause_roles`. `states` has the form of
    `write_states`. Each table has the smallest type of whole numbers that has its numbers,
    as the roles of the teacher have: the examples of 81 cells then fit on a graphics card
    of 16 GiB."""
    flat = {name: np.asarray(table).reshape(len(table), -1) for name, table in states.items()}
    roles = cause_roles(flat["alive"], flat["recall"], flat["decide"], found, order)
    result = {"cand": flat["alive"], "recall": flat["recall"], "decide": flat["decide"]}
    result |= {"naked": roles["naked"], "causes": roles["causes"]}
    return trained._named(result)


def teacher_sound(states, order, part=100_000):
    """Return what the rule of the normal program says of each state: True if the state has
    no conflict. This is for the checks of a result. No training here gets it."""
    states = np.asarray(states, dtype=bool)
    sound = [
        trained.sudoku_roles(states[begin : begin + part], order=order)["sound"][:, 0] > 0
        for begin in range(0, len(states), part)
    ]
    return np.concatenate(sound) if sound else np.zeros(0, dtype=bool)
