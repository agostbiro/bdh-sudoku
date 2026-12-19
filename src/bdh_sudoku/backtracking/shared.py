"""One model for three tasks: a Sudoku, a maze and a SAT problem. Its input is a text.

The model has the rules of the three models of this folder in one graph (`circuit.rules`,
`maze.rules`, `sat.rules`), and one search for all of them: the stack of levels, the detector of
a rest and the pulses of `parts.Search` are the same neurons for the three tasks.

The input is a text in ASCII. A token is one character, and the model reads one character in
each round. A token has no place: the table `place_emb` has one line. The three kinds of text:

- A Sudoku: one symbol for each cell, line by line, with a space between two symbols. A symbol
  is a digit, or `.` for an empty cell: `5 3 . . 7 . . . .` and so on.
- A maze: one symbol for each cell, line by line, with a space between two symbols: `.` for a
  free cell, `#` for a wall, `S` for the start and `G` for the goal. The text has no end of a
  line. The model is made for one number of rows and of columns.
- A SAT problem: the word `BEGIN`, the literals of each clause with the word `CLOSE` after
  each clause, then the word `END`, with a space between two words. The literal `x12` is the
  variable 12, and `not-x12` is its opposite.

The text does not say which task it is. The model finds it after the end of the text:

- The letter `B` opens the reading of a formula. The model reads only the `B` of the word
  `BEGIN`: no neuron follows the other letters of this word. If the text ends with the word
  `END`, the start neuron of SAT fires in the first round after the text.
- A text of symbols is a grid. The model counts the symbols. In the first round after the
  text, an `end` neuron fires if the text ends after the last cell of the Sudoku, and another
  one if it ends after the last cell of the maze. The two can fire together, if the two grids
  have the same number of cells. One round later, the letter `S` decides. With an `S` in the
  text, the start neuron of the maze fires after the `end` neuron of the maze. With no `S`,
  the start neuron of Sudoku fires after the `end` neuron of the Sudoku.

Each task has its own start neuron (`parts.Tasks`). The reading makes the start neuron of the
task of the text active. Its synapse opens the gates of the neurons of this task. The neurons
of the two other tasks have no output in the run. If the text ends in another place, no start
neuron fires, and the run stops with no answer.

The thresholds of a task come from its neuron `on`, which copies the bias neuron in a run of this
task (`parts.Task`). Thus the run of a task is the run of the model for this task alone, some
rounds later: the same answer, and the same guesses in the same order. The maze is the one
exception in the number of rounds: the search waits for `WINDOW` rounds with no write at each
rest, as Sudoku and SAT need, and the model for the maze alone waits for fewer rounds.

The reading is new. The rules of the three tasks need the same facts as in their own models:
a neuron for each clue of a Sudoku, for each wall of a maze and for each literal of a formula.
Here no token gives such a neuron its activity. The reading makes it from the characters:

- `cell[c]` and `step[c]` count the symbols of a grid. A neuron of a clue or of a wall fires
  if the count is at its cell and the character is its symbol.
- Neurons that follow the letters of a word read `CLOSE`, `END` and `not-`. `number` reads a
  number digit by digit: the neuron of the number 12 fires if the digit 2 comes after the
  number 1.

No neuron has an output in the first round of a run: each gate reads the synapses, and they
are empty. Thus the first symbol of a grid goes to a synapse, and the neurons of the cell 0
read it from there in the next round (see `build`).

The model expects a correct text: it does not check the text. `sudoku_text`, `maze_text` and
`formula_text` make correct texts.

As a script, the module compares the model with the three normal programs of this folder and
writes the counts to `results/shared/summary.json`.
"""

import argparse
import dataclasses
import json
import math
import time

import numpy as np

from bdh_sudoku.backtracking import circuit, maze, parts, relayed, sat
from bdh_sudoku.backtracking.fast import FastKernel, solutions
from bdh_sudoku.backtracking.fast import solve as solve_alone
from bdh_sudoku.backtracking.parts import BIG, Search, Tasks
from bdh_sudoku.backtracking.search import search as search_program
from bdh_sudoku.data import load_train
from bdh_sudoku.paths import REPO_DIR

SUMMARY_FILE = "results/shared/summary.json"

# The sizes of the model of the script. It runs each set that fits into these sizes: a smaller
# maze is in the corner of the grid with walls around it (`maze.fit`), and a formula can have
# fewer variables and clauses. For a larger maze, the script makes a second model with the
# rows and the columns of this maze.
BASE = {"rows": 16, "columns": 16, "variables": 50, "clauses": 240}

# The limit of rounds for one Sudoku puzzle in the script. The model itself has no limit.
ROUNDS = 4_000_000

# The number of Sudoku puzzles of the script whose guesses are compared with the program.
EVENTS = 2_000

# The seed of the draw of a random sample of the problems of the comparison (`--sample`).
SAMPLE_SEED = 0

# The names of the tasks. The groups of the task `maze` have names such as `maze.wall`.
TASKS = ("sudoku", "maze", "sat")

# A token is the ASCII code of a character.
VOCAB = 128

# The symbols of a grid: of a Sudoku with up to 9 digits, and of a maze.
SYMBOLS = ".123456789#SG"

# The characters that have a neuron. The letters are those of the words CLOSE, END and not-,
# the B of BEGIN and the x of a variable. The model reads only the B of BEGIN: no neuron
# follows its other letters. Of them, the I has no neuron. E, G and N have one for another
# use: E and N are letters of END, and G is a symbol of a maze.
CHARS = " " + SYMBOLS + "0BCDELNOnotx-"

# The number of rounds for which the model looks back for a write. See `parts.Search`.
WINDOW = max(circuit.WINDOW, maze.WINDOW, sat.WINDOW)

# The role of each group of neurons that this module makes: the reading of a text.
READING = {
    "tick": "Each character makes it active.",
    "char": "A character makes its neuron active.",
    "symbol": "Each symbol of a grid makes it active.",
    "early": "A key. It has an input in the rounds 0, 1 and 2 only.",
    "mark": "The letter S makes it active. Its synapse tells that a grid is a maze.",
    "awake": "1 in each round with a character, when the gates of the reading are open.",
    "gone": "1 in the first round after the last character.",
    "cell": "1 if the next symbol of a grid is the symbol of this cell. `cell[0]` is a key.",
    "step": "1 if the character of this round is the symbol of this cell.",
    "end": "1 if the text ended after the last cell of the grid of a task.",
    "sat.word_close": "Follows the letters of CLOSE. The last neuron is 1 at the end of the word.",
    "sat.word_end": "Follows the letters of END. The last neuron is 1 at the end of the word.",
    "sat.word_not": "Follows the characters of `not-`.",
    "sat.number": "1 for the number that the digits after an x give so far, with its sign.",
    "sat.seen": "The literal whose text ended in this round.",
    "sat.clause": "1 for the clause that the text is in: the count of the clauses.",
    "sat.shut": "1 after the word CLOSE of a clause. Writes that the clause is there.",
}

# The role of each group of the model. A group of a task has the name of the task in front, and
# the role that it has in the model for this task alone.
ROLES = dict(parts.ROLES)
for _task, _module in zip(TASKS, (circuit, maze, sat), strict=True):
    ROLES |= {f"{_task}.{_name}": _role for _name, _role in _module.ROLES.items()}
    ROLES[f"{_task}.start"] = "Fires one time, after a text of this task. It opens the gates."
    ROLES[f"{_task}.on"] = "The bias, one round later, in a run of this task: its thresholds."
ROLES["on"] = "The bias, one round later. An edge from it is a threshold of the search."
ROLES |= READING


def role_of(model, name):
    """Return the role of a group of a model of `build`. A group of the Sudoku of a model
    with the net of `relayed.py` has the role of `relayed.ROLES`: such a model has other
    groups for the guess, and some groups of both have another role in it."""
    task, _, short = name.partition(".")
    if task == "sudoku" and "sudoku.count_cause" in model.groups and short in relayed.ROLES:
        return relayed.ROLES[short]
    return ROLES[name]


def build(rows, columns, variables, clauses, order=3, form=None, score=None):
    """Return the model for a Sudoku whose boxes have the side `order`, for the mazes of a grid
    with `rows` rows and `columns` columns, and for formulas with up to `variables` variables
    and `clauses` clauses.

    With `form`, a `relayed.Form`, the Sudoku of the model chooses its guess with the neurons
    of the net of `relayed.py` for this form, with no score: the guess is the first open
    candidate until a training gives the blocks of the net their weights (`circuit.rules`,
    `trained.wire`). The groups of this net have the roles of `relayed.ROLES` (`role_of`).
    The search of the three tasks then waits `relayed.MORE` rounds longer for a rest, as
    this net needs: a run of a maze or of a formula has the same answer and the same moves
    or guesses, and more rounds. A run of a Sudoku has another rule of the guess, and so
    other guesses. With
    `score`, a `relayed.Rule`, the net has the weights of this rule from the start, with the
    neurons of the form, or with those that the score needs if there is no form."""
    side = order * order
    if order not in (2, 3):
        raise ValueError("The side of a box must be 2 or 3: a digit is one character.")
    if rows < 1 or columns < 1 or rows * columns < 3:
        raise ValueError("A maze needs 3 or more cells.")
    if variables < 1 or clauses < 1:
        raise ValueError("A model needs 1 or more variables and 1 or more clauses.")
    grids = {"sudoku": side * side, "maze": rows * columns}

    c = Tasks(VOCAB, 1, TASKS)
    g, bias = c.g, c.bias
    sudoku, walker, logic = (c.tasks[name] for name in TASKS)

    # --- The characters ---------------------------------------------------------------------
    # The vector of a token has a 1 at the code of its character. The encoder gives each
    # character of `CHARS` its own neuron. Each character makes `tick` active.
    tick = g.neurons("tick")
    char = dict(zip(CHARS, g.neurons("char", len(CHARS)), strict=True))
    g.embed(np.eye(VOCAB, dtype=np.int64), np.zeros((1, VOCAB), dtype=np.int64))
    g.encode(tick, np.arange(VOCAB))
    g.encode(list(char.values()), [ord(letter) for letter in char])
    # The letter S is one time in a maze, and not in a Sudoku. It has a second neuron. The
    # synapse of this neuron tells a maze from a Sudoku at the end of the text.
    mark = g.neurons("mark")
    g.encode(mark, ord("S"))
    g.synapses(mark, bias)
    space = char[" "]
    symbols = np.array([char[letter] for letter in SYMBOLS])
    # Each symbol of a grid also makes the neuron `symbol` active.
    symbol = g.neurons("symbol")
    g.encode(symbol, [ord(letter) for letter in SYMBOLS])

    # --- The gates of the reading -----------------------------------------------------------
    # A neuron has an output only if a synapse opens its gate. Two facts do this for the
    # reading, each one for one kind of text:
    # - The letter B is only in the word BEGIN. Its neuron writes a synapse in the round 0. It
    #   opens the gates of the reading of a formula from the round 1 on.
    # - `step[0]` fires one time, in the round 1 of a grid (see below). Its synapse opens the
    #   gates of the reading of a grid from the round 3 on.
    cells = max(grids.values())
    cell = g.neurons("cell", cells)
    step = g.neurons("step", cells)
    g.synapses(char["B"], bias)
    g.synapses(step[0], bias)

    def in_formula(numbers):
        g.gate(numbers, char["B"])

    def in_grid(numbers):
        g.gate(numbers, step[0])

    # `awake` is 1 in each round with a character, and `gone` is 1 in the round after the last
    # character: the round before had a character and this round has none.
    #
    # A neuron of the reading has `tick` as its threshold: an input of -1 in each round with a
    # character. The first round after the text has no threshold. There a neuron can fire with
    # one of its two inputs. `gone` inhibits each neuron of the reading in the next round, so
    # this error does not go on. The start neuron of SAT fires only in the first round after
    # the text, and only from a neuron that fired in the last round of the text. An `end`
    # neuron of a grid fires in the same way, and the start neuron of a grid fires one round
    # after its `end` neuron (see below).
    awake = g.neurons("awake")
    gone = g.neurons("gone")
    for numbers in (awake, gone):
        in_formula(numbers)
        in_grid(numbers)
    g.excite(awake, tick)
    g.excite(gone, awake)
    g.excite(gone, tick, -BIG)

    # --- The first two rounds of a grid -----------------------------------------------------
    # The round 0 reads the symbol of the cell 0. No neuron has an output in this round. The
    # Hebbian rule stores the symbol: `cell[0]` has an input in the rounds 0 and 1, and it is
    # the key of a synapse from the neuron of each symbol. The round 1 reads a space. A neuron
    # with the input `first` and a gate that reads this synapse fires in the round 1 only:
    # - `step[0]` and `cell[1]`, for each symbol,
    # - the neuron of the cell 0 for a clue or a wall, for its own symbol (see `read_cells`).
    # A neuron that fires in the round 1 or later inhibits `first` and the key from then on.
    late = (cell[1], step[1], awake)

    def first(numbers):
        g.excite(numbers, space)
        for neuron in late:
            g.excite(numbers, neuron, -BIG)

    g.excite(cell[0], symbol)
    first(cell[0])
    g.synapses(symbols, cell[0])
    for numbers in (step[0], cell[1]):
        first(numbers)
        g.gate(numbers, symbols)
    # The round 2 reads the symbol of the cell 1. The synapse of `step[0]` is not there yet.
    # The space of the round 1 is there, on the key `early`. This key has an input in the
    # rounds 0, 1 and 2 only: `step[1]` and `awake` inhibit it later. Thus the synapse is
    # written one time, in the round 1 of a grid, and a gate can read it in the round 2 only.
    # It opens the gates of the neurons of the cell 1 in this round.
    early = g.neurons("early")
    g.excite(early, tick)
    g.excite(early, [step[1], awake], -BIG)
    g.synapses(space, early)
    g.gate(cell[1], space)
    g.gate(step[1], space)

    # --- The count of the cells -------------------------------------------------------------
    # `cell[c]` is 1 from the round after the symbol of the cell c - 1 to the round before the
    # symbol of the cell c. `step[c]` is 1 in the round of the symbol of the cell c. `tick` is
    # the threshold: it is 1 in each round with a character.
    in_grid(cell[1:])
    in_grid(step[1:])
    g.excite(cell[1:], cell[1:])
    g.excite(cell[2:], step[1:-1])
    g.excite(cell[1:], symbol, -BIG)
    g.excite(step[1:], cell[1:])
    g.excite(step[1:], symbol)
    g.excite(step[1:], tick, -1)
    g.excite(cell[1:], gone, -BIG)
    g.excite(step[1:], gone, -BIG)
    # The gates of `awake` open in the round 3. If a text ends before it, `awake` did not fire.
    # Then `step[1]` of the round 2 makes `gone` fire in the round 3.
    g.excite(gone, step[1])

    def read_cells(facts, kinds):
        """Let the neuron `facts[c, k]` fire in the round that reads the symbol `kinds[k]` in
        the cell c. The neurons of the cell 0 fire in the round 1."""
        count = len(facts)
        kind = np.array([char[letter] for letter in kinds])
        first(facts[0])
        g.gate(facts[0], kind)
        g.excite(facts[1:], cell[1:count, None])
        g.excite(facts[1:], kind[None, :])
        g.excite(facts[1:], tick, -1)
        g.excite(facts[1:], gone, -BIG)
        in_grid(facts[1:])
        g.gate(facts[1], space)

    # --- The words of a formula -------------------------------------------------------------
    def text(name, *shape):
        numbers = logic.g.neurons(name, *shape)
        in_formula(numbers)
        g.excite(numbers, gone, -BIG)
        return numbers

    def word(name, letters):
        """Return neurons that follow the letters of a word. The neuron of a letter fires in
        the round of this letter, if the neuron of the letter before fired in the round
        before."""
        numbers = text(name, len(letters))
        g.excite(numbers, [char[letter] for letter in letters])
        g.excite(numbers[1:], numbers[:-1])
        g.excite(numbers[1:], tick, -1)
        return numbers

    close = word("word_close", "CLOSE")
    last = word("word_end", "END")
    minus = word("word_not", "not-")
    # The start neuron of the task fires in the first round after the text, if the text ended
    # with the word END.
    g.excite(logic.start, last[-1])
    g.excite(logic.start, tick, -BIG)
    g.excite(logic.start, gone, -BIG)
    in_formula(logic.start)

    # `number[s, n]` fires in the round of the last digit so far of the number n. The sign s
    # is 1 after `not-`. `number[s, 0]` fires at the letter x. The number n comes from the
    # number n // 10 and the digit n % 10.
    number = text("number", 2, variables + 1)
    g.excite(number[:, 0], char["x"])
    g.excite(number[0, 0], minus[-1], -1)
    g.excite(number[1, 0], minus[-1])
    g.excite(number[1, 0], tick, -1)
    for value in range(1, variables + 1):
        g.excite(number[:, value], number[:, value // 10])
        g.excite(number[:, value], char[str(value % 10)])
        g.excite(number[:, value], tick, -1)
    # `seen[l]` fires in the round of the space after the text of the literal l. The literal
    # 2 * v is the variable v + 1 of the text, and 2 * v + 1 is its opposite.
    seen = text("seen", 2 * variables)
    g.excite(seen.reshape(variables, 2), number[:, 1:].T)
    g.excite(seen, space)
    g.excite(seen, tick, -1)

    # `clause[j]` is 1 while the text is in the clause j. `shut[j]` fires in the round after
    # the word CLOSE of the clause j, and the count goes to the next clause. The count starts
    # in the round 1: `clause[0]` gets an input from `tick`, and `awake` takes it away from the
    # round 2 on. The start neuron ends the count.
    clause = text("clause", clauses)
    shut = text("shut", clauses)
    g.excite(clause, clause)
    g.excite(clause[1:], shut[:-1])
    g.excite(clause, shut, -BIG)
    g.excite(clause, logic.start, -BIG)
    g.excite(clause[0], tick)
    g.excite(clause[0], awake, -1)
    # Both inputs of `shut` are outputs of the round before. Thus its threshold is `awake`.
    g.excite(shut, clause)
    g.excite(shut, close[-1])
    g.excite(shut, awake, -1)

    # --- The search and the rules of the three tasks ----------------------------------------
    levels = max(grids["sudoku"] + 1, grids["maze"], variables + 1)
    if score is not None and not isinstance(score, relayed.Rule):
        raise ValueError("A score of the model for three tasks is a rule of `relayed.py`.")
    window = WINDOW
    if form is not None or score is not None:
        window = max(WINDOW, circuit.WINDOW + relayed.MORE)
    search = Search(c, levels, None, window)
    clue = circuit.rules(sudoku, parts.begin(sudoku, 3), order, search, score=score, form=form)
    wall, origin, goal = maze.rules(walker, parts.begin(walker, 3), rows, columns, search)
    sat.rules(logic, seen, clause, shut, search)
    read_cells(clue, SYMBOLS[1 : side + 1])
    read_cells(np.stack([wall, origin, goal], axis=1), maze.SYMBOLS[1:])

    # --- The start of a grid task -----------------------------------------------------------
    # `end` of a task fires in the first round after the text, if the last character was the
    # symbol of the last cell of its grid. One round later the start neuron of the task has an
    # input. Its gate reads the synapse of `mark`. With it, the start neuron of the maze has
    # an open gate. Without it, that of the Sudoku has one.
    ends = dict(zip(grids, g.neurons("end", len(grids)), strict=True))
    for name, count in grids.items():
        g.excite(ends[name], step[count - 1])
        g.excite(ends[name], tick, -BIG)
        g.excite(ends[name], gone, -BIG)
        in_grid(ends[name])
        g.excite(c.tasks[name].start, ends[name])
    in_grid(sudoku.start)
    g.gate(sudoku.start, mark, -1)
    g.gate(walker.start, mark)

    return c.model()


def tokens_of(text):
    """Return the tokens of a text: the ASCII code of each character."""
    return np.frombuffer(text.encode("ascii"), dtype=np.uint8)


def sudoku_text(clues):
    """Return the text of a Sudoku from the digit of each cell, 0 for an empty cell."""
    return " ".join("." if digit == 0 else str(int(digit)) for digit in np.ravel(clues))


def maze_text(grid):
    """Return the text of a maze from the token of each cell (see `maze.SYMBOLS`)."""
    return " ".join(maze.SYMBOLS[int(token)] for token in np.ravel(grid))


def formula_text(formula):
    """Return the text of a formula. The number k of a clause is the variable k, and -k is its
    opposite."""
    words = ["BEGIN"]
    for clause in formula:
        words += [f"x{k}" if k > 0 else f"not-x{-k}" for k in clause]
        words.append("CLOSE")
    return " ".join([*words, "END"])


@dataclasses.dataclass(frozen=True)
class Sizes:
    """The sizes of a model of `build`."""

    order: int  # The side of a box of the Sudoku.
    rows: int  # The rows and the columns of the grid of the maze.
    columns: int
    variables: int  # The largest numbers of variables and of clauses of a formula.
    clauses: int


def sizes(model):
    """Return the `Sizes` of a model of `build`.

    The groups have the sizes, but not the rows of the maze: a group has one neuron for each
    cell. The weights have them. An `option` neuron of the first cell has an edge with a
    positive weight from the `free` neuron of the cell below it, and the number of this cell
    is the number of columns. An edge with a negative weight does not count: weights that a
    training found can have such edges from other cells (`trained.py`).

    A model can carry its sizes in a field `sizes` (`inner.Sized`). Then they come from this
    field: the `option` neurons of a training with inner neurons have no fixed cell, and their
    weights do not show the grid.
    """
    known = getattr(model, "sizes", None)
    if isinstance(known, Sizes):
        return known
    groups = model.groups
    free, option = groups["maze.free"], groups["maze.option"]
    down = model.gx_target == option[0, maze.DIRECTIONS.index((1, 0))]
    sources = model.gx_source[down & (model.gx_weight > 0)]
    below = np.flatnonzero(np.isin(free, sources))
    columns = int(below[0]) if len(below) else len(free)
    return Sizes(
        math.isqrt(groups["sudoku.answer"].shape[1]),
        len(free) // columns,
        columns,
        len(groups["sat.free"]),
        len(groups["sat.clause"]),
    )


def checked_clues(clues, order):
    """Return the clues of some puzzles (puzzles, cells) after a check of the digits."""
    side = order * order
    clues = np.asarray(clues)
    if clues.size % side**2:
        raise ValueError(f"A puzzle must have {side**2} cells.")
    clues = clues.reshape(-1, side**2)
    if not clues.size:
        return np.zeros((0, side**2), dtype=np.uint8)
    if not np.issubdtype(clues.dtype, np.integer):
        raise ValueError("A clue must be a whole number.")
    if not 0 <= clues.min() <= clues.max() <= side:
        raise ValueError(f"A clue must be a digit from 0 to {side}.")
    return clues


def checked_formulas(formulas, variables, clauses):
    """Return the formulas as lists of clauses, after a check of their literals and of their
    sizes. A clause of the result is a list of literals.

    A formula or a clause can be an iterator, which gives its parts one time only. The check,
    the text and a comparison must use the lists of the result, and not the input again.
    """
    result = []
    for formula in formulas:
        lines = []
        for clause in formula:
            # The check of the size comes before the copy of the next clause. Thus a formula
            # that is too long ends here, also if it gives clauses with no end.
            if len(lines) == clauses:
                raise ValueError(f"A formula must have {clauses} clauses at most.")
            lines.append(list(clause))
        sat.literals_of(lines, variables)
        result.append(lines)
    return result


def run(fast, texts, read, max_rounds=None, threads=None, wipe=False):
    """Run the model on each text and return the `Runs` of `FastKernel.run`.

    The model gets only the tokens of a text: one character in each round. The runs watch the
    first `push` neuron and the first `pop` neuron. They read the neurons `read`, then `done`
    and `failed`. `max_rounds` is a limit of rounds for each text. With None, there is no
    limit: each run goes on until a round with no token changes nothing. With `wipe`, the run
    sets the y of all neurons to 0 at each rest of the search. The model must then go on from
    the synapses alone.
    """
    groups = fast.model.groups
    watch = [groups["push"][0], groups["pop"][0]]
    read = np.concatenate([np.ravel(read), [groups["done"], groups["failed"]]])
    wipe = groups["quiet"] if wipe else None
    lines = [tokens_of(text) for text in texts]
    return sat.run_streams(fast, lines, max_rounds, watch, read, threads, wipe)


def solve(fast, clues, max_rounds=None, threads=None, wipe=False):
    """Run the model on the text of each Sudoku puzzle (puzzles, cells). Return the
    `fast.Solutions`. See `run` for the other arguments."""
    model = fast.model
    answer = model.groups["sudoku.answer"]
    clues = checked_clues(clues, sizes(model).order)
    runs = run(fast, [sudoku_text(line) for line in clues], answer, max_rounds, threads, wipe)
    return solutions(runs, *answer.shape, model.count, max_rounds)


def walk(fast, mazes, max_rounds=None, threads=None, wipe=False):
    """Run the model on the text of each maze and return the `maze.Walks`. See `run` for the
    other arguments."""
    size = sizes(fast.model)
    tokens = maze.checked_mazes(mazes, size.rows, size.columns)
    return _walk(fast, tokens, max_rounds, threads, wipe)


def _walk(fast, tokens, max_rounds=None, threads=None, wipe=False):
    """Return the `maze.Walks` of `walk` for the cells of some mazes, after their check."""
    model = fast.model
    path = model.groups["maze.path"]
    runs = run(fast, [maze_text(line) for line in tokens], path, max_rounds, threads, wipe)
    return maze.walks(runs, model.count, max_rounds)


def answer(fast, formulas, max_rounds=None, threads=None, wipe=False):
    """Run the model on the text of each formula and return the `sat.Answers`. See `run` for
    the other arguments."""
    size = sizes(fast.model)
    formulas = checked_formulas(formulas, size.variables, size.clauses)
    return _answer(fast, formulas, max_rounds, threads, wipe)


def _answer(fast, formulas, max_rounds=None, threads=None, wipe=False):
    """Return the `sat.Answers` of `answer` for some formulas, after their check."""
    model = fast.model
    true = model.groups["sat.answer"]
    texts = [formula_text(formula) for formula in formulas]
    runs = run(fast, texts, true, max_rounds, threads, wipe)
    return sat.answers(runs, len(model.groups["sat.free"]), model.count, max_rounds)


def _firings(fast, text, rounds, names, wipe):
    """Return the outputs that are not 0 of the neurons of two groups in a run of a text (see
    `FastKernel.firings`)."""
    groups = fast.model.groups
    numbers = np.concatenate([groups[name].ravel() for name in names])
    wipe = groups["quiet"] if wipe else None
    return fast.firings(tokens_of(text), rounds, numbers, wipe=wipe)


def sudoku_events(fast, clues, rounds, wipe=False):
    """Return the guesses of the model on a Sudoku puzzle and the guesses that it takes back,
    in their order, in the form of the events of `search.search`: the cells and the digits
    count from 0. A round that is not one neuron with the output 1 gives the event
    ("error", round)."""
    cells, side = fast.model.groups["sudoku.decide"].shape
    names = ("sudoku.decide", "sudoku.undecide")
    lines = _firings(fast, sudoku_text(clues), rounds, names, wipe)
    events = []
    for kind, number in sat.firing_events(cells * side, lines):
        if kind == "error":
            events.append((kind, number))
        else:
            events.append((kind, number // side, number % side))
    return events


def maze_events(fast, grid, rounds, wipe=False):
    """Return the moves of the model in a maze and the moves that it takes back, in their
    order, in the form of the events of `maze.escape` (see `maze.model_events`)."""
    size = sizes(fast.model)
    tokens = maze.checked_mazes(grid, size.rows, size.columns)[0]
    return _maze_events(fast, tokens, rounds, wipe)


def _maze_events(fast, tokens, rounds, wipe=False):
    """Return the events of `maze_events` for the cells of one maze, after their check.

    The events come from the list of the outputs that are not 0. This list is short. A table
    with the y of each neuron in each round is large for a long run.
    """
    lines = _firings(fast, maze_text(tokens), rounds, ("maze.step", "maze.unstep"), wipe)
    words = {"guess": "move", "back": "back", "error": "error"}
    events = [(words[kind], number) for kind, number in sat.firing_events(len(tokens), lines)]
    # The first `step` of a run is not a move: it puts the start cell on the level 0.
    if events[:1] != [("move", int(np.flatnonzero(tokens == maze.START)[0]))]:
        return [("error", 0), *events]
    return events[1:]


def sat_events(fast, formula, rounds, wipe=False):
    """Return the guesses of the model on a formula and the guesses that it takes back, in
    their order, in the form of the events of `sat.dpll` (see `sat.model_events`)."""
    # The group has the number of variables. `sizes` reads the graph, which takes more time.
    variables = len(fast.model.groups["sat.decide"])
    lines = _firings(fast, formula_text(formula), rounds, ("sat.decide", "sat.undecide"), wipe)
    return sat.firing_events(variables, lines)


def reading_rounds(cells):
    """Return how many rounds later the search of a Sudoku starts than in the model for Sudoku
    alone.

    That model reads one token for each cell, and its bias neuron fires in the first round
    after the last token. This model reads a space between two symbols: cells - 1 more rounds.
    It finds the task after the end of the text: its bias neuron fires in the fourth round
    after the last character, which is 3 rounds later. The thresholds of the task come from
    its neuron `on`, which fires one round after the bias. After the text, the search thus
    starts 4 rounds later than in that model, and the whole run is cells + 3 rounds longer.
    """
    return cells + 3


def compare_puzzles(fast, alone, clues, answers, events=0, max_rounds=None, threads=None):
    """Run the model, and the model for Sudoku alone, on each puzzle. Return counts.

    `alone` is the `FastKernel` of a model of `circuit.build`, and `answers` has the solution
    of each puzzle (puzzles, cells). The result is a dictionary:

    - `puzzles`: the number of puzzles, and `stopped`: the runs that stopped by themselves.
    - `solved`: the runs that stopped with `done` and with the solution of `answers`.
    - `same_as_alone`: the puzzles where the two models stop by themselves and end in the same
      way: the same answer, the same numbers of guesses and of guesses taken back, and a run
      of this model that is longer by the rounds of `reading_rounds`.
    - `compared_guesses`: how many of the first `events` puzzles have a run that stopped by
      itself. Only these runs get the comparison of each guess.
    - `same_guesses`: of these puzzles, those where the model makes the guesses of the program
      `search.search` and takes back the same guesses, in the same order.
    - numbers of the runs: the rounds, the guesses, the guesses taken back, the largest synapse
      and the parts of the neurons with x > 0 and with y > 0 (the mean of the puzzles of the
      mean of the rounds of a run).
    """
    model = fast.model
    order = sizes(model).order
    clues = checked_clues(clues, order)
    answers = np.asarray(answers).reshape(clues.shape)
    result = solve(fast, clues, max_rounds, threads)
    other = solve_alone(alone, clues, max_rounds, threads)
    stopped = result.rounds > 0
    solved = stopped & result.done & ~result.failed & (result.digits == answers).all(axis=1)
    # A run that the limit ended has no end to compare.
    same = stopped & (other.rounds > 0)
    same &= result.rounds == other.rounds + reading_rounds(clues.shape[1])
    same &= (result.digits == other.digits).all(axis=1)
    for name in ("done", "failed", "pushes", "pops"):
        same &= getattr(result, name) == getattr(other, name)
    same_guesses = 0
    compared = np.flatnonzero(stopped[:events])
    for number in compared:
        expected = []
        search_program(clues[number], order, expected)
        same_guesses += sudoku_events(fast, clues[number], int(result.rounds[number])) == expected
    rounds = np.where(stopped, result.rounds, max_rounds or 0)
    return {
        "puzzles": len(clues),
        "stopped": int(stopped.sum()),
        "solved": int(solved.sum()),
        "same_as_alone": int(same.sum()),
        "compared_guesses": len(compared),
        "same_guesses": int(same_guesses),
        "rounds_mean": float(rounds.mean()) if len(rounds) else 0.0,
        "rounds_max": int(rounds.max(initial=0)),
        "guesses_mean": float(result.pushes.mean()) if len(rounds) else 0.0,
        "guesses_max": int(result.pushes.max(initial=0)),
        "backs_max": int(result.pops.max(initial=0)),
        "max_sigma": int(result.max_sigma.max(initial=0)),
        "x_active": float(result.x_active.mean()) if len(rounds) else 0.0,
        "y_active": float(result.y_active.mean()) if len(rounds) else 0.0,
    }


def compare_mazes(fast, mazes, max_rounds=None, threads=None, directions=maze.DIRECTIONS):
    """Run the model and the program `maze.escape` on each maze (mazes, rows, columns). Return
    counts of their agreement (see `maze.agreement`). `directions` is the order of the
    directions of the program."""
    mazes = np.asarray(mazes)
    size = sizes(fast.model)
    tokens = maze.checked_mazes(mazes, size.rows, size.columns)
    result = _walk(fast, tokens, max_rounds, threads)

    def events_of(number):
        return _maze_events(fast, tokens[number], int(result.rounds[number]))

    return maze.agreement(mazes, result, events_of, max_rounds, directions)


def compare_formulas(fast, formulas, max_rounds=None, threads=None):
    """Run the model and the program `sat.dpll` on each formula. Return counts of their
    agreement (see `sat.agreement`).

    The program gets the number of variables of the model, also for a formula that uses fewer
    variables. The model has neurons for each of its variables. A variable that is in no clause
    has no value at the start, as each other variable. When the search comes to it, the model
    guesses a value for it, and the program with the variables of the model does the same. A
    search that ends with a conflict before does not come to it. A program that gets only the
    variables of the formula makes no such guess.
    """
    size = sizes(fast.model)
    formulas = checked_formulas(formulas, size.variables, size.clauses)
    result = _answer(fast, formulas, max_rounds, threads)

    def events_of(number):
        return sat_events(fast, formulas[number], int(result.rounds[number]))

    return sat.agreement(formulas, size.variables, result, events_of, max_rounds)


def _facts(model):
    """Return the sizes of a model and of its graphs, for the summary."""
    facts = dataclasses.asdict(sizes(model)) | {"neurons": model.count}
    facts |= {"gx_edges": len(model.gx_weight), "gy_edges": len(model.gy_weight)}
    return facts | {"gs_synapses": len(model.gs_value)}


class WrongArgument(ValueError):
    """An argument of the script has a value that the script cannot use."""


def parser(description, summary_file):
    """Return the parser of the arguments of the comparison of `compare`."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--puzzles", type=int, help="Use only the first puzzles of train.csv.")
    parser.add_argument("--mazes", type=int, help="Use at most this number of mazes in a set.")
    help_text = "Use at most this number of formulas in a set."
    parser.add_argument("--formulas", type=int, help=help_text)
    help_text = f"Compare the guesses of this number of puzzles with the program ({EVENTS})."
    parser.add_argument("--events", type=int, default=EVENTS, help=help_text)
    help_text = "Use a random sample: this share of the problems of each set, above 0 to 1."
    parser.add_argument("--sample", type=float, help=help_text)
    parser.add_argument("--summary-file", default=summary_file)
    return parser


def sample(count, share, number):
    """Return the numbers of the problems of a random sample of a set of `count` problems, in
    rising order. The sample has the share `share` of the set, and one problem or more. With
    None as the share, it has each problem. `number` is the number of the set in the
    comparison: each set has its own draw, and a draw is the same in each run."""
    if share is None:
        return np.arange(count)
    rng = np.random.default_rng([SAMPLE_SEED, number])
    return np.sort(rng.choice(count, size=max(1, round(share * count)), replace=False))


def compare(arguments, model_of=None, rounds=None):
    """Run the comparison of the script and return its summary.

    `arguments` has the arguments of `parser`. A wrong number is a `WrongArgument`. `model_of`
    builds a model from the sizes of `build`. Without it, the model is the one of `build`. A
    second module can thus run the same comparison with other weights.

    `rounds` is a limit of rounds for the run of a maze or of a formula. A run that the limit
    ends counts as a run that did not stop. With None, these runs have no limit: the model of
    `build` stops by itself. A run of a Sudoku puzzle has the limit `ROUNDS` in each case.

    With `--sample`, the comparison runs a random sample of the problems: this share of the
    puzzles, and this share of the mazes and of the formulas of each set (`sample`). The
    guesses of the first `--events` puzzles of the sample are compared with the program. The
    summary then has the part `sample`: the share, the seed of the draw, and the number of
    problems of each set before the draw.
    """
    for name in ("puzzles", "mazes", "formulas"):
        if getattr(arguments, name) is not None and getattr(arguments, name) < 1:
            raise WrongArgument(f"--{name} must be 1 or more.")
    if arguments.events < 0:
        raise WrongArgument("--events must be 0 or more.")
    share = getattr(arguments, "sample", None)
    if share is not None and not 0 < share <= 1:
        raise WrongArgument("--sample must be above 0, and 1 at most.")
    model_of = build if model_of is None else model_of
    models = {}

    def model_for(**changes):
        """Return the kernel of the model with the sizes of `BASE` and these changes."""
        key = tuple((BASE | changes).values())
        if key not in models:
            models[key] = FastKernel(model_of(**(BASE | changes)))
        return models[key]

    # The Sudoku puzzles of train.csv. The script does not read test.csv. The check of the
    # number comes before the model: `model_of` can need much time.
    puzzles = load_train(REPO_DIR / "data" / "train.csv")
    count = len(puzzles.clues) if arguments.puzzles is None else arguments.puzzles
    if not 1 <= count <= len(puzzles.clues):
        raise WrongArgument(f"--puzzles must be from 1 to {len(puzzles.clues)}.")
    base = model_for()
    summary = {"base": _facts(base.model)}
    whole = {"share": share, "seed": SAMPLE_SEED, "puzzles": count, "mazes": [], "formulas": []}
    if share is not None:
        summary["sample"] = whole
    chosen = sample(count, share, 0)
    count = len(chosen)
    start_time = time.monotonic()
    alone = FastKernel(circuit.build())
    counts = {name: 0 for name in ("puzzles", "stopped", "solved", "same_as_alone")}
    counts |= {"compared_guesses": 0, "same_guesses": 0}
    sums = {name: 0.0 for name in ("rounds_mean", "guesses_mean", "x_active", "y_active")}
    largest = {name: 0 for name in ("rounds_max", "guesses_max", "backs_max", "max_sigma")}
    for start in range(0, count, 65536):
        stop = min(count, start + 65536)
        events = max(0, min(arguments.events, stop) - start)
        some = chosen[start:stop]
        clues, answers = puzzles.clues[some], puzzles.solutions[some]
        part = compare_puzzles(base, alone, clues, answers, events, ROUNDS)
        for name in counts:
            counts[name] += part[name]
        for name in sums:
            sums[name] += part[name] * part["puzzles"]
        for name in largest:
            largest[name] = max(largest[name], part[name])
        print(
            f"{counts['puzzles']} puzzles, {counts['puzzles'] - counts['solved']} not solved, "
            f"{counts['puzzles'] - counts['same_as_alone']} not as the model for Sudoku alone, "
            f"{time.monotonic() - start_time:.0f} s",
            flush=True,
        )
    means = {name: value / count for name, value in sums.items()}
    seconds = {"seconds": round(time.monotonic() - start_time)}
    summary["sudoku"] = {"rounds_limit": ROUNDS} | counts | means | largest | seconds

    summary["mazes"] = {"seed": maze.SEED, "sets": []}
    for number, (kind, rows, columns, count) in enumerate(maze.SETS):
        count = count if arguments.mazes is None else min(count, arguments.mazes)
        whole["mazes"].append(count)
        start_time = time.monotonic()
        fits = rows <= BASE["rows"] and columns <= BASE["columns"]
        fast = base if fits else model_for(rows=rows, columns=columns)
        size = sizes(fast.model)
        make = maze.corridor_mazes if kind == "corridors" else maze.random_mazes
        grids = make(count, rows, columns, maze.SEED)[sample(count, share, 1 + number)]
        grids = np.stack([maze.fit(grid, size.rows, size.columns) for grid in grids])
        counts = compare_mazes(fast, grids, rounds)
        facts = {"kind": kind, "maze_rows": rows, "maze_columns": columns} | _facts(fast.model)
        seconds = {"seconds": round(time.monotonic() - start_time)}
        summary["mazes"]["sets"].append(facts | counts | seconds)
        print(
            f"{rows} by {columns}, {kind}: the same moves on {counts['same_moves']} of "
            f"{counts['mazes']} mazes.",
            flush=True,
        )

    summary["formulas"] = {"seed": sat.SEED, "sets": []}
    for number, (kind, variables, least, most, count) in enumerate(sat.SETS):
        count = count if arguments.formulas is None else min(count, arguments.formulas)
        whole["formulas"].append(count)
        start_time = time.monotonic()
        fits = variables <= BASE["variables"] and most <= BASE["clauses"]
        fast = base if fits else model_for(variables=variables, clauses=most)
        if kind == "mixed":
            formulas = sat.mixed_formulas(count, variables, least, most, sat.SEED)
        else:
            formulas = sat.random_formulas(count, variables, least, most, sat.SEED)
        some = sample(count, share, 1 + len(maze.SETS) + number)
        formulas = [formulas[one] for one in some]
        counts = compare_formulas(fast, formulas, rounds)
        facts = {"kind": kind, "formula_variables": variables, "least": least, "most": most}
        facts |= _facts(fast.model)
        seconds = {"seconds": round(time.monotonic() - start_time)}
        summary["formulas"]["sets"].append(facts | counts | seconds)
        print(
            f"{variables} variables, {kind}: the same guesses on {counts['same_guesses']} of "
            f"{counts['formulas']} formulas.",
            flush=True,
        )
    return summary


def main():
    arguments_parser = parser(__doc__.split("\n")[0], SUMMARY_FILE)
    arguments = arguments_parser.parse_args()
    try:
        summary = compare(arguments)
    except WrongArgument as error:
        arguments_parser.error(str(error))
    summary_file = REPO_DIR / arguments.summary_file
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
