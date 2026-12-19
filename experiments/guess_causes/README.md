# The guess from the four causes of a candidate

**Short result.** The hand-written model for Sudoku (`circuit.build`) makes its guess in the
first cell with 2 candidates. A second form of the model chooses its guess with a rule that
reads more of the state: the four causes of each candidate. On 199,391 puzzles of the second
half of `data/train.csv`, it takes back 28.15 guesses for a puzzle, and the present model 53.70:
47.6% fewer. It needs 42.9% fewer rounds, and each answer is right. No choice here came from
these puzzles: the counts for a training read the first half of the file, and the run leaves out
the puzzles of the checks of the counts, which are also the puzzles of the tries that led to the
classes.

The rule has four classes of candidates, which are chosen by hand. Their order comes from a
count over puzzles and their answers. The count runs plain searches with random guesses, which
are written by hand, and their rules are the causes that the answers give. It reads no teacher.
6 of 6 counts at 81 cells give the same order. In a run of 1,992 puzzles with each of the 24
orders, the model with this order takes back the fewest guesses. The weights of the new neurons
are written by hand, from this order: no training by gradient descent ran here. On each of the
3,831,994 puzzles of the file, the model ends with a right answer.

## The words

- A **candidate** is one digit in one cell that the search has not removed. A **state** says
  which candidates are alive. A Sudoku of 81 cells has 729 candidates, and one of 16 cells has
  64.
- The **search** of the model removes candidates with two rules until nothing changes. Then it
  makes a **guess**: one candidate becomes the only one of its cell. If a conflict shows later,
  the search **takes the guess back**: the state before the guess comes again, without this
  candidate. The number of the guesses taken back says how long a search is.
- A **cause** is a set of candidates of which the answer has exactly one: the candidates of one
  cell, or the places of one digit in one row, in one column or in one box. 81 cells have 324
  causes. Each candidate is in four causes: that of its cell, and three others.
- A cause with exactly 2 candidates is a **pair**. If one candidate of a pair is wrong, the
  other one is right. Example: a cell with the candidates 3 and 7 is a pair, and so is a row in
  which only two cells can still have the digit 5.
- The **present model** is `circuit.build(3)`. Its guess is the smallest digit of the first cell
  with 2 candidates, or of the first cell with more if no cell has 2. It reads one of the four
  causes: the cell.
- The **program** is `search.search`: the same search as a normal program. The tests compare it
  with the model, guess by guess.
- A **teacher** is the rule function of the normal search program (`trained.sudoku_roles`),
  which knows the rows, the columns and the boxes. Earlier trainings of this project got their
  targets from it. The count of this folder does not read it, and it reads no table of the rows,
  the columns and the boxes. Two checks of this folder do read such things: `model.py` compares
  the guesses of the model with the program, and `count.py` says if the causes that the answers
  gave are those of the rules of Sudoku.

## 1. The rule: four classes of candidates

A candidate that is alive, in a cell with 2 or more candidates, has one of four classes
(`choice.CLASSES`):

| Class | The cell of the candidate | Its three other causes |
|---|---|---|
| `both` | is a pair | exactly one is a pair |
| `cell` | is a pair | none is a pair |
| `place` | is a pair | two or three are pairs |
| `place` | has 3 or more candidates | one or more are pairs |
| `open` | has 3 or more candidates | none is a pair |

An **order** of the classes says which class is the best: the four names, the best first. The
guess is the first candidate of the best class that a candidate of the state has: the first in
the order of the cells, and then of the digits. There are 24 orders. `choice.classes_of` and
`choice.choose` are the rule as a normal program, and `search.search` runs a search with it
(`classes=`).

The four classes are chosen by hand. Before this work, some tries with a plain search compared
rules with 2 to 20 classes on puzzles of the second half of `data/train.csv`. By the notes of
those tries, the rule with these four classes had nearly the gain of the largest ones: it took
back 47% to 50% fewer guesses than the rule of the present model, and rules with 10 to 14
classes 50% to 56% fewer. No log of this folder has those tries, and no test checks these
numbers: they are background, and no result of this folder. By the same notes, the puzzles of
the tries were the puzzles of the checks of `count.py` with the seeds 0, 1 and 2 (5,994
different puzzles). The runs of the model on puzzles of the second half leave these puzzles out.

## 2. The order of the classes comes from a count

The **cost** of a first guess in a state is the number of the guesses of a search that starts at
the state with this guess, and makes each later guess at random. `answers.choice_costs` counts
it for the four classes:

1. A search with random guesses runs for each of 1,000 puzzles. Each state in which it makes a
   guess, and which has candidates of 2 or more classes, is kept.
2. For 8,000 kept states at most, chosen at random, 6 candidates of each class at most are the
   first guess of a search. A state gives each of its classes the mean of the logarithm of these
   costs.
3. For each two classes, the **gap** of a state with both is the difference of their two means.
   One class is cheaper than the other if the mean of the gaps is more than 3 times its error
   away from 0.
4. The result is an order if the count says which class is cheaper for each two of the four, and
   these 6 answers are one order. Else the count gives no order.

The searches of the count are plain searches that are written by hand (`answers.random_search`):
they take candidates away with the causes, and they guess at random. The causes come from the
answers of 2,000 puzzles (`answers.causes`): 324 causes at 81 cells and 64 at 16 cells, which
are the causes of the rules of Sudoku. The classes of a candidate come from these causes too
(`answers.cause_classes`). So the count reads puzzles and their answers. It reads no teacher and
no table of the rows, the columns and the boxes. What is given by hand: the form of a cause, the
plain search, and the four classes.

**81 cells.** For each of 3 seeds, the count ran for 1,000 of the 2,000 puzzles of the first
half of the file that gave the causes, and again for 1,000 of 2,000 puzzles of the second half,
with the same causes and with other random numbers. Each of the 6 counts gives the order `both`,
`cell`, `place`, `open`. The table has the two classes that are nearest in each count, `cell`
and `place`: the mean of their gaps, its error, and how many errors the mean is away from 0.

| Seed | Puzzles | Kept states | Gap of `cell` and `place` | Error | Errors from 0 |
|---|---|---|---|---|---|
| 0 | first half | 212,938 | -0.0373 | 0.0051 | 7.3 |
| 0 | second half | 200,477 | -0.0418 | 0.0051 | 8.2 |
| 1 | first half | 187,328 | -0.0398 | 0.0050 | 8.0 |
| 1 | second half | 206,345 | -0.0409 | 0.0050 | 8.2 |
| 2 | first half | 198,900 | -0.0460 | 0.0050 | 9.2 |
| 2 | second half | 201,959 | -0.0419 | 0.0050 | 8.4 |

In the first count, the mean of the logarithm of the cost is 0.65 for `both`, 1.14 for `cell`,
1.21 for `place`, 1.79 for `open`. Each other two classes are 31 errors or more apart in each
count. No search of a count reached its limit of 20,000 guesses: none of the 1,049,445 searches
of a first guess, and none of the 6,000 searches of the step 1.

The error of a mean takes the states as independent, and the states of one puzzle are not: the
8,000 states of a count come from 1,000 puzzles. The six counts read different puzzles, but for
a few, and their six means of the table have a standard deviation of 0.0029: no more than the
error of one count.

**16 cells.** A puzzle of 16 cells with one answer needs no guess, so the count uses puzzles
with few clues, made from the answers (as the count of two classes of cells in
`experiments/answer_targets`). Each of the 6 counts gives no order: none says which of `cell`
and `open` is cheaper. The 5 other answers are the same in each count: `cell` and `open` are
cheaper than `both` and `place`, and `both` is cheaper than `place`. So the small puzzles with
few clues have other costs than the puzzles of 81 cells, where `both` is the cheapest class. The
small model is for the tests of the neurons, with each of the 24 orders.

## 3. The rule in the model

`circuit.build(order, classes=...)` gives the model with this rule, for one order of the
classes. `choice.wire` makes the neurons. The search of the model, its memory in the synapses
and its timing are those of the present model: only the neurons that choose the guess are
others. The table has the groups at 81 cells. The round is the number of rounds after a change
of the candidates in which the group has its last change.

| Round | Group | Neurons | What it is at a rest |
|---|---|---|---|
| 1 | `two_up`, `three_up`, `four_up` | 243 | The candidates of a cell less 1, 2 and 3, or 0. |
| 1 | `two_places`, `three_places`, `four_places` | 729 | The places of a digit in a row, a column or a box less 1, 2 and 3, or 0. |
| 2 | `in_open`, `no_pair`, `cell_pair`, `cell_only` | 2,916 | Four marks of a candidate. Its class is a sum of them. |
| 3 | `absent` | 4 | 1 if no candidate has one of the 1, 2, 3 or 4 best classes. |
| 4 | `pick` | 729 | 1 for each candidate of the best class that a candidate has. |
| 4 | `pick_over` | 729 | 0. Between two rests: what `pick` has above 1. |
| 4 | `can_branch` | 1 | 1 if a candidate has a class: there is a guess. |
| 5 | `cell_pick` | 81 | The number of the picked candidates of a cell. |
| 6 | `first_cell` | 81 | 1 if no cell before this one has a picked candidate. |
| 7 | `branch` | 729 | 1 for the guess. |

- **A sum of counters says if a cause is a pair.** With the counters `two`, `three` and `four`
  of a cause, two - 2 * three + four is 1 for exactly 2 candidates and 0 for each other number.
  So no neuron says this for a cause: a mark of a candidate reads the counters. `in_open` reads
  those of its cell, and each of the three other marks reads those of all four causes of the
  candidate.
- **The class of a candidate is a sum of its four marks** (`choice.MARKS`). With alive (the
  candidate), opened and pair (its cell has 2 or more, or exactly 2 candidates) and pairs (how
  many of its three other causes are pairs): `in_open` = relu(alive + opened - 1), `no_pair` =
  relu(alive + opened - 1 - pair - pairs), `cell_pair` = relu(2 * alive + 2 * pair - 2 - pairs),
  and `cell_only` = relu(alive + pair - 1 - pairs). Then `both` is `cell_pair` - 2 *
  `cell_only`, `cell` is `cell_only`, `open` is `no_pair`, and `place` is `in_open` - `no_pair` -
  `cell_pair` + `cell_only`.
- **The order of the classes is in the weights of `absent` and `pick`.** A class has a rank: 4
  for the best one, down to 1. `pick` = relu(`absent[0]` + `absent[1]` + `absent[2]` + rank - 3)
  is 1 for a candidate if no candidate has a better class.
- **The timing of the search does not change.** After the last change of the candidates, the
  search does not read `can_branch` before the round 5, and `branch` not before the round 8.
  Here they have their last change in the rounds 4 and 7.
- **Between two rests, the groups hold numbers of different rounds.** `pick` can then be up to
  4. `pick_over` = relu(the same sum - 1) takes away what it has above 1, so `branch` is 0 or 1
  in each round. The neuron `decide` of the search needs this: a `branch` of 2 would write a
  guess with no pulse of the search.

With the order of the count, the model has 17,204 neurons and 294,817 weights between them (the
edges of gx), and the present model 12,178 and 243,700. Each order has the same number of
neurons, and 292,630 to 298,462 weights. Each weight is a whole number. In the first run of part
5, 7.30% of its neurons have an input above 0 in a round and 4.05% an output above 0, and in the
present model 7.97% and 3.18%.

## 4. The model with each of the 24 orders

`model.py` ran the model with each order on 1,992 puzzles of the second half of
`data/train.csv`, with a limit of 1,000,000 rounds for a puzzle, which no run reached. The first
line is the present model. 192 of these puzzles are also in the first run of part 5.

| Order of the classes | Runs that ended | Right answers | Guesses | Taken back | Rounds |
|---|---|---|---|---|---|
| the present model | 1,992 | 1,992 | 115,776 | 110,254 | 6,799,349 |
| `both`, `cell`, `place`, `open` | 1,992 | 1,992 | 59,448 | 54,357 | 3,673,233 |
| `both`, `cell`, `open`, `place` | 1,992 | 1,992 | 61,448 | 56,393 | 3,807,604 |
| `cell`, `both`, `place`, `open` | 1,992 | 1,992 | 85,385 | 80,488 | 5,153,329 |
| `cell`, `both`, `open`, `place` | 1,992 | 1,992 | 88,858 | 84,037 | 5,381,748 |
| `cell`, `place`, `both`, `open` | 1,992 | 1,992 | 89,163 | 84,170 | 5,366,013 |
| `cell`, `place`, `open`, `both` | 1,992 | 1,992 | 89,163 | 84,170 | 5,366,013 |
| `both`, `place`, `cell`, `open` | 1,992 | 1,992 | 94,444 | 89,020 | 5,636,368 |
| `both`, `place`, `open`, `cell` | 1,992 | 1,992 | 94,444 | 89,020 | 5,636,368 |
| `both`, `open`, `place`, `cell` | 1,992 | 1,992 | 98,142 | 93,261 | 5,926,698 |
| `both`, `open`, `cell`, `place` | 1,992 | 1,992 | 98,164 | 93,283 | 5,927,482 |
| `cell`, `open`, `place`, `both` | 1,992 | 1,992 | 113,649 | 108,725 | 6,399,991 |
| `cell`, `open`, `both`, `place` | 1,992 | 1,992 | 113,653 | 108,729 | 6,399,783 |
| `place`, `both`, `cell`, `open` | 1,992 | 1,992 | 155,940 | 149,887 | 9,068,551 |
| `place`, `both`, `open`, `cell` | 1,992 | 1,992 | 155,940 | 149,887 | 9,068,551 |
| `place`, `cell`, `both`, `open` | 1,992 | 1,992 | 155,940 | 149,887 | 9,068,551 |
| `place`, `cell`, `open`, `both` | 1,992 | 1,992 | 155,940 | 149,887 | 9,068,551 |
| `place`, `open`, `both`, `cell` | 1,992 | 1,992 | 155,940 | 149,887 | 9,068,551 |
| `place`, `open`, `cell`, `both` | 1,992 | 1,992 | 155,940 | 149,887 | 9,068,551 |
| `open`, `both`, `place`, `cell` | 1,992 | 1,992 | 2,952,636 | 2,947,798 | 127,604,660 |
| `open`, `both`, `cell`, `place` | 1,992 | 1,992 | 2,952,702 | 2,947,864 | 127,607,548 |
| `open`, `place`, `both`, `cell` | 1,992 | 1,992 | 2,953,219 | 2,948,379 | 127,639,660 |
| `open`, `place`, `cell`, `both` | 1,992 | 1,992 | 2,953,219 | 2,948,379 | 127,639,660 |
| `open`, `cell`, `both`, `place` | 1,992 | 1,992 | 2,957,241 | 2,952,408 | 127,974,459 |
| `open`, `cell`, `place`, `both` | 1,992 | 1,992 | 2,957,289 | 2,952,457 | 127,978,600 |

The order of the count, `both`, `cell`, `place`, `open`, takes back the fewest guesses: 50.7%
fewer than the present model. 12 of the 24 orders take back fewer guesses than the present
model. Each run ended with the right answer. The 6 orders with `open` first take back 27 times
the guesses of the present model. The 6 orders with `place` first have the same numbers of
guesses, of guesses taken back and of rounds.

## 5. The model with the order of the count

The model with the order `both`, `cell`, `place`, `open` and the present model ran on puzzles of
the second half of `data/train.csv`, with no limit that a run reached. The puzzles are chosen at
random, with a seed, less the puzzles of the checks of `count.py`.

| Seed | Puzzles | Model | Right answers | Guesses for a puzzle | Taken back for a puzzle | Rounds for a puzzle |
|---|---|---|---|---|---|---|
| 0 | 199,391 | present | 199,391 | 56.42 | 53.70 | 3316.18 |
| 0 | 199,391 | four causes | 199,391 | 30.71 | 28.15 | 1895.07 |
| 1 | 19,941 | present | 19,941 | 57.60 | 54.90 | 3384.37 |
| 1 | 19,941 | four causes | 19,941 | 30.72 | 28.16 | 1896.76 |
| 2 | 19,925 | present | 19,925 | 56.64 | 53.90 | 3327.69 |
| 2 | 19,925 | four causes | 19,925 | 31.01 | 28.43 | 1911.32 |

The model with the four causes takes back 47.6%, 48.7% and 47.3% fewer guesses, and it needs
42.9%, 44.0% and 42.6% fewer rounds. Each run of both models ended with a correct grid that has
the clues, and the two grids of a puzzle are the same. In the first 2,000, 500 and 500 puzzles
of the three runs, each guess of the model and each guess that it took back is that of the
program with the same rule. The runs left out 609, 59 and 75 puzzles that the checks of
`count.py` read. The three runs share some puzzles: they have 234,937 different puzzles in all.

The logs have the seconds of each line: the time to make the model, to run it and to count, for
one run on this machine. In the run of part 4, which compares no guess, the 1,992 puzzles took
1.3 seconds with the model of this order and 1.5 seconds with the present model. This is no
careful measure, and it does not say what a round costs.

**The whole file.** Both models also ran on each of the 3,831,994 puzzles of `data/train.csv`
(`logs/model_all.log`). This run has the puzzles that the counts and the tries read, so it is a
check that each search ends with a right answer, and it is no second measure of the gain. Each
run of both models ended with a correct grid that has the clues, and the two grids of a puzzle
are the same. The model takes back 28.13 guesses for a puzzle and the present model 54.15, and
it needs 1894.35 rounds for a puzzle and the present model 3340.18.

**16 cells.** The small model ran 2,000 made-up puzzles with each of the 24 orders. Most of
these puzzles have more than one answer. Each run ended with a correct grid, and each guess of
each run is that of the program with the same order. The present model makes 4,178 guesses and
takes back 0; the orders make 3,030 to 4,237 guesses, and 8 of them take guesses back. These
runs test the neurons. They say little of the rule.

## What the runs do not show

- **The classes are chosen by hand.** The count chooses among the 24 orders of four given
  classes. It does not find the classes, and it does not say if other classes are better. The
  tries that led to the classes are not in the logs: what part 1 says of them, and of their
  puzzles, is from notes. Two later experiments have no classes of a person: in
  `experiments/guess_turns` a count makes the classes, and in `experiments/guess_learned`
  gradient descent learns a score of a candidate.
- **The count is a search program too.** Its plain search is written by hand, and so is the form
  of a cause. What it does not have is the teacher, and a table of the rows, the columns and the
  boxes.
- **A file of puzzles with one answer is given.** The description of the file says that each
  puzzle has one answer. No run here checks it.
- **The order in a class is chosen by hand**: the first cell, and its smallest digit.
- **No weight here is learned by gradient descent.** A program writes the weights of the new
  neurons from the order of the count. Writing them was the simpler way: the rule is known as a
  formula once the order is known. A training of these neurons in the module of the inner
  neurons (`inner.py`), with a target for the guess only, is not tried.
- **The cost of the count is that of a search with random later guesses**, not of the search of
  the model. The order that it gives is still the best of the 24 in the model, in the puzzles of
  part 4.
- **The counts of 16 cells give no order**, and the answers that they do give are not those of
  the counts of 81 cells.
- **The puzzles of 81 cells are those of `data/train.csv`, and those of 16 cells are made up.**
  No run reads `data/test.csv`, and this is no result for the benchmark of the project.
- **The model for three tasks (`shared.py`) and the trainings of the module keep the present
  rule.** The new rule is in the model for Sudoku alone.

## The files

- `count.py`: the count of the order (`logs/count_full.log`, `logs/count_small.log`).
- `model.py`: the model with one order or more, against the present model and the program
  (`logs/orders_full.log`, `logs/model_full*.log`, `logs/model_all.log`,
  `logs/model_small.log`).
- `run.sh` writes a log, and `runs.sh` has the runs of the logs. Each run is on the processor,
  in the dev container.
- The rule and its neurons are in `src/bdh_sudoku/backtracking/choice.py`, and the count in
  `src/bdh_sudoku/backtracking/answers.py`. `tests/test_choice.py` tests them, and
  `tests/test_guess_causes.py` reads the logs.

