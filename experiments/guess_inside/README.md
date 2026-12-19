# The guess of Sudoku, trained in the module of the inner neurons

**Short result.** The search of the model fills a grid with **guesses**. When its rules write no
more digit, it chooses a **candidate**, one digit in one cell that is still possible, and writes it.
A guess that leads to a conflict is **taken back**. The rule that chooses the candidate decides how
long a search is. The measure here is the number of the guesses that the searches of some puzzles
take back: fewer is better.

`experiments/guess_relayed` learned such a rule with no teacher. A small net gives each candidate a
cost, and gradient descent fits the net with costs that plain searches measure: it learns which
candidate of a state costs less. But that training ran outside the model: a program then built a
model around each trained net, with the neurons that this net needed.

Here the model is there first. Its Sudoku has the neurons of the net before a training, in a fixed
**form**: for each candidate 16 numbers to send, 48 marks and 15 levels. `inner.train`, the module
that trains the other rules of the model for three tasks, trains this rule too, with a new method
("cost"). It gives the model the weights as **tables**, as it does for each other rule. The net has
seven **blocks**: a block is a set of neurons with the neurons that they read, and its table has one
weight for each pair of them. A training changes weights of the model, and no neuron.

Three bars and one comparison were stated before the runs of 81 cells ran. Each bar is met.

- **Bar 1: the trainings are those of `guess_relayed`.** The module draws the puzzles of a seed as
  that experiment does, and it runs the same descent. So with the same seed it must give the same
  score. It does: each of the 18 turns of the six trainings has the counts, the losses and the score
  of the turn of `guess_relayed` with the same seed, number for number (section 3). This is a check
  of the new path. It is no new measure of the rule: the same seeds are the same trainings.
- **Bar 2: the tables are the rule.** In each state of a check, each neuron of the seven blocks has,
  with its table, the output that the learned rule gives as a normal program: in 3,000 of 3,000
  states of searches of the puzzles of the trainings, and in 600 of 600 states of searches of other
  puzzles (section 3). The seven blocks have 67,554 of the neurons of the net. Its 923 other neurons
  have hand-written weights and no table: this check does not run them, and bar 3 does.
- **Bar 3: the trained model makes the guesses of the plain search.** The table has the guesses that
  the searches of the 2,000 puzzles of the check of each seed take back. The first column is the
  plain search of `guess_relayed` with the score of the seed. The two others are the model for three
  tasks with the tables of the seed: with hand-written weights for each other rule, and with the
  learned weights of an earlier run for them (section 4). The numbers are the same, as they must be.
  Each run of each model ends with a correct grid that has the clues, and for each of the 2,000
  puzzles of each seed both models make, guess by guess, the guesses of the plain search.

| Seed | Plain search, `guess_relayed` | Model, other weights by hand | Model, other weights learned |
|---|---|---|---|
| 0 | 27,300 | 27,300 | 27,300 |
| 1 | 25,717 | 25,717 | 25,717 |
| 2 | 23,744 | 23,744 | 23,744 |
| 3 | 26,450 | 26,450 | 26,450 |
| 4 | 24,803 | 24,803 | 24,803 |
| 5 | 25,934 | 25,934 | 25,934 |
| Mean | 25,658 | 25,658 | 25,658 |

- **Bar 3 also asked that the two other tasks keep their answers.** They do. The search of a model
  with the net waits 3 rounds longer at each rest, and the three tasks share this search. On 3,000
  mazes and 1,000 formulas, each model with the net has the answer and each move or guess of the
  normal programs. The mean of the rounds of a run of a set is 5.0% to 19.4% higher (section 4).
- **The comparison: one model before and after its training.** Before its training, the model with
  the net guesses the first candidate that is open: on the puzzles of the check of the seed 0 it
  takes back 162,796 guesses. After the training of the seed 0 it takes back 27,300: 83.2% fewer.
  The present model, which has no net and guesses in the first cell with 2 candidates, takes back
  111,320 on the same puzzles, and the trained model 75.5% fewer than that (section 4).

The cost is the size of the model: 89,139 neurons, against 21,145 for the present model. 67,554 of
them are in the seven blocks that learn.

This step changes where the weights of the guess come from. It does not change what a person still
chooses: the form of the net, the numbers of its neurons, and the numbers and the loss of the
training are those of `guess_relayed`. Section 7 has the list.

One more run, which no bar asked for: one run of the module trains each chain of the Sudoku of the
model with the net, from 2,000 puzzles and their answers and with no teacher. Each is solved, and
the model with their tables makes the guesses of the plain search too (section 5).

**A later step: the last block of Sudoku that learned with the teacher.** The Sudoku of the model
with the net has 13 blocks that learn. The chains `guess`, `writes` and `conflict` have 12 of them.
The last one, `naked`, says that a candidate is the only one of its cell, and its learned weights
still came from a training with the teacher. It is now a fourth chain, with no inner neuron, and it
learns from the same puzzles and their answers. It is solved for each of 6 seeds of each size, and
its table is the hand-written one each time, weight for weight (section 5). At 16 cells the first
training of a seed solves it. At 81 cells the first training does for 3 of the 6 seeds: the others
take 2, 2 and 4 trainings, because the module stopped the ones before at a check. In a control with
no such stop, the first training solves the chain for each seed. With the four chains of one run, no
weight of the Sudoku of the model comes from a training with the teacher. The chains of the maze
and of the formulas did when these runs ran: two later experiments, `experiments/formula_answers`
and `experiments/maze_ways`, train them with no teacher.

## The words

- A **candidate** is one digit in one cell that the search has not removed. A **state** says which
  candidates are alive. 81 cells have 729 candidates.
- The **search** removes candidates with two rules until nothing changes. Then it makes a **guess**:
  one candidate becomes the only one of its cell. If a conflict shows later, the search **takes the
  guess back**: the state before the guess comes again, without this candidate.
- A **cause** is a set of candidates of which the answer has exactly one: the candidates of one
  cell, or the places of one digit in one row, in one column or in one box. 81 cells have 324
  causes. The causes come from puzzles and their answers (`answers.causes`), with no table of the
  rows, the columns and the boxes. The **graph of the causes** says which candidate is in which
  cause, and the **kind** of a cause is a number that a rule gives it from this graph alone: for
  Sudoku the cells, the rows with the columns, and the boxes.
- A candidate is **open** if it is alive and each of its causes has 2 or more candidates: it can be
  a guess.
- The **net** is the rule of the guess of `relayed.py`. A candidate reads counters of its causes,
  **sends** numbers to its causes, and makes **marks** from the counters and from what the other
  candidates of its causes send. A weighted sum of the marks is the **cost** that the net gives the
  candidate. The **levels** cut the costs into classes, and the guess is the first open candidate of
  the best class. `experiments/guess_relayed/README.md` has the net in full.
- The **form** of the net is the number of its neurons of each kind for one candidate: how many
  numbers it sends, how many marks it has, and how many levels there are.
- A **block** is a set of neurons that learn together, with the neurons that they read. Its
  **table** has a row for each of its neurons and a column for each neuron that they read: a weight
  that is not 0 is one edge of the model.
- A **chain** is a list of blocks that one training of `inner.train` solves together. The model for
  three tasks has chains for each task. For Sudoku: `writes` (which digits the rules write),
  `conflict` (is the state wrong), `guess`, and `naked` (is a candidate the only one of its cell).
  An **inner neuron** is a neuron of a chain that only learned neurons read: no example has a number
  for it. The chain `naked` has none: it is one block, and each of its neurons has a target in each
  example.
- The **cost of a first guess** in a state is the number of the guesses of a search that starts at
  the state with this guess. The training measures it with plain searches. The fit does not learn
  this number itself. Its target is the logarithm of the cost, with the second loss plus a number of
  the group of the candidate, and its loss counts only how the candidates of one state differ: a
  number that is the same for each candidate of a state changes no loss (`costed.targets_of`,
  `costed.loss_of`). A **turn** is one round of the training: searches, measured costs, a fit.
- A **plain search** is a normal program with the causes as its only rules. A **teacher** is the
  rule function of the normal search program of the repository. No training of this folder reads the
  teacher.
- The **present model** is the model for three tasks of `shared.build` with no net: its guess is in
  the first cell with 2 candidates, or the first cell with more if no cell has 2.

## 1. The model with the net

`shared.build(..., form=relayed.Form(sends, marks, levels))` gives the Sudoku of the model the
neurons of the net for this form. The full model has the form 16, 48, 15 (`inner.NET_FORM`): the
largest numbers that a training of `guess_relayed` can give. With no score, the weights of the net
are those of the rule with no weight (`relayed.flat`): each open candidate has the cost 0, and the
guess is the first open candidate.

The net has seven blocks (`relayed.BLOCKS`, `trained.NET`). A rule gives each of them a table
(`relayed.tables`):

| Block | Neurons at 81 cells | Weights that are not 0, six trainings |
|---|---|---|
| `count_cause` | 2,592 | 25,920 |
| `in_open` | 729 | 7,290 |
| `sent` | 11,664 | 395,847 to 396,576 |
| `relay` | 5,184 | 46,656 |
| `mark` | 34,992 | 3,381,102 to 3,459,834 |
| `level` | 10,935 | 556,227 to 567,162 |
| `pick` | 1,458 | 118,098 to 119,556 |
| All seven | 67,554 | 4,531,869 to 4,622,265 |

- `count_cause`, `in_open` and `relay` have the graph of the causes: the counters of each cause, if
  a candidate is open, and the sum of what the candidates of a cause send. Their weights are 1, -1
  and thresholds. They come from the causes that the answers of the training give, and they are the
  same for each score with these causes.
- `sent`, `mark`, `level` and `pick` have the weights of the score. The weights of a block are the
  same at each candidate, for each kind of cause.

The net has 923 more neurons, with weights that no training changes: they say if a class of
candidates is there (`no_open`, `absent`), they find the first cell with a candidate of the best
class (`cell_pick`, `first_cell`), and three groups hold a number times 2^20, for a weight that does
not fit into one edge. The neurons of the next guess (`branch`, `can_branch`), which the present
model has too, read them. A table is large and has few weights that are not 0: the table of `mark`
has 34,992 rows and 8,507 columns, and 3,381,102 to 3,459,834 weights. So a table of the net is kept
as a list of its weights (`graph.Sparse`).

A score that uses fewer neurons than the form has leaves neurons with no weight. The search of the
model waits 3 rounds longer at each rest than that of the present model, as this net needs
(`relayed.MORE`). The three tasks share one search, so the mazes and the formulas wait longer too.

## 2. The training in the module

`inner.train` trains a chain with the method "cost" (`inner.COST_GUESS`) in these steps:

1. **The puzzles and the causes.** The puzzles of a seed are those of a lesson from answers
   (`answers.puzzles_of`): for 81 cells, 2,000 puzzles of the first half of `data/train.csv`. Their
   answers give the causes (`answers.causes`).
2. **The rule.** `costed.learned_rule` learns a score in three turns, as in `guess_relayed`: plain
   searches of the puzzles, measured costs of first guesses, a fit by gradient descent with floats,
   whole numbers by a scale, and levels. The net of the fit has the neurons of the blocks `sent` and
   `mark` and their inputs. The numbers of its neurons are those of the form of the model.
3. **The tables.** `relayed.tables` makes the table of each block from the rule, for the form of the
   model.
4. **Two checks.** In states of searches with the learned rule, each neuron of each of the seven
   blocks must have, with its table, the output that the rule gives as a normal program
   (`inner.cost_wrong`). The first check has up to 500 states of the puzzles of the training. The
   searches run again, with the rule of the last turn: a state of this check can be a state of a
   fit. The second has up to 100 states of a fifth as many other puzzles: for 81 cells, puzzles of
   the second half of `data/train.csv`. For 16 cells a puzzle with one answer needs no guess, so
   both checks search puzzles with few clues, made again from the answers of their puzzles, as the
   turns do. The checks do not run the neurons of the net with hand-written weights.

The chain is **solved** if the training gave a rule, each check has a state, and no state of either
check is wrong. Its tables then go into the model with `inner.wire`, in the place of the weights of
the seven blocks.

This is not the method of the other chains ("shared"), and "solved" says less here:

- For another chain, an example has a target that a neuron must give, and a solved chain is right in
  each example. Here the target comes from measured costs: their logarithms, compared among the
  candidates of one state. The fit comes near it and does not meet it. The checks say that the
  tables are the learned rule. How good the rule is, only the guesses that a search takes back say.
- The check reads the states that it gets. A weight that no neuron uses in them could be another
  number. `tests/test_relayed.py` tests the tables of made-up rules in random states too.
- Each neuron of the net has its place. Hand-written neurons read `level` and `pick`, and a block
  has the same weights at each candidate. No neuron is spare, and no two swap their places.
- If the answers give other causes than those of the Sudoku of the model, the chain fails. The
  search of the model is written for these causes. This is a check with a table of the rules
  (`answers.known_causes`), which the training itself does not read.

## 3. The trainings: 81 cells

Six trainings, with the seeds 0 to 5 and the second loss of `guess_relayed` (`loss=group`). The fit
ran on the graphics card, and three trainings ran at the same time.

| Seed | Numbers sent | Marks | Levels | Weights of the tables | Edges of the model | States, training puzzles | States, other puzzles | Seconds |
|---|---|---|---|---|---|---|---|---|
| 0 | 16 | 48 | 15 | 4,613,517 | 4,892,159 | 500 | 100 | 2,410 |
| 1 | 16 | 48 | 15 | 4,619,349 | 4,897,991 | 500 | 100 | 2,025 |
| 2 | 16 | 48 | 15 | 4,622,265 | 4,900,907 | 500 | 100 | 2,409 |
| 3 | 16 | 48 | 15 | 4,619,349 | 4,897,991 | 500 | 100 | 2,011 |
| 4 | 16 | 48 | 15 | 4,617,162 | 4,895,804 | 500 | 100 | 2,346 |
| 5 | 16 | 47 | 15 | 4,531,869 | 4,810,511 | 500 | 100 | 1,796 |

- **Each turn is the turn of `guess_relayed`.** A line of a turn has counts of its searches (the
  puzzles, their guesses, the states that it kept, the first guesses that it measured), three losses
  (of a score that is the same for each candidate, of the fit, and of the fit with whole numbers),
  the scale, and the score with each of its whole numbers. Each of the 18 lines has each of these
  fields as the line of the log `group_hear` of `experiments/guess_relayed` has it for the same seed
  and turn. Two fields are left out of this comparison: the time, and the plain searches of the
  puzzles of a check, which only the older line has (this script does not run them). The logs have
  counts and scores, and not each puzzle, state or cost. So the scores are those whose plain
  searches that experiment measured.
- **No state of a check is wrong:** 0 of 3,000 and 0 of 600. The states of the second check are of
  400 puzzles of the second half of `data/train.csv`: a draw of their own for each seed. No fit
  reads the second half. The check runs after the fit and changes no weight. It decides if the chain
  counts as solved: a chain with a wrong state gets no tables, and its seed has no model in section
  4. No chain was refused here.
- **The model has the same neurons each time:** 89,139. Before a training its graph has 360,695
  edges, and after it 4,810,511 to 4,900,907.
- The columns "Numbers sent", "Marks" and "Levels" say how many neurons of the form the score of the
  seed uses.

## 4. The model runs

The puzzles of a seed are the 2,000 puzzles of its check in `guess_relayed`: puzzles of the second
half of `data/train.csv`. No training reads them. No choice of this experiment was made with them:
its numbers and its loss are those of `guess_relayed`, where the puzzles of the check of the seed 0
chose numbers and the second loss.

**With hand-written weights for each other rule.** The model is `shared.build` with the form, and
the tables of the seed in the place of the weights of the seven blocks. For the seed 0:

| Model | Neurons | Edges | Guesses | Guesses taken back | Rounds |
|---|---|---|---|---|---|
| Present model, no net | 21,145 | 274,390 | 116,772 | 111,320 | 7,056,040 |
| With the net, before the training | 89,139 | 360,695 | 168,170 | 162,796 | 10,919,402 |
| With the net, trained | 89,139 | 4,892,159 | 31,050 | 27,300 | 2,412,719 |

- For each seed, the trained model takes back as many guesses as the plain search of `guess_relayed`
  with the score of the seed (the table at the top), and it makes as many guesses. For each of the
  2,000 puzzles it makes, guess by guess, the guesses and the guesses taken back of the plain search
  with the learned rule. The same holds for the model before its training and the plain search with
  the rule with no weight.
- Each of the 16,000 runs ends with a correct grid that has the clues.
- The present model takes back 111,320 guesses: the number of the plain search with its rule in
  `guess_relayed`. The plain search with the four classes that a person chose takes back 58,567 on
  these puzzles there.
- In a round of a run of the trained model, 4.59% to 5.37% of the neurons have an input above 0, and
  3.92% to 4.70% an output above 0.

**With learned weights for each other rule.** `results/inner/answers_weights.npz` has the weights of
a saved run of the module (`--answers`): each chain of each task with the method "shared". The
chains `writes` and `conflict` of Sudoku learned from puzzles and their answers there, with no
teacher, and the chains of the maze and of the formulas with the teacher. Each block of no chain has
the weights of `trained.py`, which learned with the teacher. The chain `guess` of that run is for
the present rule of the guess, and a model with the net does not have its blocks: the net is in its
place.

| Model | Neurons | Edges | Guesses | Guesses taken back | Rounds |
|---|---|---|---|---|---|
| Model of the saved run, no net | 21,145 | 270,129 | 116,772 | 111,320 | 7,056,040 |
| With the net, before the training | 89,139 | 359,675 | 168,170 | 162,796 | 10,919,402 |
| With the net, trained | 89,139 | 4,891,139 | 31,050 | 27,300 | 2,412,719 |

Each count of the runs above holds for these models too: the same guesses taken back for each seed,
a correct grid in each run, and the guesses of the plain search for each of the 2,000 puzzles of
each seed.

**Mazes and formulas.** Each model of the runs above also runs the first 1,000 mazes and the first
200 formulas of each set of the repository that fits the model: seven models with the net and one
with no net, of each of the two kinds. That is 48,000 runs of mazes and 16,000 runs of formulas.
Each run has the answer of the normal program (`maze.escape`, `sat.dpll`) and each of its moves or
guesses. The rounds are the mean of a run, for the seed 0 with hand-written weights:

| Set | Problems | Rounds, present model | Rounds, model with the net | More |
|---|---|---|---|---|
| Mazes, random walls, 8 by 8 | 1,000 | 843.7 | 932.1 | 10.5% |
| Mazes, random walls, 16 by 16 | 1,000 | 1,795.6 | 2,143.5 | 19.4% |
| Mazes, corridors, 15 by 15 | 1,000 | 1,397.6 | 1,637.0 | 17.1% |
| Formulas, 10 variables, clauses of 3 literals | 200 | 1,500.1 | 1,624.9 | 8.3% |
| Formulas, 20 variables, clauses of 3 literals | 200 | 2,848.3 | 2,990.1 | 5.0% |
| Formulas, 30 variables, clauses of 3 literals | 200 | 5,324.3 | 5,596.4 | 5.1% |
| Formulas, 50 variables, clauses of 3 literals | 200 | 20,655.7 | 22,060.1 | 6.8% |
| Formulas, 12 variables, mixed clauses | 200 | 795.2 | 880.8 | 10.8% |

The rounds of a maze or a formula do not depend on the weights of the net: each model with the net
has the same ones.

## 5. One run for each chain of Sudoku

In the runs above, a run of the module trained the guess alone, and the other chains of Sudoku had
hand-written weights or the weights of a saved run. Here one run of `inner.train` trains the four
chains, for the seed 0 (`train.py` with `chains=sudoku`): first `guess` with the method "cost", then
`writes`, `conflict` and `naked` with the method "shared". Each reads the same 2,000 puzzles and
their answers. No training reads the teacher.

The chain `naked` came in a later step than the three others (`inner.ANSWER_NAKED`). A neuron of
`naked` says that a candidate is the only one of its cell. The answer neurons read these neurons,
and so do the neurons that remove candidates. It is one block with no inner neuron, and it was the
last block of the Sudoku of this model with no training from puzzles and their answers: its learned
weights came from a training with the teacher (`trained.py`), and the model of the run with three
chains had its hand-written weights. Now its states are those of the lesson of `writes` and of
`conflict`, and its target comes from the causes of the answers: the candidate is alive, and no
other candidate of the cause of its cell is (`answers.cause_roles`). No two weights of the chain are
shared: at 81 cells each of its 729 neurons can read each of the 729 candidates, and the training
finds the 9 that it needs.

| Chain | Method | Wrong examples of its own | Wrong examples of the teacher | Trainings | Seconds |
|---|---|---|---|---|---|
| `guess` | cost | 0 of 600 | none | 1 | 1,103 |
| `writes` | shared | 0 of 1,080,000 | 0 of 1,158,440 | 1 | 1,600 |
| `conflict` | shared | 0 of 1,080,000 | 0 of 1,158,440 | 1 | 86 |
| `naked` | shared | 0 of 1,080,000 | 0 of 1,158,440 | 1 | 28 |

- Each chain is solved. For `guess`, the examples are the states of the two checks of section 2. For
  the three others, they are the examples of the training and of its test (`inner.train`).
- After the training of `writes`, of `conflict` and of `naked`, the module compares each with
  examples of the teacher. No training reads this check, and "solved" does not read it. Not each
  state of this check is new to a chain. The states are those of the saved run of the module with
  answers, and the main README counts their repeats ("Puzzles and answers as a source in the
  module").
- The table of `naked` is the hand-written one, weight for weight: 1 for the candidate of the
  neuron, -1 for each other candidate of its cell, and no other weight. The chain has no inner
  neuron, so each of its neurons has its place and the two tables can be compared. The inner neurons
  of the other chains can have other places than in the hand-written model.
- This is no new training of a rule. The guess has the seed of the first run of section 3: its three
  turns are those turns again, and its tables have the same numbers of weights. The two other chains
  have the seed and the numbers of the saved run of the module with answers
  (`results/inner/answers_training.json`), and they have its examples. Their five tables are the
  tables of that run (`results/inner/answers_weights.npz`), weight for weight. This was compared
  once by hand: the tables of this run are not in the repository. So the run shows that one call of
  the module trains each chain of the Sudoku of the model with the net. It is no second training of
  `writes` or of `conflict` with another draw. The training of `naked` is new: the table below has
  it with six seeds.
- The run was alone on the graphics card, and the four trainings took 47 minutes.

The model has the tables of the 13 blocks of the four chains: each block of its Sudoku that learns.
So no weight of the Sudoku of this model comes from a training with the teacher. Each other weight
is hand-written: the reading of a puzzle, the search, the memory, the 923 neurons of the net with
fixed weights, the maze and the formulas. On the 2,000 puzzles of the check of the seed 0:

| Model | Neurons | Edges | Guesses | Guesses taken back | Rounds |
|---|---|---|---|---|---|
| With the net, four chains of one run | 89,139 | 4,892,159 | 31,050 | 27,300 | 2,412,719 |

Each run ends with a correct grid that has the clues. For each of the 2,000 puzzles, the model
makes, guess by guess, the guesses of the plain search with the learned rule, and it takes back the
27,300 guesses of the table at the top. On the 3,000 mazes and the 1,000 formulas of section 4, it
has the answer and each move or guess of the normal programs. The learned table of `naked` is the
hand-written one, and the counts are those of the model of the run with three chains: the edges, the
guesses, the guesses taken back and the rounds. The script of the model checks the table of `naked`
against what the log of the training says of it (`hand`).

**The chain `naked` alone.** `naked.py` trains this chain alone, for the seeds 0 to 5 at each size,
with the numbers of the run above: 2,000 puzzles, 300,000 random states made from the puzzles and
their answers, and 600,000 states with few candidates.

| Size | Seeds | Solved | Trainings of each seed | Wrong examples of its own | Wrong examples of the teacher | The hand-written table | Weights | Seconds |
|---|---|---|---|---|---|---|---|---|
| 16 cells | 6 | 6 | 1, 1, 1, 1, 1, 1 | 0 of 6,480,000 | 0 of 6,592,327 | 6 of 6 | 256 | 11 to 13 |
| 81 cells | 6 | 6 | 1, 2, 1, 2, 1, 4 | 0 of 6,480,000 | 0 of 6,951,161 | 6 of 6 | 6,561 | 28 to 51 |
| 81 cells, no training stopped | 6 | 6 | 1, 1, 1, 1, 1, 1 | 0 of 6,480,000 | 0 of 6,951,161 | 6 of 6 | 6,561 | 28 to 30 |

- The chain is solved for each seed. A training that does not give whole numbers that are right in
  each of its examples is followed by the next one: up to 8 of them (`inner.SHARED`). Each training
  of this chain has the same examples and starts with weights of 0, so only its random batches
  differ. At 16 cells the first training solved the chain for each seed. At 81 cells it did for 3 of
  the 6 seeds. The seeds 1 and 3 took 2 trainings, and the seed 5 took 4. `Seconds` has each
  training of a seed.
- The module stopped each of the 5 other trainings at 81 cells at its first check, before its end:
  more than a tenth of the examples were mistakes when the cost of the size of a weight had its
  whole size (`give_up` of `inner.SHARED`, a setting of each chain with this method). A mistake of
  this check is an example with a sum farther than 0.3 from its target (`inner.FAR`), with the
  weights of that step, which are no whole numbers yet. No training went to its end with a wrong
  example. The log has this for each training (`tried`).
- The last row is a control of this stop (`naked_patient`, with `give_up=0`): the module stops no
  training. The first training then solves the chain for each of the 6 seeds, with the hand-written
  table. So the first trainings of the seeds 1, 3 and 5, which the module stopped, find the rule
  with each of their steps: for this chain the stop comes too early. The trainings of the seeds 0, 2
  and 4 are those of the row above again, and the two later trainings of the seed 5 that the module
  stopped are not in the control. The chain of the module keeps the share of each chain with the
  method: a stop costs seconds here, and a share for this chain alone would be one more choice by
  hand. No model has the weights of the control.
- The examples of its own are those of the training and of its test. Of the 900,000 states of a
  training, 300,000 are random states made from the 2,000 puzzles and their answers, and 600,000 are
  states with few candidates, which are made with no puzzle. A test has a fifth as many of each:
  60,000 states made from 400 other puzzles, and 120,000 with few candidates. "Solved" reads the
  examples of the training only.
- The teacher is a check after a training, as above. Its states with few candidates are the states
  of the training again, so not each state of this check is new.
- For 81 cells, the 400 puzzles of the test of a seed are the puzzles of the second check of the
  training of the guess with this seed, of the second half of `data/train.csv`: 2,398 different
  puzzles for the six seeds, which section 7 counts. The control reads them again. Before a
  training, the lesson checks that each answer of these puzzles has exactly one candidate of each
  cause, and no training starts if one does not. A training ran for each seed, so this was the case
  for none. After that the test changes no weight, and "solved" does not read it. For 16 cells the
  puzzles of a test are made up with another seed, and a puzzle of the training can come again
  there.
- What this says: gradient descent with whole numbers finds this rule from puzzles and answers for
  each seed, with no weight given and no weight shared, and the rule that it finds is the
  hand-written one. At 81 cells the module stopped 5 of the 11 trainings, and the control shows for
  3 of them that the training finds the rule if it is not stopped. No run has a training that went
  to its end and did not find it. The rule is small: one layer, and 9 weights for a neuron at 81
  cells. The target is not free of knowledge: section 7 says what is still by hand.

## 6. 16 cells

Three trainings in the module for the small model (a Sudoku of 16 cells, a maze of 3 by 4 cells,
formulas with 5 variables), with the form of the full model. A puzzle of 16 cells with one answer
needs no guess, so the puzzles have few clues, as in `guess_relayed`.

- Each of the 9 turns is the turn of the log `group_small` of `experiments/guess_relayed`.
- Each chain is solved: 0 of 1,500 and 0 of 300 states are wrong.
- The model has 8,224 neurons. On the 2,000 puzzles of the check of each seed, each run stops by
  itself and ends with a correct grid that has the clues, and the model makes, guess by guess, the
  guesses of the plain search.
- For the seed 0: the present model makes 5,825 guesses, the model with the net before its training
  5,393, and the trained model 3,270. Most of these puzzles have more than one answer, so a search
  takes back few guesses: 1, 6 and 1.

One run of the module for each of the four chains, as in section 5, for the seeds 0, 1 and 2
(`train_all_small`):

- Each of the 12 chains is solved, and no example of the teacher is wrong. The trainings of
  `writes`: the first one solved it for each seed. Those of `conflict`: the first one solved it for
  each seed. Those of `naked`: the first one solved it for each seed. The table of `naked` is the
  hand-written one for each seed.
- The guess of a seed has the turns and the tables of the training of the seed above.
- The model with the tables of the 13 blocks of a seed ends each of the 2,000 runs of the check of
  the seed with a correct grid that has the clues, and it makes, guess by guess, the guesses of the
  plain search.

## 7. What this changes, and what is still by hand

The goal of this work is one training method that gives a model the rules of a task from examples,
with no step that a person designs for the task. Two limits stand in the way. The step of the guess
moves neither of them: it changes where the weights of one rule come from. The later step of the
chain `naked` ends the first limit for the Sudoku of the model with the net.

**The first limit: a teacher gives the targets.** For the guess of Sudoku this limit fell before:
since `experiments/guess_learned` the target is a cost that plain searches measure, and the causes
come from puzzles and their answers. The two rule chains `writes` and `conflict` learn from puzzles
and their answers since `experiments/answer_targets`. The block `naked` was the last part of the
Sudoku of the model with the net that learned with the teacher, and the chain `naked` ends that
(section 5). So for this Sudoku no state and no target of a training comes from the teacher: the
teacher is a check after a training. In these runs the chains of the maze and of the formulas still
came from trainings with the teacher. A later experiment, `experiments/formula_answers`, trains the
chains of the formulas from formulas and their answers: the search for the causes finds the two
literals of each variable there, and no clause.

**The second limit: people choose the layout.** By hand, as in `guess_relayed`:

- the form of the net: counters, numbers to send, marks, a weighted sum, levels;
- the numbers of its neurons (16, 48, 15), which are now also the numbers of the neurons of the
  model;
- the steps and the numbers of the training (`costed.NUMBERS`), the form of the loss, the plain
  search, and the order of the candidates in a class;
- the neurons of the net with fixed weights, which choose the first candidate of the best class;
- the form of a cause (a set of candidates with exactly one in the answer), and the rule that gives
  a cause its kind;
- the sums that make the targets of `writes` and of `naked` from the causes (`answers.cause_roles`).
  The numbers of the candidates say there which cause is a cell: the order of the neurons of the
  model has this knowledge.

New here, and also by hand:

- the list of the seven blocks;
- the graph of the causes in the model before a training. `circuit.build` takes it from a table of
  the rows, the columns and the boxes (`answers.known_causes`), as the search of the model does. So
  the blocks `count_cause`, `in_open` and `relay` have their weights before a training. The training
  makes their tables again from the causes that the answers give, and these must be the same causes:
  a chain with other causes fails.

**What changed.**

- The model has its neurons before the training, and each training gives the same model other
  weights. Before, each score had a model of its own.
- The module of the inner neurons trains the guess and puts it into the model, as it does for each
  other chain: tables, a check, `inner.wire`. Before, a script trained outside, and `circuit.build`
  wrote the neurons.
- The trained model for three tasks has the better guess, also together with the learned weights of
  the other chains, and one run of the module can train the four chains of Sudoku.
- With the chain `naked`, each block of the Sudoku of the model that learns has its weights from
  puzzles and their answers.

**What is open.**

- The method "cost" is a second method next to "shared", with its own meaning of "solved". One
  method for each chain is not there.
- The descent runs on a copy of the net with floats and tied weights, not on the neurons of the
  model: the tables are made from its result.
- No new measure of the rule was made. The puzzles are those of the checks of `guess_relayed`, and
  the run of that experiment with 19,450 puzzles that no choice read was not made again: the scores
  are the same, number for number, so the plain searches would be the same ones. 25 of those 19,450
  puzzles are among the 2,398 puzzles of the second checks of the six trainings here. A second check
  searched them with the learned rule of its seed, and it refused no chain.
- One run of the module trains the four chains of Sudoku of the model with the net (section 5). It
  does not train the chains of the maze and of the formulas: `experiments/formula_answers` has the
  chains of the formulas with no teacher, and `experiments/maze_ways` those of the maze. The chain
  `naked` is for the model with the net. In the model without the net, the blocks `naked` and
  `can_branch` of Sudoku are in no chain, and their learned weights are still those of a training
  with the teacher.
- The run of the four chains at 81 cells has one seed. At 16 cells it has three.

## 8. How to run

`runs.sh` has the runs of the logs of this folder, in their order. The trainings of 81 cells need
`data/train.csv` and about 40 minutes each on the graphics card, three at a time. The tables of the
trainings are not in the repository (`weights/`): a log has the score of each training, and
`relayed.tables` makes the tables from a score. No run reads `data/test.csv`.

```bash
cd experiments/guess_inside
./runs.sh
```

`tests/test_guess_inside.py` tests the three scripts, and it computes the numbers of this text again
from the logs.
