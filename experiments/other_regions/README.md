# A fourth task: a Sudoku with other regions

The trainings of this repository give a model the rules of three tasks: Sudoku, mazes and formulas
(SAT). Since the last experiments, their lessons come from problems and their answers, with no
teacher. This experiment measures how far that is from a method for a task that nobody prepared the
code for. It gives the training a fourth task, for which no file of `src/` was written, and lists
what a person had to add.

**The short result.**

- **The task.** A Sudoku with other regions: an answer has each digit once in each row, each column
  and each region, and the regions are not the boxes of Sudoku. The model is the model of Sudoku,
  with the hand-written rules of the boxes. Before a training it gives a right grid for 133 of
  24,000 puzzles of the task with one answer, at the full size of 9 by 9 cells.
- **The training gets puzzles of the task with their answers, and nothing else of the task.** Each
  step is the step of Sudoku, with no change: the search for what the answers have in common, the
  states, the targets, the chains and their settings. No file of `src/` knows the regions. No
  teacher runs: not for a state, not for a target, and not for a check after a training.
- **Each chain is solved.** The three rule chains train for 6 seeds, and for 6 more seeds that no
  trial ran, at two sizes: 72 of 72 chains are solved, with 75 trainings. Each learned rule is the
  rule of a hand-written model of the regions, which no training read.
- **The learned model solves the puzzles of the task.** At the full size, each of the 12 learned
  models runs 4,000 other puzzles: 24,000 of 24,000 runs on puzzles with one answer end with the
  answer, and 24,000 of 24,000 runs on puzzles with few clues end with a right grid. Each run ends
  with the grid of the run of the hand-written model of the regions, after as many guesses, guesses
  taken back and rounds.
- **What a person had to add: four things** (section 8). A program that makes puzzles and answers of
  the task, with the settings of its puzzles; a record of the task, which is the record of Sudoku
  with three other functions and one switch; that switch in the module, which is not about this
  task; and the choice of regions that the model has places for.
- **The limit that this found: the places.** The chain `conflict` of the model of Sudoku has exactly
  as many places for inner neurons as Sudoku has rules: 324. The search finds each set of candidates
  of which each answer has exactly one, also a set that no rule names. With more sets than places,
  the chain `conflict` has no training. `layouts.py` draws 1,050 random layouts of regions, 7 steps
  of each of 150 random walks from the boxes, with 120 answers each: 2 other than Sudoku gave
  exactly the sets of their rules, and each other gave 333 sets or more. So the regions of this task
  were chosen to fit the model (section 4).
- **What this does not show.** The task is as near to Sudoku as a task can be: the same text of a
  puzzle, the same search, the same blocks of neurons, the same guess. All of these are
  hand-written, and none was learned again. A task with another text or another search needs a new
  hand-written model first.

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas (SAT) by a search inside the model. Most of its weights are written by hand.
- A **block** is a group of neurons with the weights that they read. A **chain** is a set of blocks
  that one training solves together. Its **inner** neurons have no target: the training finds what
  they say.
- A **lesson** is what a training of a chain gets: states of a search, and for each state the value
  that some neurons must give (the **targets**).
- The **teacher** is the rule function of a normal search program. For Sudoku it knows the rows, the
  columns and the boxes.
- A **candidate** is a digit that a cell can still get. A **cause** is a set of candidates of which
  each answer has exactly one. In Sudoku the causes are the rules: the 9 candidates of a cell, and
  the 9 places of a digit in a row, in a column or in a box. The search for the causes finds these
  sets in answers, with no knowledge of the rules.
- A **region** is a set of cells that holds each digit once, as a box of Sudoku does. A **layout**
  is a way to cut the grid into regions.
- A **place** is an inner neuron of the model that can take the work of one cause.

## 2. The task

A grid of 9 by 9 cells has 9 rows, 9 columns and 9 regions of 9 cells. A puzzle has digits in some
cells, and its answer has each digit from 1 to 9 once in each row, each column and each region. With
the boxes of 3 by 3 cells as the regions, this is Sudoku. The task has other regions
(`regions.FULL`). Each letter is a region:

    A A B B B B C C C
    A A A B B B C C C
    A A A A B B C C C
    D D D D D E F F F
    D D D E E E F F F
    D E E E E E F F F
    G G G H H H I I I
    G G G H H H I I I
    G G G H H H I I I

Five regions are boxes of Sudoku (C, F, G, H, I), and four are not. The small size is a grid of 4 by
4 cells with 4 regions (`regions.SMALL`): the boxes of 2 by 2 cells, one row down. Two of them are
not one piece:

    C C D D
    A A B B
    A A B B
    C C D D

`regions.py` makes the puzzles. It draws an answer with a search, and takes digits away while the
puzzle still has one answer. It is the data of the task: nothing in it is a neuron, a state of a
search of the model or a target. A puzzle is given to the model as a puzzle of Sudoku is: the text
does not say where the regions are.

## 3. What a training gets

The module of the inner neurons (`inner.train`) trains the chains of Sudoku from puzzles and their
answers. A training takes a record for a task (`inner.Problems`): how to draw problems and their
answers, and how to find what the answers have in common. `train.py` gives it the record of Sudoku
with four other fields (`problems_of`). Three are functions: the puzzles of the training, the
puzzles of the test, and a check of the found sets against the sets of the rules of the task. The
check runs once after the search, and it is a fact of the log only: a test gives a record whose
check says no, and each training gets the same examples. The fourth field is the switch that says
that the teacher does not know the task. Then a lesson has the steps of a lesson of Sudoku:

1. Draw 2,000 puzzles of the task with their answers.
2. Search the answers for the causes: the sets of candidates of which each answer has exactly one.
   The search is not told the regions. For the regions of the task it finds 324 sets at the full
   size and 64 at the small size, for each seed, and they are the sets of the rules of the task: a
   cell, and a digit in a row, in a column or in a region.
3. Check the causes with 400 other puzzles: each of their answers must fit. No answer did not.
4. Make the states and the targets from the answers and the causes, with the functions of Sudoku. A
   lesson has two kinds of states. The first are random states of a search, made from the puzzles
   and their answers: 300,000 at the full size and 200,000 at the small size. The second are random
   states with few candidates, which come from no puzzle and do not depend on the regions: 600,000
   and 100,000. A target is a sum over the causes: a candidate leaves if another candidate of one of
   its causes is a digit of the grid, and a state has a conflict if a cause has no candidate left.
5. Train the three chains: `writes` (which candidates leave), `conflict` (if the state has a
   conflict) and `naked` (a candidate is the only one of its cell). A training of `conflict` gets
   some more examples: for each cause, the states with this cause alone, 5 at the small size and 10
   at the full size, which is 320 and 3,240 states.

The three chains have 6 blocks. In three of them, `hidden`, `writes` and `no_place`, a hand-written
weight depends on the boxes. No other weight of the model does: a test puts the tables of these
three blocks of the model of Sudoku into the hand-written model of the regions, and gets the model
of Sudoku. A lesson does not read the hand-written tables of the blocks that it trains: a test makes
them 0 in the model, and each of the three chains gets the same examples and the same sites.

**The checks.** The teacher of the module knows the boxes, and not this task. So a record can
say that the teacher does not know its problems (`Problems.teacher`), and a chain then has no
check with it. These are the checks here:

- **The test of a lesson:** a fifth as many states of each kind, with the targets that the causes
  give. Its random states of a search come from the 400 other puzzles. Its states with few
  candidates come from no puzzle: they have other random numbers than those of the lesson of the
  same seed (section 5 has what they share with another seed).
- **A hand-written model of the regions** (`reference` of `train.py`): the model of Sudoku while its
  rule function for the units returns the rows, the columns and the regions. No training reads it.
  The rule of each learned chain is compared with its rule. A learned inner neuron can sit in
  another place than the hand-written one, so the comparison ignores the places (`rule_of`).
- **Runs of the model with the learned tables** on 4,000 other puzzles of each seed, next to the
  runs of the hand-written model of the regions and of the model of Sudoku. 2,000 puzzles have one
  answer, and each of their clues is needed. 2,000 have the digits of 25% to 45% of the cells of an
  answer, at random: such a puzzle can have more answers, which no search counts, and a run is right
  with any grid that has the clues and each digit once in each row, each column and each region.

## 4. Which regions the model has places for

The chain `conflict` of the model of Sudoku has 324 inner neurons for the causes of a conflict at
the full size, and 64 at the small size: one place for each rule of Sudoku. The search for the
causes finds each set of candidates of which each answer has exactly one. That can be more sets than
the rules name: sets that follow from the rules. An example at the small size is a layout with the
first and the last row as regions. Its rules name 56 different sets, since a region that is a row
gives no new set, and its answers give 8 more.

There are two conditions here, and the second is stricter than the first:

- **What a training needs.** The chain `conflict` fails before a training if the answers give more
  causes than the model has places, or if the number of its inner neurons is no whole number for
  each cause. A test runs a lesson of each kind. The trainings of the two other chains start then;
  they were not run to their end.
- **What the choice of the task asked for.** `layouts.py` counts the layouts whose answers give the
  sets of their rules and nothing more, with another set for each rule. The example above does not
  pass, and a training needs less: it has 64 causes, as many as the places, and its trainings start.
  The stricter condition is for the check. The hand-written model of the regions has its neurons for
  the rules that the layout names. A learned rule with 8 sets more is no wrong rule, and it is not
  the rule of that model: the comparison of the two would say no. Such a comparison was not run.

At the small size `layouts.py` takes each of the 117 ways to cut the grid into 4 regions of one
piece, with each answer (`logs/layouts_small.log`). 8 layouts have no answer. 1 layout gives the
sets of its rules and nothing more: the boxes of Sudoku. Of the other 108, 100 give more than 64
sets (28 more than 2,000): the model has no places for them. 6 give 64 sets, 8 more than their rules
name, as the example above: the model has the places, and the rules do not name each set. 2 give the
48 sets of their rules: the four rows as the regions, and the four columns, where the rule of a
region is the rule of a row or of a column. The chain `conflict` fails before a training with the
four rows, since 64 inner neurons are no whole number for each of 48 causes: a test runs this
lesson. So the regions of the small task are not of one piece: the boxes one row down give the 64
sets of their rules, and other answers than the boxes do.

At the full size it draws 1,050 layouts. For each of 150 seeds, one random walk starts from the
boxes of Sudoku, and two regions trade a cell in each step. The layouts of a seed are this walk
after 4, 6, 8, 10, 14, 20 and 30 trades: 7 steps of one walk, and not 7 draws with nothing in
common. 120 answers of each layout are searched (`logs/layouts_full.log`). 3 layouts give the 324
sets of their rules: Sudoku itself, and two layouts with 5 boxes of Sudoku each. The task has the
first of the two. Each other layout gave 333 sets or more, and 135 gave more than 2,000: more than
the places.

The search does not run if none of the answers has one of the candidates. At the small size this is
so for no layout. At the full size it was so for 2 layouts with their 120 answers. This was chance:
the script gives such a layout 480 answers, and these had each candidate. Both are among the layouts
with more sets than their rules name.

With 120 answers a set can have one candidate in each answer by chance, so a count of 120 answers
can be too high: more answers take such a set away. The 3 layouts with the sets of their rules are
sure, since the set of a rule holds for each answer. A second count asks if chance is where the
other sets come from. It takes the first 70 layouts, those of the seeds 0 to 9, with 120 answers and
with 1,000 (`logs/layouts_few.log`, `logs/layouts_more.log`). The two lines of the counts are equal:
no layout gives the sets of its rules only, and 6 give more than 2,000 sets, with 120 answers and
with 1,000. So for these 70 layouts, more answers do not take the other sets away. The other 980
layouts have one count only, with 120 answers, and the 2 of the paragraph before with 480.

So a person chose the regions of the task with the search of the module, so that the lesson fits the
model and the hand-written model of the check has the rules that a lesson can find. The result of
this experiment is thus: the method works for a task of this family that the model has the places
for. It is not: the method works for any regions.

## 5. The trainings

Each chain trains for the seeds 0 to 5 (`logs/train_small.log`, `logs/train_full.log`). Then the
seeds 100 to 105 ran once, after each choice (`logs/fresh_small.log`, `logs/fresh_full.log`). A
chain is solved if the whole numbers of a training give each target of each example. A training that
does not solve a chain runs again with another seed: a chain has up to 8 trainings. Another seed
gives other first weights and other random batches of the examples. The chain `naked` has no inner
neuron, and its weights start at 0 each time: only its batches are other ones. The 3 second
trainings of the logs are all of `naked`.

**The trials before these runs.** The regions of the small size changed once. The first choice had
the first and the last row as regions: the example of section 4. The count of section 4 showed that
its answers give other sets than its rules name. Its answers are the answers of the regions of the
task: the 288 grids are the same, and a test compares them. So the change gave the 8 other sets a
name, as the rules of two regions. It did not change the answers, or the causes that a lesson finds:
the small task is the first choice with other names of its rules. A trial of the seed 0 with the
first choice ran on the processor and was stopped, since it was slow. With the regions of the task,
the seed 0 ran as a trial, and then the seeds 0 to 5 ran with an older form of the log: the same
trainings as those of the log here. At the full size no training ended before the run of the log: a
stop of the machine cut a first run of the same command before the first line of a chain, and the
run of the log started again from the first seed. The hand-written model of the regions ran 200
puzzles of each set there, and this chose the share of the clues of the set `few clues`: with 10% to
45% of the cells, and with 20% to 45%, one run of 200 did not stop.

**What the count of section 4 read of these seeds.** The count draws the 120 answers of a layout
with the random numbers of a training of the seed 0 (`regions.grids`). So for the regions of the
task, its 120 answers are the answers of the first 120 puzzles of the training of the seed 0 at the
full size. The count chose the regions with them. It read no puzzle, and no answer of another seed,
of a test or of a run of a model.

One more thing is shared. The random walk of the layouts of a seed takes the random numbers of the
first puzzle of a training of this seed at the full size: `regions.py` gives the walk the key of the
seed and the side, and NumPy fills a short key with zeros, which are the kind "training" and the
number 0 of a puzzle. A test checks this. The count made the walks of the seeds 0 to 149, so also of
the seeds 0 to 5 and 100 to 105: 42 layouts of the seeds 100 to 105, of which none is the layout of
the task, which has the seed 11. The walk and the puzzle use the same random numbers for other
things, and no layout of these seeds went into a puzzle, an answer or a training. So the seeds 100
to 105 are the measure of which no choice read a puzzle, an answer or a result. Not each of their
random numbers was new.

The small size, 4 by 4 cells:

| Chain | Blocks | Solved, of 12 seeds | Trainings of the 12 seeds | Examples of a seed, and of its test | Wrong examples | The rule of the regions | The rule of Sudoku |
|---|---|---|---|---|---|---|---|
| `writes` | `hidden`, `writes` | 12 | 12 | 300,000 and 60,000 | 0 | 12 of 12 | 0 of 12 |
| `conflict` | `empty_cell`, `no_place`, `sound` | 12 | 12 | 300,000 and 60,000 | 0 | 12 of 12 | 0 of 12 |
| `naked` | `naked` | 12 | 12 | 300,000 and 60,000 | 0 | 12 of 12 | 12 of 12 |

The full size, 9 by 9 cells:

| Chain | Blocks | Solved, of 12 seeds | Trainings of the 12 seeds | Examples of a seed, and of its test | Wrong examples | The rule of the regions | The rule of Sudoku |
|---|---|---|---|---|---|---|---|
| `writes` | `hidden`, `writes` | 12 | 12 | 900,000 and 180,000 | 0 | 12 of 12 | 0 of 12 |
| `conflict` | `empty_cell`, `no_place`, `sound` | 12 | 12 | 900,000 and 180,000 | 0 | 12 of 12 | 0 of 12 |
| `naked` | `naked` | 12 | 15 | 900,000 and 180,000 | 0 | 12 of 12 | 12 of 12 |

- **72 of 72 chains are solved**, with 75 trainings: the first training solves 69 of them, and no
  chain needed more than 2. This is a count of these seeds, and no promise for another one.
- **The learned rules are those of the regions.** For each seed and each chain, the blocks of the
  chain have the rule of the hand-written model of the regions. The rule of `naked` reads the
  candidates of a cell only, so it is also the rule of Sudoku. The rules of `writes` and of
  `conflict` are not those of Sudoku, for any seed.
- **No teacher checked these numbers.** The random states of a test come from other puzzles, made by
  the same program with other random numbers, and its states with few candidates from no puzzle. A
  test of the scripts replaces seven functions of the teacher with ones that fail, and a chain still
  trains: the three of the module that ask the teacher (`teacher`, `_cause_sites`, `states_of`), and
  its rule function and its search in `trained.py` (`sudoku_roles`, `sudoku_steps`, `search_states`,
  `roles_of`).

The examples of a seed in these tables are those of its lesson. The trainings of `conflict` get the
320 or 3,240 states with one cause alone on top (section 3).

**How new the examples of a test are.** An example of a test is no new state for a chain if an
example of the training of the seed has the same values of the neurons that the chain reads. The
small grid has 288 answers with these regions, and a training has up to 288 of them. So at the small
size the test of a lesson is a weak check: almost each answer of a test is an answer of the
training, and 14.8% to 23.9% of the examples of the test of a chain of a seed are a state of its
training (section 6 has the counts of the puzzles and the answers). The full size is the measure:
there it is 5.4% to 8.1%. The tables below have the sums over the seeds.

This count has two limits. It is of the lesson, without the states that a training of `conflict`
gets on top: an example of a test can be one of them, and the count does not say so. And it is of
one seed. The states with few candidates of the test of a seed have the random numbers of those of
the lesson of the seed that is 5 higher. At the full size, the first 100,000 of the 120,000 such
states of a test are states of that lesson: the test of the seed 0 shares them with the training of
the seed 5, and the test of the seed 100 with the training of the seed 105. At the small size the
draws differ; a direct count for the seeds 0 and 100, which no test repeats, found a quarter of them
among the states of that lesson. A model reads the lesson of its own seed only, so its test is still
a test for it. But the tests and the lessons of the 6 seeds of a log are not 6 draws with nothing in
common.

The examples of the tests, the small size:

| Chain | Examples of the tests of the 12 seeds | Of these, a state that the training of the seed had |
|---|---|---|
| `writes` | 720,000 | 109,297 |
| `conflict` | 720,000 | 169,144 |
| `naked` | 720,000 | 169,144 |

The examples of the tests, the full size:

| Chain | Examples of the tests of the 12 seeds | Of these, a state that the training of the seed had |
|---|---|---|
| `writes` | 2,160,000 | 120,610 |
| `conflict` | 2,160,000 | 170,675 |
| `naked` | 2,160,000 | 170,675 |

## 6. The runs of the learned model

The model with the learned tables of a seed runs 2,000 puzzles of each of the two sets. The puzzles
come from the program of the lesson, with other random numbers. At the full size no puzzle is there
twice in a set of a seed, and no puzzle of a set is a puzzle of the lesson of the same seed or of
its test. The counts do not compare the two sets of a seed, or the puzzles of two seeds. At the
small size puzzles repeat, and some puzzles of a run are puzzles of the lesson of the seed.

The counts of a seed:

| For a seed, over the 12 seeds | Small | Full |
|---|---|---|
| Different puzzles of a training, of 2,000 | 1,999 to 2,000 | 2,000 |
| Different answers of a training | 286 to 288 | 2,000 |
| Different puzzles of a test, of 400 | 400 | 400 |
| Of these, no puzzle of the training | 398 to 400 | 400 |
| Different answers of a test | 196 to 220 | 400 |
| Of these, no answer of the training | 0 to 2 | 400 |
| Different puzzles of the set `one answer`, of 2,000 | 1,928 to 1,964 | 2,000 |
| Puzzles of the set `one answer` that are no puzzle of the lesson | 1,997 to 2,000 | 2,000 |
| Different puzzles of the set `few clues`, of 2,000 | 1,997 to 2,000 | 2,000 |
| Puzzles of the set `few clues` that are no puzzle of the lesson | 1,998 to 2,000 | 2,000 |

The next tables have the sums of the runs over the 12 seeds of a size.

The runs, the small size:

| Puzzles | Model | Runs | Stopped | Right | With a guess | Guesses of a run | Guesses taken back | The run of the model with the regions |
|---|---|---|---|---|---|---|---|---|
| one answer | Hand-written, with the regions | 24,000 | 24,000 | 24,000 | 0 | 0.00 | 0.00 |  |
| one answer | Hand-written, with the boxes: the model before a training | 24,000 | 24,000 | 5,577 | 5,702 | 0.32 | 0.00 |  |
| one answer | With the learned tables | 24,000 | 24,000 | 24,000 | 0 | 0.00 | 0.00 | 24,000 |
| few clues | Hand-written, with the regions | 24,000 | 24,000 | 24,000 | 14,791 | 0.89 | 0.00 |  |
| few clues | Hand-written, with the boxes: the model before a training | 24,000 | 24,000 | 8,759 | 7,715 | 0.46 | 0.00 |  |
| few clues | With the learned tables | 24,000 | 24,000 | 24,000 | 14,791 | 0.89 | 0.00 | 24,000 |

The runs, the full size:

| Puzzles | Model | Runs | Stopped | Right | With a guess | Guesses of a run | Guesses taken back | The run of the model with the regions |
|---|---|---|---|---|---|---|---|---|
| one answer | Hand-written, with the regions | 24,000 | 24,000 | 24,000 | 21,852 | 8.62 | 6.81 |  |
| one answer | Hand-written, with the boxes: the model before a training | 24,000 | 24,000 | 133 | 20,012 | 7.72 | 0.51 |  |
| one answer | With the learned tables | 24,000 | 24,000 | 24,000 | 21,852 | 8.62 | 6.81 | 24,000 |
| few clues | Hand-written, with the regions | 24,000 | 24,000 | 24,000 | 22,440 | 7.37 | 1.87 |  |
| few clues | Hand-written, with the boxes: the model before a training | 24,000 | 24,000 | 3,346 | 13,930 | 4.96 | 0.14 |  |
| few clues | With the learned tables | 24,000 | 24,000 | 24,000 | 22,440 | 7.37 | 1.87 | 24,000 |

- **The learned model is right where the hand-written model of the regions is.** At the full size it
  ends 24,000 of 24,000 runs on puzzles with one answer with the answer, and 24,000 of 24,000 runs
  on puzzles with few clues with a right grid. Each of the 48,000 runs of a size ends as the run of
  the hand-written model of the regions does: with the same grid and the same end, after as many
  guesses, guesses taken back and rounds. The comparison is of these numbers, and not of the cell
  and the digit of each guess. The equal rules of section 5 say more: each trained neuron with a
  target has the same weights in the two models, but for the places of the inner neurons.
- **The model before a training is not.** With the rules of the boxes, the model ends 133 of 24,000
  runs on puzzles with one answer with a right grid at the full size, and 5,577 of 24,000 at the
  small size.
- **The full size has guesses that are taken back.** A run on a puzzle with one answer makes 8.62
  guesses on average at the full size, and takes 6.81 of them back: the learned rule for a conflict
  stops wrong guesses. At the small size the mean of the guesses taken back is 0.00 for each line of
  2,000 runs: fewer than 10 guesses of a line are taken back. A run reads the rule for a conflict in
  each round, so the rule is tried there too, but almost only where it must say that the state has
  no conflict.
- **Runs that do not stop.** A run has a limit of rounds. At the full size, 0 of 24,000 runs on
  puzzles with few clues reach it, with the learned model and with the hand-written model of the
  regions alike.

## 7. A control: the same script with the boxes

`train.py regions=boxes` runs the same steps with the boxes of Sudoku as the regions, and with
puzzles of the same program (`logs/boxes_small.log`, the small size, the seeds 0 to 5). Each of the
18 chains is solved, and each learned rule is the rule of Sudoku. Each learned model ends each of
its 4,000 runs with a right grid, as the model of Sudoku does. So the regions of a lesson, and
nothing else, decide which rules a training learns.

## 8. What a person had to add

The project asks for one training method that gives a model the rules of a task from examples, with
no step that a person designs for the task. This is the list for this task.

**Added for the task:**

1. **The data** (`regions.py`, 332 lines): a program that makes answers and puzzles of the task.
   With a file of puzzles and answers it would be a reader of the file. Its settings are choices of
   a person too. A puzzle of a training keeps the clues of 30% to 60% of its cells, and more if a
   clue cannot go while the puzzle has one answer. A search for an answer starts again after 2,000
   steps.
2. **The record of the task** (`problems_of` in `train.py`): the record of Sudoku with 4 other
   fields. Three are functions: the puzzles of a training, the puzzles of its test, and the check of
   the found sets against the rules, which is a fact of the log and which no training reads. The
   fourth, `teacher`, is the switch: it says that the teacher does not know the task.
3. **One switch in the module** (`inner.py`), which is not about this task: a chain has no check
   with the teacher if the record says so. The experiment before this one,
   `experiments/sites_from_data`, had already made the record, and had taken the limit of the number
   of the puzzles of the data file away for other problems.
4. **The choice of the regions** (section 4): regions whose answers give the sets of their rules and
   no more, which is as many causes as the model has places.

For the checks only, and read by no training: the hand-written model of the regions, the comparison
of two rules, the runs with their two sets of puzzles, and the counts of the puzzles and the states
that are there more than once. The settings of the two sets are choices of a person too: 2,000
puzzles of each for a seed, and the share of the clues of the set `few clues`, 25% to 45%, which
trials chose (section 5).

**Not added: reused from Sudoku, and written by hand there.**

- The text of a puzzle, and the neurons that read it.
- The search: its memory, its control, the guess, and the limit of 4,000,000 rounds of a run.
- The blocks, the groups that each block reads, and which neurons are inner.
- The numbers of a lesson: 2,000 puzzles, 400 more for its test, and the numbers of the states of
  each kind.
- The functions that make the states of a lesson, and the sums that make a target from the causes.
- The sites of the chain `writes`: the digits, by the order of the neurons.
- The settings of each training.

**Against the two limits of the project.**

- **Limit 1, a teacher gives the targets.** No teacher runs here, also not as a check. But the sums
  that make a target from a cause are those that a person wrote for Sudoku. They fit the task
  because its rules have the form of the rules of Sudoku: each digit once in a set of cells. A rule
  of another form, as a sum of the digits of a region, is no cause, and the search would not find
  it.
- **Limit 2, people choose the layout.** Nothing moved. The layout of Sudoku fits the task because
  the task was chosen to fit it, down to the number of the places.

**What a next step can be.**

- **Places to spare.** A pool of inner neurons with more places than a task has causes, of which
  some stay with no work. Then the regions of a task need not fit the model, and the count of
  section 4 would have no part in the choice of a task.
- **A task with one more rule.** A Sudoku with its two diagonals has 18 causes more. It needs the
  same places to spare.
- **The guess for this task.** The hand-written guess does not read the regions. A learned guess
  from the answers of the task, as `experiments/guess_inside` has for Sudoku, is not tried here.

## 9. How to run

Each command runs in the dev container, in this folder. `run.sh` writes the output of a script to a
log of `logs/`, with the command as its first line. `runs.sh` has the runs of the nine logs in their
order. The four counts of the layouts need no graphics card. A training of the full size takes about
30 minutes for a seed with one graphics card and 16 threads.

```bash
./run.sh layouts_small layouts.py size=small
./run.sh train_small train.py size=small seeds=0,1,2,3,4,5 device=cuda compare=2000 \
    workers=16 threads=16
```

The docstring of each script has its arguments and the meaning of each key of a line. The tests of
`tests/test_other_regions.py` run the scripts on the processor, with one short training, and check
the numbers of this text against the logs.

**Which code made the logs.** The four logs of the counts are of `layouts.py` and `regions.py` from
before the last changes of this folder. With the code of this folder the four counts ran again, and
each gave the lines of its log. The five logs of the trainings are of a copy of the code from before
the last changes of the experiment before this one (`experiments/sites_from_data`). The copy already
had the limit of the number of the puzzles for the data file only. `train.py` and `regions.py`
differ from the copy in three things, and no logged run reaches one of them:

1. Checks that end a run with a message: a seed of 1,000 or more as an argument of `train.py`, a
   clue that is no digit of the grid, and a limit of a count of answers below 1.
2. `rule_of` refuses a chain whose inner neurons read inner neurons. None of the three chains is
   such a chain.
3. A run that the limit of the rounds ends counts with the rounds of the limit in the mean of the
   rounds of a line. Each logged run stopped before the limit.

`src/` differs from the copy in four files (`inner.py`, `maze.py`, `sat_answers.py`, `trained.py`),
in five things:

1. The sites of the maze refuse the links of a grid of another form (`inner._link_sites`).
2. The sites of a formula take the groups by their names (`inner._formula_sites`), and the form of
   the causes of a formula checks the numbers of the literals (`sat_answers.cause_form`).
3. The fact `known` of the records of Sudoku and of the formulas compares the sets in any order
   (`inner._same_causes`). The record of this folder has a `known` of its own.
4. Six functions make a tuple of the directions of a maze that they get (`inner.states_of`,
   `trained.maze_roles`, `trained.maze_steps`, `trained.search_states`, `maze.escape`,
   `maze.agreement`). A training of this folder gives no directions, and those of the module are a
   tuple.
5. A lesson of the maze refuses a grid with one row or one column.

Of these five, the first, the second and the fifth are for the maze and the formulas only. So none
of the five is taken to change a training of this folder. A run shows it for the small size: with
the code of this folder, the three trainings of the small size ran again on the same graphics card,
and each of the 126 lines of their logs came out the same but for its seconds. The logs of this
folder are those of the first runs. The two trainings of the full size did not run again: they take
about 6 hours.
