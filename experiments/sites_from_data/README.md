# The sites of a chain from the data, and one first half of a lesson

This experiment takes two things that a person told a training out of the lesson of a chain: the
rows and the columns of the maze, and which neurons of a formula belong to one variable. Both now
come from the answers of the problems of the lesson. It also gives the three tasks one function for
the first half of a lesson.

**The short result.**

- **The rows and the columns of the maze come from the ways.** The chain `moves` of the maze learns
  one set of weights for all cells. For this the training must know where each cell is. It took the
  rows and the columns from the sizes of the model. Now it finds them in the links of the ways of
  the lesson: which cells follow each other in a way. It is still told that the cells make a grid of
  rows and columns. The rows and the columns of the model give no position any more: two checks read
  them, and a check can only refuse a lesson (section 2).
- **Which literals are one variable comes from the answers.** Two chains of the formulas took it
  from the order of the neurons. Now they take it from the causes that the search finds in the
  answers of the lesson. This is a narrow step: the form in which a person wrote an answer has the
  two literals of a variable as a pair with one true member, so the pairs are there for the search
  to find (section 4).
- **The logs of the trainings came out the same.** Four logs of trainings ran again with the new
  code, 6 seeds each: the maze and the formulas, at the small and at the full size. Each of the 100
  lines is the line of the log before but for its seconds, and each of the 72 chains is solved
  (section 5).
- **Fewer wrong lessons pass.** A lesson with too few mazes can miss a link of the grid and still
  pass its checks. In the count before this experiment, 15 lessons of 520 passed with a wrong rule.
  With 11 of them the links are no grid: the chain `moves` now has no training with such a lesson,
  with a reason. The other 4 pass with the grid of the model, and their steps have more in common
  than the rule: they still pass. None of this happened with the 2,000 mazes of a lesson. These are
  the counts of 40 draws of made-up mazes for each number, of the lessons of one size each, and no
  proof for other mazes (section 3).
- **One first half of a lesson for the three tasks.** A lesson with no teacher starts the same way
  in each task: draw problems with their answers, find what the answers have in common, and check it
  with other problems. This is now one function, and a task gives it a record of 9 fields. The
  second half, the states and their targets, is still a function of its own for each task. One chain
  is not part of this: the guess of Sudoku that learns from the cost of a search draws its puzzles
  itself (section 6).
- **What still comes from the order of the neurons:** the digits and the cells of Sudoku, and the
  clauses of a formula (section 7).

## 1. The words

- The **model** is one net of neurons of the BDH family that solves Sudoku puzzles, mazes and
  formulas (SAT) by a search inside the model. Most of its weights are written by hand.
- A **block** is a group of neurons with the weights that they read. A **chain** is a set of blocks
  that one training solves together. A **lesson** is what a training of a chain gets: states of a
  search, and for each state the value that some neurons must give (the **targets**).
- The **teacher** is the rule function of a normal search program. The lessons of this experiment
  have no teacher: their states and targets come from problems and their answers.
- A **site** is a place where a chain does the same work: a cell of the maze, or a variable of a
  formula. A chain with sites learns one set of weights, and each site uses it. A site has a
  **position**: whole numbers. A weight between two neurons has a class: the groups and the kinds of
  the two neurons, and the offset from the position of the one site to that of the other, with its
  direction. One column to the right is another class than one column to the left. Each weight of a
  class has the same value. So a training needs two things that the examples do not say: which
  neuron belongs to which site, and where each site is.
- A **way** is the answer of a maze: cells from the start to the goal. A **link** is a pair of two
  cells of which the second follows the first in a way.
- A **literal** is a variable of a formula or its opposite. A **cause** is a set of literals of
  which each answer has exactly one true: the search for causes finds these sets in the answers.

## 2. The rows and the columns of the maze, from the links

With ways enough, the links of a lesson are the pairs of two neighbors of the grid: this is the
result of `experiments/maze_ways`. `maze_answers.grid_of` now reads a row and a column for each cell
from the links alone. It is not told the rows and the columns of the grid. It gets the number of the
cells, as the size of the table of the links. Two things in it are from a person: it looks for a
grid of rows and columns and for nothing else, and it takes the first corner by the numbers of the
cells.

- A **corner** is a cell with two links. The first corner is the corner with the smallest number.
- The function counts, for each cell, the links of the shortest way from the first corner, and from
  a second corner.
- From these two numbers it gets a row and a column for each cell: how far the cell is along the
  line between the two corners, and how far from this line.
- **The check.** The positions must fill a grid, and the links must be exactly the pairs of two
  cells that are one step apart. If not, the function tries the next corner as the second one. If no
  corner fits, the links are no grid, and this is an error with a reason (`maze_answers.NoGrid`): a
  link with no link back, a missing link, or a link between two cells that are not neighbors.

An example with 3 rows and 4 columns. The cells have the numbers 0 to 11, row by row. The corners
are 0, 3, 8 and 11. From the corner 0 the cell 6 is 3 links away, and from the corner 3 it is 2
links away. The corners 0 and 3 are 3 links apart. So the cell 6 is (3 - 2 + 3) / 2 = 2 steps along
the line from 0 to 3, and (3 + 2 - 3) / 2 = 1 step away from it: the row 1 and the column 2.

Which corner is the first, and thus where the row 0 and the column 0 are, comes from the numbers of
the cells. For the cells of a model, which are numbered row by row, the result is the row and the
column that the model has: a test checks this for 9 grids, from one cell to 16 by 16 cells
(`tests/test_maze_answers.py`). A grid of one row or one column is a line, with its ends in the
place of the corners. `grid_of` reads such a line, but a lesson of the maze refuses a grid of one
row or one column for another reason (`experiments/fewer_targets`).

The chain `moves` has the sites "links" for this (`inner.ANSWER_MAZE`): a site is a cell, with the
row and the column that the links of its lesson give. The rows and the columns of the model give no
position. Two checks read them (`inner._link_sites`): the links are for as many cells as the model
has, and the grid of the links has as many rows and as many columns as the model. Each check can
only refuse a lesson: the chain then has no training, and its line has the reason.

The second check is there because links with some missing can be a grid of another form. A way that
goes through each of the 12 cells of the small size, with no other link, is one line of 12 cells.
`grid_of` reads it as a grid of one row, and the weights of such sites would be shared between the
wrong cells. The check has a cost for the claim of this text: a person still gives the rows and the
columns, for a refusal. With ways that step between neighbors of the grid of the model, the two
checks pass only with each link of the grid: a grid of as many rows and columns has as many links.

## 3. How often the links give the grid

`grids.py` draws 40 lessons for each number of mazes, as the count of `experiments/fewer_targets`
did, with the same seeds. A lesson has two checks with other mazes, a fifth as many: each step of
their ways is a link, and has what the steps of the lesson have in common. No training runs. The
last column has the lessons that pass both checks and are wrong: a link is missing, or the steps
have more in common than the rule. It has them before this experiment and now: now a lesson whose
links are no grid is not among them.

A count is of the lessons of one size. At the small size, such a lesson is the lesson of a training.
A training of `moves` at the full size has two lessons, with the same number of mazes and the same
seed: it fits the weights to the lesson of the small size, and it checks them with the lesson of the
full size. So a wrong lesson of the full size is a wrong check of a training, and not a descent on
wrong examples. The script does not count the two lessons of one training together.

The small size, 3 rows and 4 columns (`logs/grids_small.log`):

| Mazes of a lesson | Fails a check of the lesson | Passes, and the links are no grid | Passes, with the grid of the model | Of these, the rule of the grid and nothing more | Passes with a wrong lesson, before and now |
|---|---|---|---|---|---|
| 5 | 39 of 40 | 1 | 0 | 0 | 1 and 0 |
| 10 | 38 of 40 | 2 | 0 | 0 | 2 and 0 |
| 20 | 36 of 40 | 4 | 0 | 0 | 4 and 0 |
| 50 | 18 of 40 | 1 | 21 | 17 | 5 and 4 |
| 100 | 2 of 40 | 0 | 38 | 38 | 0 and 0 |
| 300 | 0 of 40 | 0 | 40 | 40 | 0 and 0 |
| 2,000 | 0 of 40 | 0 | 40 | 40 | 0 and 0 |

The full size, 16 rows and 16 columns (`logs/grids_full.log`):

| Mazes of a lesson | Fails a check of the lesson | Passes, and the links are no grid | Passes, with the grid of the model | Of these, the rule of the grid and nothing more | Passes with a wrong lesson, before and now |
|---|---|---|---|---|---|
| 100 | 40 of 40 | 0 | 0 | 0 | 0 and 0 |
| 250 | 40 of 40 | 0 | 0 | 0 | 0 and 0 |
| 500 | 17 of 40 | 3 | 20 | 20 | 3 and 0 |
| 1,000 | 0 of 40 | 0 | 40 | 40 | 0 and 0 |
| 2,000 | 0 of 40 | 0 | 40 | 40 | 0 and 0 |
| 4,000 | 0 of 40 | 0 | 40 | 40 | 0 and 0 |

- **A missing link is now seen.** With 500 mazes at the full size, 3 of 40 lessons passed both
  checks with a link missing. Their links are no grid, so the chain has no training with such a
  lesson.
- **A rule that is too narrow is not seen.** With 50 mazes at the small size, 21 of 40 lessons pass
  both checks with the grid of the model. In 4 of these 21, the steps have more in common than the
  rule of the grid. The log does not say what. The links say nothing about this, and a training
  still starts.
- **The mazes of a lesson are enough, in these draws.** With 2,000 mazes, each of 40 draws at each
  size gives the grid of the model and the rule. The draws have the seeds 0 to 39. A training of the
  maze with the seed s has the lesson of the seed s + 10: `inner.train` adds 10 times the number of
  the task, and the maze is the task number 1. So the lessons of the trainings of the maze of
  section 5, with the seeds 0 to 5, are the draws 10 to 15 of these 40.
- **No lesson that passed its checks gave another grid.** The links of such a lesson were the grid
  of the model or no grid. Links that are a grid with other rows and columns are possible (section
  2), and the chain would have no training with them. The script has a count for it (`other`), and
  it is 0 in each line. A lesson that fails a check is counted as failed, and the script does not
  look at its links.

## 4. The variables of a formula, from the causes

A formula has two literals for each variable. The model has a neuron for each literal in some
groups, and one for each variable in others. Two chains of the formulas, `values` and `writes`,
learn one set of weights for all variables: a site is a variable. Which two literals are one
variable came from the order of the neurons: the neurons of a variable are side by side.

The search for the causes already finds this in the answers of a lesson: the two literals of a
variable are a set of which each answer has exactly one true. So the two chains now have the sites
"causes" (`inner.ANSWER_FORMULAS`): a site is a cause of the lesson. The neuron of a literal belongs
to the site of its cause. A group with one neuron for each cause has the causes in the order of
their smallest literal, which is also the order of the targets of the lesson. A lesson with causes
of another form fails with a reason before a training: a literal is a whole number of a literal of
the model, each literal must be in one cause, a cause has two literals, and there are as many causes
as the model has variables.

**What the search is given, and what it finds.** An answer of a formula is a value for each
variable. A lesson writes it as literals (`sat_answers.true_literals`): two numbers for each
variable, side by side, one for the variable and one for its opposite, and exactly one of the two is
true. A person wrote this form, and in it the two literals of a variable are a cause by
construction. The search does not read the order of the numbers. It finds the pairs among all sets
of literals, and with few answers it finds other sets too, which the checks of a lesson refuse. So
the step is narrow: the sites of the two chains now read the found pairs, and no longer the order of
the neurons.

Four things about these sites are still from a person. The form of an answer as literals. The order
of the sites, which is that of the smallest literal of each cause, and the order of the two literals
of a site, the smaller one first. The two lists of the groups that have a neuron for each literal or
for each cause (`inner.LITERAL_GROUPS`, `inner.CAUSE_GROUPS`): a group gets its sites by its name,
and the neuron number i of a group of the literals is the literal number i. And the states with few
causes of a lesson, which are made from the variables of the model as with the teacher
(`inner.sat_few`).

With the causes of the rule, these are the sites that the order of the neurons gave (a test compares
them). So a training with such a lesson has the sites of before. The third chain with sites,
`conflict`, has a clause as a site, and still takes it from the order of the neurons: a clause is a
part of a formula, and not of its answer.

## 5. The logs of the trainings came out the same

The trainings of the maze and of the formulas ran again with the code of this experiment, with the
arguments of the logs of `experiments/maze_ways` and of `experiments/formula_answers`: the seeds 0
to 5 at the small and at the full size (`logs/maze_small.log`, `logs/maze_full.log`,
`logs/formulas_small.log`, `logs/formulas_full.log`). Each of the 100 lines is the line of the log
there but for its seconds: the same counts of the examples, of the trainings and of the weights, and
the same runs of the learned model. The logs have 72 lines of a chain, and each chain is solved. The
two texts there say what the lines mean.

A line has counts, and no site and no weight. So the same lines alone do not show the same sites.
Two more things do. Each line of a chain says that the links of its lesson are the pairs of two
neighbors of the grid, or that its causes are the two literals of each variable (`known`). And tests
show that these links give the rows and the columns of the model, and these causes the variables of
the model (`tests/test_maze_answers.py`, `tests/test_inner.py`). So each training gets the sites of
before. A line of the full size has `known` of the lesson of the full size. The chain `moves` there
fits its weights to a lesson of the small size, and the sites of the descent are from the links of
that lesson. It is the lesson of the training at the small size with the same seed: both have 2,000
mazes, and a test checks that a training makes its two lessons with the same numbers. The line of
that training has its `known`. The two chains of the formulas with these sites have one lesson each.
The examples of a lesson are not in a line either: a line has their number, which is the same, and
tests show that the first half of a lesson draws the problems of before. The teacher, which checks a
chain after its training and decides nothing, finds no wrong example in a line.

**Which code made the logs.** This is a report, which the logs cannot show. The two logs of the
counts are of the code of this text. The four logs of the trainings are from an earlier copy of it.
The log of the formulas at the full size is of a second run: a stop of the machine cut the first one
after 5 of its 6 seeds. In what a training computes, the code of this text differs from the copy in
these things:

- a lesson of the maze refuses a grid of one row or one column,
- the two scripts of the trainings refuse an argument that is there twice, and the one of the maze a
  device that is no cpu and no cuda,
- six functions of the maze make a tuple of the order of the four directions, which was a tuple in
  each run,
- the sites of the maze have the check of the rows and the columns of the grid of the links (section
  2),
- the sites of the formulas go by the names of the groups and no longer by their numbers of neurons,
  and a literal of a cause must be a whole number of a literal of the model (section 4),
- the fact `known` of Sudoku and of the formulas compares the causes in any order,
- and the largest number of puzzles of the data file is no limit for other problems than those of
  the file.

This text takes none of them to change a training of these two sizes, for these reasons. Each line
of a chain has `known`, from the comparison in the order of the search: so the links of each lesson
are the grid of the model, which passes the new check, and the causes are equal in any order too. A
test compares the sites that the names of the groups give with those that the numbers of neurons
gave, for both chains. And no training here has other problems than those of the module. A run shows
it too. After the last change the four trainings ran again with the code of this text, on the same
graphics card, and each of the 100 lines of the four logs came out the same but for its seconds. The
logs of this folder are those of the first runs.

## 6. One first half of a lesson

A lesson with no teacher has two halves. The first half finds what the answers have in common. The
second half makes states and their targets from it. The first half had the same steps in each task,
written three times. It is now one function, `inner.found_of`:

- draw problems with their answers,
- find what the answers have in common: the causes for Sudoku and for the formulas, the links for
  the maze,
- draw a fifth as many other problems, and count how often one of their answers does not fit the
  found things,
- fail with a reason, before any training, if the answers are too few for the search, if an answer
  of the test does not fit, or if the found things do not fit the model.

A task gives this function a record (`inner.Problems`, `inner.PROBLEMS`) with 9 fields: how to draw
problems for the training and for the test, the search, the count of the misfits and the text of its
reason, two more facts for the log, and a check of the form of the found things. A later experiment,
`experiments/other_regions`, added the ninth: if the teacher of the task knows the problems, which
says if it can check a chain after its training. No field is the teacher: none says what a neuron
must give in a state. `inner.train` takes a table from the name of a task to such a record
(`problems`, as in `{"sat": record}`), so the lessons of a task can have other problems than those
of the module.

One chain with no teacher does not use this function: the chain of the guess of Sudoku with the
method "cost". It has no lesson of states. It draws its puzzles from the data itself
(`inner._cost_chain`), and `problems` does not reach it.

The second half is still a function of its own for each task: which states a lesson has, and the
sums that make a target from the found things. This is where most of the knowledge of a person about
a task still is.

## 7. What this changes, and what is still by hand

The project asks for one training method that gives a model the rules of a task from examples, with
no step that a person designs for the task. Two limits stand in the way.

**Limit 1: a teacher gives the targets.**

- **Not moved.** The targets of each lesson are what they were.
- **One check more with no teacher.** A lesson of the maze with a missing link, which passed the two
  checks of a lesson, now gives no training of the chain `moves`. The check reads the links, and the
  rows and the columns of the model.

**Limit 2: people choose the layout.**

- **Moved, for two things, and narrowly.** The positions of the cells of the maze, and which
  literals are one site, are read from the answers of a lesson, and no longer from the sizes of the
  model or the order of the neurons.
- **What a person still gives for these two things.** For the maze: that the cells make a grid of
  rows and columns, the numbers of the cells for the choice of the first corner, and the rows and
  the columns of the model for two checks of the sites, which can only refuse a lesson. For the
  formulas: the form of an answer as literals, which has the pairs in it, the order of the sites,
  and the lists of the groups (section 4).
- **Where else a lesson of the maze reads the rows and the columns of the model:** the program that
  makes up its mazes, which also numbers the cells row by row; the number of the cells, for the
  table of the links and for the random states; the refusal of a grid of one row or one column; and
  two facts of the log that compare with the grid, which nothing reads (`known`, `rule`). No sum of
  a target reads them, and no position of a site.
- **Still from the order of the neurons:** the digits of a Sudoku (the chain `writes`), its cells
  (the chain `guess` of `inner.ANSWER_CHAINS`), and the clauses of a formula (the chain `conflict`).
  In a group with a neuron for each candidate, the neuron number i is of the cell number i divided
  by the number of the digits, and its digit is the rest of this division. In a group with a neuron
  for each clause, the neuron number i is of the clause number i.
- **Still chosen by a person for each chain:** which blocks train together, which groups a block may
  read, that a chain has sites at all and of which kind, the states of a lesson, and the settings of
  a training.
- **The form of the positions is chosen too.** `grid_of` looks for a grid of rows and columns, and
  for nothing else. Links of another shape, a ring or a grid with a hole, are an error.

**What a next step can be.**

- **The cells and the digits of Sudoku from the causes.** A cause of the answers of Sudoku is a
  cell, or a digit in a row, a column or a box. The cells and the digits could be read from the
  causes, as the variables are here.
- **A task that the module does not know.** With the record of a task, a training can have other
  problems than those of the module. `experiments/other_regions` does this for a Sudoku with other
  regions.

## 8. How to run

Each command runs in the dev container, in this folder. `run.sh` writes the output of a script to a
log of `logs/`, with the command as its first line. `runs.sh` has the runs of the six logs in their
order. The first two need no graphics card and take about three minutes. The last four are the
trainings of `experiments/maze_ways` and of `experiments/formula_answers`: about 70 minutes with one
graphics card and 16 threads. The lines of their logs have 58 minutes of it.

```bash
./run.sh grids_small grids.py size=small counts=5,10,20,50,100,300,2000 draws=40
./run.sh maze_full ../maze_ways/train.py size=full seeds=0,1,2,3,4,5 device=cuda \
    compare=2000 threads=16
```

The docstring of `grids.py` has its arguments and the meaning of each key of a line. The tests of
`tests/test_sites_from_data.py` run it on the processor. Two of them read the logs: one checks the
numbers of this text, and one compares the four logs of the trainings with those of the two
experiments before.
