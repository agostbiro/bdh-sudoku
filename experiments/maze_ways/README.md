# The maze, trained from mazes and their ways out

**Short result.** The model for three tasks finds the way out of a maze with a search inside the
model. It enters a free cell next to its place, and it steps back when no such cell is left. Five
**blocks** of neurons of this search learn their weights: a block is a set of neurons with the
neurons that they read. Until now each training of these blocks had a **teacher**: the rule function
of the normal search program, which says in each state of a search what each neuron must give. The
teacher finds the cells next to a cell from its row and its column.

Here the five blocks train with no teacher. A training reads made-up mazes with a **way** out each:
the cells from the start to the goal, in their order. One thing comes from the ways.

- **Which cells are next to each other.** A **link** is a pair of two cells of which the second
  follows the first in a way. With ways enough, the links are the pairs of two neighbors of the
  grid. What reads the ways is not told what a row or a column is: it reads the numbers of the cells
  only.

The results:

- **Each block is solved each time.** The five blocks are in two **chains**, the sets of blocks that
  one training solves together. Each chain is solved for each of 6 seeds at each of two sizes of the
  model, and for each of 6 more seeds of each size that no trial ran: 48 of 48 chains. The larger
  chain learns the weights of one cell with a small grid, at both sizes. So its trainings at the
  full size are those of the small size again, with the same lesson and the same seed: the 12 seeds
  have 15 different trainings of it, each run at both sizes, and the full size adds the check that
  these weights are right at each cell of the larger grid. The whole numbers of a chain are right in
  each example of its own, 0 of 15,684,980 wrong, and in each example of its test, 0 of 3,138,442
  (sections 4 and 6).
- **The teacher agrees.** The teacher is a check after a training. It makes states of its own, with
  the targets of its rule function: 0 of 19,152,218 examples are wrong. At the full size, a grid of
  16 by 16 cells, 5,084,087 of the 5,124,662 examples of the teacher of the larger chain are new: no
  example of the lesson of the same seed at this size has the same values of the neurons that the
  chain reads. The fit of this chain has examples of a grid of 3 by 4 cells only, and the lesson of
  the full size is the check of its weights. At the small size, 3 by 4 cells, 111,130 of 4,451,447
  are: such a grid has few states, so its checks say little that the training did not see. The
  counts are for each seed, and a state can be in the checks of two seeds (section 4).
- **The model makes the moves of a normal program.** The model with the learned tables of a seed
  makes the moves of a normal search program, in the same order, on each of 6,000 mazes of the
  comparison at the full size, for each of the 12 seeds (sections 5 and 6).
- **It is another search than the hand-written model.** A way gives no order of the neighbors of a
  cell: a search may try each free neighbor that it did not enter, and a way does not say which one
  first. The targets take the order of the cells, so the search tries up, left, right, down. The
  hand-written model tries up, right, down, left. Both find a way out of the same 5,178 of the 6,000
  mazes, and the same way for 2,538 of them. For 810 of the 6,000 mazes they make the same moves in
  the same order (section 5). The normal program of the comparison has the order of the model that
  it checks.
- **The links need many mazes.** With 2,000 mazes, each of 40 draws gives each of the 960 links of
  the full grid. With fewer, a link can be missing. Most such lessons fail a check before a training
  starts. Some pass it: with 250 mazes, 2 of 40; with 500 mazes, 4 of 40. A training would start
  with them. A fact of the lesson says that a link is missing (`known`), but it compares the links
  with the grid, and no step of the method reads it (section 3).

What this does not do:

- **The targets are sums that a person wrote.** The ways give the links. The sum that makes the
  targets from the links is written by hand: the search enters the first free cell that a link from
  its place enters. It is the rule of the teacher, with the links in the place of the rows and the
  columns. That the search enters a free cell only, and that it takes the first one, is not learned
  from the ways. A later experiment, `experiments/fewer_targets`, finds in the ways that the neuron
  `free` of the cell of a move must be on. What this neuron says is still written, and so is the
  first cell.
- **The order of the search is a convention.** The ways do not say which neighbor comes first. The
  order of the cells is the order of the neurons of the model: a person chose to take it.
- **The layout is by hand, and it knows the grid.** Which blocks there are, what each reads, which
  neurons are inner, the states and the settings are chosen by a person. The larger chain shares its
  weights between the cells of the grid, and the classes of the shared weights come from the rows
  and the columns of the cells: this part still gets the grid by hand (section 7). A later
  experiment, `experiments/sites_from_data`, reads the rows and the columns from the links.
- **A program that knows the grid makes the mazes.** It draws a way as a walk from a cell to a
  neighbor. This is the source of the examples, as a book of solved mazes would be. No maze of
  another source is in a lesson.
- **The search does not get better.** The learned tables give a depth-first search with a fixed
  order, as the hand-written tables do.

## The words

- A **maze** is a grid of cells. A cell is free or a wall. One free cell is the **start** and one is
  the **goal**. Two cells are **neighbors** if one is above, below, left or right of the other. A
  **way** is a list of cells from the start to the goal: each one is a neighbor of the cell before
  it, none is a wall, and none is there two times. A maze can have more than one way, or none.
- The **model** is a model of the BDH family: neurons with whole numbers as weights, and synapses
  that a Hebbian rule writes. It reads a maze as a stream of tokens, one for each cell, and then
  searches for a way, each step inside the model. A **normal program** (`maze.escape`) is the same
  search as plain code: the comparisons run both.
- The search is a **depth-first search**: from its place it enters the first free neighbor that it
  did not enter before. If there is none, it steps back to the cell before, and tries the next
  neighbor there. The **order** of the four directions says which neighbor is the first.
- A **state** is what the rule neurons read in one round of a search. `here` has the place of the
  search. `free` has the cells that are no wall and that the search did not enter. `arrive` has the
  place of the search if it is the goal.
- A **block** is a set of neurons with the neurons that they read. Its weights are a **table**: one
  whole number for each pair of a neuron and a neuron that it reads. A **chain** is a set of blocks
  that one training solves together. An **inner neuron** is a neuron of a chain for which no example
  has a target: the training must find what it has to say from the targets at the end of the chain.
- A **site** is a part of the model that has the same weights as each other part of its kind. With
  the cells as the sites, a training learns the weights of one cell, and each cell gets them.
- The **teacher** is the rule function of the normal search program (`trained.maze_roles`). For each
  state it says what each rule neuron must give. It finds the neighbors of a cell from its row and
  its column.
- A **link** is a pair of two cells of which the second follows the first in a way.
- The **hand-written** weights are the weights that a person wrote for the model before any
  training. They are the reference here.
- A chain is **solved** if a training gives whole numbers that give each target of each example. A
  **seed** sets the random numbers of a run: the mazes, the states and the batches. A **training**
  is one descent of a chain. If it does not solve the chain, the next training follows with the same
  examples.
- The **small** model has a grid of 3 by 4 cells. The **full** model has a grid of 16 by 16 cells.

## 1. The five blocks

The table has the five blocks of the maze of the model that learn, in the order of a round. A weight
counts if it is not 0. The learned tables of `moves` are not the same for each seed: the table has
the least and the most of the 12 seeds of a size. The fourth column has what a neuron says in the
hand-written model. For the two inner blocks this is no claim about a learned neuron: no check
compares what a learned inner neuron says with it.

| Block | Chain | Reads | A neuron of the hand-written model says | Neurons, full | Weights by hand, full | Learned, full | Neurons, small | Weights by hand, small | Learned, small |
|---|---|---|---|---|---|---|---|---|---|
| `option` | `moves` | `here`, `free` | the search can go from its cell in its direction (inner) | 1,024 | 2,880 | 4,131 to 4,433 | 48 | 102 | 154 to 173 |
| `move` | `moves` | `option` | its option is the first one of its cell (inner) | 1,024 | 2,560 | 993 to 1,024 | 48 | 120 | 41 to 46 |
| `can_move` | `moves` | `move` | there is a move | 1 | 1,024 | 768 | 1 | 48 | 35 |
| `enters` | `moves` | `move` | the search enters its cell now | 512 | 1,920 | 1,472 | 24 | 68 | 58 |
| `arrived` | `arrived` | `arrive` | the search is in the goal | 1 | 256 | 256 | 1 | 12 | 12 |

The search reads `can_move` to know if it can go on or must step back, the neurons of `enters` for
its new place, and `arrived` to know that it is done. The neurons of `enters` are two groups of the
same form: one marks the cell as entered, and one makes it the place of the search.

The chain `moves` has two inner blocks. No example has a target for the neurons of `option` or of
`move`: the training gets the targets of `can_move` and of `enters`, and must find the inner neurons
itself. A cell has 4 places for each kind of inner neuron. The block `arrived` was in no chain
before this experiment: its learned weights came from a training of one block with the teacher
(`trained.py`). It is a chain with no inner neuron here.

## 2. A lesson with no teacher

A **lesson** is the set of the examples of the chains of one seed (`inner._maze_lesson`). No part of
it calls the teacher: the tests replace the rule function of the teacher and its search with
functions that fail, and the lesson is still made.

- **The mazes.** A maze is made up with a way (`maze_answers.planted`). The way is drawn first: it
  starts in a random cell and goes to a random neighbor that it did not enter, until it has a random
  number of cells or no such neighbor is left. Its first cell is the start, and its last cell is the
  goal. Then each other cell is a wall with a chance that is random for each maze. So no program
  solves a maze. A lesson has 2,000 mazes. One of three has the grid of the model. Each other one
  has a random number of rows and of columns, from 1 to those of the model: a smaller grid is in the
  corner, with walls around it, and such a draw can give the whole grid too.
- **The links.** The function `maze_answers.links` reads the ways and marks each pair of two cells
  of which the second follows the first. It reads the numbers of the cells only. At the full size
  the lesson of each seed has 960 links, and at the small size 34: each pair of two neighbors of the
  grid, in both directions. No training reads this comparison with the grid.
- **A check of the links.** A fifth as many mazes, made with another seed, are the test of the
  lesson. If a step of one of their ways is no link, the lesson fails before a training starts: the
  ways of the training were too few (section 3). The mazes of the test are not all other mazes. At
  the small size 152 of the 400 mazes of the test of the seed 0 are mazes of its training too, with
  the same way: a grid of 12 cells has few mazes. At the full size 5 are, each in a smaller grid.
  And the seed of the test is the seed of the lesson and 5 more: the test of the seed 0 has the
  first 400 mazes of the training of the seed 5. So the six seeds of a log are not six runs that
  share nothing.
- **The states.** A way gives a state for each of its cells, and for 48 random cells of it if it has
  more: the search is in this cell, and it entered the cells of the way before it
  (`maze_answers.states`). With a chance of a half, such a state gets a random part of the grid as
  more entered cells: a search enters cells off its way and comes back from them. These states are
  made up, and a search need not reach each of them: the random part can have the goal or a later
  cell of the way, which no search enters before it is there. The random part can be empty too, so
  fewer than half of the states get a cell. 300,000 more states are random: a random place, and each
  cell free with a random chance. The function that draws them is the one of the trainings with the
  teacher (`trained.maze_random`); it gives no target. At the full size the lesson of the first seed
  has 343,995 states, and its test 68,869.
- **The targets.** The function `maze_answers.link_roles` makes them with three sums that a person
  wrote. Two of them read the links. `enters`: the first free cell, in the order of the cells, that
  a link from the place of the search enters. `can_move`: there is such a cell. The third reads no
  link. `arrived`: the search is in the goal. The state says where the goal is (`arrive`): in a
  state of a way it is the last cell of the way, and in a random state it is a random draw. So the
  ways give three things: the links, the place and the entered cells of the states of the ways, and
  the goal of these states.

The order needs a choice. A depth-first search may try each free neighbor of its cell that it did
not enter. Not each of them is a step of a way: one can be a dead end, as the cell above the start
in the example below. A way does not say which neighbor a search must try first. The targets take
the order of the cells, which is the order of the neurons: the cells of a grid are counted line by
line, so the neighbor above comes first, then the left one, the right one, and the one below. The
hand-written model and the teacher try up, right, down, left. An example with a grid of 3 by 4
cells. `S` is the start, `G` the goal and `#` a wall. The numbers are the cells of the way that each
search finds, in their order:

```text
the maze          up, right, down, left      up, left, right, down
                  (hand-written model)       (order of the cells)

G # . #           G # . #                    G # . #
. . S .           4 1 S .                    2 1 S .
. . # .           3 2 # .                    . . # .
```

The first search tries the cell above the start, which is a dead end, and then the cell on the
right, also a dead end. It then goes left and down, where it finds a longer way. The second search
goes left before it goes down. Both are right answers.

The teacher is still there as a check after a training. For this check it gets the order of the
cells as its order of the four directions (`trained.maze_roles` with `maze.CELL_ORDER`), and it
makes states of its own: the states of its searches of other mazes, and random states. The tests
check that no function of the teacher runs for a lesson or in a training: with a training that is
made up, and with a short real one on the processor.

## 3. How many mazes the links need

The script `links.py` counts, for some numbers of mazes, how often a lesson gives each link of the
grid. A line has 40 lessons with the seeds 0 to 39. No training runs. A lesson with a missing link
is of one of two kinds. Either a step of a way of its test is no link: the lesson then fails, and no
training starts. Or the test does not have such a step: a training would start with a wrong lesson,
in which the search never goes from one cell to one of its neighbors.

The small size, 3 by 4 cells (`logs/links_small.log`):

| Mazes | Each link of the grid | A step of the test is no link: no training | A link is missing and the lesson passes: a training would start | Fewest links of a lesson |
|---|---|---|---|---|
| 5 | 0 of 40 | 33 | 7 | 8 of 34 |
| 10 | 0 of 40 | 31 | 9 | 16 of 34 |
| 20 | 0 of 40 | 29 | 11 | 25 of 34 |
| 50 | 30 of 40 | 8 | 2 | 32 of 34 |
| 100 | 39 of 40 | 1 | 0 | 33 of 34 |
| 300 | 40 of 40 | 0 | 0 | 34 of 34 |
| 2,000 | 40 of 40 | 0 | 0 | 34 of 34 |

The full size, 16 by 16 cells (`logs/links_full.log`):

| Mazes | Each link of the grid | A step of the test is no link: no training | A link is missing and the lesson passes: a training would start | Fewest links of a lesson |
|---|---|---|---|---|
| 100 | 0 of 40 | 40 | 0 | 763 of 960 |
| 250 | 0 of 40 | 38 | 2 | 936 of 960 |
| 500 | 28 of 40 | 8 | 4 | 957 of 960 |
| 1,000 | 40 of 40 | 0 | 0 | 960 of 960 |
| 2,000 | 40 of 40 | 0 | 0 | 960 of 960 |
| 4,000 | 40 of 40 | 0 | 0 | 960 of 960 |

With 1,000 mazes or more at the full size, and with 300 or more at the small size, each of the 40
lessons has each link. A training here has 2,000 mazes. The last column but one is the weak point:
with too few mazes, a lesson can miss a link and still pass its check, and a training starts. Two
things can still show the fault, and neither stops a training. The facts of the lesson have `known`,
which is false then: this is how the script counts this column. It compares the links with the grid,
so it knows the grid, and no step of the method reads it. And the teacher checks the whole numbers
after a training, on states of its own (`teacher_wrong_examples` of a line): it can find a wrong
example then, but its states are a sample, and a chain counts as solved with no look at this check.
So the number of the mazes must be large for the grid, and the counts above are what says that 2,000
is.

## 4. The trainings

The script `train.py` trains the two chains for some seeds (`inner.train` with `inner.ANSWER_MAZE`).
The fit is on the graphics card. The chain `moves` has the settings that it has with the teacher:
20,000 steps, shared weights with the cells as the sites, and a training with the sizes of the small
model. A training of the full model learns the weights for a grid of 3 by 4 cells, with a lesson of
2,000 mazes of that size, and puts them at each cell of the grid of 16 by 16. The lesson of the full
grid is then a check of these weights: the chain is solved if they are right in each of its
examples. The chain `arrived` is one neuron that reads each cell.

The small size (`logs/train_small.log`):

| Chain | Solved | Trainings of each seed | Examples of a seed | Wrong, of all |
|---|---|---|---|---|
| `moves` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 309,029 to 309,262 | 0 of 1,854,781 |
| `arrived` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 309,029 to 309,262 | 0 of 1,854,781 |

The full size (`logs/train_full.log`):

| Chain | Solved | Trainings of each seed | Examples of a seed | Wrong, of all |
|---|---|---|---|---|
| `moves` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 343,637 to 345,165 | 0 of 2,065,439 |
| `arrived` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 343,637 to 345,165 | 0 of 2,065,439 |

At the small size the first training solves `moves` for each of the 6 seeds: 6 trainings.

**The trainings of `moves` at the full size are those of the small size.** The training of a seed at
the full size makes the lesson of the small grid with the same seed, and its descent has the same
examples and the same seed (`inner.train`: a test compares the calls of the descent at the two
sizes). The script `runs.sh` runs both sizes, so each of the 15 trainings of `moves` of the 12 seeds
ran two times: the lines of the two sizes list 30 (`tried`). In the logs, `small_examples` of a line
of the full size is the number of the examples of the small size, and the trainings that did not
solve the chain are the same ones. So the two tables above have 6 seeds of this chain, and not 12.
What the full size adds is the lesson of the larger grid as a check, the checks below, and the model
of section 5. For the same reason, `links` and `known` of a line of `moves` at the full size are
facts of the lesson of the larger grid, and not of the lesson that the fit has: the line of the same
seed in the log of the small size has those, as it is the same lesson. The chain `arrived` has no
smaller grid: it trains at each size, with one training for each seed.

The checks of the same trainings. An example of a check is **new to the chain** if no example of the
lesson of the same seed and the same size has the same values of the neurons that the chain reads.
For `moves` at the full size, this lesson is the check of the weights at each cell of the full grid:
the fit has the examples of the small grid only, and no count compares with those. The test has the
states of the ways of other mazes and other random states, with the targets of the same links. The
teacher makes its own states and its own targets. The counts are for each seed, and a sum over seeds
is no count of different states: the random states of the teacher of a seed are the random states of
the lesson of the seed 2 below it, so those of the teacher of the seed 2 are those of the lesson of
the seed 0.

The small size:

| Chain | Test examples | Wrong | New to the chain | Examples of the teacher | Wrong | New to the chain |
|---|---|---|---|---|---|---|
| `moves` | 371,016 | 0 | 9,086 | 2,225,341 | 0 | 55,674 |
| `arrived` | 371,016 | 0 | 0 | 2,225,341 | 0 | 0 |

The full size:

| Chain | Test examples | Wrong | New to the chain | Examples of the teacher | Wrong | New to the chain |
|---|---|---|---|---|---|---|
| `moves` | 413,920 | 0 | 409,913 | 2,561,366 | 0 | 2,541,031 |
| `arrived` | 413,920 | 0 | 0 | 2,561,366 | 0 | 0 |

The neuron of `arrived` reads one neuron for each cell, and one of them fires at most: it has as
many states as the grid has cells and one more, so no example of a check is new to it. For `moves`
at the small size, few examples are new: a grid of 12 cells has few states. At the full size nearly
each example of a check is new.

The two chains of a seed need 58 to 113 seconds at the small size and 68 to 131 seconds at the full
size, over the 12 seeds of each size. This is the sum of `seconds` of the two lines of a seed. The
clock of a chain starts after the lesson of the seed is made, and the time to make the states of the
teacher is taken out. It has the fit, the checks of the examples, the count of the new examples and,
for `moves` at the full size, the making of the lesson of the small grid. So it is no time of a
whole run, and no time of the fit alone.

## 5. The model with the learned tables

After the trainings of a seed, the script puts the learned tables in the place of the hand-written
weights of the five blocks (`inner.wire`) and runs the model on mazes. Each other weight of the
model is hand-written. The mazes are the first 2,000 of each set of the comparison of the
hand-written model that fits the grid (`maze.SETS`): mazes with random walls, and mazes with
corridors, which have exactly one way. The small model has one set of 2,000 mazes with random walls
in its grid. The mazes of the comparison are made apart from those of a lesson, by other functions
with a seed of their own, and nothing keeps the two sets apart. At the full size none of the 6,000
is a maze of the lesson of a seed or of its test, for each of the 12 seeds, and none is a maze of
the lesson of the small grid of a seed, put in the corner of the full grid. At the small size 319 to
394 of the 2,000 are a maze of the lesson of a seed or of its test: a grid of 12 cells has few
mazes, and the 2,000 are 1,710 different ones.

The normal program gets the order of the directions of the model that it checks: up, right, down,
left for the hand-written model, and the order of the cells for a model with learned tables. The
table has the counts of the hand-written model. Each of the 6 models with learned tables has the
same counts, each against the program with its own order: only the numbers of rounds differ (below).
The last two columns compare a model with the program of the other order. An **answer** is the set
of the cells of the way, or that there is no way: the count of the same answers does not look at the
order of the cells. The count of the same moves does.

The small size:

| Set | Mazes | With a way out | The model stopped | Same answer as the program | Same moves, in order | Same answer as the other order | Same moves as the other order |
|---|---|---|---|---|---|---|---|
| random walls, 3 by 4 | 2,000 | 1,774 | 2,000 | 2,000 | 2,000 | 1,249 | 852 |

The full size:

| Set | Mazes | With a way out | The model stopped | Same answer as the program | Same moves, in order | Same answer as the other order | Same moves as the other order |
|---|---|---|---|---|---|---|---|
| random walls, 8 by 8 | 2,000 | 1,607 | 2,000 | 2,000 | 2,000 | 794 | 379 |
| random walls, 16 by 16 | 2,000 | 1,571 | 2,000 | 2,000 | 2,000 | 568 | 180 |
| corridors, 15 by 15 | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 | 251 |

So each model with learned tables stops by itself on each maze, gives the way of the normal program
with the order of the cells, and makes its moves in the same order: on each of 2,000 mazes at the
small size and 6,000 at the full size, for each of the 6 seeds. A maze with no way out counts as the
same answer if the model says that there is none. The two orders agree on which mazes have a way
out, as they must: 822 of the 6,000 mazes of the full size have none. So the 3,362 same answers of
the two orders at the full size are these 822 mazes and 2,540 mazes with a way of the same cells.
The logs do not say if the cells are in the same order. The test of this text runs the program with
each order again: for 2,538 of the 2,540 mazes the two ways are the same, cell for cell, and for 2
they have the same cells in another order. A maze with corridors has one way, so the two searches
differ there in their moves only.

The search is not better and not worse: it is the same kind of search with another order. The mean
number of rounds of a run, for the hand-written model and for the 12 models with learned tables of
the full size (this section and section 6):

| Set | Hand-written model | Each of the 12 models with learned tables |
|---|---|---|
| random walls, 8 by 8 | 922.6 | 935.1 |
| random walls, 16 by 16 | 2,150.2 | 2,088.2 |
| corridors, 15 by 15 | 1,635.8 | 2,027.5 |

A model with learned tables does not have the edges of the hand-written model, and none of its four
tables of `moves` is the hand-written one: its rule has another order. No check compares the inner
neurons of a learned model with those of the hand-written model, so the logs do not say what a
learned inner neuron says. The table of `arrived` is the hand-written one for each seed, weight for
weight.

## 6. Six seeds that no trial ran

The seeds 0 to 5 were not free of choices: trials with seeds of their own came before them. The
seeds 100 to 105 had no run before the one of these logs, which was made after the last choice of
the lesson and of the settings. This is a report of how the runs were made: the logs show the
results of these seeds, and they cannot show what ran before them. One more fact of this kind: the
six logs are from an earlier copy of the code. In what a run computes, the code of this text differs
from the copy in one call. The copy gave the teacher of a check the order of the four directions as
an argument for each task. The code now gives it for the maze only, and there both give the order of
the cells: the call of the chains of this text is the same. The script `links.py` does not make this
call. Each other change since the copy is a text, a check of the arguments of the two scripts, or a
tuple that is made of an order of the directions, which was a tuple in each run.

The small size (`logs/fresh_small.log`):

| Chain | Solved | Trainings of each seed | Examples of a seed | Wrong, of all |
|---|---|---|---|---|
| `moves` | 6 of 6 | 1, 2, 2, 2, 1, 1 | 309,115 to 309,332 | 0 of 1,855,131 |
| `arrived` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 309,115 to 309,332 | 0 of 1,855,131 |

| Chain | Test examples | Wrong | New to the chain | Examples of the teacher | Wrong | New to the chain |
|---|---|---|---|---|---|---|
| `moves` | 371,184 | 0 | 9,255 | 2,226,106 | 0 | 55,456 |
| `arrived` | 371,184 | 0 | 0 | 2,226,106 | 0 | 0 |

The full size (`logs/fresh_full.log`):

| Chain | Solved | Trainings of each seed | Examples of a seed | Wrong, of all |
|---|---|---|---|---|
| `moves` | 6 of 6 | 1, 2, 2, 2, 1, 1 | 343,583 to 345,382 | 0 of 2,067,139 |
| `arrived` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 343,583 to 345,382 | 0 of 2,067,139 |

| Chain | Test examples | Wrong | New to the chain | Examples of the teacher | Wrong | New to the chain |
|---|---|---|---|---|---|---|
| `moves` | 413,101 | 0 | 408,811 | 2,563,296 | 0 | 2,543,056 |
| `arrived` | 413,101 | 0 | 0 | 2,563,296 | 0 | 0 |

At the small size the 9 trainings of `moves` of the six seeds have 3 that did not solve the chain:
the module stopped 3 at a check, with more than a tenth of the examples far from their targets (1 at
the stage of can_move, enters, 2 at the stage of move). The next training of the seed followed each
of them, with the same examples. The first training solves `moves` for 3 of the 6 seeds, and no seed
needed more than 2 trainings. The module trains a chain up to 8 times.

At the full size the trainings of `moves` are these again (section 4), and so are the ones that did
not solve the chain.

The model with the learned tables of each of these seeds makes the moves of the normal program with
the order of the cells, in the same order, on each of the 2,000 mazes of the small size and on each
of the 6,000 of the full size. Over the 12 seeds of this text, the first training solves `moves` for
9, and no seed needed more than 2 trainings. The full size has the same trainings of this chain, so
it adds no seed to this count. This is a count of these seeds, and no promise for another one.

## 7. What this changes, and what is still by hand

The project asks for a training method with no step that a person designs for a task. Two limits
measure the distance.

**Limit 1: a teacher gives the targets.**

- **Gone for the maze:** no state and no target of a training comes from the rule function of the
  search program. With the earlier steps, this holds for each learned weight of each of the three
  tasks of a model with the net: Sudoku, the formulas and the maze.
- **Still by hand:** the three sums that make the targets. Two of them read the links: they say that
  the search goes along a link, to a free cell, to the first one, and the ways give the first of
  these three things only. A later experiment, `experiments/fewer_targets`, takes the second one
  from the ways too, with the neuron `free` of a cell as a person wrote it down. The third sum says
  that the search is done in the goal. It reads no link: the goal of a state of a way is the last
  cell of the way, and that of a random state is a random draw.
- **Still by hand:** the order of the search. It is the order of the neurons, which a person chose
  to take. The formulas have the same choice for their guess.
- **Still by hand:** the states. A person chose that a state is a cell of a way with the cells
  before it, that a random part of the grid counts as entered too with a chance of a half, which
  gives states that a search need not reach, and that 300,000 random states come with them.

**Limit 2: people choose the layout.**

- **Not moved:** the blocks, what each reads, and which neurons are inner are those of the
  hand-written model.
- **Not moved:** the sites of the chain `moves` are the cells of the grid, and the classes of its
  shared weights come from the rows and the columns of the cells (`inner._grid_sites`). So the
  layout of the training gets the grid. The links could give the sites: this is not done here.
  A later experiment, `experiments/sites_from_data`, does it.
- **The lesson is not free of the grid either.** What reads the ways (`maze_answers.links`) and what
  makes the targets (`maze_answers.link_roles`) get no row, no column and no table of neighbors, and
  neither the rule function of the teacher nor the normal program gives an example. But the function
  that makes the mazes walks the rows and the columns, and the fact `known` of a lesson compares the
  links with the grid: it is a report, which chooses no target and stops no training.
- **Not moved:** the settings of the chain `moves` are those that a person chose for the training
  with the teacher, and the smaller grid of its training too.
- **New, and by hand:** the settings of the chain `arrived`. Until now this block had a training of
  its own with the teacher (`trained.py`: 3,000 steps, and a cost of 0.0001 for the size of a
  weight). Here it is a chain with one site and with the numbers of a chain that names none: 10,000
  steps, a cost of 0.001, and up to 8 trainings, as each chain of this method.

One more thing is new for the maze and is no gain: the model of a training is no more the search of
the hand-written model. Each earlier training of the maze had the targets of the teacher, with the
order of the hand-written model. Here the tables give a search with another order, and the check of
them is a normal program with that order. This is not new for the repository: the learned guess of
the Sudoku already gives another search than the hand-written rule.

## 8. How to run

The script `runs.sh` has the runs of the logs of this folder, in their order. A run of a training
needs a graphics card. Each run writes a log whose first line is its command.

```bash
./runs.sh
```

The six logs: `logs/links_small.log` and `logs/links_full.log` (section 3), `logs/train_small.log`
and `logs/train_full.log` (sections 4 and 5), and `logs/fresh_small.log` and `logs/fresh_full.log`
(section 6). A training on a graphics card does not give the same numbers on another card. The test
`tests/test_maze_ways.py` reads the logs and checks the numbers of this text against them.
