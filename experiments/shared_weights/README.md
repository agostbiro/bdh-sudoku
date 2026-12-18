# Tries: gradient descent with shared weights

These scripts are the first tries of one idea. They are not part of the package, and no test
runs them. `src/bdh_sudoku/backtracking/inner.py` has the methods that the model uses. The
idea is now one of them: the method "shared" (see
[The method in the module](#the-method-in-the-module)).

## The idea

A chain is a set of blocks of rule neurons that learn together: its inner blocks have no
targets, and only the blocks after them have targets (see `inner.py`). `guess` has one such
block, and `moves` has two. In the runs of the module, plain gradient descent did not solve
the chain `guess` of Sudoku. Without the option `--shared`, which is the last part of this
text, the saved run of the script of the module does not train the chain `moves` of the
maze at 16 by 16: it has no weights for it at this size.

Here the weights are shared. A group is a set of neurons that does the same work at another
place: a cell of the Sudoku, or a cell of the maze. Each group has the same weights. Then
gradient descent has few numbers to learn, and each number gets a signal from each group.

- `guess`: the groups come from the examples (the steps 1 to 3 of `inner.derive`). A weight
  between two groups depends on the offset of the two groups in the order of the groups.
- `moves`: the grid is given by hand. A weight depends on the offset of the two cells: a
  convolution.

## Results

"Search" is the training with fractions: an example is wrong if a neuron is more than 0.3
away from its target. "Whole numbers" is the result after the rounding: an example is wrong if
a neuron is not equal to its target. Each line has 4 seeds, the small maze has 3.

| Chain | Size | Search | Whole numbers |
|---|---|---|---|
| `guess` | 16 cells | 4 seeds with at most 437 of 317,531 wrong | 2 seeds exact |
| `guess` | 81 cells | 2 seeds with 782 and 4,724 of 1,229,772 wrong | 1 seed exact |
| `moves` | 3 by 4 | 3 seeds with 0 wrong | 1 seed exact |
| `moves` | 16 by 16 | 4 seeds with 0 wrong | 2 seeds exact |

The lines come from `logs/run_grid9.log`, `logs/run_full3.log` and `logs/run_maze_full2.log`.
The runs of the small maze printed to the screen: they have no log. The other logs are older
tries. No result is in the model: the weights are not in the form of `trained.py`.

The runs of `guess` with 16 cells had first weights of the size 0.1 for the pick neurons. The
code now takes this size from the number of inputs of the neuron: with 16 cells, 0.09 for
`pick_pair` and 0.064 for `pick_open`. So a new run gives other numbers.

## The method in the module

`inner.py` has the idea as a method of a chain: "shared" (`inner.SHARED_CHAINS`, and
`inner.train`). `module_run.py` runs it, and `module_check.py` runs a model with its weights.
It differs from the tries above:

- The result must fit the model: the inner neurons in use must not be more than the places of
  the model. The tries above did not check this.
- The unit of a neuron is its smallest clear output, divided by a whole number if its input
  weights then are whole numbers.
- A training with more than 10% wrong examples stops, and the next one starts with other
  random weights and the same examples: up to 8 trainings for a chain, and up to 24 for
  `guess`.
- A counter of Sudoku has one weight for the candidates of its cell (`Chain.alike`): it
  counts them, and it does not see the digits. With a weight for each digit, trainings gave
  counters that fit no whole numbers.
- Each inner block of `guess` starts with spare neurons, and they leave in the training
  (`Chain.fade`). The block `branch` has targets: it has the neurons of the model only, and
  none of them leaves. A pool keeps as many kinds of neurons as the model has places in a
  cell. The other kinds leave one after the other, from the step at which the cost of the
  size of a weight has its whole size, and only while the training is right. The next kind
  is the one that the others miss the least. A kind that they do not miss leaves at once.
  The output of another kind falls slowly while the training stays right, and the neurons
  that stay learn its work. A kind whose work they do not learn comes back, and another one
  is the next. At 85% of the steps, each kind that is still spare leaves at once.
- The two pick blocks of `guess` are one block in the training (`Chain.loose`). In the
  model, a `pick_pair` neuron reads the `pair` neurons only, and a `pick_open` neuron reads
  both kinds. In the training, each pick neuron reads both kinds, and the training chooses
  which kind of neuron does which work. When the spare kinds have left, each kind that
  stays gets a group of the model: the choice with the smallest weights that the model does
  not have. These weights then leave like a spare kind, and the result has the blocks of
  the model.
- The weight of a counter for the candidates of its cell is not below 0: it counts upward.
- The chain `guess` has options of its own (`Chain.options`). Its first weights are 0.3
  times those of the method. The cost of the size of a weight starts at 5% of the steps,
  and it has its whole size at 30%: with the method, it starts at 30% and is whole at 60%.
  The cost is 0.0001, a tenth of the cost of the method. The optimizer has the `eps` 0.001:
  a step is then small if the gradient of a weight is small.
  [The changes for `guess`](#the-changes-for-guess) has the reasons of these four points.
- `guess` also trains with examples of two states (`Chain.late`, see
  [Examples of two states](#examples-of-two-states)).
- The inner neurons of the maze rest in 10% of the examples (`Chain.rest`). The training
  then makes copies of a neuron, and not neurons that do one work in parts with fractions.
  Neurons that do one work in parts become one neuron before the rounding (`_join_parts`).
- Each choice of the rounding is one for a kind of neuron, and not for a neuron: a cell at
  the border of a grid has fewer weights than a cell in the middle.
- The chain of the maze trains with the sizes of the small model, 3 by 4 cells, for a model
  of each size (`Chain.small`). The class of a weight is the kinds of its two neurons and the
  offset between their cells: its value does not depend on the size of the grid. So the
  whole numbers of the small model go to the sizes of the model (`inner.widen`), and the
  examples of the model check them.

### Examples of two states

An early version of the chain `guess` trained with
examples of one state: the candidates, and the guess of the program for them. With 8
trainings at most, it solved 2 of 3 seeds of the small model, and the seed 0 at 81 cells,
with 0 of 965,874 examples wrong (`logs/module_guess_one_state_small.log`,
`logs/module_guess_one_state_full.log`). The model with these weights did not solve
puzzles: the comparison stopped with a number that does not fit into 64 bits
(`logs/module_check_sudoku_one_state.log`). Of the first 40 puzzles of the sample of
`train.csv`, 12 ended so.

The reason is the time between two rests of the search. In the model, each block of a chain
has a round of its own. The block `branch` reads the pick neurons, and it reads the
candidates too: 3 rounds after the counters did. While the candidates change, the pick
neuron of a cell comes from older candidates than those that `branch` reads. The search
makes a guess if the sum of three neurons is above 2: `can_branch`, "the search is at rest"
and "there is no conflict". `can_branch` is a sum of `branch` neurons. With the hand-written
weights, one `branch` neuron at most fires in each round: the sum is then above 2 at a rest
only. The learned weights had a rule that is right in each state and wrong between two
states: "the digit 8 is the guess of a picked cell with the candidates 8 and 9", and "the
digit 9 is never the guess". With newer candidates, two `branch` neurons of a cell can then
fire in one round. `can_branch` is then 2, and with no conflict the search makes a guess
while it is not at rest.

So the chain now also trains with examples of two states (`inner.two_states`): the
candidates of a first state for the counters, and those of a second state for `branch`. The
second state is the first one with a share of the candidates of another example. The target
is the rule of the program for both: the smallest candidate, in the second state, of the
cell that the first state picks. The weights of the version with one state are wrong in
3,675 of 46,183 such examples at 81 cells, and the hand-written weights in none. A `branch`
neuron that never fires in one state (the digit 9) gets its place in a cell from these
examples (`inner.late_sites`). The counts of the 40 puzzles and of the 46,183 examples come
from runs that printed to the screen: they have no log.

The chain `moves` of the maze has no block that reads a given group after its first block:
it needs no such examples.

### The changes for `guess`

Before the last four points of the list above, most trainings of `guess` failed: 3 of 24
solved the chain in the small model, and 2 of 34 at 81 cells (see
[`guess` before the changes](#guess-before-the-changes)). The states of trainings that
failed showed three reasons. Each one has a change:

- **No pick neuron fired at the start.** With the first weights of the method, each pick
  neuron stopped to fire in about the first 25 steps. The training was then wrong in each
  example with a guess, until the cost of the size of a weight started at 30% of the steps.
  With first weights of 0.3 times the size, the pick neurons learn from the first step: a
  training of the small model then had no wrong example after 750 to 1,500 steps, with no
  cost. So the cost can start at 5% of the steps.
- **The kinds had the work of other groups than in the model.** A training often made the
  rule with a `pick_pair` neuron that did the work of `pick_open`, or with a spare kind.
  It lost the rule when the spare kinds left from a fixed step on. Now the kinds leave one
  after the other, and only while the training is right. The two pick blocks read the same
  groups (`loose`), and each kind gets its group of the model at the end.
- **At 81 cells, the cost took the rule away.** A cell has up to 9 candidates there. The
  kind `open` must say the same for a cell with 2 candidates and for one with 9. With the
  cost of the method, a training found the rule: 7,902 of its 2,195,646 examples were
  wrong at the step 6,000. It lost the rule while the cost grew. In two other trainings
  that lost it, most mistakes were in examples with a guess and no pair, and in cells with
  7 to 9 candidates. With a tenth of the cost, the first weights of 0.3 times the size and
  the larger `eps` of the optimizer, the training keeps the rule. This is what these
  trainings showed. A later log of a training with the options of the chain has 7,661
  wrong examples at the step 14,500 and 248,976 at the step 14,750, and the cost is the
  same from the step 12,000 on (`logs/rate_guess_full_steps.log`). So the cost that grows
  is not the only thing that takes the rule away at 81 cells.

`rate.py` counts the trainings that solve the chain. Each training of a seed runs to its
end, also after one that solved the chain. A training solves the chain here if its whole
numbers are right in each example of the training and fit the places of the model:

| Version | Size | Trainings | Solved the chain |
|---|---|---|---|
| before the changes | 16 cells | 24 | 3 |
| before the changes | 81 cells | 34 | 2 |
| with the changes | 16 cells | 36 | 15 |
| with the changes | 81 cells | 12 | 7 |

The lines with the changes come from `logs/rate_guess_small.log` and
`logs/rate_guess_small_seeds_3_5.log`, and from `logs/rate_guess_full.log` and
`logs/rate_guess_full_trainings_2_3.log`. A seed of the small model has 6 trainings: 4, 2,
2, 2, 4 and 1 of them solved the chain with the seeds 0 to 5. A seed at 81 cells has 4: 3, 3
and 1 solved it with the seeds 0, 1 and 2. The first two trainings of each seed at 81 cells
gave 5 of 6, and the next two gave 2 of 6: the first 6 alone said too much. Of the 21
trainings of the small model that did not solve the chain, 12 stopped in the search, 8 when
the spare neurons had left, and 1 after the whole numbers of the counters. Of the 5 at 81
cells, 3 stopped in the search, 1 when the spare neurons had left, and 1 after the whole
numbers of the counters. A training that solved the chain took 128 to 170 seconds in the
small model and 578 to 589 seconds at 81 cells. Other runs used the graphics card at the
same time.

What two of the changes do, from runs of the small model with a trial version of the code.
Each run had the new way to leave, and the cost from 5% of the steps on. Each one had the
first weights, the cost and the `eps` of the method. The runs printed to the screen: they
have no log.

| `loose` | Counter not below 0 | Trainings | Solved the chain |
|---|---|---|---|
| yes | yes | 18 | 12 |
| yes | no | 12 | 5 |
| no | yes | 18 | 8 |
| no | no | 6 | 0 |

At 81 cells, 14 trainings with the cost of the method solved nothing: 8 with the settings
of the first line of this table, and 6 with others, as a smaller step, a later cost, the
groups of the model from the start, or the smaller first weights and the larger `eps`. One
training with 0.0003 as the cost stopped in the search. The first training with 0.0001
solved the chain. These runs have no log too.

The cost that fits 81 cells is not the best one for the small model.
`logs/rate_guess_small_cost_1e-3.log` and `logs/rate_guess_small_cost_1e-3_seeds_3_5.log`
have 36 trainings of the small model with the cost of the method, 0.001, and with each
other option of the chain: 24 of 36 solve the chain (4, 4, 5, 4, 5 and 2 with the seeds 0
to 5), and 15 of 36 with the cost of the chain. The chain has the cost for 81 cells: this
is the size of the model of the comparison
([Tries for one cost at both sizes](#tries-for-one-cost-at-both-sizes-of-guess) has the
tries for one setting). The two other
options of the optimizer and of the first weights show no such difference in the small
model. The seed 2 had 6 trainings with the first weights of the method, and 6 with its
`eps`: 2 of 6 solved the chain each time, as with the options of the chain. These two runs
have no log.

### Tries for one cost at both sizes of `guess`

The chain `guess` has the cost of the size of a weight that fits 81 cells: 0.0001. In the
small model, more trainings solve the chain with 0.001. This part has more trainings with
some costs, and two tries for one setting that fits both sizes. Neither try is in the code:
the chain keeps its cost.

**More trainings.** `rate.py` ran three more seeds of the small model, and the trainings 2
and 3 of each seed at 81 cells. A seed has 6 trainings in the small model and 4 at 81
cells:

| Size | Cost | Trainings | Solved the chain | For each seed |
|---|---|---|---|---|
| 16 cells | 0.0001 | 36 | 15 | 4, 2, 2, 2, 4, 1 |
| 16 cells | 0.0005 | 18 | 11 | 4, 3, 4 |
| 16 cells | 0.001 | 36 | 24 | 4, 4, 5, 4, 5, 2 |
| 81 cells | 0.0001 | 12 | 7 | 3, 3, 1 |
| 81 cells | 0.0002 | 12 | 4 | 0, 3, 1 |

The lines come from the logs `rate_guess_small`, `rate_guess_small_cost_5e-4`,
`rate_guess_small_cost_1e-3`, `rate_guess_full` and `rate_guess_full_cost_2e-4` of `logs/`.
The lines with 36 and with 12 trainings have a second log each: its name ends with
`_seeds_3_5` or with `_trainings_2_3`. At 81 cells, 0.001 solved none of the 14 trainings
of the part above: they had a trial version of the code and have no log.

How sure two of these differences are. The trainings of two costs come in pairs: the
training with one number of a seed has the same examples and the same first weights for
each cost. So the test reads the pairs in which only one of the two costs solved the chain.
It gives the chance of a split at least this uneven if both costs are as good (the exact
sign test, with two sides). A script that is not in the repository computed the numbers.

- Small model, 0.001 against 0.0001, 36 pairs: both solved 13, only 0.001 solved 11, only
  0.0001 solved 2, and neither solved 10. The chance is 0.02: the larger cost is better in
  the small model.
- 81 cells, 0.0001 against 0.0002, 12 pairs: both solved 3, only 0.0001 solved 4, only
  0.0002 solved 1, and neither solved 4. The chance is 0.38: this difference can be chance.

The exact test of Fisher for two shares does not use the pairs: it gives 0.06 and 0.41. A
seed has one set of examples for all its trainings, so the trainings of a seed are not
apart from each other: neither test counts this.

**The first try: a cost for the cells together.** A pick neuron reads the kinds of each
cell, and its weight depends on the offset between two cells. So a larger model has more
weights of this kind. The hand-written tables of the two pick blocks (`trained.hand`) have
528 weights at 16 cells and 13,203 at 81 cells, each of the size 1. With one weight for
each offset, as in the method, they are 63 at 16 cells and 323 at 81. A training has
2,116 classes of weights at 16 cells and 10,546 at 81 (`inner._ties`): 1,984 and 10,304 of
them are in the pick blocks. A script that is not in the repository made these counts.
With one cost, the pick weights of the hand-written rule then cost about 5 times more at
81 cells: 323 against 63. This was the reason for the try. The other blocks of the chain
are not in this count, and no run measured the sum of the sizes of the weights of a
trained rule.

The try divides the cost by the number of the cells. With 0.016 for the cells together,
this is 0.001 at 16 cells and 0.000198 at 81. The runs at 81 cells have the cost 0.0002,
and not 0.016 / 81: no run has the divided cost itself, and no run tested that this
difference of 1% changes nothing. With 0.0002, 4 of 12 trainings solved the chain, and 7
of 12 with 0.0001. The runs do not show that the larger cost is worse at 81 cells, and
they do not show that it is as good. The try gives the small model its better cost, and
its runs give 81 cells no more solved trainings. A training at 81 cells takes longer than
one of the small model, so the chain keeps the cost that has more solved trainings there.

**The second try: a cost that grows while the training is right.** This try has no number
for a size. It changes the 40,000 steps with fractions of the first part of a training.
The cost is 0 until 5% of these steps. From then on, in each step, it grows by a 10,000th
of 0.001 if the mean error of the last steps is not above 0.0025, and it falls as fast if
this error is above 0.005. It stays as it is in a step in which a spare neuron is on its
way out: a neuron that leaves at once does not hold it. The largest cost is 0.001. The
next part of the training keeps the last cost, and the stages of the whole numbers have
no cost, as in each training of the method. The mean error is the one that the leaving of
the spare neurons reads. A spare neuron starts to leave only while it is not above 0.01,
until the step 34,000: there each neuron that is still spare leaves. The code of this try
is not in the module. `cost_tries.diff` has it with its tests, as the option `bear` of
`inner.learn`, with the option `split` of the first try.

- Small model, the 18 trainings of the seeds 0, 1 and 2
  (`logs/trial_guess_small_bear.log`): 8 solved the chain (4, 2 and 2). In each of them the
  cost was 0.001 at the end of the steps in which it can change (`level` is 1 in the log).
  In each of the 10 others it was 0 there: 9 stopped in the search, and 1 when the spare
  neurons had left. The log has no line for the steps between. The cost of 0.001 on its
  fixed plan solved these 8 trainings and 5 more.
- 81 cells, one training of the seed 0 (`logs/trial_guess_full_bear.log`). It was stopped
  by hand after the step 19,250, before the check of the search at the step 23,000: no
  training of this try ran to its end at 81 cells. The cost was 0 at each of the 77
  counts, one each 250 steps. It can change in each step, so the log does not say that it
  was 0 between two counts. The training had 2,774 wrong examples at the step 10,500, with
  a mean error of 0.0026, near the limit, and 362,285 at the step 10,750. From the step
  11,000 on, it had 311,488 to 332,063 at each of the 34 counts.

So this setting of the try was not better than the fixed plan in the small model. It
solved 8 of the 18 trainings, and the fixed plan with the same largest cost solved 13:
only the fixed plan solved 5 of the pairs, and only the try solved none (0.06 with the
sign test). Other limits than 0.0025 have no run. A reason that fits, and that no run
tested: the cost on its fixed plan also helps a training that is not yet right. At 81
cells, the one training was not right at a count of its 19,250 steps. It came near the
rule one time, and it had lost it at the next count, with a cost of 0 at both counts.

**How a training goes at each size.** Three logs have the number of the wrong examples
each 250 steps, for the first training of the seed 0 with the cost on its fixed plan. The
cost starts at the step 2,000 and has its whole size from the step 12,000 on. The weights
are fractions in these steps: an example is wrong if a neuron is more than 0.3 away from
its target. The counts are those of the examples of the training, at each 250th step: a
change between two counts is not in the log.

| Size | Cost | First count with no wrong example | The 41 counts while the cost grows | Log |
|---|---|---|---|---|
| 16 cells | 0.0001 | step 1,500 | 16 with a wrong example, at most 474,443 | 1 |
| 16 cells | 0.001 | step 1,500 | 35 with a wrong example, at most 63,719 | 2 |
| 81 cells | 0.0001 | step 20,750 | each one, 165,281 to 1,544,356 | 3 |

The logs are `logs/rate_guess_small_steps.log` (1), `logs/rate_guess_small_cost_1e-3_steps.log`
(2) and `logs/rate_guess_full_steps.log` (3). The three trainings solved the chain. In the
small model, both trainings have no wrong example at the counts of the steps 1,500, 1,750
and 2,000, before the cost starts, and they have wrong examples again while the cost
grows. The one with 0.0001 has none at each count from the step 12,250 on, and the one
with 0.001 at each count from the step 20,750 on. At 81 cells, the first count with fewer
than 1,000 wrong examples is the one of the step 16,000, with 969. This is after the cost
has its whole size. Its spare neurons leave from the step 15,912 to the step 19,509, and
each count after the step 21,000 has at most 61 wrong examples. These are three
trainings: no run counted how often a training of each size goes this way.

**What these runs do not say.** A division that comes near the two costs is easy to find
after these runs: 0.064 divided by the number of the candidates, 64 and 729, is 0.001 and
0.000088, and the cost of the chain at 81 cells is 0.0001. No run has 0.000088. What to
divide by is a free choice here, and the model has two sizes only: no third size can
test such a choice. It is also not known why a training at 81 cells is right so late, and
why the training of the second try lost the rule: no run has another step of the
optimizer with the options of the chain.

### Results

A seed here is a set of examples. A chain is solved if one of the trainings of the seed gives
whole numbers that are right in each example and that fit the places of the model. "Search"
is a training that stopped with fractions, "fade" is one that stopped when the spare neurons
had left, and "stage" is one that stopped after the rounding of a block: of `counters`, of
`option`, of `move`, or of the two blocks with a target, `can_move` and `enters`
("targets"). The trainings of a seed end with the first one that solves the chain: the last
one of a solved seed is not in the list.

| Chain | Size | Seed | Result | The trainings |
|---|---|---|---|---|
| `guess` | 16 cells | 0 | solved: 0 of 315,483 examples wrong | 1 |
| `guess` | 16 cells | 1 | solved: 0 of 315,601 examples wrong | 2: search 1 |
| `guess` | 16 cells | 2 | solved: 0 of 315,469 examples wrong | 5: fade 1, search 2, `counters` 1 |
| `guess` | 81 cells | 0 | solved: 0 of 965,874 examples wrong | 1 |
| `guess` | 81 cells | 1 | solved: 0 of 964,758 examples wrong | 1 |
| `guess` | 81 cells | 2 | solved: 0 of 965,122 examples wrong | 2: search 1 |
| `moves` | 3 by 4 | 0 | solved: 0 of 209,104 examples wrong | 3: stage of `move` 1, of `option` 1 |
| `moves` | 3 by 4 | 1 | solved: 0 of 208,973 examples wrong | 3: stage of `move` 2 |
| `moves` | 3 by 4 | 2 | solved: 0 of 208,941 examples wrong | 2: stage of the targets 1 |
| `moves` | 16 by 16 | 0 | solved: 0 of 354,792 examples wrong | 2: stage of `move` 1 |
| `moves` | 16 by 16 | 1 | solved: 0 of 353,930 examples wrong | 3: targets 1, search 1 |
| `moves` | 16 by 16 | 2 | solved: 0 of 354,465 examples wrong | 1 |

The examples of `guess` in the table are the examples of one state. A training of `guess`
also has as many examples of two states, and the states that the search for the sites made
(2,048 with 16 cells, 263,898 with 81 cells): the whole numbers of a solved seed are right
in each of them. A solved chain is also right in each of its test examples. For `guess`,
the test examples of one state come from a fifth as many searches as the examples: 193,101
test examples for 964,758 examples with the seed 1 at 81 cells. There are as many test
examples of two states. The
trainings of `moves` at 16 by 16 are trainings with 3 by 4 cells: their whole numbers then
have no wrong example of the 16 by 16 model. The lines come from
`logs/module_guess_small_loose.log`,
`logs/module_maze_small.log` and `logs/module_maze_full.log`, and those of `guess` at 81
cells from `logs/module_check_sudoku_loose_seed0.log` (and `seed1`, `seed2`).
The lines of `guess` are those of the chain with its changes
([The changes for `guess`](#the-changes-for-guess)). The runs of `moves` ran again with
the code of these changes: they gave the same trainings and the same counts as the logs.

`module_check.py` trains a chain, puts its weights into the model of the comparison, and runs
the model. Each other block has the weights of `trained.py`.

| Chain | Model | Seed | Problems | Result |
|---|---|---|---|---|
| `moves` | 16 by 16 | 0 | 2,000 mazes of each of 3 sets | the moves of the program: 6,000 |
| `moves` | 16 by 16 | 1 | 2,000 mazes of each of 3 sets | the moves of the program: 6,000 |
| `moves` | 16 by 16 | 2 | 2,000 mazes of each of 3 sets | the moves of the program: 6,000 |
| `moves` | 31 by 31 | 0 | 500 mazes of each of 4 sets | the moves of the program: 2,000 |
| `guess` | 81 cells | 0 | 191,600 puzzles of `train.csv` | solved: 191,600 (see below) |
| `guess` | 81 cells | 1 | 191,600 puzzles of `train.csv` | solved: 191,600 (see below) |
| `guess` | 81 cells | 2 | 191,600 puzzles of `train.csv` | solved: 191,600 (see below) |

The sets of the mazes are those of the comparison that fit the grid: 8 by 8 and 16 by 16
with random walls, 15 by 15 and 31 by 31 with corridors. The 31 by 31 model has 0 wrong
examples of 374,952 with the weights of a training with 3 by 4 cells. The puzzles are a
random sample of 5% of `train.csv`, the same one for each seed: the model solves each one,
and each run ends as the run of the model for Sudoku alone. The comparison reads the
guesses and the steps back of the first 2,000 puzzles only: they are those of the program
in each of them. It does not read the `branch` neurons in each round. In this model,
`can_branch` has the weights of `trained.py`: they read the `branch` neurons of the digits
1 to 8, and not the one of the digit 9, which fires in no example of one state. The part
that writes the digit of a guess reads each `branch` neuron. The lines come from
`logs/module_check_maze_16_seed0.log` (and `seed1`, `seed2`), `logs/module_check_maze_31.log`
and `logs/module_check_sudoku_loose_seed0.log` (and `seed1`, `seed2`).

What the runs show:

- The method solves `moves` with each of the 3 seeds, in the small model and at 16 by 16. A
  training with 12 cells gives the weights of a grid of each size that ran, and the model
  with them makes the moves of the program. With the first version of the method, no
  training of `moves` gave whole numbers that are right.
- The method solves `guess` with each of the 3 seeds, in the small model and at 81 cells:
  after 1, 2 and 5 trainings in the small model, and after 1, 1 and 2 at 81 cells. Before
  the changes, the seed 0 at 81 cells was not solved after 24 trainings.
- The model with the weights of each of the 3 seeds at 81 cells solves each of 191,600
  puzzles of `train.csv`, a random sample of 5%. Each run ends as the run of the model for
  Sudoku alone, and the model makes the guesses of the program in each of the 2,000 puzzles
  whose guesses the comparison reads. The script does not read `test.csv`.
- A part of the trainings of `guess` still fails: 15 of 36 trainings solve the chain in the
  small model, and 7 of 12 at 81 cells. Before the changes, 3 of 24 and 2 of 34 did. The
  chain still has up to 24 trainings for a seed.

What is not known:

- The table of the results below has 3 seeds for a chain and a size. Two counts have 6
  seeds: the trainings of `guess` in the small model, and the runs of `conflict` of SAT on
  the CPU. The shares of the trainings of `guess` that solve the chain come from 36
  trainings of the small model, and from 12 at 81 cells, with 3 seeds.
- No one setting of the cost of the size of a weight is known to be good for both sizes of
  `guess`. The small model does better with 0.001: 24 of 36 trainings solve the chain, and
  15 of 36 with 0.0001. At 81 cells, 0.001 solved none of 14 trainings, 0.0002 solved 4 of
  12, and 0.0001 solved 7 of 12. Two tries are in
  [Tries for one cost at both sizes](#tries-for-one-cost-at-both-sizes-of-guess). A cost
  divided by the number of the cells is 0.001 in the small model and 0.000198 at 81 cells:
  the runs with 0.0002 there solved fewer trainings than the cost of the chain, 4 against
  7 of 12, which can be chance. A cost that grows while the training is right solved 8 of
  18 trainings of the small model, where the fixed 0.001 solved 13, and it has no training
  at 81 cells that ran to its end. A cell has up to 4 candidates in the small model and up
  to 9 at 81 cells: a cost that reads the largest sum of the inputs of a neuron has no run.
- No run at 81 cells has the cost of the chain with the first weights of the method, or
  with its `eps`: it is not known if 81 cells need these two options.
- The four other chains of the model have runs of their own
  ([The four other chains](#the-four-other-chains)). With digits as the sites, the method
  did not solve `conflict` of Sudoku at 81 cells: it is not known why the search there
  ends with a neuron for a part of the cells, rows, columns and boxes only, and where 4
  of the 18 trainings of the small model lose the rule. The chain of the module has other
  sites now, the causes of a conflict, which the method finds with the teacher
  ([`conflict` of Sudoku](#conflict-of-sudoku)). It is not known if gradient descent can
  find these causes with no teacher, and if the search for them works for another chain:
  no other chain has a run with it. 10 of 24 trainings of `conflict` of SAT with 240
  clauses stop in the search, and none of the 10 has a detector there: a kind of neuron
  that fires for a conflict only
  ([`conflict` of SAT with 240 clauses](#conflict-of-sat-with-240-clauses)).
  It is not known why fewer trainings pass the check with 240 clauses than with 8 to
  120, and none of the 6 tested changes of one setting let each training pass. The
  option `fold` does not end each failure of this chain after the rounding of `sound`.
- The script of the module uses the method with the option `--shared` only
  ([One model with the method in each chain](#one-model-with-the-method-in-each-chain)).
  Without the option, the script, its saved weights and the notebook do not use the
  method. The whole model has 3 runs, each on the same sample of 5% of the problems.
- The examples of two states have a second state with random changes: it is not a state
  that a search gives. The comparison above reads the answers of the puzzles, and the
  guesses and the steps back of 2,000 of them: no run reads the `branch` neurons in each
  round of a search.
- In the model of the comparison, `can_branch` does not read the `branch` neuron of the
  digit 9. The part that writes the digit of a guess reads it (`decide` of `circuit.py`).
  In an example of one state, the target of this neuron is 0: only the examples of two
  states need it to fire.

### `guess` before the changes

Before the changes, the chain had the groups of the model from the start, and the first
weights, the cost and the `eps` of the method. Each spare kind was chosen at one step, when
the cost had its whole size, and the outputs of all of them fell to 0 until 85% of the
steps. Its results, in the form of the first table of the results:

| Size | Seed | Result | The trainings |
|---|---|---|---|
| 16 cells | 0 | solved: 0 of 315,483 examples wrong | 14: fade 10, search 3 |
| 16 cells | 1 | solved: 0 of 315,601 examples wrong | 1 |
| 16 cells | 2 | solved: 0 of 315,469 examples wrong | 9: fade 4, search 4 |
| 81 cells | 0 | not solved | 24: fade 16, search 8 |
| 81 cells | 1 | solved: 0 of 964,758 examples wrong | 6: fade 3, search 2 |
| 81 cells | 2 | solved: 0 of 965,122 examples wrong | 4: fade 1, search 2 |

The lines come from `logs/module_guess_small.log` and `logs/module_check_sudoku_seed0.log`
(and `seed1`, `seed2`). The model with the weights of the seed 1, and the one with those of
the seed 2, solved each of the 191,600 puzzles of `train.csv`, with the guesses of the
program in each of the 2,000 puzzles whose guesses the comparison reads. The seed 0 at 81
cells was not solved: none of its 24 trainings gave whole numbers that are right. 3 of the
24 trainings of the small model solved the chain, and 2 of 34 at 81 cells. At 81 cells, a
training took 4.1 minutes (seed 0), 6.8 minutes (seed 1) and 4.3 minutes (seed 2) on
average: the time of the run of the chain divided by the number of its trainings. Other
runs used the graphics card at the same time. An earlier version, with 8 trainings at most
and examples of one state, solved 1 of 3 seeds of the small model.

Why a training of `guess` failed then, from the weights of trainings with examples of one
state:

- With spare neurons to the end, the whole numbers that are right use 3 kinds of neurons in
  a cell, and the model has places for 2 (`pair` and `open`).
- The two pick neurons of a cell often have the work of each other. A pick neuron then reads
  kinds of neurons that leave. When they have left, it has no input above 0, and it does not
  come back. With examples of two states, 6 trainings of the small model that stopped at
  "fade" were wrong in 12% to 76% of their examples (they printed to the screen).
- Some trainings have counters that fit no small whole numbers together with the kinds, such
  as a counter of "one more than the candidates". The weights of the pick neurons are then
  thirds, and they round to 0.

Tries that did not help then, each with the small model of `guess`. The first six had examples
of one state only, and their trainings printed to the screen: they have no log.

- No spare pick neurons (the first version), with the new counters: 12 trainings, none with
  a fit.
- Spare neurons to the end: 5 trainings, 2 with whole numbers that are right, none with a
  fit.
- No spare kinds of neurons: 6 of 7 trainings stopped in the search.
- The neurons leave until 95% of the steps: one of the two trainings that solved the chain
  with 85% no longer solved it.
- A pick neuron that reads one kind of neuron only: 10 trainings, 1 solved.
- A unit of a neuron from the smallest whole numbers that give its outputs: the rounding of
  the kinds then worked in 3 of 4 trainings in which it had failed, and each of the 3 then
  failed at the pick neurons.
- With examples of two states, a training that goes on with up to 25% of wrong examples in
  place of 10%: 5 trainings, none solved. The 2 that then passed the search were wrong in
  more than 70% of the examples after the rounding of the counters.

### The four other chains

The runs above have two chains, `guess` and `moves`. The model has four more chains, and
this part has the runs of the method with them.

Three words of this part:

- A **site** is the place that the first part of this text calls a group: a place where
  the same work is done, with the same weights. The module has this word, and its "group"
  is a group of neurons of the model, as the candidates `cand`: such a group has neurons
  of each site.
- The **threshold weight** of a neuron is its weight for an input that is 1 in each state.
  The neuron adds it to the sum of its other inputs. A neuron with this weight alone has
  the same output in each state.
- A formula of **SAT** is a list of clauses. A clause is a list of literals, and a literal
  is a variable or its negation. The task is a value for each variable with which each
  clause has a true literal.

The four chains:

- `writes` of Sudoku. Its inner neurons are the hidden singles (`hidden`): a digit has one
  place in a row, a column or a box. Its neurons with a target count the causes that
  remove a candidate (`elim` and `trail`): a peer cell gets the digit, or the own cell
  gets another digit.
- `conflict` of Sudoku. Its inner neurons find a cell with no candidate (`empty_cell`) and
  a digit with no place in a row, a column or a box (`no_place`). Its neuron with a target
  says that there is no conflict (`sound`).
- `values` of SAT. Its inner neurons find the variables with no value (`free`). Its neurons
  with a target are the two literals of each variable with no value (`force`: a clause can
  force such a literal, and which clause does is another part of the model) and the first
  variable with no value, for the next guess (`pick`).
- `conflict` of SAT. Its inner neurons find a clause in which each literal is false
  (`empty`). Its neuron with a target says that there is no conflict (`sound`).

The method solves three of them with each of 3 seeds, in the small model and in the model
of the comparison: `writes`, and the two chains of SAT. They are chains of
`inner.SHARED_CHAINS` now. `conflict` of Sudoku came later, and it is in the list too.
With digits as its sites, no training solved it at 81 cells. Its sites are now the causes
of a conflict: the candidates of a cell, and those of a digit in a row, a column or a
box. The method finds them by asking the teacher, and then 18 of 18 trainings solve the
chain in the small model, and 12 of 12 at 81 cells
([`conflict` of Sudoku](#conflict-of-sudoku), which has the tries in the order of the
work).

What `writes` and the two chains of SAT have that `guess` and `moves` do not have.
`conflict` of Sudoku differs in both points: its sites come from the teacher, and its
weights from an inner neuron to `sound` stay from -1 to 1
([its part](#the-chain-of-the-module-the-search-finds-the-causes)).

- **The order of the neurons gives the sites** (`Chain.sites`). A site of `writes` is a
  digit. A group with a neuron for each candidate has the 9 digits of a cell side by side:
  its neuron `i` is the digit `i % 9` (4 digits and `i % 4` in the small model). A hidden
  single of a digit reads the candidates of this digit only, with the same weights for
  each digit. A `writes` neuron of a candidate also reads the neurons of the other digits
  of its cell. A site of `values` is a variable, and a site of `conflict` of SAT is a
  clause. These sites do not come from the examples, as the cells of `guess` do. They are
  given, as the grid of the maze is.
- **A weight from an inner neuron to a neuron with a target has no limit** (`excite` is
  False). In `guess` and `moves`, such a weight stays from 0 to 1. A `pick` neuron and a
  `sound` neuron need weights below 0. With the limit, a training of `writes` of the small
  model stopped after the rounding of `writes`: each output weight of an inner neuron
  above 0.05 was from 0.3 to 0.7 before, and 9 of 10 were from 0.52 to 0.58. This run
  printed to the screen.
- **A neuron with the same output in each state goes to the thresholds** (`fold`, for
  `conflict` of SAT). See [The option `fold`](#the-option-fold).
- **`conflict` of SAT trains with 8 clauses** (`Chain.small`, as `moves`). The rule of this
  chain does not depend on the number of clauses: the whole numbers of the small model go
  to the 240 clauses of the model of the comparison, and its examples check them.

#### Results of the three chains

The table has the form of the one above. "No fit" is a training with whole numbers that
are right in each example, with more inner neurons in use than the model has places. The
"stage" of `values` is the one of its two blocks with a target, `force` and `pick`.

| Chain | Size | Seed | Result | The trainings |
|---|---|---|---|---|
| `writes` | 16 cells | 0 | solved: 0 of 315,483 examples wrong | 1 |
| `writes` | 16 cells | 1 | solved: 0 of 315,601 examples wrong | 1 |
| `writes` | 16 cells | 2 | solved: 0 of 315,469 examples wrong | 1 |
| `writes` | 81 cells | 0 | solved: 0 of 965,874 examples wrong | 1 |
| `writes` | 81 cells | 1 | solved: 0 of 964,758 examples wrong | 1 |
| `writes` | 81 cells | 2 | solved: 0 of 965,122 examples wrong | 1 |
| `values` | 5 variables | 0 | solved: 0 of 319,935 examples wrong | 3: stage 1, no fit 1 |
| `values` | 5 variables | 1 | solved: 0 of 319,994 examples wrong | 1 |
| `values` | 5 variables | 2 | solved: 0 of 320,155 examples wrong | 3: stage 1, no fit 1 |
| `values` | 50 variables | 0 | solved: 0 of 967,814 examples wrong | 1 |
| `values` | 50 variables | 1 | solved: 0 of 967,339 examples wrong | 1 |
| `values` | 50 variables | 2 | solved: 0 of 967,517 examples wrong | 2: stage 1 |
| `conflict` of SAT | 8 clauses | 0 | solved: 0 of 319,935 examples wrong | 1 |
| `conflict` of SAT | 8 clauses | 1 | solved: 0 of 319,994 examples wrong | 1 |
| `conflict` of SAT | 8 clauses | 2 | solved: 0 of 320,155 examples wrong | 1 |
| `conflict` of SAT | 240 clauses | 0 | solved: 0 of 967,814 examples wrong | 1 |
| `conflict` of SAT | 240 clauses | 1 | solved: 0 of 967,339 examples wrong | 1 |
| `conflict` of SAT | 240 clauses | 2 | solved: 0 of 967,517 examples wrong | 1 |

A solved chain is also right in each of its test examples: 63,059 to 64,090 of them in
the small model, and 192,566 to 193,899 in the model of the comparison. The trainings of
`conflict` of SAT with 240 clauses are trainings with 8 clauses. The lines come from
`logs/module_writes_small.log`, `logs/module_values_small.log`,
`logs/module_sat_conflict_small.log`, `logs/module_check_writes_seed0.log` (and `seed1`,
`seed2`) and `logs/module_check_sat_seed0.log` (and `seed1`, `seed2`).

A training of `writes` at 81 cells takes about 30 minutes. Its count of wrong examples
does not fall step by step. In a training of the seed 0, it was 0 after 5,750 steps,
782,113 after 6,500 steps, 0 after 9,500 steps and 578,150 after 10,000 steps. From the
step 22,750 to the step 30,000, each count was from 2 to 389. It was 4,999 at the step
30,250, and 0 from the step 30,500 on, also after the rounding. These counts are in
`logs/trial_writes_full_seed0.log`: a run of a trial script, which is not in the
repository, with the examples and the settings of the chain. Its result is the one of
`logs/module_check_writes_seed0.log`.

`module_check.py` puts the weights of the trainings into the model of the comparison and
runs the model: 81 cells, 50 variables and 240 clauses. Each other block has the weights
of `trained.py`.

| Chains | Seed | Problems | Result |
|---|---|---|---|
| the two of SAT | 0 | 2,000 formulas of each of 5 sets | the program: 10,000 of 10,000 |
| the two of SAT | 1 | 2,000 formulas of each of 5 sets | the program: 10,000 of 10,000 |
| the two of SAT | 2 | 2,000 formulas of each of 5 sets | the program: 10,000 of 10,000 |
| `writes` | 0 | 191,600 puzzles of `train.csv` | solved: 191,600 |
| `writes` | 1 | 191,600 puzzles of `train.csv` | solved: 191,600 |
| `writes` | 2 | 191,600 puzzles of `train.csv` | solved: 191,600 |

The sets of the formulas are those of the comparison: 10, 20, 30 and 50 variables with 3
literals in a clause, and 12 variables with clauses of mixed lengths. 6,837 of the 10,000
formulas have a solution. "The program" in the table means: the model stops, its answer
is the one of the program, its values make each clause true if there is a solution, and
its guesses are those of the program. The puzzles are the sample of 5% of `train.csv` of
the table above. Each run of the model with the weights of `writes` ends as the run of
the model for Sudoku alone, and its guesses are those of the program in each of the 2,000
puzzles whose guesses the comparison reads. The script does not read `test.csv`.

#### With no shared weights

With `sites=one`, the chain is one site: no two weights are shared, and each other
setting is the one of the chain. The numbers are the trainings of the seeds 0, 1 and 2
until the chain is solved.

| Chain | Size | With the sites | With one site |
|---|---|---|---|
| `writes` | 16 cells | 1, 1, 1 | 1, 1, 1 |
| `values` | 5 variables | 3, 1, 3 | 7, 6, 2 |
| `conflict` of SAT | 8 clauses | 1, 1, 1 | 2, 1, 1 |
| `values` | 50 variables | 1, 1, 2 | 1, 1, 1 |
| `conflict` of SAT | 240 clauses | 1, 1, 1 | not solved after 8, 8, 8 |

With no shared weights, `conflict` of SAT is not solved with 240 clauses: each of the 24
trainings stopped in the search. This run trains with 240 clauses (`small=False`): with no
shared weights, a training with 8 clauses has no weights for the other clauses. With the
sites and a training with 240 clauses, the seeds needed 4, 2 and 1 trainings
([The option `fold`](#the-option-fold)).

`values` does not need the shared weights at 50 variables: 1 training with each seed. In
the small model, it needed fewer trainings with the sites for 2 of the 3 seeds. `writes`
is solved at the first try both ways in the small model, and it has no run with one site
at 81 cells.

The lines of one site come from `logs/module_writes_small_one.log`,
`logs/module_values_small_one.log`, `logs/module_sat_conflict_small_one.log`,
`logs/module_values_full_one.log` and `logs/module_sat_conflict_full_one.log`. With one
site and without `fold`, `conflict` of SAT with 8 clauses has the same numbers of
trainings: 2, 1 and 1 (`logs/module_sat_conflict_small_one_no_fold.log`).

#### The option `fold`

Without this option, 5 of the 8 trainings of `conflict` of SAT in the small model failed,
and the seed 2 was not solved with 240 clauses:

| `conflict` of SAT | Without `fold` | With `fold` |
|---|---|---|
| 8 clauses: the trainings of the seeds 0, 1, 2 | 2, 1, 5 | 1, 1, 1 |
| 8 clauses, on the CPU: the seeds 0 to 5 | no run | 1, 2, 2, 1, 1, 1 |
| 240 clauses, a training with 240 clauses | 4, 2, not solved after 8 | 4, 2, 1 |
| 240 clauses, a training with 8 clauses | no run | 1, 1, 1 |

Each of the 5 trainings of the small model that failed stopped after the rounding of
`sound`. One of them was looked at (the first one of the seed 2, with a script that
printed to the screen). What it printed, before the whole numbers: one `empty` neuron of
each clause had no input weight but its threshold weight of 0.36, so its output was 0.36
in each state. `sound` read each of these 8 neurons with the weight 0.347, and its own
threshold weight was 0. After the rounding of `sound`, 125,097 examples were wrong.

What follows from these numbers, and was not measured step by step: the 8 neurons together
were the threshold of `sound`, since 8 times 0.36 times 0.347 is 1. The stage of `empty`
gives a neuron its unit, which is its output: the threshold weight of such a neuron is
then 1, and its output weight an eighth. The stage of `sound` rounds an eighth to 0. The
runs with `fold` fit this: on the graphics card, each of the 3 seeds then needs 1 training.

The cost of the size of a weight can prefer this form. It counts a class of shared weights
one time. The threshold weight of 1 costs 1. The two shared weights of 0.36 and 0.347
cost 0.71. With n clauses and the output b of the neuron, the cost is b + 1 / (n b): it
is 2 / sqrt(n) at the least, which is 0.13 with 240 clauses.

With `fold`, when the input weights of an inner block are whole numbers, the output of
each such neuron goes to the threshold weights of the neurons that read it
(`inner._fold`). The neuron then has no weights. Nothing changes if a reader has no
threshold, or if the weights would not be shared weights any more.
The chains `guess` and `moves` do not have the option: their runs of the results are from
before it, and the later runs of `guess` have it off.
In the maze, no reader of a neuron with a threshold has a threshold itself, so the option
would change nothing there.

`fold` does not end each failure after the rounding of `sound`. The runs above are runs
on the graphics card. On the CPU the random numbers are others, and 2 of 8 trainings of 6
seeds stopped there (`logs/module_sat_conflict_small_cpu.log`: the first trainings of the
seeds 1 and 2). A script printed their weights to the screen. They had learned another
rule: each clause with a literal that is not false adds the same fraction to the sum of
`sound` (0.56 in one training, 0.12 in the other), and the sum is 1 with 8 such clauses.
Such a rule fits a model with 8 clauses only, and its weights are no whole numbers. One
of the two had a neuron with the same output in each state too: `fold` moved it, and the
fractions stayed. On the graphics card, each first training with `fold` solved the chain:
the 3 seeds of `logs/module_sat_conflict_small.log`, the 3 seeds of the checks, and the
seeds 3 to 5 in a trial run that printed to the screen.

A training with 240 clauses can stop in the search, with `fold` and without it: 4 of 7
trainings with `fold` did
([`conflict` of SAT with 240 clauses](#conflict-of-sat-with-240-clauses)).
A training with 8 clauses solved the
chain at the first try with each seed. The lines come from
`logs/module_sat_conflict_small_no_fold.log`,
`logs/module_check_sat_no_fold_seed0.log` (and `seed1`, `seed2`),
`logs/module_sat_conflict_small.log`, `logs/module_check_sat_direct_seed0.log` (and
`seed1`, `seed2`: with `fold` and a training with 240 clauses) and
`logs/module_check_sat_seed0.log` (and `seed1`, `seed2`).

#### `conflict` of SAT with 240 clauses

The chain of the module trains with 8 clauses, and its weights go to 240 clauses. A
training with the 240 clauses of the model of the comparison often stops in the search: at
step 6,000 of its 10,000 steps, more than 10% of the examples are wrong, and `inner.learn`
ends it (`give_up`). `sat_conflict_look.py` looks into such trainings. It runs each of the
8 trainings of a seed, with the stop or with none, and it prints the weights step by
step. Each count of trainings below is from a run with 24 trainings on the graphics card:
8 for each of the seeds 0, 1 and 2. Seven more logs have one training each. A run of 24
trainings with no stop has `give_up=0`, and each stage of its whole numbers has one step
(`short=1`): such a run says how the search goes, and not if the chain is solved.

**The chain.** A given neuron for each clause, `tight`, says how near the clause is to a
conflict: 0 if two or more of its literals are not false, or if the place has no clause;
1 if one literal is not false; 2 if each literal is false, which is a conflict. `sound` is
1 if no clause has a conflict, and 0 else. Between them is the inner block `empty`. A
training has 4 `empty` neurons for each clause, and the neurons with the same number in
each clause are a **kind**: they share their weights. A kind has 3 numbers: its weight for
`tight` (w), its threshold weight (a), and its weight in `sound` (v). With the threshold
weight of `sound` (b), a training has 13 numbers, with 8 clauses and with 240. The
hand-written rule is one kind with w = 1, a = -1 and v = -1, and b = 1: the kind fires for
a clause with a conflict only. Such a kind is a **detector** here, if it takes more than
0.5 from the sum of `sound` for each clause with a conflict. The script says that a kind
fires at a value of `tight` if its input there is above 0.001. A **silent** kind fires at
no value of `tight`: its output for a clause is 0, or below 0.001, so the error of the
examples reaches its weights little or not at all. An **always-on** kind fires at each
value.

**How many trainings stop.** With the stop, 14 of the 24 trainings solve the chain, and 10
stop in the search (`logs/sat_look_240_stop.log`). The first trainings of each seed are
the 7 trainings of the older runs above, and they end as they did there. With no stop,
the search of most of the 10 does not get right later (`logs/sat_look_240_steps.log`,
with a line each 250 steps): 9 of the 10 have more than 10% of the examples wrong in a
line of the last 1,000 steps. One is right from step 8,250 on (seed 0, training 1). This
training, and one that is right in each second line only (seed 1, training 0), ran as
whole trainings with no stop. They end with 188,277 and 187,637 wrong examples after the
whole numbers: the number of the examples with no conflict of their seed
(`logs/sat_look_240_late_seed0_training1.log`, `logs/sat_look_240_late_seed1_training0.log`).
The 8 others have no whole training with no stop: their runs end after the search.

**13 of the 14 trainings that pass have a detector.** In the log with a line each 250
steps, 13 of the 14 trainings that pass the check have a detector in a line up to step
6,000. The other one has its first detector at step 9,250 (seed 2, training 3). None of
the 10 trainings that fail has a detector in a line. At step 6,000, each kind of 6 of the
10 is silent or fires at `tight` 0. In the 4 others, a kind fires at `tight` 1 and 2, and
none fires at `tight` 2 only. With 8 clauses, a training can pass with no detector: 4 of
the 24 trainings have no detector in a line, and each of the 24 passes.

**7 of the 10 trainings that fail swing between two states at the check.** `inner.learn`
looks for the wrong examples each 250 steps (`check`). If it finds some, half of the
examples of a step come from them until the next look. In 7 of the 10 trainings that
fail, the lines from step 5,000 to step
6,000 swing: from each line to the next, the number of wrong examples with no conflict
goes up or down by more than half of all examples with no conflict. Seed 0, training 0 is
one of them. At the steps 5,500 and 6,000, each of its 188,277 examples with no conflict
is wrong, and none with a conflict. At the steps 5,250 and 5,750, 24,502 and 15,783
examples with no conflict are wrong, and 185,276 and 221,645 with a conflict. In the last
1,000 steps, 8 of the 10 swing. One does not swing in a line: each of its examples with
no conflict is wrong from step 100 to the end (seed 0, training 5). With no look
(`check=100000`), 17 of 24 trainings have at most 10% of the examples wrong at step
6,000, and 7 do not (`logs/sat_look_240_no_hard.log`): 4 of the 10 trainings pass then, 6
still fail, and 1 of the 14 others fails. A run with no look has other random draws from
its first look on, so this count does not say how much of the stops comes from the look.

**The number of clauses.** The same run with fewer clauses, with no stop. The 8 clauses
are those of the small model: it has 5 variables in the place of 50, and its training has
200,000 random states and 100,000 states with few causes, in the place of 300,000 and
600,000. The runs with 30, 60 and 120 clauses have the model of the comparison with fewer
clauses (`clauses=`). Each number of clauses has examples and first weights of its own.
A training is right
from a step if the line of this step and each later line have fewer than 10% of the
examples wrong: these logs have a line each 500 steps. With more lines, such a step can
be a later one, because a training that swings can be right in each second line: the log
with a line each 250 steps has 5, 14 and 16 trainings with 240 clauses that are right by
the steps 3,000, 6,000 and 10,000, and the log of the table has 6, 14 and 16. No log
says that a training is right in the steps between two lines. The columns: the mean
number of
clauses with `tight` 1 in an example with no conflict; the trainings that are right from
a step up to 3,000, which is before the cost; the trainings with at most 10% of the
examples wrong at step 6,000, the step of the check; and the trainings that are right
from a step up to 10,000.

| Clauses | `tight` 1 | Right by 3,000 | Pass at 6,000 | Right by 10,000 |
|---|---|---|---|---|
| 8 | 1.1 | 12 | 24 | 24 |
| 30 | 6.1 | 12 | 24 | 24 |
| 60 | 10.4 | 16 | 23 | 23 |
| 120 | 16.1 | 15 | 22 | 22 |
| 240 | 24.0 | 6 | 14 | 16 |

Two things are different with 240 clauses. Fewer trainings are right in the first 3,000
steps: 6, against 12 to 16. And of the trainings that are not, fewer pass the check: 8 of
18, against 12 of 12, 12 of 12, 7 of 8 and 7 of 9. The logs are
`logs/sat_look_8_clauses.log`, `logs/sat_look_30_clauses.log` (and `60`, `120`, `240`).

**The cost of the size of a weight.** The cost is 0 up to step 3,000. It grows from step
3,001 on, and it has its whole size at step 6,000. With 8 clauses, 12 trainings are right
before it starts, and each of the 12 others is right from a step between 3,500 and 4,500.
With no cost (`cost=0`), 2 of these 12 are right from the same steps, 3,500 and 4,000,
and the 10 others are not right at the end: their last line has 10% or more of the
examples wrong (`logs/sat_look_8_no_cost.log`). So the cost made the difference for 10 of
these 12 trainings with 8 clauses. With 240 clauses, it made the difference for 2 of 18:
of the 18 trainings that are not right before step 3,000, 8 pass the check with the cost,
and 6 of the same 8 with no cost (`logs/sat_look_240_no_cost.log`).

**Changes of one thing, with 240 clauses.** Each run has no stop, and a line each 500
steps. The columns have the trainings that are right from a step up to 3,000, up to 6,000
and up to 10,000:

| Change | By 3,000 | By 6,000 | By 10,000 | Log |
|---|---|---|---|---|
| None | 6 | 14 | 16 | `sat_look_240_clauses` |
| No cost (`cost=0`) | 6 | 12 | 13 | `sat_look_240_no_cost` |
| 10 times the cost (`cost=0.01`) | 6 | 14 | 15 | `sat_look_240_cost_10` |
| The cost grows from step 1,001 on (`late=0.1`) | 11 | 15 | 18 | `sat_look_240_cost_early` |
| A tenth of the rate (`rate=0.001`) | 1 | 8 | 11 | `sat_look_240_rate` |
| 8 kinds for each clause (`spare=8`) | 9 | 17 | 19 | `sat_look_240_spare_8` |
| No look for the wrong examples (`check=100000`) | 10 | 16 | 19 | `sat_look_240_no_hard` |

None of these 6 changes lets each training pass. At step 6,000 itself, 19 trainings with
8 kinds have at most 10% of the examples wrong, and 17 with no look: 2 and 1 of them have
more in a later line. With `late=0.1`, the cost has its whole size at step 2,000, and the
check is there: 5 of the 24 trainings pass it, so with the stop this setting would end 19
trainings. The same number of trainings that pass does not mean the same trainings: with
10 times the cost, 13 of the 14 are the same, one more passes (seed 0, training 5), and
one does not pass any more (seed 0, training 6). With 24 trainings from 3 sets of
examples, a difference of a few trainings can be chance. The largest difference in these
runs is between the numbers of clauses: 24 of 24 trainings pass the check with 8 clauses
and with 30, and 14 of 24 with 240.

**Three trainings, step by step.** Three trainings of seed 0 have a log with a line each
250 steps (`logs/sat_look_240_trace_training0.log`, and `training1`, `training6`). Two of
them have a log with a line each 10 steps for the 400 steps after the start of the cost
(`logs/sat_look_240_cost_start_training0.log`, and `training6`).

- **Training 6 passes.** It starts with one silent kind and three always-on kinds. In
  each line from step 100 to step 2,750, each example with no conflict is wrong: the mean
  of the sum of `sound` is 0.19 to 0.55 for these examples, and their target is 1. After
  step 3,000 the cost grows, and the weights of the silent kind run to 0: w from -0.09 to
  0.00 in 20 steps, and a from -0.93 to -0.04 in 60 steps. Its v is -0.003 at step 3,060,
  -0.140 at step 3,070 and -0.210 at step 3,080: the kind is silent in each of these
  lines. At step 3,750 the kind fires at `tight` 1 and 2 (w 0.19, a -0.19), and at step
  4,000 at `tight` 2 only (w 0.29, a -0.29, v -1.27). At step 4,250 it is a detector
  (w 0.37, a -0.38, v -1.82), and from this step on no example is wrong.
- **Training 0 stops.** It starts with the same four patterns, and its silent kind has
  larger weights (w -0.65, a -1.68). After step 3,000 they run to 0 too: w is 0.03 after
  60 steps, and a is -0.10 after 100 steps. In the line of step 3,090 the kind fires at
  each value of `tight` (w -0.01, a 0.02), and in the line of step 3,100 it is silent
  again. Then w is below 0 (-0.13 at step 3,140), and v stays near 0 (-0.02). The kind is
  silent in each later line, and from step 6,000 on its three weights print as 0.00. Each
  of the three other kinds fires at `tight` 0 at the end. The training swings from step
  5,000 on.
- **Training 1 stops, and it is right late.** It starts with two kinds that fire at
  `tight` 1 and 2. In both, w and a are nearly the same number with opposite signs (0.92
  and -0.92, 0.40 and -0.39 at step 5,000): each kind is at the edge between firing at
  `tight` 1 and not. The training swings from step 500 to step 8,250. The rate of the
  training goes down from step to step, to a tenth at the end, and the swing gets smaller.
  From step 8,500 on, no example is wrong. No kind is a detector at the end, and the
  whole training does not solve the chain (above).

A guess from these lines, which no run tests. The cost alone moves a weight to 0, and the
v of the silent kind of training 6 goes away from 0 after step 3,060. The error of the
examples can do this, and it reaches v only when the kind fires. So the kind may have
fired between two lines, when its weights were near 0, as the kind of training 0 did at
step 3,090. If this is so, the cost can help in this way: it brings the weights of a
silent kind near 0, where a small step lets the kind fire again. No line shows the kind
of training 6 while it fires, and the script does not print the state of the optimizer,
which also has a part in each step. Why the kind of training 6 became a detector and the
kind of training 0 did not is not known: in the lines after it, the kind of training 0
has a weight for `tight` below 0 and a threshold weight below 0, and such a kind fires
at no value.

What these runs do not show:

- Why fewer trainings pass the check with 240 clauses. One number that differs is in the
  table: an example with no conflict has 24 clauses with `tight` 1 in the mean, against
  1.1 with 8 clauses. Through a kind that fires at `tight` 1 and not at `tight` 0, these
  clauses then move the sum of `sound` of such an example about 21 times as far with the
  same weights: this is the ratio of the two means. No run tests if this is the reason.
- That the number of clauses alone makes the difference. The run with 8 clauses also has
  fewer variables and fewer examples, and each number of clauses has other examples and
  other first weights.
- A setting with which each training with 240 clauses passes: 6 changes of one setting
  were tried. The chain of the module keeps its training with 8 clauses.
- The changes with the stop and with the whole rounding: each run of a change has no stop
  and a rounding of one step for each stage. Only the run with no change has both forms.
- What the stop costs: 2 of the 10 trainings that stop ran as whole trainings with no
  stop, and the 8 others did not.
- More than 24 trainings for a count. A count has 3 sets of examples, one for each seed,
  and 8 trainings with each set.
- Other random numbers than those of the graphics card: on the CPU the trainings of a
  seed are others.

#### `conflict` of Sudoku

This chain is in the module now, with the sites of the last part below:
[the search finds the causes](#the-chain-of-the-module-the-search-finds-the-causes). The
parts before it have the tries that led there, in the order of the work. They start with
digits as the sites.

With one site for each neuron, as the tries of these parts have it, no one set of sites
fits the two inner blocks of this chain. A `no_place` neuron does the
same work for each digit: with digits as the sites, the neurons of a row, a column or a
box share their weights (4 neurons in the small model, 9 at 81 cells). An `empty_cell`
neuron reads each digit of its cell: it is not the neuron of one digit. With cells as the
sites, it is the other way round.

The tries here have digits as the sites, and `empty_cell` as a block with no sites
(`Chain.plain`): such a neuron has one weight for the candidates of a cell. They have
`fold`, a tenth of the cost (0.0001), 30,000 steps, a rate of 0.003 in place of 0.01, and
`again` 1,000: each 1,000 steps until the step 21,000, the inner neurons with almost no
output weight get new random weights. In the method, `again` is 0, which is off.

| Try | Size | Seed | Result | The trainings |
|---|---|---|---|---|
| digits and `plain` | 16 cells | 0 | solved: 0 of 315,483 examples wrong | 3: stage 2 |
| digits and `plain` | 16 cells | 1 | not solved | 8: stage 5, wrong 3 |
| digits and `plain` | 16 cells | 2 | not solved | 8: stage 3, wrong 5 |
| digits and `plain` | 81 cells | 0 | not solved | 8: stage 8 |
| digits and `plain`, no `fold` | 16 cells | 0 | solved: 0 of 315,483 examples wrong | 3: stage 2 |
| one site | 16 cells | 0 | not solved | 8: stage 4, wrong 4 |

"Wrong" is a training with whole numbers that are wrong in a part of the examples: in 779
to 1,812 of them with digits as the sites, of 315,469 or 315,601, and in 10,874 to 17,005
of 315,483 with one site. A "stage" with digits as the sites in the small model is the
one of `sound`. At 81 cells it is the one of `no_place` in 6 trainings, of `sound` in 1
and of `empty_cell` in 1. With one site, the two inner blocks learn as one block, and the
stage is the one of this block.

The two last lines have the seed 0 only. Without `fold`, this seed has the same result as
with it: for this seed, the option changes nothing. The run with one site had the 3 seeds:
it was stopped after the seed 0, which took 15 minutes, to give the graphics card to the
checks of `writes`. The lines come from
`logs/module_sudoku_conflict_small.log`, `logs/module_sudoku_conflict_full.log`,
`logs/module_sudoku_conflict_small_no_fold.log` and
`logs/module_sudoku_conflict_small_one.log`.

In the last training of the seed 2, 14 of the 16 `empty_cell` neurons are in use, and
1,491 of its 315,469 examples are wrong. The log does not say what each neuron finds.

The first reason that came to mind: each cell needs an `empty_cell` neuron of its own, and
each row, column and box a group of `no_place` neurons of its own. With these sites, the
neurons of two cells share no weight, and nor do those of two rows, columns or boxes. So
the training has to find each of them alone, and the chain has one neuron with a target
for all of them. In `conflict` of SAT, each clause has the same weights: a neuron that
finds one clause in which each literal is false finds each such clause. The next parts
have runs that look at this. In the two trainings of the small model that were looked
into, it is not what happens: the search ends with a neuron for each cell and unit, or
for each but one cell, and the rule is lost in the last stage of the whole numbers. At 81
cells, the search ends with such a neuron for a part of the cells and units only. This
fits the reason. The runs do not show that the missing sharing is the cause.

More settings ran for the seed 0 of the small model, with scripts that printed to the
screen. No training of them solved the chain: without `again`, with `again` and 8 neurons
for each place of the model in place of 4 (`spare`), and with `rest` 0.1 (with and
without `again`). With `rest` 0.1 and no `again`, each of 4 trainings gave whole numbers,
wrong in 2,356 to 6,351 examples. The weights of one of them were printed: 4 cells and
one of the 12 rows, columns and boxes had no neuron that finds them. The threshold weight
of `sound` was 1, and its other weights were -1.

##### Where the trainings of the small model stop

Three words of this part and of the next ones:

- A **unit** is a row, a column or a box.
- A **cause** of a conflict is a cell with no candidate, or a unit with no place for a
  digit. The small model has 16 cells, and 12 units with 4 digits each: 64 causes. A
  Sudoku with 81 cells has 27 units with 9 digits each: 324 causes.
- A **detector** is an inner neuron with the weights of a neuron that finds one cause.
  It reads the candidates of one cell alone, or those of one digit in one unit alone, with
  weights below 0. Its threshold weight is above 0, and its weight in `sound` is below 0.
  With weights of the right sizes, it fires if none of these candidates is there, and
  `sound` then does not fire.

`conflict_look.py` runs one training of the try above and prints what its inner neurons
find. The script has the causes of each example from the states of the training: the model
does not get them. It counts a neuron as a detector if its weights for the candidates of
the cause are below -0.2 and its other weights for candidates are not, its threshold
weight is above 0.2, and its weight in `sound` is below -0.3. This count reads the weights
only. It does not say that the neuron fires for this cause alone, or that its output is
enough to turn `sound` off: in `logs/conflict_look_small_seed1_both.log`, each cell and
unit has such a neuron at the end of the search, and 10,295 examples with one cause are
wrong there.

The first training of two seeds of the table above. Both failed:

| Training | End of the search | `empty_cell` | `no_place` | `sound` |
|---|---|---|---|---|
| seed 1 | 0 of 315,601 wrong, a detector for each cause | 867 | 0 | 1,760 |
| seed 0 | 60 of 315,483 wrong, a detector for 15 cells and each unit | 0 | 0 | 51,321 |

The three last columns have the examples that are wrong after the rounding of the stage
of a block. After a rounding, the weights that are not yet whole numbers learn on: the
867 examples are right again after the next stage. Until the last stage, `sound` is a
fraction, and an example is wrong if `sound` is more than 0.3 away from its target. After
the last stage, it is wrong if `sound` is not equal to its target.

In both, the search ends with few or no wrong examples, and no example is wrong after the
stage of `no_place`. The stage of `sound` is the last stage, and the rule is
lost in it. The logs have the weights at the start of this stage. The stage then pulls
the weights of `sound` to whole numbers for 5,000 steps and rounds them: the logs do not
have the weights right before the rounding. What they show:

- **An inner neuron gives more than 1 when it fires.** The stage of an inner block gives
  each neuron a unit of size, so that its input weights are whole numbers (`_scale_out`).
  Most neurons then have a threshold weight of 1 and a weight near -1 in `sound`. Some got
  a finer unit: a threshold weight of 2, 3 or 4, and a weight in `sound` that is smaller
  by about the same number. In the seed 1, at the start of the stage of `sound`, one
  `empty_cell` neuron had 4 and -0.35, and 4 `no_place` neurons had 3 and -0.35. The
  nearest whole number of -0.35 is 0. After the stage, 15 of the 16 `empty_cell` neurons
  and 44 of the 48 `no_place` neurons are in use, one cell and 4 units with a digit have
  no neuron that finds them, and each of the 1,760 wrong examples has a conflict. That
  the neurons that left are these 5 fits the numbers: the log does not say it.
- **The threshold weight of `sound` is a fraction.** In the seed 0 it was 0.28 at the
  start of its stage, and 5 inner neurons had a weight above 0.03 in `sound`, with a sum
  of 0.45. The nearest whole number of 0.28, and of each of these 5 weights, is 0. After
  the stage, each of the 51,321 examples with no conflict is wrong, and no example with a
  conflict is: a `sound` that never fires gives these numbers.

The weights that the last stage rounds have no stage after them: no weight is left that
still learns and could repair the rounding. The chains `guess` and `moves` do not have
this order. Their weights from an inner neuron to a neuron with a target have a limit
from 0 to 1 (`excite`), and these weights get their whole numbers before the last inner
blocks. `sound` needs weights below 0, so the try had no such limit.

The lines come from `logs/conflict_look_small_seed1.log` and
`logs/conflict_look_small_seed0.log`.

##### Two options: `inhibit` and `per_weight`

`inhibit` of `learn` makes the limit of `excite` from -1 to 1. After each step, a weight
of `sound` from an inner neuron is set back into this range. When neurons become one,
the sum of their weights can be outside it until the next step. These weights then get
their whole numbers before the inner blocks, and the inner blocks and the threshold
weight of `sound` still learn after that.

With `inhibit` alone, the first training of the seed 1 still fails: 1,526 examples are
wrong, and 2 cells have no neuron that finds them
(`logs/conflict_look_small_seed1_inhibit.log`). At the end of the search, each of 16
`empty_cell` neurons had a threshold weight near 0.5, and weights above 0 for candidates,
with a sum of 0.5 to 1.4. At the start of the last stage, 2 `empty_cell` neurons had a
threshold weight of 0: such a neuron never fires. A reason that fits, and that no run
tested: the small weights above 0 did a part of the work of the threshold, the rounding
took them away, and a threshold weight below a half became 0. The cost of the size of a
weight would make this form cheap. It counts a class of weights one time. A weight of
`empty_cell` for the candidates of a cell is a class of 4 weights, one for each digit,
and the threshold weight is a class of 1 weight.

`per_weight` of `learn` makes the cost count each weight of a class. With both options,
the same training solves the chain (`logs/conflict_look_small_seed1_both.log`).

`rate.py` counts the trainings that solve the chain: 6 trainings for each of 3 seeds, each
with other random weights at the start. The lines have the same 18 trainings.

| Options | Seed 0 | Seed 1 | Seed 2 | Of 18 |
|---|---|---|---|---|
| none (`excite=False fold=True`, as the tries above) | 1 | 0 | 0 | 1 |
| `per_weight` | 0 | 0 | 0 | 0 |
| `inhibit` | 4 | 1 | 1 | 6 |
| `inhibit` and `per_weight` | 4 | 4 | 6 | 14 |

The first line is the try of the table above. `per_weight` alone solves no training, and
`inhibit` alone solves 6. Both solve 14: each seed has a training that solves the chain,
and the first training of each seed does. 14 trainings are solved with both options and
not with none, and 1 the other way round: a sign test of these 15 gives 0.001.

The 4 trainings that fail with both options stop in the stage of an inner block. They are
not right without the stop either: `conflict_look.py` has no stop (`give_up` is 0), and it
ends them with 1,524 to 48,773 wrong examples. At the start of the first stage, the
threshold weight of `sound` was from -0.08 to 0.32 in the 4, and 3 to 31 inner neurons
had a weight above 0.03 in `sound`. At the start of the last stage, it was 2.16, 0.69,
0.38 and 2.21. The logs do not say where these trainings lose the rule.

The lines come from `logs/rate_conflict_small_before.log`,
`logs/rate_conflict_small_per_weight.log`, `logs/rate_conflict_small_inhibit.log` and
`logs/rate_conflict_small.log`, and the 4 trainings are in
`logs/conflict_look_small_seed0_training2_both.log`, and in the logs with `seed0_training5`,
`seed1_training4` and `seed1_training5` in their names.

##### 81 cells: the search does not find the detectors

At 81 cells, no training of the try solved the chain, with the two options or without
them. The runs have the seed 0, and its 965,874 examples.

| Options | Trainings | Solved | Where they stopped |
|---|---|---|---|
| none | 2 | 0 | the stage of `no_place`, with 99,834 and 120,291 examples wrong |
| `inhibit` and `per_weight` | 4 | 0 | the search, with 111,451 to 156,662 wrong |
| both, a cost of 0.00001 | 2 | 0 | the stages of `empty_cell` and of `sound` |
| both, a cost of 0.00001, `eps` 0.001 | 2 | 0 | the stage of `sound` |
| both, a rate of 0.001 | 2 | 0 | the search |
| both, a rate of 0.0003 | 2 | 0 | the search |

Here the search itself ends with many wrong examples. `conflict_look.py`, for the first
training:

| Run | Wrong at the end of the search | Detectors | Wrong with whole numbers |
|---|---|---|---|
| no options | 87,199 | 3 of 81 cells, 9 of 27 units | 114,996: each example with no conflict |
| both, a cost of 0.00001 | 78,629 | 9 cells, 11 units | 40,376 |
| the same with `eps` 0.001 and 120,000 steps | 87,771 | 19 cells, 5 units | 53,073 |
| 30,000 steps, at most one cause in an example | 72,520 of 155,108 | none | 40,112 |

In each of these runs, the search ends with a detector for a part of the causes only,
also with 4 times the steps. This fits the first reason above. In the run with 120,000
steps, the cost starts after a half of them (`late=0.5 ramp=0.2`). The last line has both
options, a
cost of 0.00001, `eps` 0.001, and the 155,108 examples with no cause or with one cause:
its 40,112 wrong examples are those with a conflict.

A reason that fits: 850,878 of the examples have a conflict, and only 40,112 of them
have one cause. That is 124 for each of the 324 causes on average: the examples of each
cause were not counted. An example with more causes can be right with a detector for one
of them. In the small model with the seed 1, 23,721 of 315,601 examples have one cause:
370 on average for each of 64 causes. The last line has the same 40,112 examples with one
cause, and no example with more: their share is 26% in place of 4%, and their number is
the same. The search then finds no detector. So a small share of such examples is not
the whole reason. A small number of them for each cause has no run.

The lines come from `logs/rate_conflict_full_before.log`, `logs/rate_conflict_full.log`,
`logs/rate_conflict_full_cost_1e-5.log`, `logs/rate_conflict_full_eps.log`,
`logs/rate_conflict_full_rate_1e-3.log` and `logs/rate_conflict_full_rate_3e-4.log`, and
from `logs/conflict_look_full_before.log`, `logs/conflict_look_full.log`,
`logs/conflict_look_full_long.log` and `logs/conflict_look_full_one_cause.log`.

##### A try with a cause as a site

`conflict_sites.py` is a try with other sites: each cause is a site, and each site has the
same weights.

- A cell is a site of `empty_cell`. A neuron of a cell reads the candidates of this cell
  only. Its weight for a digit is the same in each cell.
- A unit with a digit is a site of `no_place`. A neuron of it reads the candidates of this
  digit in the cells of the unit only. Its weight for the first cell of the unit is the
  same in each unit and for each digit, and so on for the other cells.
- The weight of `sound` for an inner neuron is the same in each site.

With 4 neurons for each place of the model, the training at 81 cells has 89 classes of
weights: 40 for each inner block and 9 for `sound`. The training does not have to find
which candidates are of one cause: the script says it. What it finds is the values of the
weights, and which of the 4 neurons of a site does the work.

The try has one more limit, `below`: a weight of an inner neuron for a candidate stays at
0 or below. A candidate can then only turn the neuron off. The script sets this limit
after each step: new random weights can be above 0 until the next step. The try has
`inhibit`, and not `per_weight`.

| Run at 81 cells | Trainings | Solved |
|---|---|---|
| a cause as a site, with `below` | 6: 2 for each of 3 seeds | 5 |
| the same without `below` | 2 | 0 |
| the same with `below` and `per_weight` | 2 | 0 |
| the sites of the try above (the digits), with `below` and `per_weight` | 2 | 0 |

Each of the 5 has 81 `empty_cell` neurons and 243 `no_place` neurons in use, as the model
has places, and whole numbers that are right in each example of its training. The one
that failed stopped in the search. Without `below`, one of the 2 trainings gave whole
numbers that are right in each example, with 243 `empty_cell` neurons in use: 3 for each
cell, where the model has a place for 1. With `per_weight`, a weight that 243 sites share
costs 243 times as much. With the digits as the sites and `below`, none of 2 trainings
solved the chain: both stopped in the stage of `sound`. The 4 trainings with these sites
and no `below`, in the part before this one, stopped in the search.

In the small model, 17 of 18 trainings solve the chain with this try: 6 for each of 3
seeds. The one that failed stopped in the search.

What the try is not (the next part has what came of it in the module):

- It is not in the module. When it ran, `inner.Sites` had one site for a neuron, and a
  candidate is in 4 sites here: its cell, and its row, its column and its box with its
  digit. The script puts a function of its own in the place of `inner._ties`, and it sets
  the limit `below` after each step of the optimizer.
- Its sites do not come from the examples: the script knows the rows, the columns and the
  boxes. The sites of `guess` come from the examples and the teacher, and those of the
  maze from the grid.
- No model has its weights: the script counts the trainings and keeps no tables.

The lines come from `logs/conflict_sites_full.log`,
`logs/conflict_sites_full_not_below.log`, `logs/conflict_sites_full_per_weight.log`,
`logs/conflict_sites_full_digits.log` and `logs/conflict_sites_small.log`.

##### The chain of the module: the search finds the causes

`conflict` of Sudoku is a chain of `inner.SHARED_CHAINS` now, with a cause as a site, as in
the try above. These things differ from the try:

- The module is not told the rows, the columns and the boxes. It finds the causes itself,
  with the teacher.
- The two inner blocks are one block with one pool of places, and a cell and a unit with a
  digit have the same weights. The try had two blocks, each with its own places, with
  weights for the cells and other weights for the units.
- States of the search join the examples: those of its last check, 320 in the small model
  and 3,240 at 81 cells. The try had the examples only.
- The limit `below` is there from the first weights on. The try set it after each step of
  the optimizer only.

No run has one of these changes alone: the counts of the try and those of the chain do not
say which of them makes the difference.

**The search for the causes** (`inner._cause_sites`, the sites "causes" of `Chain.sites`).
The teacher is the rule of the normal program: it gets a table of candidates, and it says
if this state has a conflict. The chain `guess` gets its sites with the same teacher. The
search knows the form of the rule, and not its parts: `sound` is 0 if each candidate of
some set is 0. Such a set is a cause.

1. The teacher must say "no conflict" for the state with each candidate, and "conflict"
   for the state with none.
2. A walk starts at a state with a conflict. It takes the candidates that are 0 there, one
   at a time in a random order, and makes each of them 1 if the teacher still says
   "conflict". The candidates that are 0 at the end are a cause: with one more of them,
   the conflict is gone.
3. 256 walks go at one time. They start at states with a conflict in which no cause that
   is known so far is 0: examples of the training, and 65,536 random states that the
   search makes, each with its own share of candidates. New walks start until no such
   state is left.
4. A check. The causes must give the target of each example and of each state that the
   teacher got: the random states, and the states of the walks. Then the teacher gets
   each cause alone, which must be a conflict, and each cause with one of its candidates
   at 1, which must be none. These last states join the examples of the training: 5 for
   a cause in the small model, and 10 at 81 cells.

| Size | Causes | States for the teacher | Time |
|---|---|---|---|
| 16 cells | 64: 16 cells, and 12 units with 4 digits | 81,936 to 82,740 | below 1 s |
| 81 cells | 324: 81 cells, and 27 units with 9 digits | 377,438 to 380,650 | 6 to 7 s |

The lines have 3 seeds each. For each seed, the causes are the candidates of each cell,
and those of each digit in each row, each column and each box: `conflict_causes.py` knows
the units for this comparison only. With the examples with no conflict only, the search
finds the same causes, for each seed and at both sizes: the random states then give each
of them
(`logs/conflict_causes_small.log`, `logs/conflict_causes_full.log`,
`logs/conflict_causes_small_calm.log`, `logs/conflict_causes_full_calm.log`).

**The sites.** A candidate is in 4 causes: its cell, and its row, its column and its box
with its digit. `inner.Sites` now has a table for such a group: the sites of each neuron,
and its kind in each of them. An inner neuron reads the candidates of its own cause only.
Its weight for the first candidate of its cause is the same in each cause, and so on for
the other candidates, in the order of the model. The two inner blocks have the same
sources and the same reader. So they learn as one block, `empty_cell+no_place`, as with
the method "build": the training has 4 inner neurons for each cause, and the model has a
place for 1. At 81 cells the training has 45 classes of weights: 40 for the inner block
(4 neurons of a cause, each with 9 candidates and a threshold) and 5 for `sound`. The
small model has 25.

**The limit `below`** is an option of `learn` now: a weight of an inner neuron for a
candidate stays at 0 or below. The first weights, and the new weights of an idle neuron,
start below 0, and the limit is set again after each step. In the try, new weights could
be above 0 until the next step. The other settings are those of the try: `inhibit`, a
cost of 0.0001, 30,000 steps, a rate of 0.003, and `again` 1,000.

**The trainings.**

| Run | Size | Trainings | Solved |
|---|---|---|---|
| the chain | 16 cells | 18: 6 for each of 3 seeds | 18 |
| the chain | 81 cells | 12: 4 for each of 3 seeds | 12 |
| the chain without `below` | 16 cells | 6: 2 for each of 3 seeds | 5 |
| the chain without `below` | 81 cells | 6: 2 for each of 3 seeds | 4 |

Each training that solved the chain has one inner neuron in use for each cause, 64 or
324, which is the number of the places of the model, and whole numbers that are right in
each example. Without `below`, the training of the small model that failed gave whole
numbers that are right in each example with 192 neurons in use: 3 for each cause. The
two at 81 cells stopped in a stage of the whole numbers. The 6 trainings with `below`
that have the same seeds and the same numbers solved the chain, at both sizes. With 6
trainings, this does not show that the chain needs the limit
(`logs/rate_conflict_causes_small.log`, `logs/rate_conflict_causes_full.log`,
`logs/rate_conflict_causes_small_not_below.log`,
`logs/rate_conflict_causes_full_not_below.log`).

`inner.train` ends with the first training that solves the chain. For each of 3 seeds, at
both sizes, this was the first training:

| Size | Examples | Test examples | Wrong | The hand-written tables |
|---|---|---|---|---|
| 16 cells | 315,469 to 315,601 | 63,059 to 63,109 | 0 | 3 of 3 |
| 81 cells | 964,758 to 965,874 | 192,566 to 193,355 | 0 | 3 of 3 |

The examples are those of the task: a training also has the 320 or 3,240 states of the
last check of the search, which the column does not count, and its whole numbers are
right in them too. The test examples are a second set, made in the same way with another
seed. The two sets are not apart, and a state can be in both: each search of a puzzle
starts with each candidate there.

The last column says in how many of the 3 trainings the tables are those of the
hand-written model with the inner neurons in other places (`same_as_hand` of
`module_run.py`). In the hand-written model, an inner neuron has a weight of -1 for each
candidate of its cause and a threshold weight of 1, and `sound` has a weight of -1 for each
inner neuron and a threshold weight of 1. So each of the 6 trainings gave the rule of the
hand-written model, weight for weight. A training at 81 cells took 93 to 101 seconds, with
the search for the causes (`logs/module_sudoku_conflict_causes_small.log`,
`logs/module_sudoku_conflict_causes_full.log`).

**The model with the weights.** `module_check.py` trains the chain for the model of the
comparison, puts its weights into the model, and runs it on 191,600 puzzles of
`data/train.csv`, a random sample of 5%. The other blocks have the weights of
`trained.py`. The script does not read `data/test.csv`.

| Seed | Solved | Same end as the model for Sudoku alone | Guesses of the program |
|---|---|---|---|
| 0 | 191,600 of 191,600 | 191,600 | 2,000 of 2,000 |
| 1 | 191,600 of 191,600 | 191,600 | 2,000 of 2,000 |
| 2 | 191,600 of 191,600 | 191,600 | 2,000 of 2,000 |

The third column counts the puzzles whose run ends as the run of the hand-written model
for Sudoku alone. The last column has the first 2,000 puzzles of the sample: the puzzles
in which the model makes the guesses of the normal program
(`logs/module_check_conflict_seed0.log`, and `seed1` and `seed2`).

**What this is, and what it is not.**

- The search gives a large part of the rule, and gradient descent does not. The search
  says which candidates belong together, and an inner neuron reads the candidates of its
  own cause only. So gradient descent does not find the rows, the columns and the boxes.
  The training finds the values of 45 classes of weights, and it ends with one of the 4
  neurons of a cause in use. Gradient descent, the stages of the whole numbers and the
  joining of neurons do this together: no run says which part of the training does what.
- The search does not prove that the target has the form of its rule. It has no sites if
  a state that the teacher got does not fit the causes. A state that the teacher did not
  get can still differ.
- The search needs the teacher: about 380,000 answers at 81 cells. The chain `guess` of
  the method needs it too. The method "build" solves this chain from the examples alone.
- The search is for one form of rule: one neuron with a target that is 0 if each given
  neuron of a set is 0. `conflict` of SAT has no run with it: its teacher is for Sudoku
  only (`inner.teacher`).
- The search does not prove that it has each cause. A cause that is 0 alone in no example
  and in no random state can stay unknown. The search then says that it failed if the
  causes do not fit the model: a given neuron in no cause, or inner groups with no whole
  number of neurons for each cause.
- The two inner blocks are one pool of places. A place of `empty_cell` can get the neuron
  of a row with a digit: after this training, the names of the two blocks say nothing
  about the neurons in them. The method "build" has the same pool.
- A training needs a whole number of neurons of each inner group for each cause. With 4
  neurons for each place of the model (`spare`), `empty_cell` has 1 for each cause and
  `no_place` has 3. With 2 or 3, the search says that the causes do not fit.
- Without the option `--shared` of the next part, the script of the module and its saved
  results still have the method "build" for this chain: `inner.CHAINS` did not change.

### One model with the method in each chain

In each comparison of a model above, the model had the weights of the method in one
chain, or in the two chains of SAT, and each other block had the weights of `trained.py`.
(A part of the runs above trained a chain and put no weights into a model.) In this run,
one model has the weights of the method in each of its six chains. The script of the
module does it, with the option `--shared`:

```bash
python -m bdh_sudoku.backtracking.inner --shared --train
```

The script trains the chains of `inner.SHARED_CHAINS` one after the other: `guess`,
`writes` and `conflict` of Sudoku, `moves` of the maze, and `values` and `conflict` of
SAT. Each chain has its own settings, those of the runs above. The script then puts the
weights into one model and compares this model with the three programs, as it does
without the option: on a random sample of 5% of the problems of the comparison. It does
not read `test.csv`. It writes three files to `results/inner/`: `shared_weights.npz`,
`shared_training.json` and `shared_summary.json`. Without `--train`, the script reads
the first two files and does the comparison only, on the CPU. It trains what these files
do not have: with no files, each chain. A chain that a training does not solve gives no
weights to the model: its blocks keep the weights of `trained.py`.

A run with the option and a run without it have files of their own. The script guards
them in two ways: a file that a run writes cannot have the name of one of the three files
of the other run in `results/inner/`, and a run does not read or replace a file with the
facts of the other kind of run. It knows no more than that. A weights file or a summary
with a name of your own does not say its run: keep such files of the two runs apart.

The model of the comparison has 81 cells, a maze of 16 by 16, 50 variables and 240
clauses. It has 9,119 rule neurons:

| Rule neurons | Number | Their weights, if each chain is solved |
|---|---|---|
| The inner neurons of the six chains, which have no targets | 5,335 | the method |
| The neurons with a target in the six chains | 2,852 | the method |
| The neurons in no chain | 932 | `trained.py` |

The 932 neurons in no chain are the 729 `naked` neurons of Sudoku, the 200 `writes`
neurons of SAT, `can_branch` of Sudoku, `can_branch` of SAT, and `arrived` of the maze.
`trained.py` learns each of them alone from its target, and the saved model of the script
has the same weights there. Each other part of the model is hand-written, as in that
model.

The comparison has a second model, for its mazes of 31 by 31. The chain of the maze
trains again for it, with the same 3 by 4 cells, and its weights go to 31 by 31: the
chain has 7,688 inner neurons there, and 1,923 neurons with a target.

#### Results of the whole model

The script ran 3 times, with the seeds 0, 1 and 2. A seed gives the examples of each
chain and the first weights of each training. With each seed, each of the six chains was
solved. The numbers of the table are the trainings of a chain until it is solved: a
chain has up to 8, and `guess` has up to 24.

| Seed | `guess` | `writes` | `conflict` | `moves` | `values` | `conflict` of SAT |
|---|---|---|---|---|---|---|
| 0 | 1 | 1 | 1 | 2 | 1 | 1 |
| 1 | 1 | 1 | 1 | 3 | 1 | 1 |
| 2 | 2 | 1 | 1 | 1 | 2 | 1 |

A solved chain is right in each of its examples, with whole numbers, and its inner
neurons fit the places of the model. The test examples are a second count, and they do
not decide if a chain is solved. In these runs, each chain is right in each of its test
examples too, and `guess` in each test example of two states.

5 trainings did not solve their chain, and the next training of the chain, with other
first weights, went on. 2 of them stopped in the search, where more than 10% of the
examples were wrong after 6,000 steps: one of `guess` (seed 2) and one of `moves` (seed
1). 3 stopped in a stage of the whole numbers: `moves` at `move`, the second of its two
inner blocks (seed 0), `moves` at `can_move` and `enters` (seed 1), and `values` at
`force` and `pick` (seed 2). The chain `moves` trains one time for each of its two
models, with the same result for both.

Each chain was solved, so each of the 8,187 neurons of the six chains has the weights of
its run. A model has 19 tables of these weights, one for each block of a chain. In 7 of
them, the method gave the table of `trained.py`, number for number, with each seed:
`pick_pair`, `branch` and `sound` of Sudoku, `free` and `force` of SAT, and `empty` and
`sound` of SAT, which are the whole chain `conflict` of SAT. The other 12 tables differ
from those of `trained.py`. 13 of the 19 tables are the same with each of the 3 seeds:
these 7, and `counters`, `kinds`, `empty_cell` and `no_place` of Sudoku, `can_move` of
the maze, and `pick` of SAT. The 3 models are not the same model: they have 270,733,
270,382 and 271,078 weights between their neurons, and the model of the script without
the option has 270,683.

With each seed, the comparison finds no difference in the sample between the model with
these weights and the programs. It does not compare the same things for each kind of
problem. The numbers of the table are the same with each seed:

| Problems of the sample | Number | Result |
|---|---|---|
| Puzzles of `train.csv` | 191,600 | solved: 191,600 |
| Puzzles whose guesses the comparison reads | 2,000 | the guesses of the program: 2,000 |
| Mazes of 3 sets, up to 16 by 16 | 11,000 | the moves of the program: 11,000 |
| Mazes of 31 by 31, with the second model | 100 | the moves of the program: 100 |
| Formulas of 5 sets | 13,100 | the answer and the guesses of the program: 13,100 |

Each run of a puzzle ends as the run of the hand-written model for Sudoku alone: the same
answer, the same numbers of guesses and of guesses taken back, and the same number of
rounds after the reading. This does not compare each guess with the program. The
comparison does that for the first 2,000 puzzles of the sample, and for each maze and
each formula. Each run of a maze or of a formula stops by itself. With each seed, each
count of this comparison is the count of the run without `--shared`, the largest numbers
of rounds too.

The sets of the mazes are those of the comparison: 5,000 mazes of 8 by 8 and 5,000 of 16
by 16 with random walls, 1,000 of 15 by 15 and 100 of 31 by 31 with corridors. The sets
of the formulas are 5,000 with 10 variables, 2,500 with 20, 500 with 30 and 100 with 50,
each with 3 literals in a clause, and 5,000 with 12 variables and clauses of mixed
lengths.

A run took 58 to 64 minutes: 47 to 49 minutes for the trainings on a graphics card, with
the making of their examples, and 11 to 15 minutes for the comparison on the CPU, which
did other work in a part of this time. The training of `writes` alone took 27 minutes.

The files of the seed 0 are those of `results/inner/`, and a test reads them
(`test_the_saved_run_of_the_method_shared`). The files of the seeds 1 and 2 are in
`logs/`: `whole_model_seed1_weights.npz`, `whole_model_seed1_training.json` and
`whole_model_seed1_summary.json`, and the same three for the seed 2. A second test reads
them (`test_the_saved_runs_of_the_method_shared_with_other_seeds`). The logs are
`logs/whole_model_seed0.log`, `whole_model_seed1.log` and `whole_model_seed2.log`. The
runs of the seeds 1 and 2 wrote their weights to a folder that is not in the repository:
the first line of their logs has that name, and the files in `logs/` are copies.

What these runs do not show:

- The comparison runs 5% of the problems. It says nothing of a problem that is not in the
  sample.
- There are 3 seeds. A chain of the method can need more trainings with another seed, or
  stay unsolved: 5 of the 23 trainings of these runs did not solve their chain, and 7 of
  12 trainings of `guess` solved the chain in the runs above.
- The 932 rule neurons in no chain and each hand-written part are as before. The method
  did not learn them.
- Two chains ask the teacher for more than their examples: `guess` and `conflict` of
  Sudoku. Two chains train with the sizes of the small model, and their weights go to
  the model of the comparison: `moves` and `conflict` of SAT.
- The script without the option, its saved weights and the notebook do not use the
  method: `inner.CHAINS` did not change.

## Files

- `tied_lib.py`: the examples and the groups of `guess`, the shared weights, the training.
  `train4` is the last version. The older functions are the tries before it.
- `grid5.py`: runs `guess` for some seeds and settings.
- `maze_lib.py`, `maze1.py`: the same for `moves`.
- `try1.py` to `try4.py`, `diag1.py`: older tries.
- `module_run.py`: runs the method "shared" of the module, for a chain of a task.
- `rate.py`: counts the trainings of a chain of Sudoku with the method that solve the
  chain: `guess`, `conflict`, or a try of `conflict`.
- `conflict_causes.py`: runs the search for the causes of a conflict of Sudoku, and
  compares them with the cells and the units.
- `conflict_look.py`: runs one training of the try of `conflict` of Sudoku, and prints
  which conflicts it misses and which neurons find them.
- `conflict_sites.py`: a try of `conflict` of Sudoku in which each cell, and each row,
  column and box with a digit, is a site. It counts the trainings as `rate.py` does.
- `cost_tries.diff`: the code of two tries for one cost of `guess` at both sizes, as changes
  of the module, of its tests and of `rate.py`. It is not in the module.
- `module_check.py`: trains one chain or more with the method, and compares the model that
  has their weights with the programs.
- `sat_conflict_look.py`: runs trainings of `conflict` of SAT with the clauses of the model
  as the sites, with the stop or with none, and prints the weights of each kind of neuron
  step by step.

## Run

In the dev container, from this folder, with `src` on the path:

```bash
PYTHONPATH=../../src python grid5.py 0,1,2,3 cost=1e-3,ramp=0.3,offset=1,show=1,train=4
```

```bash
PYTHONPATH=../../src python grid5.py full:0,1,2,3 cost=1e-3,ramp=0.3,offset=1,show=1,train=4
```

```bash
PYTHONPATH=../../src python maze1.py size=full seed=1 own=1 steps=30000
```

The method of the module, for the small model and for the model of the comparison:

```bash
PYTHONPATH=../../src python module_run.py sudoku seeds=0,1,2
```

```bash
PYTHONPATH=../../src python module_run.py maze seeds=0,1,2
```

```bash
PYTHONPATH=../../src python module_run.py maze size=full seeds=0,1,2
```

The share of the trainings of `guess` that solve the chain:

```bash
PYTHONPATH=../../src python rate.py seeds=0,1,2
```

```bash
PYTHONPATH=../../src python rate.py size=full seeds=0,1,2 trainings=2
```

More trainings, another cost, and the wrong examples of one training each 250 steps:

```bash
PYTHONPATH=../../src python rate.py seeds=3,4,5 chain.cost=1e-3
```

```bash
PYTHONPATH=../../src python rate.py size=full seeds=0,1,2 trainings=2 first=2 chain.cost=2e-4
```

```bash
PYTHONPATH=../../src python rate.py size=full seeds=0 trainings=1 show=1
```

The cost that grows while the training is right, with the code of the try:

```bash
git -C ../.. apply experiments/shared_weights/cost_tries.diff
```

```bash
PYTHONPATH=../../src python rate.py seeds=0,1,2 chain.cost=1e-3 split=False bear=0.0025
```

A model with the weights of the method, against the programs:

```bash
PYTHONPATH=../../src python module_check.py maze 16 16
```

```bash
PYTHONPATH=../../src python module_check.py maze 31 31 500
```

The last arguments of the check of Sudoku are the share of the puzzles and the seed:

```bash
PYTHONPATH=../../src python module_check.py sudoku 0.05 1
```

The other chains have a name. `sites=one` is a run with no shared weights:

```bash
PYTHONPATH=../../src python module_run.py sudoku chain=writes seeds=0,1,2
```

```bash
PYTHONPATH=../../src python module_run.py sat chain=values seeds=0,1,2
```

```bash
PYTHONPATH=../../src python module_run.py sat chain=conflict seeds=0,1,2
```

```bash
PYTHONPATH=../../src python module_run.py sat chain=values sites=one seeds=0,1,2
```

The models with their weights. The arguments of the check of SAT are the number of the
formulas of each set and the seed:

```bash
PYTHONPATH=../../src python module_check.py sat 2000 0 chains=values+conflict
```

```bash
PYTHONPATH=../../src python module_check.py sudoku 0.05 0 chains=writes
```

The chain `conflict` of Sudoku: the search for its causes, the count of its trainings,
the training of the module, and a model with its weights. `examples=calm` gives the search
the examples with no conflict only, and `below=False` is a training without the limit:

```bash
PYTHONPATH=../../src python conflict_causes.py size=full seeds=0,1,2
```

```bash
PYTHONPATH=../../src python rate.py chain=conflict size=full seeds=0,1,2 trainings=4
```

```bash
PYTHONPATH=../../src python module_run.py sudoku chain=conflict size=full seeds=0,1,2
```

```bash
PYTHONPATH=../../src python module_check.py sudoku 0.05 0 chains=conflict
```

The tries of `conflict` of Sudoku from before it was a chain of `inner.SHARED_CHAINS`.
`bare=1` takes the chain with no settings of the method, as it was then. The 10 logs of
`rate.py` of these tries (`rate_conflict_*` with no `causes` in the name) have commands
without it: such a command needs it now, or it gets the settings of the chain of the
module. `conflict_sites.py` adds it itself.

```bash
PYTHONPATH=../../src python module_run.py sudoku chain=conflict bare=1 sites=digits \
    plain=empty_cell excite=False fold=True rate=0.003 steps=30000 cost=1e-4 again=1000 \
    seeds=0,1,2
```

The share of the trainings of this try that solve the chain, with the two options. The
runs without them have `excite=False fold=True` in the place of the options:

```bash
PYTHONPATH=../../src python rate.py chain=conflict bare=1 chain.sites=digits \
    chain.plain=empty_cell chain.cost=1e-4 chain.steps=30000 rate=0.003 again=1000 \
    inhibit=True per_weight=True seeds=0,1,2
```

One training of the try, with what its inner neurons find. `training` is the number of the
training of the seed:

```bash
PYTHONPATH=../../src python conflict_look.py seed=1
```

```bash
PYTHONPATH=../../src python conflict_look.py seed=0 training=2 inhibit=True per_weight=True
```

```bash
PYTHONPATH=../../src python conflict_look.py size=full inhibit=True per_weight=True cost=1e-5
```

The try with a cause as a site. `below=False` is a run without the limit at 0:

```bash
PYTHONPATH=../../src python conflict_sites.py size=full seeds=0,1,2 trainings=2
```

```bash
PYTHONPATH=../../src python conflict_sites.py seeds=0,1,2
```

One model with the method in each chain, from the folder of the repository. The run
writes the files of `results/inner/`:

```bash
python -m bdh_sudoku.backtracking.inner --shared --train
```

The same with another seed, and with files of its own:

```bash
python -m bdh_sudoku.backtracking.inner --shared --train --seed 1 \
    --weights-file experiments/shared_weights/logs/whole_model_seed1_weights.npz \
    --training-file experiments/shared_weights/logs/whole_model_seed1_training.json \
    --summary-file experiments/shared_weights/logs/whole_model_seed1_summary.json
```

The trainings of `conflict` of SAT with 240 clauses: with the stop, with none, with 8
clauses, with one change, and one training with a line each 10 steps after the start of
the cost. Each log `logs/sat_look_*.log` has its command:

```bash
PYTHONPATH=../../src python sat_conflict_look.py seeds=0,1,2 trainings=8 quiet=1 every=500
```

```bash
PYTHONPATH=../../src python sat_conflict_look.py seeds=0,1,2 trainings=8 every=250 \
    give_up=0 short=1
```

```bash
PYTHONPATH=../../src python sat_conflict_look.py size=small seeds=0,1,2 trainings=8 \
    quiet=1 every=500 give_up=0 short=1
```

```bash
PYTHONPATH=../../src python sat_conflict_look.py seeds=0,1,2 trainings=8 quiet=1 \
    every=500 give_up=0 short=1 cost=0
```

```bash
PYTHONPATH=../../src python sat_conflict_look.py seeds=0 trainings=1 give_up=0 short=1 \
    every=1000 points=$(seq -s, 3000 10 3400) first=6
```

The first line of a log is its command if its name starts with `conflict_`,
`rate_conflict_`, `module_check_conflict_`, `module_sudoku_conflict_causes_`,
`whole_model_` or `sat_look_`. An older log starts with the settings of its run.
