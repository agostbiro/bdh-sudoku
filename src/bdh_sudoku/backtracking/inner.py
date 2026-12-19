"""Rule neurons that learn with no target of their own: the inner neurons.

In `trained.py` each rule neuron has a target in each example: the teacher names the role of
each neuron. Here a part of the rule neurons gets no target. The rule neurons of a task are in
two sets:

- A hand-written part of the model reads the output of the neuron: the search, the memory or
  the answer. Such a neuron keeps its target, because this part needs a fixed meaning. These
  are the neurons that write to the memory, the neurons that tell the search of a conflict, of
  a guess or of a move, and the naked singles of Sudoku, which the answer neurons read.
- Only learned neurons read the output of the neuron, and the neuron has the plain gate of
  its task. It is an **inner neuron**. It has no target and no role: the training must find a
  use for it. The `force` neurons of SAT are no inner neurons: each of them has its own gate
  to the memory, so two of them cannot swap their places. They keep their target.

A **chain** is a set of blocks that learn together: one or more blocks of inner neurons, and
the blocks with a target that read them. No example has a number for an inner neuron: a
training has the targets of these blocks only. An example is a state, as in `trained.py`.
`CHAINS` has the chains of each task, and `obstacles` checks in a model that the neurons of an
inner block can be inner. A chain can also have no inner block: it is then a block with a
target that reads given groups only, and each of its neurons has a target in each example
(`ANSWER_NAKED`).

A chain has one of four methods (`Chain.method`):

- Gradient descent (`learn`). The error of a target goes back to the inner neurons through
  the weights between them (backpropagation).
- `build`. It makes one inner neuron after the other, each from an example that is still
  wrong. It uses no gradient.
- `derive`. It finds the groups of neurons with a target that one inner neuron can serve,
  and it gives each group its inner neurons. It asks the teacher for the targets of states
  that it makes itself.
- "shared". Gradient descent in which each place of the same work has the same weights: each
  cell, each digit or each cause of a conflict of the Sudoku, each cell of the maze, each
  variable or each clause of SAT. No chain of `CHAINS` has this method: `SHARED_CHAINS` has
  its chains, and the script trains them with `--shared`. `ANSWER_CHAINS` has them too,
  with another source of the examples of the chains of Sudoku (`--answers`).

The examples of a task are the states of the searches of made-up problems, the random states
of `trained.py`, and states with few causes (`sudoku_few`, `sat_few`). In most random states,
many causes decide a target at the same time. A state with few causes has fewer of them: more
often one neuron alone decides a target there, and the examples then tell the causes apart.
The method `derive` makes more such states itself (`_alone`).

A chain of Sudoku can have another source of its examples (`Chain.source`): puzzles and
their answers (`answer_states`, `answers.py`). The teacher then makes no state and no target
of the training.
A search reads the answers and returns the **causes** of a conflict: the sets of candidates
of which each answer has exactly one. For Sudoku these are the candidates of a cell, and
those of a digit in a row, a column or a box. The causes give the targets of the two rule
chains of Sudoku, `writes` and `conflict`, and they are the sites of `conflict`. The states
are random states made from the puzzles and their answers, and random states with few
candidates, which need no puzzle: no state comes from a search. A chain of this source has
no training if an answer of other puzzles does not fit a cause: the answers were then too
few. The teacher checks the result of a training, and it does not choose (`train`). The
states of this check are not all new to the chain: a part of them are its own states again
(`train` says which).

The chain `guess` of Sudoku has this source too. No answer says which cell a guess is for.
A count does (`answers.guess_costs`): a plain search with the causes as its rules and with
random guesses runs for some of the puzzles, and the **cost** of a first guess in a state
of such a search is the number of the guesses of a search that starts there with this
guess. The count says in which of two classes of cells a first guess costs less: a cell
with 2 candidates, or a cell with more. The target of the chain is the smallest candidate
of the first cell of this class (`answers.guess_roles`). At 81 cells the class is the cell
with 2 candidates, and the target is then the rule of the teacher: no part of the training
reads that rule. The sites of the chain are the cells, which the order of the neurons
gives. Its lesson has the states of the rule chains, and states with one cell alone and
with two cells alone (`_alone_cells`): the method makes such states for the sites of a
chain, and here no teacher gives their targets. A cell of such a state has a number of
candidates, and which digits they are is random. The target comes from the count, as each
other target. The teacher's training of the chain also has random states that are made by
hand for the choice of the cell of a guess. The lesson has none of them: at 81 cells the
chain was solved without them, and a control with them solved it too (`GUESS_CHOICE`).
`ANSWER_CHAINS` has these chains, and the script trains them with `--answers`.

The block `naked` of Sudoku is in none of these chains: it reads the candidates only, and
the answer neurons read it. The causes give its target too: the candidate is single in the
cause of its cell (`answers.cause_roles`). `ANSWER_NAKED` is the chain of this block alone,
with the states of the lesson of the rule chains. It has one site: no two weights are
shared, and a neuron can read each candidate of the grid. `COST_CHAINS` has it, with the
two rule chains and with the guess of a model with the net of `relayed.py`: each learned
weight of the Sudoku of such a model then comes from puzzles and their answers.

The chains of SAT can have this source too (`ANSWER_FORMULAS`, `sat_answers.py`): made-up
formulas with an answer each (`_formula_lesson`). The same search reads the answers, and
its causes are the two literals of each variable. A clause of a formula is no cause of
this form, but for a clause with a variable and its opposite: an answer has one true
literal or more in a clause, and not exactly one. The search reads answers and no formula,
so it finds no clause: the clauses are in the formula, and the hand-written attention of
the model reads them, as with the teacher.

- `conflict` learns what an answer is. Its states are made from the formulas, in two
  kinds: a state with the answer of its formula inside is sound, and a state with a value
  for each variable is sound if the values are an answer. No rule of a search says which
  clause a state lacks. The chain has `small`, as with the teacher: the lesson of the
  small sizes is made in the same way.
- `values` gets its targets from the causes: a variable has no value if each literal of its
  cause is alive, and the guess is for the first such cause.
- `writes` and `can_branch` are the two other blocks of SAT that learn. They are chains
  with no inner block here, as `naked` of Sudoku, and the causes give their targets too.

`COST_CHAINS` has these four chains: no learned weight of the SAT of a model then comes
from a training with the teacher.

The chains of the maze can have this source too (`ANSWER_MAZE`, `maze_answers.py`):
made-up mazes with a way out each (`_maze_lesson`). An answer of a maze is a way, and the
search for the causes does not read it: a way is cells in an order, and not a set with one
true member of each cause. What the ways give is the **links**: the pairs of two cells of
which the second follows the first in a way. With ways enough these are the pairs of two
neighbors of the grid, which the teacher finds from the rows and the columns.

- `moves` gets its targets from what the steps of the ways into a cell have in common
  (`maze_moves`, `maze_answers.common`): the search was in one of some cells, which is
  the links, and the cell was free. The search enters the first cell that a step can
  enter. No sum of the lesson says that such a cell is free or a neighbor: a count over
  the steps finds both. A way gives no order of the neighbors of a cell, so "first" is
  in the order of the cells, which the order of the neurons gives: up, left, right,
  down. The hand-written model and the teacher have the order up, right, down, left. A
  model with these weights thus makes another search than the hand-written model. The
  chain has `small`, as with the teacher: the lesson of the small sizes is made in the
  same way. Its sites are the cells, with the rows and the columns that the links of a
  lesson give (the sites "links", `_link_sites`): the rows and the columns of the model
  give no position, and two checks read them.
- `arrived` is the other block of the maze that learns: a chain with no inner block.

`COST_CHAINS` has these two chains: no learned weight of the maze of a model then comes
from a training with the teacher. The teacher of the check of such a chain has the order
of the cells (`states_of` with `maze.CELL_ORDER`).

What stays chosen by hand: which blocks are inner, the groups that a block can read
(`trained.BLOCKS`), the method of a chain, and the number of places for inner neurons in the
model: the sizes of the groups of the hand-written model. A training can find a rule that
needs fewer neurons. With the source "answers", the form of a cause is chosen by hand too,
and so are the sums that make the targets of `writes` and of `naked` from the causes
(`answers.cause_roles`): the numbers of the candidates say there which cause is a cell.
For SAT, the sums that make the targets of `values`, `writes` and `can_branch` from the
causes are written by hand too (`sat_answers.cause_roles`), and so are the two kinds of
states of `conflict`.

The training of a chain with gradient descent (`learn`):

1. Start. Each inner block has `spare` times as many neurons as the model has places for it,
   and random weights.
2. Grow. Gradient descent (Adam) on the squared error of the targets, with a cost for the size
   of each weight. The cost makes the weights of a neuron 0 if the examples do not need the
   neuron. In each example, each inner neuron rests with a small probability: its output is
   0 there. A set of neurons that is right only together is then often wrong. An inner neuron
   with no output weight gets no signal. Thus, from time to time, each such neuron gets new
   random weights. The spare neurons and the resting neurons are settings from tries: no
   saved run compares them with other settings.
3. Calm. Some steps in which no neuron rests.
4. Harden. The model needs whole numbers. relu(a * u) * v is relu(u) * (a * v) for a positive
   a. Thus the input weights of an inner neuron can be divided by a positive number with no
   change of a sum: the unit of the neuron (`_units`). The unit makes the largest input weight
   1, 2, 3 or 4: the smallest of them with which each weight of the neuron is near a whole
   number (`_unit`). A neuron that cannot fire and a neuron with no output weight lose each
   weight. Then some steps pull each weight to the nearest whole number. Then each weight is
   rounded, and the inner neurons with the same input weights become one neuron (`_settle`).
5. Repair. If the whole numbers get an example wrong, the inner neurons that had a weight far
   from a whole number before the rounding get new random weights, and the steps 2 to 4 run
   again. This is a cycle.
6. The inner neurons in use go to the places of the model (`_narrow`). With more of them than
   places, the training of the chain failed.

The training of a chain with the method `build` (see the function for each step):

1. Each weight starts at 0. Each neuron with a target gets a threshold, and weights from the
   given groups, from the examples in which its target is above 0.
2. An example that is still wrong is the seed of a new inner neuron. The neuron fires in the
   seed, and its output weights take the error of the seed away.
3. The neuron gets conditions on its sources until it makes no right example wrong. Then it
   loses each condition that the examples do not need. A condition is a weight of 1 or -1.
4. This goes on until no example is wrong. Then each neuron leaves that the examples do not
   need.

The method is for a chain with one layer of inner neurons that have a threshold. The two
chains `conflict` have this form: a state has a conflict if one cause or more are there, and
an inner neuron is the detector of one cause. In the experiment with a small model (`small`),
gradient descent solves the chain of SAT and does not solve the chain of Sudoku. A likely
reason: a detector of a rare cause does not fire in most examples and gets no signal there,
and the cost of the size of its weights is larger than the error of the few examples that
need it.

The training of a chain with the method `derive` (see the function for each step):

1. Each neuron with a target gets conditions: the inputs that are 1, or 0, in each example
   in which the neuron has its target. The teacher checks each condition in small examples
   that the method makes.
2. Two neurons with conditions against each other are in one group: the same input must be 1
   for one and 0 for the other. The target of a group is the sum of the targets of its
   neurons. In the chain `guess`, a group is the neurons of one cell.
3. The method makes states with one group alone and with two groups alone, and the teacher
   gives their targets: they say which of two groups comes first.
4. The counters and the kinds get no weights of their own for each neuron. The method tries
   a small set of settings, the same for each group: a counter is a function of the number of
   inputs of its group that are 1, and a kind reads the two counters of its group.
5. For a setting, the neurons of the pick blocks learn the targets of the groups with
   gradient descent, one block after the other, each neuron alone (`_fit`). The first
   setting with which no target is left is the result.
6. A neuron with a target reads the pick neurons of its group, and it gets a weight for each
   of its conditions.

The method is for the form of the chain `guess` of Sudoku: four inner blocks in three
layers, and one block with a target. The counters read the candidates, the kinds read the
counters, and the two pick blocks read the kinds, side by side. Its rule is "the first cell
of the best kind": a cell with 2 candidates before a cell with more. Gradient descent on the
whole chain does not solve it in the experiment with a small model: it ends with no inner
neuron in use. The method takes the chain apart. The targets of the groups are targets for
the pick neurons that come from the targets of `branch`, and each fit is then for one neuron
alone.

The target of a `branch` neuron is the guess that the rule proposes for the candidates of a
state. The teacher gives it in each state: also in a state with a conflict, or with a
candidate to remove, in which the search does not take the guess. The method needs this: a
state with one cell alone has a conflict.

The training of a chain with the method "shared" (`learn` with `sites`, and `train`):

1. A **site** is a place where the same work is done (`Chain.sites`, `sites_of`). For the
   chain `guess` of Sudoku the sites come from the examples and from the teacher, with the
   steps 1 to 3 of `derive`: a site is a cell. For the chain `conflict` of Sudoku they
   come from the examples and from the teacher too, with another search (`_cause_sites`):
   a site is a cause of a conflict, and a candidate is in 4 of them. With the source
   "answers", the causes that the answers give are these sites, and the teacher gets no
   question (`_answer_sites`). The sites of each other chain are given. For
   the maze a site is a cell of the grid. For the chain `writes` of Sudoku a site is a
   digit, for the chain `values` of SAT a variable, and for the chain `conflict` of SAT a
   clause: the order of the neurons of the model gives these sites (`COUNTED`). With the
   source "answers", two of these come from the answers of a lesson and are not given:
   the rows and the columns of the cells of the maze, from the links of the ways
   (`_link_sites`), and the variables of SAT, as the causes of the answers
   (`_formula_sites`).
2. Each site has the same weights. A weight has a class: the kinds of its two neurons, and the
   offset between their sites. Each weight of a class has the same value (`_ties`). A block
   of `Chain.wide` reads the neurons of other sites, and each other block reads the neurons
   of its own site only. A block of `Chain.alike` has one weight for the given neurons of a
   site: a counter of Sudoku counts the candidates of its cell.
3. Gradient descent on the whole chain at one time, as in `learn`. The gradient of a weight is
   the mean of the gradients of its class. The options are those of `SHARED`, and a chain
   can have its own (`Chain.options`). The cost of the size of a weight starts late: with
   the cost from the first step, the inner neurons lose their weights before they have a
   use. In the chains `guess` and `moves`, a weight from an inner neuron to a neuron with
   a target stays from 0 to 1: this gives the last inner neurons their size. In the chain
   `conflict` of Sudoku it stays from -1 to 1 (`inhibit` in `Chain.options`): `sound` needs
   weights below 0. The three other
   chains have no such limit (`excite` False in `Chain.options`): a `pick` neuron and a
   `sound` neuron of SAT need weights below 0, and with the limit, the output weights of
   the inner neurons of `writes` stayed near a half in a training. The size of an inner
   neuron then comes from its outputs (`_scale_out`).
4. A chain can have more parts in these steps. With `Chain.rest`, each inner neuron rests
   in a share of the examples: the training then makes copies of a neuron, and not neurons
   that do one work in parts with fractions. With `Chain.fade`, the training starts with
   spare neurons, and they leave before the whole numbers: one kind of neuron after the
   other, while the training is right, until each pool has as many kinds of neurons as the
   model has places in a site (`fade` of `learn`). With `Chain.loose`, some blocks read
   the same groups in the training, and their neurons are one pool: a neuron gets its
   group of the model when the spare neurons have left, and not before the training.
5. The whole numbers come for one block after the other, in the order of the rounds. The
   blocks that are not yet whole numbers go on with the training (`stages` of `learn`). The
   unit of a neuron comes from its outputs (`_scale_out`). Neurons that do one work in parts
   become one neuron (`_join_parts`). Each such choice is one for a kind of neuron, and not
   for a neuron: a cell at the border of a grid has fewer weights.
6. A training with too many wrong examples stops. The next one starts with other random
   weights, on the same examples: up to `tries` trainings (`train`).
7. A chain with `Chain.small` trains with the sizes of a smaller model. The value of a class
   does not depend on the number of sites, if no block reads further than the small model is
   wide (`Chain.reach`). So the whole numbers of the small model go to the sizes of the
   model (`widen`), and the examples of the model check them. The chain of the maze trains
   with 3 by 4 cells.
8. A chain with `Chain.late` also trains with examples of two states (`two_states`). In the
   model, the block `branch` of `guess` reads the candidates 3 rounds after the counters.
   While the search is not at rest, these candidates are newer than those of the pick
   neurons, and the model needs the rule there too. An example of two states has both, and
   the rule of the program for both as its target.

The method uses more than the examples, as `derive` does: the teacher answers the states of
the search for sites, and these states join the examples (of the search for the causes of
`conflict` of Sudoku, only the states of its last check join them: the states with one
cause alone). It learns each weight of each block: it has no settings for the counters and
the kinds. A chain with the source "answers" has no question to the teacher: its sites are
given, or they are the causes of the answers.

A chain is **solved** if its inner neurons in use fit into the places of the model, and its
whole numbers give each training example exactly. The weights of a solved chain have the form
of the weights of `trained.py`: a table for each block. `wire` puts them into the model. The
blocks of a chain that is not solved, and the blocks that are in no chain, keep the weights of
`trained.py`: `inner_model` builds the model from the two stores.

Two inner blocks with the same sources and the same readers learn as one block: `empty_cell`
and `no_place` of Sudoku. A learned neuron can then have a place in each of them (`Layout`).

Limits of the methods:

- The method `derive` is for one form of chain, and a person made it for the chain `guess` of
  Sudoku. It uses more than the examples: it asks the teacher for the targets of states that
  it makes. And it does not learn the weights of the counters and of the kinds one by one.
  It tries settings in which each group has the same weights, and in which a counter reads
  each input of its group with the same weight. This is an assumption about the rule.
- Without `--shared` and without `--answers`, the script solves the chain `moves` of the
  maze in the small model only. For the model of the comparison, it trains this chain
  with `--all-chains` only: the saved run of this kind has no weights for it. The method
  "shared" solves it for that model (`experiments/shared_weights/README.md`): the script
  uses this method with `--shared` and with `--answers` only.
- An inner neuron whose largest input weight is more than `MOST` units has no whole numbers
  after `_units`.
- Examples of one state do not show what a block must do between two states of the search.
  The method "shared" has examples of two states for one block only: `branch` of Sudoku
  (`TWO_STATES`). With examples of one state, it gave weights for `guess` that are right in
  each example, and the model with them did not solve puzzles.
- The chain `conflict` of Sudoku of the method "shared" gets a large part of its rule
  from the search for its sites, and not from gradient descent. A site is a cause of a
  conflict: the candidates of a cell, or those of a digit in a row, a column or a box.
  The search finds these sets with the teacher (`_cause_sites`). With the source
  "answers", another search finds them in the answers of puzzles (`answers.causes`), and
  the teacher gets no question. In both cases an inner neuron
  reads the candidates of its own cause only. So the training does not find which
  candidates belong together. It finds the values of the weights, at 81 cells those of
  45 classes, and it ends with one neuron in use for each site: gradient descent, the
  stages of the whole numbers and the joining of neurons do this together. The weights for
  the candidates stay at 0 or below (`below` of `learn`): the form of the rule that the
  search checked says that a candidate makes no conflict. The search is for one form of
  rule: one neuron with a target that is 0 if each given neuron of a set is 0. It does
  not prove that it has each cause. The two inner blocks are one pool: a place of
  `empty_cell` can get the neuron of a row with a digit, so the names of the two blocks
  say nothing about the neurons that this training puts there.
  Before the causes were the sites, the tries had digits as the sites and `empty_cell` as
  a block with no sites (`Chain.plain`): 1 of 18 trainings of the small model solved the
  chain, and 14 of 18 with the options `inhibit` and `per_weight` of `learn`. At 81 cells
  no training did, with the options or without them: in the trainings that were looked
  into, the search ended with a neuron for a part of the cells and of the rows, columns
  and boxes only (`experiments/shared_weights/README.md` has the runs).
  With the teacher, the sites of the chains `writes`, `values` and `conflict` of SAT, and
  of `moves`, do not come from the examples: the order of the neurons of the model, or the
  grid, is given. With the source "answers", those of `values` and `writes` of SAT and of
  `moves` come from the answers of a lesson (`ANSWER_FORMULAS`, `ANSWER_MAZE`).
- The source "answers" is for the chains of Sudoku and of SAT. The search for the causes
  is told the form of a cause: a set of candidates of which each answer has exactly one.
  It is not told what a row or a box is, and it is no search for rules of any form: an
  answer of SAT has one or more true literals in a clause, and not exactly one. So for
  SAT the search finds the two literals of each variable only, the clauses come from the
  formula, and the chain `conflict` of SAT learns from what an answer is. The sums
  that make the targets of `writes` from the causes are the rule of the teacher, written
  again with the causes in the place of the rows, the columns and the boxes. The layout
  of each chain is as hand-made as with the teacher: the blocks, what they read, the sites
  of `writes` and of `guess`, and the limits of the weights. The search does not prove
  that a cause holds for an answer that it did not get, and the check with the teacher is
  a check on examples.
- The cost of a search gives one thing of the target of the chain `guess`: which of two
  classes of cells comes first. The two classes, the order of the cells in a class and the
  smallest digit are chosen by hand: they are those of the search of the program. So at 81
  cells the target is the rule of the teacher again, and the search of the model does not
  get shorter. A measurement with a plain search has rules that take back about half as
  many guesses (part 7 of `experiments/answer_targets/README.md`): they read more than
  the candidates of one cell, and the blocks of this chain cannot learn them. At 16 cells
  a puzzle with one answer needs no guess. The count is then that of puzzles with few
  clues, most of which have more than one answer, and it gives the other order of the
  classes: a cell with more than 2 candidates first. No training of the small model solved
  the chain with this order, and with the other order by hand each of 6 seeds was solved
  within 3 trainings (part 8 of that README). The blocks of the chain are those of the
  hand-written rule, with two counters and two kinds for a cell. The training keeps the
  weight of a counter for the candidates of its cell at 0 or above (`Chain.alike`). A
  count for one form of the kinds, with whole numbers up to 12, finds two such counters
  for a cell with 2 candidates first, and none for the other order: it finds them with a
  counter whose weight is below 0 (`settings` of
  `experiments/answer_targets/classes.py`). The count is no proof, and no run tests if
  this is why the trainings stop. So the cost chooses between two orders, and in these
  runs the method gave whole numbers for one of them.
- The method "shared" does not solve the chain `guess` of Sudoku in each run: a part of
  its trainings fails, and most of these stop in the search, or when the spare neurons
  have left.
  `experiments/shared_weights/README.md` has the counts of the runs. The order of the sites
  must be the order of the work: the rule of `guess` is "the first cell", and a weight of a
  pick neuron depends on the offset between two cells. The sites of Sudoku have the order
  of the neurons in the model. The grid of the maze does not come from the examples.

The method "cost" is for the chain `guess` of a model whose Sudoku has the net of
`relayed.py` (`shared.build` with a form, `COST_GUESS`, `COST_CHAINS`). Such a model has
the neurons of the net before a training, with the weights of the rule with no weight: its
guess is the first candidate that is open. The training (`train` has its steps) finds the
causes in the answers of its puzzles, learns a rule by gradient descent with a measured
cost as the target (`costed.learned_rule`), and makes a table of weights for each block of
the net (`relayed.tables`). The tables go into the model as those of each other chain do
(`wire`). What differs from the method "shared":

- The target comes from a measured cost, and is no output of a neuron. The cost is the
  number of the guesses of a plain search that starts with a candidate. The target of the
  fit is its logarithm, and the loss counts only how the candidates of one state differ
  (`costed.targets_of`, `costed.loss_of`): the fit learns which candidate of a state
  costs less, and not the number itself. It comes near its target and does not meet it.
  A solved chain then says only that the tables are the learned rule in each state of a
  check. How good the rule is, the guesses that a search takes back say.
- Each neuron of the net has its place: hand-written neurons of the guess read the blocks
  `level` and `pick`, and the weights of a block are the same at each candidate, for each
  kind of cause that the graph of the causes gives. No neuron is spare, and no two swap
  their places.
- The descent has floats. The whole numbers come from a scale after it (`costed.whole`).
  A table has few weights that are not 0, and is kept as these weights (`graph.Sparse`).
- The numbers of the neurons of the net (`NET_FORM`) and the numbers of `costed.NUMBERS`
  are chosen by hand, as is the form of the net. The module does not find them.

The script of this module does not train this chain: `experiments/guess_inside` has its
runs.

Run the module as a script to train chains and to compare the model with the three normal
programs. The comparison is the one of `shared.py`, on a random sample of its problems: the
share `SAMPLE` of the puzzles, and of each set of mazes and of formulas (`shared.sample`):

    python -m bdh_sudoku.backtracking.inner

With `--sample 1`, the comparison runs each problem. This takes about 2.5 hours.

The script trains the chains of `SCRIPT`: the chains that the training solves for the model of
the comparison. `--all-chains` trains each chain of `CHAINS`. The script needs the weights file
of `trained.py` (`results/trained/weights.npz`). The training uses the GPU if there is one. The
script writes the weights of the solved chains to `results/inner/weights.npz`, the facts of
each training to `results/inner/training.json` and the counts of the comparison to
`results/inner/summary.json`. If the file with the facts has the chains of a model, the script
does not train them again. The numbers and the chains of the run must then be those of the
file: the script refuses a run with other ones, and it refuses a weights file that has no
file with the facts. `--train` trains each chain again: the new files get `.new` at the end
of their names until the comparison ends. Then they take the places of the old files, one
after the other.

With `--shared`, the script trains each chain of `SHARED_CHAINS` in the place of the chains
of `SCRIPT`: each chain of each task then has the method "shared", the chain of the maze
too. `--all-chains` changes nothing in this run. A chain that a training solves gives its
weights to the model. The blocks of a chain that is not solved, and the blocks of no
chain, keep the weights of `trained.py`. The run has its own files:
`results/inner/shared_weights.npz`, `results/inner/shared_training.json` and
`results/inner/shared_summary.json`. As without the option, the script trains the chains
that the file with the facts does not have: with no files, it trains each chain.

    python -m bdh_sudoku.backtracking.inner --shared

With `--answers`, the script trains each chain of `ANSWER_CHAINS`: the chains of
`--shared`, with puzzles and their answers as the source of the three chains of Sudoku.
The numbers of the run are those of the other runs: `--searches` is then also the number
of the puzzles, and `--random` and `--few` are the numbers of the states of these chains:
one of the two must be 1 or more. The chain `guess` has its states of cells alone too.
For 81 cells the puzzles are
puzzles of the first half of `data/train.csv`, so `--searches` is 1,915,997 at most, and
those of the test of a chain are puzzles of the second half. Only the `--random` states are
made from puzzles: the `--few` states are random candidates, and they are the states with
few candidates of the teacher again. The comparison draws its sample from the whole file:
some puzzles of the training are in it.
The run has its own files: `results/inner/answers_weights.npz`,
`results/inner/answers_training.json` and `results/inner/answers_summary.json`. It is a
run of its own: the script refuses `--answers` with `--shared`.

    python -m bdh_sudoku.backtracking.inner --answers

The three kinds of run have files of their own, and the script guards them in two ways. A
file that a run writes cannot have the name of one of the three files of another kind of
run in `results/inner/`. And facts name the method and the source of each chain: a run
does not read a file with the facts of another kind of run, and it does not replace such
a file, also not with `.new` or `.part` at the end of the name. This is all that the
script knows. A
weights file or a summary with a name of your own, facts with no chain, and a file that
cannot be read do not say their run: the script replaces them where a run of their own
kind would. With names of your own, keep the files of the kinds of run apart.

With `--small`, the script does an experiment and no comparison. It trains each chain of
`CHAINS` for a small model, one time with each seed of `SMALL_SEEDS` (`small`). It trains each
chain of the methods `build` and `derive` a second time, with gradient descent on the same
examples. This is no comparison with equal means: `derive` also gets the answers of the
teacher to the states that it makes, and gradient descent does not. It writes the facts to
`results/inner/small.json`, and the weights of the solved chains of the first seed to
`results/inner/small.npz`. The experiment has no run with `--shared` or with `--answers`.
"""

import dataclasses
import hashlib
import itertools
import json
import math
import time

import numpy as np

from bdh_sudoku.backtracking import answers, costed, graph, maze, maze_answers, relayed
from bdh_sudoku.backtracking import sat_answers, shared, trained
from bdh_sudoku.paths import REPO_DIR

WEIGHTS_FILE = "results/inner/weights.npz"
TRAINING_FILE = "results/inner/training.json"
SUMMARY_FILE = "results/inner/summary.json"
SMALL_FILE = "results/inner/small.json"
SMALL_WEIGHTS_FILE = "results/inner/small.npz"
# The files of a run of the script with `--shared`: each chain has the method "shared".
SHARED_WEIGHTS_FILE = "results/inner/shared_weights.npz"
SHARED_TRAINING_FILE = "results/inner/shared_training.json"
SHARED_SUMMARY_FILE = "results/inner/shared_summary.json"
# The files of a run of the script with `--answers`: each chain has the method "shared", and
# the chains of Sudoku have the source "answers" (`ANSWER_CHAINS`).
ANSWERS_WEIGHTS_FILE = "results/inner/answers_weights.npz"
ANSWERS_TRAINING_FILE = "results/inner/answers_training.json"
ANSWERS_SUMMARY_FILE = "results/inner/answers_summary.json"

# The numbers of the training of the script: the made-up problems, the random states and the
# states with few causes of a task, the factor of the spare neurons, and the seed. See
# `train`.
TRAINING = {"searches": 2000, "random": 300_000, "few": 600_000, "spare": 4, "seed": 0}

# The share of the problems of the comparison that the script runs: a random sample. The
# comparison of each problem takes about 2.5 hours.
SAMPLE = 0.05

# The chains that the script trains for the models of the comparison: the training solves
# them at this size. `--all-chains` trains each chain.
SCRIPT = {"sudoku": ("writes", "conflict", "guess"), "maze": (), "sat": ("values", "conflict")}

# The experiment with a small model (`small`): the sizes of the model, the numbers of a
# training, and the seeds.
SMALL_SIZES = shared.Sizes(2, 3, 4, 5, 8)
SMALL_TRAINING = {"searches": 2000, "random": 200_000, "few": 100_000, "spare": 4}
SMALL_SEEDS = (0, 1, 2)

# The cost of the size of a weight is small. A weight below this number counts as 0 in the
# training with fractions.
SMALL = 0.05
# An example whose sum is farther than this from its target is a mistake of the training with
# fractions. A half of each batch comes from the mistakes.
FAR = 0.3
# The method `derive`: the weight of an example with a target of 0 in the fit of a pick block
# that is not the last one (`_fit`), and the largest weight of a kind in a setting
# (`_settings`).
QUIET = 20.0
KIND_MOST = 2


# The methods of the training of a chain (see `Chain`).
METHODS = ("descent", "build", "derive", "shared", "cost")
# Where the examples of the training of a chain come from (see `Chain.source`).
SOURCES = ("teacher", "answers")
# The roles of Sudoku that the answers of puzzles give (`answer_states`). A chain with the
# source "answers" reads only these groups, and only these are its targets.
ANSWER_ROLES = ("cand", "recall", "decide", "naked", "causes", "sound")
# The roles of the guess of Sudoku that the cost of a search gives (`answers.guess_costs`,
# `answers.guess_roles`): the cell of the guess, and the guess. A chain with the source
# "answers" can learn `branch`. `pick` is for the examples of two states (`ANSWER_TWO`).
GUESS_ROLES = ("pick", "branch")
# The roles of SAT that formulas and their answers give (`_formula_roles`): the state, and
# the targets. A chain of SAT with the source "answers" reads only these groups, and only
# these are its targets. `sound` comes from what an answer is (`sat_answers.states`), and
# only the states that are made from formulas have it. Each other target comes from the
# causes of the answers (`sat_answers.cause_roles`).
SAT_ANSWER_ROLES = ("alive", "tight", "force", "decide", "undecide")
SAT_ANSWER_ROLES += ("force_input", "pick", "can_branch", "falsify", "sound")
# The roles of the maze that mazes and their ways give (`_maze_roles`): the state, and the
# targets. A chain of the maze with the source "answers" reads only these groups, and only
# these are its targets. The targets come from what the steps of the ways have in common
# (`maze_answers.move_roles`).
MAZE_ANSWER_ROLES = ("here", "free", "arrive", "can_move", "arrived", "enters")
# The states for the choice of the cell of a guess (`answers.choice_states`) of a lesson with
# the roles of the guess, as a share of the number of its random states. These states are
# made by hand for the rule of a guess, and the half of the random states of the teacher
# are such states (`trained.sudoku_random`). The lesson has none: at 81 cells the chain
# `guess` was solved without them. A control with them (0.5) solved it too, some trainings
# sooner for each of its 2 seeds, which are too few to say that these states help (part 8
# of `experiments/answer_targets/README.md`). The number is here for that control.
GUESS_CHOICE = 0.0
# The largest number of pairs of a state and a cause for which `_answer_roles` makes the
# roles at a time: a table of 128 MiB of numbers of 4 bytes.
ANSWER_PAIRS = 2**25

# The options of `learn` for the method "shared": no cost of the size of a weight in the first
# 30% of the steps, weights from 0 to 1 from an inner neuron to a neuron with a target, smaller
# first weights, no resting neurons, the unit of a neuron from its outputs, no new weights for
# idle neurons in the part "grow", whole numbers for one block after the other, and no repair
# cycle: a training that is wrong in more than 10% of the examples stops, and the next one of
# up to 8 trainings starts with other random weights (`tries` is for `train`, each other
# option is for `learn`). The spare neurons stay to the end. A chain can have its own numbers
# for `rest`, `fade` and `tries`, and its own options of `learn` (`Chain`). They come from
# tries (`experiments/shared_weights`).
SHARED = {"late": 0.3, "excite": True, "init": 1.0, "rest": 0.0, "units": "outputs"}
SHARED |= {"again": 0, "stages": True, "cycles": 0, "give_up": 0.1, "tries": 8, "fade": 0.0}


@dataclasses.dataclass(frozen=True)
class Chain:
    """Blocks of a task that learn together. The names are those of `trained.BLOCKS`.

    `method` is the method of the training of the chain: "descent" is gradient descent
    (`learn`), "build" makes one inner neuron after the other from the wrong examples
    (`build`), "derive" finds groups of neurons with a target and gives each group its
    inner neurons (`derive`), and "shared" is gradient descent in which each site has the
    same weights (`learn` with `sites`). `cost` and `steps` are for "descent" and "shared":
    the cost of the size of a weight and the number of steps of the part "grow" of the
    training of the chain in the script.

    `wide` and `reach` are for "shared". A block of `wide` reads the neurons of other sites
    too: a weight then depends on the offset between the two sites. `reach` is the largest
    such offset, in each dimension of the positions of the sites: None is no limit. Each
    other block reads the neurons of its own site only. An inner block of `tight` has no
    spare neurons: the training uses only as many of its neurons in a site as the model has
    places for them. A block of `alike` has one weight for the given neurons of a site: its
    neuron does not see which of them fires, it counts them. This weight is not below 0: the
    output of the neuron does not fall with their number. `rest` is the share of the
    examples in which an inner neuron rests in the part "grow", and `fade` is the share of
    the steps of this part at which the spare neurons have left (see `learn`): None is the
    number of the method. `small` has the sizes of a smaller model: the chain then trains
    with these sizes, and the weights of each class go to the sizes of the model (`widen`).
    None is a training with the sizes of the model. A block of `late` reads the given groups
    some rounds after the first block of the chain: the chain then also trains with examples
    of two states (`two_states`). `tries` is the largest number of trainings of the chain:
    None is the number of the method.

    `inner` can be empty, for the method "shared": the chain is then its blocks with a
    target, which read given groups only. No neuron of it is inner, `spare` has no use, and
    the training is the gradient descent of the method with its whole numbers. The weights
    of such a chain start at 0 in each training (`_start`): a next training of the chain
    has other random batches of the same examples, and no other first weights.

    The inner blocks of `loose` read the same groups in the training: each group that one
    of them reads in the model. Blocks that then have the same wires learn as one block,
    and the groups that they read are one pool (`Layout`). So the training chooses which of
    its neurons does the work of which group of the model. Each kind of neuron gets its
    group when the spare neurons have left, and the weights that the model does not have
    leave then (`fade` of `learn`): such a chain needs `fade`, and it cannot have `small`.
    `options` has more options of `learn` for the chain, as pairs of a name and a value:
    they come after those of the method.

    `sites` says where the sites of the chain come from, for "shared" (`sites_of`). "found":
    from the examples and from the teacher. "causes": from the examples and from the
    teacher too, for a chain with one neuron with a target: a site is a set of given
    neurons, and the target is 0 if each of them is 0. With the source "answers", the
    causes of the answers of the lesson are these sites of a chain of Sudoku
    (`_answer_sites`), and "causes" of a chain of SAT is another thing: a site is a cause
    of the answers of the lesson, the two literals of a variable (`_formula_sites`). The
    teacher gets no question for either. "grid": the cells of the grid of the
    maze, with the rows and the columns of the model. "links": the cells of the maze, with
    the rows and the columns that the links of the ways of a lesson give
    (`maze_answers.grid_of`), for a chain with the source "answers".
    "digits" and "cells": the digits and the cells of the Sudoku. "variables" and "clauses":
    those of the formula of SAT. "one": the chain is one site, and no two weights are
    shared. None is "found" for Sudoku and "grid" for the maze.

    The neurons of an inner block of `plain` have no sites: such a neuron is not the neuron
    of one site, and it is a kind of its own. It has one weight for the given neurons of a
    kind, the same in each site. With digits as the sites, a neuron of `empty_cell` of
    Sudoku has one weight for the candidates of a cell: it reads each digit of the cell in
    the same way. A block of `plain` is no block of `wide`, of `tight`, of `alike` or of
    `loose`, and its chain has no `fade` and no `small`. It does not learn as one block
    with a block that is not in `plain`.

    `source` says where the examples of a training come from. "teacher": the states of the
    module and the targets of the teacher (`states_of`). "answers": puzzles and their
    answers, and the teacher makes no state and no target (`answer_states`). The causes of a
    conflict that the answers give are then the sites of a chain with the sites "causes",
    with no question to the teacher. This source is for a chain of Sudoku with the method
    "shared" whose given groups and targets are among `ANSWER_ROLES` and `GUESS_ROLES`: the
    cost of a first guess in a plain search gives the roles of the guess
    (`answers.guess_costs`). A chain that needs these roles and has the sites "cells" also
    trains with states of one cell or two cells alone (`_alone_cells`). A chain with the
    source "answers" has no `small` and no sites "found": these need the teacher. A block
    of its `late` needs a rule for two states that reads no role of the teacher
    (`ANSWER_TWO`). The teacher still checks the result of a training, and it does not
    choose (`train`).

    A chain of SAT with the method "shared" can have the source "answers" too: formulas
    and their answers (`_formula_lesson`). Its given groups and targets are among
    `SAT_ANSWER_ROLES`. Its sites come from the order of the neurons ("variables",
    "clauses" or "one"), or from the causes of the answers of its lesson ("causes"). It
    can have `small`: the lesson of the small sizes then comes from formulas and their
    answers too. It has no `late`.

    A chain of the maze with the method "shared" can have the source "answers" too: mazes
    and their ways (`_maze_lesson`). Its given groups and targets are among
    `MAZE_ANSWER_ROLES`, and it can have `small`. Its sites are the grid of the model
    ("grid"), the grid that the links of the ways of its lesson give ("links"), or "one".
    It has no `late` and no `loose`. Each chain of the maze of a training has the same
    source.

    The method "cost" is for the chain of the guess of a model whose Sudoku has the net of
    `relayed.py` (`shared.build` with a form), with the source "answers". Its blocks are
    those of this net (`trained.NET`). No neuron of it has a target that an example gives:
    the target comes from the cost of a first guess, which plain searches of the puzzles
    measure (`costed.learned_rule`). `taught` has the two blocks that read the cost, and whose
    neurons the hand-written choice of the first candidate reads. `options` has the form
    of the loss (`loss`) and whole numbers of a training (`COST_NUMBERS`), each 1 or more.
    The numbers `sends`, `marks` and `classes` are not among them: the model has the
    neurons. Each other field has no use for this method. `train` says what a solved chain
    of this method is.
    """

    name: str
    inner: tuple[str, ...]  # The blocks with no target, in the order of the rounds.
    taught: tuple[str, ...]  # The blocks with a target that read them.
    cost: float = 1e-3
    steps: int = 10_000
    method: str = "descent"
    wide: tuple[str, ...] = ()
    reach: int | None = None
    tight: tuple[str, ...] = ()
    alike: tuple[str, ...] = ()
    rest: float | None = None
    fade: float | None = None
    small: shared.Sizes | None = None
    late: tuple[str, ...] = ()
    tries: int | None = None
    loose: tuple[str, ...] = ()
    options: tuple[tuple[str, object], ...] = ()
    sites: str | None = None
    plain: tuple[str, ...] = ()
    source: str = "teacher"


# The chains of each task. Each block that only learned neurons read is the inner block of a
# chain. In Sudoku, the chain `writes` finds the hidden singles, the chain `conflict` finds the
# cells with no candidate and the units with no place for a digit, and the chain `guess` finds
# the count of the candidates of a cell, the cells that are open, and the first of them.
# Gradient descent solves the chain `guess` with no seed in the experiment with a small model:
# its method is `derive`.
CHAINS = {
    "sudoku": (
        Chain("writes", ("hidden",), ("writes",), cost=1e-4, steps=30_000),
        Chain("conflict", ("empty_cell", "no_place"), ("sound",), method="build"),
        Chain(
            "guess", ("counters", "kinds", "pick_pair", "pick_open"), ("branch",), method="derive"
        ),
    ),
    "maze": (Chain("moves", ("option", "move"), ("can_move", "enters")),),
    "sat": (
        Chain("values", ("free",), ("force", "pick"), cost=1e-4, steps=20_000),
        Chain("conflict", ("empty",), ("sound",), method="build"),
    ),
}

# The chains of the method "shared": the blocks of the chains of `CHAINS` with the same names.
# A pick neuron of Sudoku reads the kinds of each cell. A counter of Sudoku has one weight for
# the candidates of its cell: with a weight for each digit, a training gave counters that
# fit no whole numbers. Each inner block of `guess` starts with spare neurons, and they leave in
# the training: with no spare pick neurons most trainings stopped in the search, and with
# spare neurons to the end, the whole numbers that were right had more neurons in use than
# the model has places. The block `branch` reads the candidates 3 rounds after the counters:
# with examples of one state only, a training gave weights that are right in each example,
# and the model with them made guesses while the candidates still changed. The two pick
# blocks of `guess` read the same groups in the training (`loose`): with the groups of the
# model from the start, most trainings made the rule with the neurons of other groups than
# the model has, and lost it when the spare neurons left. The chain has its own options.
# With smaller first weights (`init`), the pick neurons learn from the first step: with
# those of the method, each of them stopped to fire in the first steps, and the training
# was wrong in each example until the cost started. The cost starts after 5% of the steps
# and grows in 25% of them. It is a tenth of the cost of the method, and the optimizer has
# a larger `eps`: with the cost of the method, the trainings at 81 cells found the rule and
# lost it again while the cost grew. A cell there has up to 9 candidates, and a small
# change of the weight of a counter is a large change of a sum. A part of the trainings of
# `guess` still fails: in the runs of `experiments/shared_weights`, 15 of 36 solved the chain
# in the small model, and 7 of 12 at 81 cells. So the chain has up to 24 trainings. Before
# `loose` and the options, 3 of 24 and 2 of 34 did. The cost is the one for 81 cells: with
# the cost of the method, 24 of 36 trainings solved the chain in the small model, and none
# of 14 at 81 cells. Two tries for one setting of both sizes are not in the code (see the
# README there). A cost divided by the number of the cells is the cost of the method in the
# small model: the runs at 81 cells with 0.0002, near this cost, solved 4 of 12 trainings.
# A cost that grows only while the training is right solved 8 of 18 in the small model, and
# its one training at 81 cells was stopped early, with a cost of 0 at each count. An option
# neuron of the maze reads its
# cell and the cells next to it, and a neuron of `enters` reads the moves of the cells next
# to its cell. The chain of the maze trains with the sizes of the small model: a weight
# between two cells next to each other is the same in a maze of each size. Its inner
# neurons rest: the training then makes copies of a neuron, and not neurons that share a
# work in parts that fit no whole numbers.
# The chains `writes` of Sudoku, and `values` and `conflict` of SAT, have sites that the order
# of the neurons gives (`Chain.sites`): a digit, a variable and a clause. A neuron of `writes`
# also reads the neurons of the other digits of its cell, and a `pick` neuron reads the
# `free` neurons of each variable: the first of them with no value is the guess. These three
# chains have no limit of the weights from an inner neuron to a neuron with a target
# (`excite`): `pick` and `sound` need weights below 0. With the limit, a training of
# `writes` of the small model stopped in the stage of `writes`: each output weight of an
# inner neuron above 0.05 was from 0.3 to 0.7 before the rounding. The cost and the steps of
# `writes` and of `values` are those of their chains of `CHAINS`. The chain `conflict` of
# SAT has the option `fold`. Without it, 5 of 8 trainings of the small model, and each of
# 8 trainings of the example set 2 with 240 clauses, did not give whole numbers that are
# right. In a training of the small model that failed, an `empty` neuron of each clause had
# the same output in each state, and each was an eighth of the threshold of `sound`. The
# option does not end each such failure: on the CPU, 2 of 8 trainings learned to count the
# clauses that are not empty, with fractions that fit 8 clauses only. The chains `guess`
# and `moves` do not have the option: their runs of the results are from before it, and
# the later runs of `guess` have it off. This chain also
# trains with the sizes of the small model, as `moves` does (`small`): a weight of the
# hand-written rule does not depend on the number of clauses. With 240 clauses and the
# option `fold`, 4 of 7 trainings stopped in the search.
# The chain `conflict` of Sudoku has the causes of a conflict as its sites: the candidates of
# a cell, and those of a digit in a row, a column or a box. The search finds them with the
# teacher (`_cause_sites`), and an inner neuron reads the candidates of its own cause only.
# Its two inner blocks learn as one block. With 4 neurons for each place of the model
# (`spare`), a cause has 4 inner neurons in a training: 1 of `empty_cell` and 3 of
# `no_place`. Another number must give each inner group a whole number of neurons for each
# cause, or the search says that the causes do not fit. After each step of the gradient
# descent, a weight from an inner neuron to `sound` is set to the range from -1 to 1
# (`inhibit`), and a weight of an inner neuron for a candidate to 0 or below (`below`). The
# rate is 0.003, and each 1,000 steps the idle inner neurons get new weights, until 70% of
# the steps (`again`): these two numbers, the cost and the steps are those of the tries
# with digits as the sites. In the runs of `experiments/answer_targets` with the numbers
# of the method in their place, 18 of 18 trainings solved the chain in the small model
# too, and 12 of 12 at 81 cells. With no limit of the weights to `sound`, 10 of 18 and 5
# of 12 did.
# In the runs of `experiments/shared_weights`, 18 of 18 trainings solved the chain in the
# small model, and 12 of 12 at 81 cells. Without `below`, 5 of 6 and 4 of 6 did. The runs
# of `experiments/answer_targets` without it have 13 of 18 in the small model, on the
# processor, where the seeds give other random numbers, and 8 of 12 at 81 cells: the 6
# earlier trainings are among these 12, with the same results. With
# digits as the sites, no training did at 81 cells (see the limits in the text of the
# module).
# `train(size, model, chains=SHARED_CHAINS)` trains them.
SHARED_CHAINS = {
    "sudoku": (
        Chain(
            "guess",
            ("counters", "kinds", "pick_pair", "pick_open"),
            ("branch",),
            cost=1e-4,
            steps=40_000,
            method="shared",
            wide=("pick_pair", "pick_open"),
            alike=("counters",),
            fade=0.85,
            late=("branch",),
            tries=24,
            loose=("pick_pair", "pick_open"),
            options=(("late", 0.05), ("ramp", 0.25), ("init", 0.3), ("eps", 1e-3)),
        ),
        Chain(
            "writes",
            ("hidden",),
            ("writes",),
            cost=1e-4,
            steps=30_000,
            method="shared",
            wide=("writes",),
            options=(("excite", False),),
            sites="digits",
        ),
        Chain(
            "conflict",
            ("empty_cell", "no_place"),
            ("sound",),
            cost=1e-4,
            steps=30_000,
            method="shared",
            options=(("rate", 0.003), ("again", 1000), ("inhibit", True), ("below", True)),
            sites="causes",
        ),
    ),
    "maze": (
        Chain(
            "moves",
            ("option", "move"),
            ("can_move", "enters"),
            steps=20_000,
            method="shared",
            wide=("option", "enters"),
            reach=1,
            rest=0.1,
            small=SMALL_SIZES,
        ),
    ),
    "sat": (
        Chain(
            "values",
            ("free",),
            ("force", "pick"),
            cost=1e-4,
            steps=20_000,
            method="shared",
            wide=("pick",),
            options=(("excite", False),),
            sites="variables",
        ),
        Chain(
            "conflict",
            ("empty",),
            ("sound",),
            method="shared",
            small=SMALL_SIZES,
            options=(("excite", False), ("fold", True)),
            sites="clauses",
        ),
    ),
}

# The chains of a run of the script with `--answers`: those of `SHARED_CHAINS`, with puzzles
# and their answers as the source of the three chains of Sudoku. `writes` removes
# candidates, and `conflict` says if a state has a conflict. In the runs of `module.py` of
# `experiments/answer_targets`, which trains these two chains with `train` as it is, the
# first training solved each of them for each of 6 seeds in the small model, with no wrong
# example of the teacher (part 6 of the README there has the counts at 81 cells). The
# earlier tries of that folder had other states: `conflict` had no states with few
# candidates there. The target of the chain `guess` is the way of the search, and no
# answer says which cell a guess is for: the cost of a first guess in a plain search does
# (`answers.guess_costs`; part 8 of that README has the runs). The examples of this chain
# have the states of the two rule chains, and states with one cell or two cells alone
# (`_alone_cells`). The chains of the maze and of SAT keep the teacher here: the saved run
# of the script is from before the chains of SAT with this source (`ANSWER_FORMULAS`).
# The sites of such a chain, if they are not those of `SHARED_CHAINS`: the search for the
# sites of `guess` asks the teacher, and the order of the neurons gives the same sites.
ANSWER_SITES = {"guess": "cells"}
ANSWER_CHAINS = {
    task: tuple(
        dataclasses.replace(
            chain, source="answers", sites=ANSWER_SITES.get(chain.name, chain.sites)
        )
        if task == "sudoku"
        else chain
        for chain in known
    )
    for task, known in SHARED_CHAINS.items()
}


# The chains with the source "answers" for a model whose Sudoku has the net of `relayed.py`
# (`shared.build` with a form): the two rule chains of `ANSWER_CHAINS`, the chain `guess`
# with the method "cost", and the chain `naked`. For SAT they are the four chains of
# `ANSWER_FORMULAS`, and for the maze the two chains of `ANSWER_MAZE`: no chain of such a
# model has the teacher as its source. The cost of a first guess in a plain search
# is the target of `guess`, and not only the order of two classes of cells: the blocks of
# the net read the graph of the causes, one step further than the causes of a candidate.
# The loss is the second form of `experiments/guess_relayed`.
# `train(size, model, chains=COST_CHAINS)` trains them.
COST_GUESS = Chain(
    "guess",
    ("count_cause", "in_open", "sent", "relay", "mark"),
    ("level", "pick"),
    method="cost",
    options=(("loss", "group"),),
    source="answers",
)
# The block `naked` of Sudoku as a chain with no inner block: its neurons say that a
# candidate is the only one of its cell, and the answer neurons read them. Its target is
# the role `naked` that the causes of the answers give (`answers.cause_roles`), in the
# states of the lesson of the two rule chains. The chain is one site: no two weights are
# shared, and each neuron can read each candidate of the grid. Each other block of the
# Sudoku of a model with the net is in one of the three chains above, so `COST_CHAINS` has
# each learned weight of this Sudoku with no state and no target of the teacher.
# `ANSWER_CHAINS` does not have this chain: the saved run of the script with `--answers` is
# for its three chains. In its model, which has no net, `naked` stays a block of no chain,
# as `can_branch` is.
ANSWER_NAKED = Chain("naked", (), ("naked",), method="shared", sites="one", source="answers")
# The chains of SAT with the source "answers": formulas and their answers give each target
# (`_formula_lesson`). `values` and `conflict` are the chains of `SHARED_CHAINS`. The
# target of `conflict` says what an answer is: a state with an answer of its formula inside
# is sound, and a value for each variable is sound if it is an answer. The targets of
# `values` come from the causes of the answers, which are the two literals of each
# variable. `writes` and `can_branch` are the two other blocks of SAT that learn, as chains
# with no inner block, as `naked` of Sudoku: their targets come from the causes too. A
# cause is a site of `writes`, as of `values` (the sites "causes", `_formula_sites`): the
# causes of the answers say which two literals are one site, and no count of the variables
# of the model does. A clause is a site of `conflict`: the order of the neurons gives it.
# `can_branch` is one neuron, and one site. With these four chains, no learned weight of
# the SAT of a model comes from a training with the teacher. The clauses of a formula are
# not learned: the hand-written attention of the model reads them.
ANSWER_FORMULAS = tuple(
    dataclasses.replace(
        chain, source="answers", sites="causes" if chain.sites == "variables" else chain.sites
    )
    for chain in SHARED_CHAINS["sat"]
) + (
    Chain("writes", (), ("writes",), method="shared", sites="causes", source="answers"),
    Chain("can_branch", (), ("can_branch",), method="shared", sites="one", source="answers"),
)
# The chains of the maze with the source "answers": mazes and their ways give each target
# (`_maze_lesson`). `moves` is the chain of `SHARED_CHAINS`, with `small`. Its targets
# come from the links of the ways: the pairs of two cells that follow each other in a way.
# Its sites come from the links too (the sites "links"): the rows and the columns of the
# grid are not given to the training. `arrived` is the other block of the maze that learns, as a
# chain with no inner block: it is one neuron, and one site. With these two chains, no
# learned weight of the maze of a model comes from a training with the teacher. The search
# of such a model enters the first free neighbor in the order of the cells
# (`maze.CELL_ORDER`), and not in the order of the hand-written model: a way gives no order.
ANSWER_MAZE = tuple(
    dataclasses.replace(chain, source="answers", sites="links") for chain in SHARED_CHAINS["maze"]
) + (Chain("arrived", (), ("arrived",), method="shared", sites="one", source="answers"),)
COST_CHAINS = {
    task: ANSWER_FORMULAS
    if task == "sat"
    else ANSWER_MAZE
    if task == "maze"
    else tuple(COST_GUESS if chain.name == "guess" else chain for chain in known)
    + (ANSWER_NAKED,)
    for task, known in ANSWER_CHAINS.items()
}
# The form of the net of a model for these chains: the numbers of `costed.NUMBERS`. A rule
# with n classes has n - 1 levels.
NET_FORM = relayed.Form(
    costed.NUMBERS["sends"], costed.NUMBERS["marks"], costed.NUMBERS["classes"] - 1
)
# The largest numbers of the states in which `train` checks the tables of a chain with the
# method "cost": states of the searches of the puzzles of the training, and of other puzzles.
COST_CHECKS = (500, 100)
# The numbers of `costed.NUMBERS` that a chain with the method "cost" can have as options:
# the whole numbers of a training. The model has the neurons of the net, so `sends`, `marks`
# and `classes` are none of them.
COST_NUMBERS = ("puzzles", "states", "tried", "limit", "least", "turns", "steps", "batch")
COST_NUMBERS += ("scale", "top", "fine", "bins")


@dataclasses.dataclass(frozen=True)
class Sized(graph.Model):
    """A model that carries its sizes. `shared.sizes` reads the grid of the maze from the
    hand-written weights of the `option` neurons. Inner `option` neurons have other weights,
    and each has another place. Thus a model with inner neurons says its sizes itself."""

    sizes: shared.Sizes


def wire(model, learned, size):
    """Return the model with learned weights in the place of the hand-written ones (see
    `trained.wire`), as a model that carries the sizes `size`. They must be the sizes of the
    model: other sizes are a `ValueError`."""
    if shared.sizes(model) != size:
        raise ValueError(f"The model has the sizes {shared.sizes(model)}, and not {size}.")
    model = trained.wire(model, learned)
    fields = {field.name: getattr(model, field.name) for field in dataclasses.fields(model)}
    return Sized(**(fields | {"sizes": size}))


class Layout:
    """The blocks of a chain and the place of each group in their tables of weights.

    `sizes` has the number of neurons of each group in the model. `spare` is the factor for the
    groups of the inner blocks: the tables of the training have `spare` times as many neurons.

    A **pool** is a set of groups of one inner block that the same blocks read. The neurons of
    a pool can swap their places: an inner neuron has no role, and each reader has a weight
    for each place of the pool. `pools` has the pools of each inner block.

    Two inner blocks of the model with the same sources, that the same blocks read, are one
    block here, with the names of both and a `+` between them: `empty_cell+no_place`. The
    places of both are then one pool: a neuron that learns can go to each of them. `parts`
    has the blocks of the model of such a block, and `split` and `join` change tables between
    the blocks of the layout and the blocks of the model.

    The blocks of `Chain.loose` have more sources here than in the model: each group that
    one of them reads. With the same sources they can be one block, and the groups that
    they read can be one pool. A neuron of such a pool has no group of the model: `_roles`
    gives it one after the training. `model` returns the layout with the blocks of the
    model, and `split` and `join` are not for a layout with such blocks.
    """

    def __init__(self, task, chain, sizes, spare=1):
        by_name = {block.name: block for block in trained.BLOCKS[task]}
        self.task, self.chain, self.spare = task, chain, spare
        if not set(chain.loose) <= set(chain.inner):
            text = f"The blocks of `loose` of the chain {chain.name} must be inner blocks of it"
            raise ValueError(f"{text}: {sorted(set(chain.loose) - set(chain.inner))} are not.")
        # The blocks of `loose` read the same groups in the training: each group that one of
        # them reads in the model.
        wider = tuple(dict.fromkeys(name for one in chain.loose for name in by_name[one].sources))
        for one in chain.loose:
            by_name[one] = dataclasses.replace(by_name[one], sources=wider)
        every = [by_name[name] for name in (*chain.inner, *chain.taught)]
        other = (*chain.wide, *chain.tight, *chain.alike, *chain.loose)
        if not set(chain.plain) <= set(chain.inner) or set(chain.plain) & set(other):
            text = f"The blocks of `plain` of the chain {chain.name} must be inner blocks of it"
            raise ValueError(f"{text}, and no blocks of `wide`, `tight`, `alike` or `loose`.")
        if chain.plain and (chain.fade or chain.small is not None):
            text = f"The chain {chain.name} has a block with no sites (`plain`)"
            raise ValueError(f"{text}: it cannot have `fade` or `small`.")
        # The groups of the blocks of `plain`: their neurons have no sites (`_about`).
        self.plain = frozenset(name for one in chain.plain for name in by_name[one].targets)

        def read_by(block):
            """Return the blocks that read each group of a block, if they are the same."""
            sets = {frozenset(o.name for o in every if name in o.sources) for name in block.targets}
            return next(iter(sets)) if len(sets) == 1 else None

        # Inner blocks with the same sources that the same blocks read learn as one block: a
        # neuron can then have a place in each of them. `parts` has the blocks of the model.
        inside, self.parts = [], {}

        def form_of(block):
            """Return what two inner blocks that learn as one block have in common."""
            alone = block.name in chain.plain
            return block.sources, block.bias, block.linear, alone, read_by(block)

        for block in (by_name[name] for name in chain.inner):
            form = form_of(block)
            for place, other in enumerate(inside):
                same = form_of(other) == form
                if same and form[-1] is not None:
                    first = self.parts.pop(other.name, [other])
                    name = f"{other.name}+{block.name}"
                    targets = (*other.targets, *block.targets)
                    inside[place] = dataclasses.replace(other, name=name, targets=targets)
                    self.parts[name] = [*first, block]
                    break
            else:
                inside.append(block)
        self.blocks = [*inside, *(by_name[name] for name in chain.taught)]
        self.inner = frozenset(block.name for block in inside)
        made = [name for block in self.blocks if block.name in self.inner for name in block.targets]
        sources = [name for block in self.blocks for name in block.sources]
        self.made = frozenset(made)
        self.given = tuple(dict.fromkeys(name for name in sources if name not in made))
        names = dict.fromkeys(name for block in self.blocks for name in (*sources, *block.targets))
        self.slots = {name: int(sizes[name]) for name in names}
        self.width = {name: self.slots[name] * (spare if name in made else 1) for name in names}
        self.pools = {}
        for place, block in enumerate(self.blocks):
            earlier = {name for other in self.blocks[:place] for name in other.targets}
            late = [name for name in block.sources if name in made and name not in earlier]
            if late:
                raise ValueError(f"The block {block.name} reads {late[0]} before its round.")
            if block.name in self.inner:
                same = {}
                for name in block.targets:
                    readers = frozenset(o.name for o in self.blocks if name in o.sources)
                    same.setdefault(readers, []).append(name)
                self.pools[block.name] = [tuple(names) for names in same.values()]

    def narrow(self):
        """Return the layout of the model: with its number of neurons, and with no block
        that reads more groups than in the model (`Chain.loose`)."""
        return self.model()

    def among(self, block, names):
        """Return if a block of the layout is among some names of blocks of the model: the
        block itself, or one of the blocks of the model that learn as this block."""
        return any(part.name in names for part in self.parts.get(block.name, [block]))

    def model(self, spare=1):
        """Return the layout with the blocks of the model: no block reads more groups than
        in the model (`Chain.loose`). `spare` is its factor for the inner groups."""
        chain = dataclasses.replace(self.chain, loose=())
        return Layout(self.task, chain, self.slots, spare)

    def split(self, tables):
        """Return the table of each block of the model for the tables of the blocks of the
        layout: a block of the layout can be some blocks of the model that learn as one."""
        result = {}
        for block in self.blocks:
            rows = self.rows(block)
            for part in self.parts.get(block.name, [block]):
                lines = np.concatenate([np.arange(*rows[name]) for name in part.targets])
                result[part.name] = np.asarray(tables[block.name])[lines]
        return result

    def join(self, tables):
        """Return the table of each block of the layout for the tables of the blocks of the
        model: the opposite of `split`."""
        return {
            block.name: np.concatenate(
                [np.asarray(tables[part.name]) for part in self.parts.get(block.name, [block])]
            )
            for block in self.blocks
        }

    def columns(self, block):
        """Return the first column and the end of each source group in the table of a block."""
        result, begin = {}, 0
        for name in block.sources:
            result[name] = (begin, begin + self.width[name])
            begin += self.width[name]
        return result

    def rows(self, block):
        """Return the first line and the end of each target group in the table of a block."""
        result, begin = {}, 0
        for name in block.targets:
            result[name] = (begin, begin + self.width[name])
            begin += self.width[name]
        return result

    def shape(self, block):
        """Return the form of the table of weights of a block."""
        rows = sum(self.width[name] for name in block.targets)
        return rows, sum(self.width[name] for name in block.sources) + block.bias

    def lines_of(self, block, pool):
        """Return the lines of the neurons of a pool in the table of its block."""
        rows = self.rows(block)
        return np.concatenate([np.arange(*rows[name]) for name in pool])

    def columns_of(self, reader, pool):
        """Return the columns of the neurons of a pool in the table of a block that reads the
        pool, in the order of `lines_of`. Return None if the block does not read the pool."""
        if pool[0] not in reader.sources:
            return None
        columns = self.columns(reader)
        return np.concatenate([np.arange(*columns[name]) for name in pool])

    def places(self, pool):
        """Return the number of places of a pool in the model."""
        return sum(self.slots[name] for name in pool)


def sizes_of(model, task):
    """Return the number of neurons of each group of a task in a model for three tasks."""
    first = f"{task}."
    return {
        name[len(first) :]: int(np.size(group))
        for name, group in model.groups.items()
        if name.startswith(first)
    }


def obstacles(model, task, chain):
    """Return why the neurons of the inner blocks of a chain cannot be inner in a model: a
    list of texts, empty if they can.

    An inner neuron can have no reader outside the chain: no edge of gx to a neuron that is no
    neuron of a block of the chain, no gate, and no place of a synapse. An edge of gx from it
    to a neuron of the chain must be an edge that the training learns: its target is a neuron
    of a block that reads the group of the inner neuron. Its inputs come from the sources of
    its block only: no other edge of gx, no constant input, and no input from the text. Its
    gate is the gate of a plain neuron of the task: the neuron `start` of the task with the
    weight 1. Then its output is its input in each round of the search, as in the training,
    and the neurons of a pool can swap their places.
    """
    layout = Layout(task, dataclasses.replace(chain, loose=()), sizes_of(model, task))
    mine = np.zeros(model.count, dtype=bool)
    for block in layout.blocks:
        mine[trained.neurons(model, task, block)[0]] = True
    plain = tuple((int(neuron), 1) for neuron in np.ravel(model.groups[f"{task}.start"]))
    result = []
    for block in layout.blocks:
        if block.name not in layout.inner:
            continue
        targets, sources = trained.neurons(model, task, block)
        inner = np.zeros(model.count, dtype=bool)
        inner[targets] = True
        if (inner[model.gx_source] & ~mine[model.gx_target]).any():
            result.append(f"A neuron outside the chain reads the block {block.name}.")
        for name in block.targets:
            group, reads = np.zeros(model.count, dtype=bool), np.zeros(model.count, dtype=bool)
            group[np.ravel(model.groups[f"{task}.{name}"])] = True
            for reader in layout.blocks:
                if name in reader.sources:
                    reads[trained.neurons(model, task, reader)[0]] = True
            if (group[model.gx_source] & mine[model.gx_target] & ~reads[model.gx_target]).any():
                text = f"A neuron of the chain reads the group {name} with an edge that"
                result.append(f"{text} the training does not learn.")
        if inner[model.gy_value].any() or inner[model.gs_key].any() or inner[model.gs_value].any():
            result.append(f"A gate or a synapse reads the block {block.name}.")
        if trained.other_inputs(model, task, block) or model.drive[targets].any():
            result.append(f"The block {block.name} has an input that is no source of it.")
        if model.encoder[:, targets].any():
            result.append(f"The block {block.name} has an input from the text.")
        for pool in layout.pools[block.name]:
            gates = set()
            for name in pool:
                for neuron in model.groups[f"{task}.{name}"].ravel():
                    to = model.gy_target == neuron
                    pairs = zip(model.gy_value[to].tolist(), model.gy_weight[to].tolist())
                    gates.add(tuple(sorted(pairs)))
            if gates != {plain}:
                text = f"The neurons of {'+'.join(pool)} do not have the gate of a plain"
                result.append(f"{text} neuron of the task.")
    return result


def sudoku_few(count, order, seed, most=0.3, part=50_000):
    """Return random states of a Sudoku with few candidates: `alive`, `recall` and `decide`
    (count, cells, side), as `trained.sudoku_random` gives them.

    Each state has its own share of candidates, from one candidate in the grid to `most`.
    Each size of the share is equally probable: a share from 1% to 2% is as probable as one
    from 10% to 20%. A rule of the removal of candidates has few causes at a time in a state
    with few candidates, and the examples then tell the causes apart. As in
    `trained.sudoku_random`, some states have random clues, and some have a random guess.
    """
    side = order * order
    cells = side * side
    digits = np.arange(side)
    parts = []
    for begin in range(0, count, part):
        size = min(part, count - begin)
        rng = np.random.default_rng([seed, begin, 1])
        least = min(most, 1 / (cells * side))
        share = np.exp(rng.uniform(np.log(least), np.log(most), size=(size, 1, 1)))
        alive = rng.random((size, cells, side)) < share
        recall = np.zeros_like(alive)
        some = np.flatnonzero(rng.random(size) < 0.1)
        digit = rng.integers(side, size=(len(some), cells))
        given = rng.random((len(some), cells)) < 0.3
        recall[some] = (digits == digit[:, :, None]) & given[:, :, None]
        decide = np.zeros_like(alive)
        some = np.flatnonzero(rng.random(size) < 0.3)
        decide[some, rng.integers(cells, size=len(some)), rng.integers(side, size=len(some))] = True
        parts.append({"alive": alive, "recall": recall, "decide": decide})
    return trained.joined(*parts)


def sat_few(count, variables, clauses, seed, most=0.3):
    """Return random states of SAT with few causes: the arguments of `trained.sat_roles`, as
    `trained.sat_random` gives them.

    Each state has its own share of variables with no value and its own share of clauses with
    no alive literal, from one of them to `most`. Each size of a share is equally probable, as
    in `sudoku_few`. A variable with a value has one false literal, and its other literal is
    alive or false at random. Thus a state often has one clause with no alive literal, or two
    variables with no value: the examples then tell the causes apart. The other parts of a
    state are those of `trained.sat_random`.
    """
    states = dict(trained.sat_random(count, variables, clauses, seed))
    rng = np.random.default_rng([seed, 1])

    def share(number):
        # With 3 of them or fewer, the share of one of them is above `most`.
        least = min(most, 1 / number)
        return np.exp(rng.uniform(np.log(least), np.log(most), size=(count, 1)))

    free = rng.random((count, variables)) < share(variables)
    false = rng.integers(2, size=(count, variables))
    other = rng.random((count, variables)) < 0.5
    pairs = np.stack([(false != 0) & other, (false != 1) & other], axis=2)
    states["alive"] = (pairs | free[:, :, None]).reshape(count, 2 * variables)
    none = rng.random((count, clauses)) < share(clauses)
    one = rng.random((count, clauses)) < rng.random((count, 1))
    states["tight"] = np.where(none, 2, one.astype(np.int64))
    return states


def _error(reader, total, goal):
    """Return the error of each sum of a block with a target (see `_errors`)."""
    import torch

    if reader.linear:
        return total - goal
    return torch.where(goal > 0, total - goal, torch.relu(total))


def _base(layout, tables, given, targets):
    """Set the weights that a block with a target has from given groups, and its threshold:
    the weights with the least squared error on the examples in which the target of the neuron
    is above 0. For a block with `linear`, each example counts.

    Thus a neuron with a target has its target where the target is above 0, as far as its
    given sources allow. Where the target is 0, its sum can be too large: the detectors of
    `build` then take it down. A sum of 0 or less is right there, so a detector can fire in
    each such example."""
    import torch

    for block in layout.blocks:
        if block.name in layout.inner:
            continue
        table = tables[block.name]
        columns, parts = [], []
        for name, (begin, end) in layout.columns(block).items():
            if name not in layout.made:
                columns += range(begin, end)
                parts.append(given[name].to(torch.float64))
        if block.bias:
            columns.append(table.shape[1] - 1)
            count = len(targets[block.name])
            parts.append(torch.ones((count, 1), dtype=torch.float64, device=table.device))
        if not columns:
            continue
        source, goal = torch.cat(parts, dim=1), targets[block.name].to(torch.float64)
        counts = torch.ones_like(goal) if block.linear else (goal > 0).to(torch.float64)
        # One system of equations for each neuron: (source' diag(counts) source) w = ...
        left = torch.einsum("ef,en,eg->nfg", source, counts, source)
        right = torch.einsum("ef,en->nf", source, counts * goal)
        left += 1e-6 * torch.eye(len(columns), dtype=torch.float64, device=table.device)
        found = torch.linalg.solve(left, right)
        table[:, torch.as_tensor(columns, device=table.device)] = found.to(table.dtype)


def _detect(
    layout, tables, block, given, targets, generator, report=None, part=65_536, sample=131_072
):
    """Make detectors of wrong examples of the neurons of an inner block that have no weight,
    and take the detectors away that the examples do not need. Return the number of detectors
    of the block. See `build`."""
    import torch

    table = tables[block.name]
    device, size = table.device, len(next(iter(given.values())))
    readers = _readers(layout, block)
    taught = {reader.name: reader for _, _, reader, _ in readers}
    # The sum of each neuron with a target in each example.
    sums = {name: [] for name in taught}
    for begin in range(0, size, part):
        values, _, ones = _batch(given, targets, slice(begin, begin + part), torch.float32)
        found = _forward(layout, tables, values, ones)[1]
        for name in taught:
            sums[name].append(found[name])
    sums = {name: torch.cat(parts) for name, parts in sums.items()}
    goals = {name: targets[name].to(torch.float32) for name in taught}

    def far(rows=slice(None), more=None):
        """Return which examples have a sum that is far from its target: a mistake. With
        `more`, the output weights of the new neuron times `more` go on top of the sums."""
        result = None
        for name, reader in taught.items():
            total = sums[name][rows]
            if more is not None:
                total = total + more[:, None] * out[name][None, :]
            here = ~(_error(reader, total, goals[name][rows]).abs() <= FAR).all(dim=1)
            result = here if result is None else result | here
        return result

    def harm(fires, rows=slice(None)):
        """Return which of some examples are right now and wrong with the new neuron."""
        return far(rows, fires[rows]) & ~far(rows)

    source = torch.cat([given[name].to(torch.float32) for name in block.sources], dim=1)
    column = {}
    for _, lines, reader, columns in readers:
        for line, place in zip(lines.tolist(), columns.tolist(), strict=True):
            column.setdefault(line, []).append((reader.name, place))

    def lighter():
        """Take the detectors away that the examples do not need: first the detector that
        fires in the fewest examples. Return their lines."""
        nonlocal out
        used = torch.nonzero(table.any(dim=1)).ravel()
        if not len(used):
            return []
        fired = torch.stack(
            [(source @ table[line, :-1] + table[line, -1] > 0).sum() for line in used]
        )
        free = []
        for line in used[torch.argsort(fired, stable=True)].tolist():
            fires = torch.relu(source @ table[line, :-1] + table[line, -1])
            out = {name: tables[name][:, place] for name, place in column[line]}
            rows = torch.nonzero(fires > 0).ravel()
            if bool(harm(-fires, rows).any()):
                continue
            for name, place in column[line]:
                sums[name] -= fires[:, None] * out[name][None, :]
                tables[name][:, place] = 0
            table[line] = 0
            free.append(line)
        return free

    count, told, wrong, out = 0, -1, far(), {}
    # An example with no detector that the examples allow is no seed a second time.
    fresh = torch.ones(size, dtype=torch.bool, device=device)
    lines = torch.nonzero(~table.any(dim=1)).ravel().tolist()
    while True:
        mistakes = torch.nonzero(wrong & fresh).ravel()
        if len(mistakes) and not lines:
            # No neuron is left.
            lines = lighter()
            if not lines:
                break
        if report is not None and count % 16 == 0 and count != told:
            report({"step": count, "part": "build", "loss": 0.0, "mistakes": int(wrong.sum())})
            told = count
        if not len(mistakes):
            break
        choice = torch.randint(len(mistakes), (1,), device=device, generator=generator)
        example = mistakes[choice[0]]
        first = source[example]
        out = {
            name: -_error(reader, sums[name][example], goals[name][example])
            for name, reader in taught.items()
        }

        def falls(rows, places=slice(None)):
            """Return how much the sum of the new neuron falls in some examples with the
            condition of some sources: the weight -1 for a source that is 0 in the seed, or
            the weight 1 and a higher threshold."""
            values, start = source[rows][:, places], first[places][None, :]
            return torch.where(start > 0, start - values, values)

        def left(rows):
            """Return in how many of some examples the neuron still fires with one more
            condition: one number for each source."""
            total = torch.zeros(len(first), device=device)
            for some in rows.split(part):
                total += ((own[some, None] - falls(some)) > 0).sum(dim=0)
            return total

        def share(good, bad):
            good = torch.as_tensor(good, dtype=torch.float32, device=device)
            return torch.log2((good + 1e-9) / (good + bad + 1e-9))

        # Grow. With no condition the neuron fires in each example: its sum is 1.
        own, kept = torch.ones(size, device=device), []
        while True:
            fires = torch.relu(own)
            harmed = harm(fires)
            if not bool(harmed.any()):
                break
            # The examples in which the neuron fires and does no harm, and those that it
            # makes wrong. The count of the first is from a sample if they are many.
            good = torch.nonzero((fires > 0) & ~harmed).ravel()
            bad = torch.nonzero(harmed).ravel()
            some, factor = good, 1.0
            if len(good) > sample:
                order = torch.randperm(len(good), device=device, generator=generator)
                some, factor = good[order[:sample]], len(good) / sample
            mended, broken = left(some) * factor, left(bad)
            gain = mended * (share(mended, broken) - share(len(good), len(bad)))
            gain[broken >= len(bad)] = -torch.inf
            if kept:
                gain[torch.as_tensor(kept, device=device)] = -torch.inf
            place = int(gain.argmax())
            if gain[place] == -torch.inf:
                break
            kept.append(place)
            own = own - falls(slice(None), [place])[:, 0]
        if bool(harmed.any()):
            fresh[example] = False
            continue
        # Prune: take the condition away without which the neuron fires in the most examples.
        while kept:
            back = falls(slice(None), torch.as_tensor(kept, device=device))
            wider = torch.relu(own[:, None] + back)
            changed = wider != fires[:, None]
            more = (changed & (fires[:, None] <= 0)).sum(dim=0)
            for number in torch.argsort(more, descending=True, stable=True).tolist():
                rows = torch.nonzero(changed[:, number]).ravel()
                if not len(rows) or not bool(harm(wider[:, number], rows).any()):
                    break
            else:
                break
            own = own + back[:, number]
            fires = torch.relu(own)
            kept.pop(number)
        line = lines.pop(0)
        for place in kept:
            table[line, place] = 1.0 if first[place] > 0 else -1.0
        table[line, -1] = 1 - sum(float(first[place]) for place in kept if first[place] > 0)
        for name in taught:
            sums[name] += fires[:, None] * out[name][None, :]
        for name, place in column[line]:
            tables[name][:, place] = out[name]
        count, wrong = count + 1, far()
    lighter()
    return int(table.any(dim=1).sum())


def build(layout, given, targets, seed=0, device=None, report=None):
    """Train a chain with a method that makes one inner neuron after the other from the
    examples that are still wrong. It uses no gradient. Return the tables, as `learn` does,
    and the facts: the number of detectors, the number of wrong examples at the end (the one
    number of `rounds`), and the inner neurons in use of each pool.

    The method is for a chain with one layer of inner neurons: each inner block reads only
    given groups, with a threshold, and only blocks with a target read it. It is a
    `ValueError` for another chain. Gradient descent fails for such a chain when few examples
    need an inner neuron: a neuron that does not fire gets no signal, and the cost of the size
    of a weight is larger than the error of the few examples.

    1. Each weight starts at 0. `_base` sets the threshold of each neuron with a target, and
       its weights from given groups.
    2. Take an example that the tables get wrong: the seed of a new inner neuron. The output
       weights of the neuron are the error of the seed with the other sign: where the neuron
       fires with 1, it takes this error away. With no input weight the neuron fires in each
       example, and it makes many right examples wrong.
    3. Grow. Give the neuron one condition after the other, until it makes no right example
       wrong. A condition is for one source: the weight -1 if the source is 0 in the seed,
       or the weight 1 and a higher threshold if it is above 0. The neuron keeps its sum of 1
       in the seed. Each time, the condition is the one with the largest gain: the number of
       examples in which the neuron still fires and does no harm, times the growth of the
       logarithm of their share among the examples in which the neuron fires (the gain of
       the rule learner FOIL).
    4. Prune. Without a condition, the neuron fires in more examples. As long as there is a
       condition without which no right example is wrong, take one such condition away:
       the one without which the neuron fires in the most examples.
    5. Go on with 2 until no example is wrong or no neuron is left.
    6. Take the neurons away that the examples do not need: without such a neuron, no right
       example is wrong. The neuron that fires in the fewest examples is the first.

    The result has whole numbers: a neuron fires in each example that the examples allow. The
    method needs no target of an inner neuron: it reads the errors of the neurons with a
    target only. It is a method for rules of the form "one cause is enough": the weights that
    stay are the cause, if the examples have a state for each weight that must stay.
    """
    import torch

    for block in layout.blocks:
        if block.name not in layout.inner:
            continue
        readers = [reader.name for _, _, reader, _ in _readers(layout, block)]
        if not block.bias or set(block.sources) & layout.made or set(readers) & layout.inner:
            raise ValueError(f"The block {block.name} is no block for the method `build`.")
    device = trained._device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    given = {name: torch.as_tensor(value, device=device) for name, value in given.items()}
    targets = {name: torch.as_tensor(value, device=device) for name, value in targets.items()}
    tables = {
        block.name: torch.zeros(layout.shape(block), device=device) for block in layout.blocks
    }
    facts = {"detectors": 0}
    with torch.no_grad():
        _base(layout, tables, given, targets)
        for block in layout.blocks:
            if block.name in layout.inner:
                found = _detect(layout, tables, block, given, targets, generator, report)
                facts["detectors"] += found
        # A neuron with no condition fires in each state: it goes to the thresholds.
        _settle(layout, tables)
        facts["rounds"] = [wrong(layout, tables, given, targets, device)]
    wide = {name: table.cpu().numpy().astype(np.int64) for name, table in tables.items()}
    narrow, facts["in_use"] = _narrow(layout, wide)
    return narrow, facts


def teacher(task, size, layout):
    """Return the teacher of a chain for the method `derive`: a function that gives the
    targets of the blocks with a target for made-up outputs of the given groups. It takes a
    dictionary from the name of a given group to a table (states, neurons), and it returns
    the targets as `examples` gives them.

    The teacher is the role function of the task, which gives the targets of each other
    example too. Only a chain of Sudoku whose one given group is `cand` has one: the
    candidates are the whole state of a Sudoku. Another chain is a `ValueError`.

    The role function gives a target for each table of candidates: also for one that is no
    state of a search, and for one with a conflict. The target of `branch` is the guess that
    the rule proposes there. The search takes a guess only in a state with no conflict.
    """
    if task != "sudoku" or layout.given != ("cand",):
        text = f"The chain {layout.chain.name} of {task} has no teacher"
        raise ValueError(f"{text} for made-up states.")
    side = size.order**2

    def ask(given):
        alive = np.asarray(given["cand"]).reshape(-1, side * side, side) > 0
        roles = trained.roles_of(task, {"alive": alive}, trained._sizes(task, size))
        return examples(layout, roles)[1]

    return ask


def _fit(inputs, goal, generator, quiet=False, steps=3000, tries=6, part=32_768):
    """Return whole-number weights (neurons, inputs) for neurons that read `inputs` (examples,
    inputs) and have the targets `goal` (examples, neurons), and the number of wrong examples
    of each neuron. Each neuron learns alone: a sum of its inputs, with no threshold.

    The fit is gradient descent (Adam) on the squared error, as in `trained.learn`. First
    `steps` steps with fractions and a cost for the size of a weight. Then steps with the
    rounded weights in the sums: the gradient goes to the fractions. A half of each batch
    comes from the wrong examples. There is a check after each 250 steps, and each neuron
    keeps the best whole numbers of the checks: the weights of a step are not the best ones
    for each neuron at the same time.

    A neuron is right in an example if its sum is its target, or if its target is 0 and the
    sum is not above 0. The fit ends when each neuron is right in each example, or after
    `tries` times `steps` steps with rounded weights.

    With `quiet`, a neuron may stay silent where its target is above 0, but it must not fire
    where the target is 0: an example with a target of 0 has the weight `QUIET` in the error,
    and an example is wrong only if the sum is above the target. The best weights of a neuron
    then have no wrong example, and the most examples in which the sum is the target. This
    fit has 2 times `steps` steps with rounded weights.
    """
    import torch

    device, size, count = inputs.device, len(inputs), goal.shape[1]
    weights = torch.zeros((count, inputs.shape[1]), device=device, requires_grad=True)
    best = torch.zeros((count, inputs.shape[1]), dtype=torch.int64, device=device)
    score = torch.full((count,), -math.inf, dtype=torch.float64, device=device)
    least = torch.full((count,), size, dtype=torch.int64, device=device)

    def check():
        """Keep the best weights of each neuron. Return the examples that a neuron gets wrong
        which is not ready."""
        whole = weights.detach().round()
        misses = torch.zeros(count, dtype=torch.int64, device=device)
        hits = torch.zeros(count, dtype=torch.int64, device=device)
        marks = []
        for begin in range(0, size, part):
            sums = inputs[begin : begin + part].float() @ whole.T
            aim = goal[begin : begin + part].float()
            bad = torch.where(aim > 0, sums > aim if quiet else sums != aim, sums > 0)
            misses += bad.sum(dim=0)
            hits += ((aim > 0) & (sums == aim)).sum(dim=0)
            marks.append(bad)
        now = torch.where(misses == 0, hits.double(), -misses.double() - 1)
        better = now > score
        best[better], score[better] = whole[better].to(torch.int64), now[better]
        least[better] = misses[better]
        late = misses > 0 if quiet else least > 0
        return torch.nonzero(torch.cat([bad[:, late].any(dim=1) for bad in marks])).ravel()

    with torch.no_grad():
        # The weights of 0 are the first ones that a neuron keeps. With `quiet` they have no
        # wrong example: a neuron with no better weights then stays silent.
        check()
    for whole in (False, True):
        optimizer = torch.optim.Adam([weights], lr=0.02)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
        mistakes = torch.zeros(0, dtype=torch.int64, device=device)
        for step in range((2 if quiet else tries) * steps if whole else steps):
            if step % 250 == 0 and (step or whole):
                with torch.no_grad():
                    mistakes = check()
                if whole and not quiet and not bool((least > 0).any()):
                    break
            index = torch.randint(size, (4096,), device=device, generator=generator)
            if len(mistakes):
                hard = torch.randint(len(mistakes), (2048,), device=device, generator=generator)
                index[:2048] = mistakes[hard]
            used = weights + (weights.round() - weights).detach() if whole else weights
            aim = goal[index].float()
            sums = inputs[index].float() @ used.T
            error = torch.where(aim > 0, sums - aim, torch.relu(sums))
            if quiet:
                error = error * torch.where(aim > 0, 1.0, QUIET**0.5)
            loss = (error**2).sum() / len(index)
            if not whole:
                loss = loss + 1e-4 * weights.abs().sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if not whole:
                schedule.step()
    with torch.no_grad():
        check()
    return best, least


def _always(inputs, goal, part=32_768):
    """Return, for each neuron and each input, the number of examples in which the neuron has
    its target and the input is 1 (neurons, inputs), and the number of examples in which each
    neuron has its target. An input that is 1 in each of them, or in none, is a condition."""
    import torch

    device = inputs.device
    hits = torch.zeros((goal.shape[1], inputs.shape[1]), dtype=torch.float64, device=device)
    total = torch.zeros(goal.shape[1], dtype=torch.float64, device=device)
    for begin in range(0, len(inputs), part):
        aim = goal[begin : begin + part].double()
        hits += aim.T @ inputs[begin : begin + part].double()
        total += aim.sum(dim=0)
    return hits, total


def _conditions(inputs, goal, answer, generator, samples):
    """Return the conditions of each neuron with a target of 0 or 1 (step 1 of `derive`): two
    tables (neurons, inputs), True where the input must be 1 and where it must be 0 for the
    target of the neuron, and which neurons have a target above 0 in an example.

    `answer` gives the targets of states: the teacher. A condition is true in each example
    in which the neuron has its target, and the neuron loses its target in each of its
    `samples` small examples when this one input changes.

    The check changes one input at a time. A small example is not the smallest one: an input
    stays if the neuron loses its target without this input alone. Thus a condition that is
    chance can stay, if each example of the neuron has it. For example: in each example of a
    neuron, a cell before its cell has the same 3 candidates. Without one of them, that cell
    has 2 candidates and gets the guess, so each of the 3 looks needed. `derive` takes a
    condition away that is false in a state of its step 3. A condition for an input of
    another group can make the groups wrong before that: `derive` then fails, and says so.
    This needs few examples of a neuron: with many, no such input is the same in each.
    """
    import torch

    device, neurons, width = inputs.device, goal.shape[1], inputs.shape[1]
    hits, total = _always(inputs, goal)
    live = total > 0
    ones, zeros = (hits == total[:, None]) & live[:, None], (hits == 0) & live[:, None]
    owners = torch.nonzero(live).ravel()
    if not len(owners):
        return ones, zeros, live
    seeds = torch.zeros((len(owners), samples), dtype=torch.int64, device=device)
    for line, neuron in enumerate(owners.tolist()):
        mine = torch.nonzero(goal[:, neuron]).ravel()
        order = torch.randperm(len(mine), device=device, generator=generator)[:samples]
        seeds[line] = mine[order][torch.arange(samples, device=device) % len(order)]
    # A small example: each input that is 1 goes to 0 if the neuron keeps its target. The
    # inputs of an example are tried in a random order.
    small = inputs[seeds.reshape(-1)].clone()
    owner = owners.repeat_interleave(samples)
    place = torch.arange(len(small), device=device)
    order = torch.rand(small.shape, device=device, generator=generator).argsort(dim=1)
    for step in range(width):
        column = order[:, step]
        rows = place[small[place, column] > 0]
        if len(rows):
            states, here = small[rows].clone(), torch.arange(len(rows), device=device)
            states[here, column[rows]] = 0
            keep = answer(states)[here, owner[rows]] > 0
            small[rows[keep], column[rows][keep]] = 0
    line_of = torch.zeros(neurons, dtype=torch.int64, device=device)
    line_of[owners] = torch.arange(len(owners), device=device)
    claimed = ones | zeros
    for number in range(samples):
        rows, columns = torch.nonzero(claimed, as_tuple=True)
        if not len(rows):
            break
        states = small[line_of[rows] * samples + number].clone()
        here = torch.arange(len(states), device=device)
        # A condition for a 1 is wrong if the small example has a 0 there.
        gone = (states[here, columns] > 0) != ones[rows, columns]
        states[here, columns] = 1 - states[here, columns]
        gone |= answer(states)[here, rows] > 0
        claimed[rows[gone], columns[gone]] = False
    return ones & claimed, zeros & claimed, live


def _groups(ones, zeros, live):
    """Return the groups of the neurons with conditions (step 2 of `derive`): a list of lists
    of neurons, or None if two neurons of a group have no conditions against each other."""
    clash = ((ones.double() @ zeros.double().T) > 0).cpu().numpy()
    share = clash | clash.T
    first = list(range(len(share)))

    def root(neuron):
        while first[neuron] != neuron:
            neuron = first[neuron]
        return neuron

    for one, other in zip(*np.nonzero(np.triu(share, 1)), strict=True):
        first[root(int(one))] = root(int(other))
    groups = {}
    for neuron in np.flatnonzero(live.cpu().numpy()).tolist():
        groups.setdefault(root(neuron), []).append(neuron)
    groups = sorted(groups.values())
    if all(share[a, b] for group in groups for a in group for b in group if a != b):
        return groups
    return None


def _alone(group_inputs, width, rng):
    """Return the states with few causes of `derive` (step 3), a table (states, inputs): one
    group alone, 2 states for each number of its inputs that are 1, and two groups alone, a
    state for each two such numbers. Which inputs of a group are 1 is random."""
    states = []
    for mine in group_inputs:
        for many in range(1, len(mine) + 1):
            for _ in range(2):
                state = np.zeros((1, width), dtype=np.int8)
                state[0, rng.choice(mine, size=many, replace=False)] = 1
                states.append(state)
    for place, mine in enumerate(group_inputs):
        for other in group_inputs[place + 1 :]:
            numbers = np.meshgrid(
                np.arange(1, len(mine) + 1), np.arange(1, len(other) + 1), indexing="ij"
            )
            part = np.zeros((numbers[0].size, width), dtype=np.int8)
            for inputs, many in zip((mine, other), numbers, strict=True):
                rank = rng.random((len(part), len(inputs))).argsort(axis=1).argsort(axis=1)
                part[:, inputs] = rank < many.reshape(-1, 1)
            states.append(part)
    return np.concatenate(states)


def _settings(side):
    """Return the settings of the counters and the kinds of `derive` (step 4) for groups with
    `side` inputs, those with the smallest numbers first. A setting is: the sum of the sizes
    of its numbers, the weight and the threshold of the two counters, the two weights of the
    two kinds, and the output of the two kinds for each number of inputs that are 1, from 0
    to `side`. Of the settings with the same outputs, only the one with the smallest numbers
    is there."""
    counts = np.arange(side + 1)
    hinges = [(sign, base) for sign in (1, -1) for base in range(-side, side + 1)]
    found = {}
    for first, second in itertools.combinations(hinges, 2):
        outputs = [np.maximum(sign * counts + base, 0) for sign, base in (first, second)]
        kinds = {}
        for one in range(-KIND_MOST, KIND_MOST + 1):
            for other in range(-KIND_MOST, KIND_MOST + 1):
                value = np.maximum(one * outputs[0] + other * outputs[1], 0)
                if value.max() == 1 and value.min() == 0:
                    key, entry = tuple(value.tolist()), (abs(one) + abs(other), (one, other))
                    kinds[key] = min(entry, kinds.get(key, entry))
        for (kind_a, (cost_a, read_a)), (kind_b, (cost_b, read_b)) in itertools.permutations(
            kinds.items(), 2
        ):
            cost = abs(first[1]) + abs(second[1]) + cost_a + cost_b
            entry = (cost, first, second, read_a, read_b)
            found[kind_a, kind_b] = min(entry, found.get((kind_a, kind_b), entry))
    return sorted((*entry, *kinds) for kinds, entry in found.items())


def _derive_form(layout):
    """Return the blocks of a chain for the method `derive`: the top, the pick blocks, the
    counters and the kinds. A chain with another form is a `ValueError`."""
    taught = [block for block in layout.blocks if block.name not in layout.inner]
    inside = [block for block in layout.blocks if block.name in layout.inner]
    upper = [block for block in inside if taught and set(block.targets) & set(taught[0].sources)]
    lower = [block for block in inside if block not in upper]
    fits = len(taught) == 1 and len(lower) == 2 and len(upper) > 0 and len(layout.given) == 1
    if fits:
        (top,), (counting, reading) = taught, lower
        picks = tuple(name for block in upper for name in block.targets)
        fits = (
            top.bias
            and not any(block.linear for block in layout.blocks)
            and set(top.sources) == {*layout.given, *picks}
            and all(len(block.targets) == 1 for block in upper)
            and all(set(block.sources) <= set(reading.targets) for block in upper)
            and counting.bias
            and counting.sources == layout.given
            and len(counting.targets) == 2
            and reading.sources == counting.targets
            and len(reading.targets) == 2
        )
    if not fits:
        text = f"The chain {layout.chain.name} of {layout.task} has no form for the method"
        raise ValueError(f"{text} `derive`.")
    return top, upper, counting, reading


def derive(layout, given, targets, ask, seed=0, device=None, report=None, steps=3000, samples=2):
    """Train a chain whose rule is "the first group of the best kind gets the target": the
    chain `guess` of Sudoku. Return the tables with the form of the model, and facts.

    The form of the chain: one block with a target (the top) reads the one given group and
    the pick blocks. The pick blocks are inner blocks side by side: each of them reads the
    groups of the kinds, and none reads another pick block. The kinds are an inner block
    that reads the two groups of the counters, and the counters are an inner block with a
    threshold that reads the given group. Each output and each target is 0 or 1. Another
    chain is a `ValueError`.

    The method needs no target of an inner neuron. It reads the given group and the targets
    of the top, and it asks the teacher `ask` (see `teacher`) for the targets of states that
    it makes itself. The steps:

    1. Conditions (`_conditions`). A neuron of the top has a condition for an input if the
       input has the same value, 1 or 0, in each example in which the neuron has its target.
       With few examples, such a value can be chance. Thus the teacher checks each condition.
       The method takes `samples` examples of the neuron and makes each of them small: each
       input that is 1 goes to 0 if the neuron keeps its target. A condition stays only if
       the neuron loses its target in each small example when this one input changes. It
       must be true in the states of step 3 too. The check changes one input at a time: see
       `_conditions` for a condition that is chance and stays.
    2. Groups (`_groups`). Two neurons of the top are in one group if a condition of one of
       them is against a condition of the other: the same input must be 1 for one and 0 for
       the other. The given group alone then tells the two apart, and one inner neuron can
       tell both that their group has the target. Each two neurons of a group must be so:
       if not, the method fails. The inputs of a group are the inputs of the conditions of
       its neurons. In the chain `guess`, a group is the neurons of one cell, and its inputs
       are the candidates of the cell: the method finds the cells from the examples. The
       target of a group is the sum of the targets of its neurons.
    3. States with few causes (`_alone`). The method makes states with one group alone and
       with two groups alone: some inputs of these groups are 1, and each other input is 0.
       The teacher gives their targets, and they join the examples. The examples of a
       training do not say for each two groups which of them comes first: these states do.
       The groups must still hold with the conditions that are true in these states, and no
       neuron may get its first target there: if not, the method fails.
    4. The counters and the kinds (`_settings`). Here the method learns no weight of its
       own for each neuron: it tries a small set of settings. This is an assumption about
       the rule: each group has two counters and two kinds, with the same weights in each
       group. A counter reads each input of its group with the same weight, 1 or -1, and has
       a threshold: its output depends on the number of inputs that are 1 only. A kind reads
       the two counters of its group with weights from -`KIND_MOST` to `KIND_MOST`, and its
       output is 0 or 1. The settings with the smallest numbers come first. A setting can
       work only if the kinds of the groups decide which group has the target, in each
       example: a test with no fit.
    5. The pick blocks, for a setting that passes the test (`_fit`). The neurons of the
       first pick block learn the targets of the groups. A neuron may stay silent where its
       target is 1, but it must not fire where it is 0. What a block leaves is the target of
       the next block, and the last block must give its targets exactly. This is the order
       of the fits only: in the model, no pick block reads another one. The first setting
       with which no target is left is the result.
    6. The top. A neuron fires if the pick neurons of its group give 1 and each of its
       conditions holds: weights of 1 and -1 and a threshold, with no fit.

    The steps 1, 2 and 6 use no gradient, as `build`. The inner neurons of a group have the
    same place in each of their groups: the method puts them there.

    The facts: `rounds` has the number of wrong examples, among the examples and the states
    of step 3. `groups`, `asked` (the states of which the teacher gave the targets), `made`
    (the states of step 3), `settings` (the settings with a fit) and `setting` (the numbers
    of the result) say more. If a step fails, or if the result gets an example or a state of
    step 3 wrong, each weight is 0 and `failed` says why.
    `report` gets the number of examples with a target that is left after the fits of a
    setting.
    """
    import torch

    layout = layout.narrow()
    top, upper, counting, reading = _derive_form(layout)
    device = trained._device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    rng, source = np.random.default_rng(seed), layout.given[0]

    def binary(values, part=65_536):
        """Return a table of 0 and 1 with small whole numbers. Another value is a
        `ValueError`: the change of the kind of the numbers would hide it."""
        values = np.asarray(values)
        for begin in range(0, len(values), part):
            piece = values[begin : begin + part]
            if not ((piece == 0) | (piece == 1)).all():
                raise ValueError("The method `derive` needs outputs and targets of 0 and 1.")
        return torch.as_tensor(values.astype(np.int8, copy=False), device=device)

    inputs, goal = binary(given[source]), binary(targets[top.name])
    facts = {"groups": 0, "asked": 0, "made": 0, "settings": 0}
    tables = {block.name: np.zeros(layout.shape(block), dtype=np.int64) for block in layout.blocks}

    def answer(states):
        """Return the targets of the top for some states: ask the teacher."""
        states = states.cpu().numpy() if torch.is_tensor(states) else states
        facts["asked"] += len(states)
        return binary(ask({source: states})[top.name])

    def end(failed=None):
        """Return the tables and the facts. Tables with a wrong example are a failure too."""
        for last in (False, True):
            if failed is not None:
                facts["failed"] = failed
                for table in tables.values():
                    table[:] = 0
            missed = wrong(layout, tables, {source: inputs}, {top.name: goal}, device)
            if failed is not None or missed == 0 or last:
                break
            failed = f"The weights get {missed} of the examples and the made states wrong."
        facts["rounds"] = [missed]
        narrow, facts["in_use"] = _narrow(layout, tables)
        return narrow, facts

    def inputs_of(groups):
        """Return the inputs of each group, or None if an input is in two groups or a group
        has no input."""
        either = (ones | zeros).cpu().numpy()
        found = [np.flatnonzero(either[group].any(axis=0)) for group in groups]
        every = np.concatenate(found)
        if len(np.unique(every)) < len(every) or not all(len(mine) for mine in found):
            return None
        return found

    # 1 and 2. The conditions of each neuron of the top, and the groups.
    ones, zeros, live = _conditions(inputs, goal, answer, generator, samples)
    groups = _groups(ones, zeros, live)
    if not groups:
        return end("No groups: no neuron has a target, or two neurons of a group can fire.")
    group_inputs = inputs_of(groups)
    if group_inputs is None:
        return end("An input is in two groups, or a group has no input.")
    names = (*counting.targets, *reading.targets, *(block.targets[0] for block in upper))
    if len(groups) > min(layout.width[name] for name in names):
        return end("There are more groups than places for the inner neurons of a kind.")
    facts["groups"] = count = len(groups)

    # 3. The states with one group alone and with two groups alone join the examples. A
    # condition must be true in them too: this takes away what was chance in the examples.
    states = torch.as_tensor(_alone(group_inputs, inputs.shape[1], rng), device=device)
    facts["made"] = len(states)
    inputs, goal = torch.cat([inputs, states]), torch.cat([goal, answer(states)])
    hits, times = _always(states, goal[-len(states) :])
    if bool((times > 0)[~live].any()):
        return end("A state of step 3 gives a target to a neuron with no target in an example.")
    ones, zeros = ones & (hits == times[:, None]), zeros & (hits == 0)
    # The groups were made with the conditions of step 1: they must hold with those that
    # are left.
    if _groups(ones, zeros, live) != groups:
        return end("The states of step 3 take away a condition that the groups need.")
    group_inputs = inputs_of(groups)
    if group_inputs is None:
        return end("An input is in two groups, or a group has no input.")
    total, part = len(inputs), 32_768
    parts = [slice(begin, begin + part) for begin in range(0, total, part)]
    left = torch.stack(
        [goal[:, torch.as_tensor(group, device=device)].sum(dim=1) for group in groups], dim=1
    )
    if int(left.max()) > 1 or int(left.sum(dim=1).max()) > 1:
        return end("Two neurons of a group, or two groups, have a target in one example.")
    left = left.to(torch.int8)
    label = torch.where(left.any(dim=1), left.argmax(dim=1) + 1, 0)
    number = torch.stack(
        [
            inputs[:, torch.as_tensor(mine, device=device)].sum(dim=1).to(torch.int16)
            for mine in group_inputs
        ],
        dim=1,
    )

    def decide(kinds):
        """Return if the kinds of the groups decide which group has the target, in each
        example. The kinds of an example are a row of numbers with 2 bits for each group."""
        code = torch.as_tensor(np.array(kinds[0]) * 2 + np.array(kinds[1]), device=device)
        words = []
        for begin in range(0, count, 31):
            shifts = 2 * torch.arange(min(31, count - begin), device=device)
            lines = [code[number[piece, begin : begin + 31].long()] << shifts for piece in parts]
            words.append(torch.cat([line.sum(dim=1) for line in lines]))
        _, which = torch.unique(torch.stack(words, dim=1), dim=0, return_inverse=True)
        low = torch.full((int(which.max()) + 1,), count + 1, dtype=torch.int64, device=device)
        high = torch.zeros_like(low)
        low.scatter_reduce_(0, which, label, reduce="amin")
        high.scatter_reduce_(0, which, label, reduce="amax")
        return bool((low == high).all())

    def picks(kinds):
        """Return the weights of the pick blocks for the outputs of the kinds, or None if
        they do not give the targets of the groups, and the number of examples in which a
        target is left."""
        outputs = {}
        for name, kind in zip(reading.targets, kinds, strict=True):
            kind = torch.as_tensor(kind, dtype=torch.int8, device=device)
            outputs[name] = torch.cat([kind[number[piece].long()] for piece in parts])
        rest, found = left, {}
        for block in upper:
            values = [outputs[name] for name in block.sources]
            if block.bias:
                values.append(torch.ones((total, 1), dtype=torch.int8, device=device))
            values = torch.cat(values, dim=1)
            quiet = block is not upper[-1]
            weights, _ = _fit(values, rest, generator, quiet=quiet, steps=steps)
            fires = [torch.relu(values[piece].double() @ weights.double().T) for piece in parts]
            # The check comes before the small numbers: a large output would wrap there.
            pieces = zip(fires, parts, strict=True)
            if any(bool((fire > rest[piece]).any()) for fire, piece in pieces):
                return None, total
            fires = torch.cat([fire.to(torch.int8) for fire in fires])
            rest, found[block.name] = rest - fires, weights.cpu().numpy()
        stay = int(rest.any(dim=1).sum())
        return (found if stay == 0 else None), stay

    # 4 and 5. The first setting of the counters and the kinds with which the pick blocks fit.
    side, chosen, tested = max(len(mine) for mine in group_inputs), None, {}
    for cost, first, second, read_a, read_b, kind_a, kind_b in _settings(side):
        if (kind_a, kind_b) not in tested:
            tested[kind_a, kind_b] = decide((kind_a, kind_b))
        if not tested[kind_a, kind_b]:
            continue
        facts["settings"] += 1
        found, stay = picks((kind_a, kind_b))
        if report is not None:
            fact = {"step": facts["settings"], "part": "derive", "loss": 0.0, "mistakes": stay}
            report(fact)
        if found is not None:
            chosen = [list(first), list(second)], [list(read_a), list(read_b)]
            facts["setting"] = {"cost": cost, "counters": chosen[0], "kinds": chosen[1]}
            break
    if chosen is None:
        return end("No setting of the counters and the kinds fits.")

    # The tables. The neurons of the group g are in the place g of each of their groups.
    line = np.arange(count)
    for (begin, _), (sign, base) in zip(layout.rows(counting).values(), chosen[0], strict=True):
        for place, mine in enumerate(group_inputs):
            tables[counting.name][begin + place, mine] = sign
            tables[counting.name][begin + place, -1] = base
    columns = layout.columns(reading)
    for (begin, _), weights in zip(layout.rows(reading).values(), chosen[1], strict=True):
        for (first, _), weight in zip(columns.values(), weights, strict=True):
            tables[reading.name][begin + line, first + line] = weight
    for block in upper:
        table, columns = tables[block.name], layout.columns(block)
        for place, name in enumerate(block.sources):
            first = columns[name][0]
            table[:count, first : first + count] = found[block.name][:, place * count :][:, :count]
        if block.bias:
            table[:count, -1] = found[block.name][:, -1]
    # 6. The top: the pick neurons of the group, and the conditions of the neuron.
    table, columns = tables[top.name], layout.columns(top)
    need, never = ones.cpu().numpy(), zeros.cpu().numpy()
    first = columns[source][0]
    for place, group in enumerate(groups):
        for neuron in group:
            table[neuron, first + np.flatnonzero(need[neuron])] = 1
            table[neuron, first + np.flatnonzero(never[neuron])] = -1
            for block in upper:
                table[neuron, columns[block.targets[0]][0] + place] = 1
            table[neuron, -1] = -int(need[neuron].sum())
    return end()


@dataclasses.dataclass(frozen=True)
class Sites:
    """The sites of a chain, for the method "shared". A **site** is a place where the same
    work is done: a cell of the Sudoku, or a cell of the maze.

    `spots` has the position of each site (sites, dimensions): whole numbers. `site` and
    `kind` are dictionaries from the name of a group to a number for each neuron of the
    group: its site, and its kind in the site. Two neurons with the same kind do the same
    work in two sites. A neuron of no site has -1 in both: each of its weights is 0. A given
    group or a group with a target that is in neither dictionary has no sites: each of its
    neurons is one for all sites (`can_move` of the maze). A group of inner neurons is in
    neither: `_ties` gives each site the same number of its neurons, and no site to the
    neurons of a block of `Chain.plain`.

    A neuron of a given group can be in more than one site: a candidate of a Sudoku is in
    its cell, and in its row, its column and its box with its digit (`_cause_sites`).
    `site` and `kind` of such a group are tables (neurons, the most sites of a neuron): a
    line has the sites of a neuron and its kind in each of them, and -1 in both where the
    neuron has fewer sites. An inner neuron then reads the neurons of its own site, and a
    weight has the kind that the neuron that it reads has in this site. Only a block whose
    neurons have one site each reads such a group, and no block of `wide` or of `alike`.
    """

    spots: np.ndarray
    site: dict
    kind: dict


def _spots(sites):
    """Return the positions of the sites as whole numbers (sites, dimensions). A position
    that is no whole number, and two sites with one position, are a `ValueError`: the offset
    between two sites must say which two sites they are."""
    raw = np.asarray(sites.spots)
    raw = raw.reshape(len(raw), -1)
    spots = raw.astype(np.int64)
    if (spots != raw).any() or (len(spots) and len(np.unique(spots, axis=0)) < len(spots)):
        text = "The positions of the sites must be whole numbers"
        raise ValueError(f"{text}, and no two sites can have one position.")
    return spots


class _Tie:
    """The sharing of the weights of one table. Each weight has a class, and each weight of a
    class has the same value. A weight of no class (-1 in `ids`) is 0."""

    def __init__(self, ids, count, device):
        import torch

        flat = np.where(ids < 0, count, ids).ravel()
        found, first = np.unique(flat, return_index=True)
        firsts = np.zeros(count + 1, dtype=np.int64)
        firsts[found] = first
        self.shape, self.classes = ids.shape, count
        self.ids = torch.as_tensor(flat, device=device)
        self.first = torch.as_tensor(firsts, device=device)
        self.sizes = torch.bincount(self.ids, minlength=count + 1).clamp(min=1).float()
        # The weights of each class, side by side: the place after the last weight of the
        # table is the filler, and its value is 0. A sum over them has one order of the
        # numbers on each device, so two runs with one seed give the same weights.
        real = np.flatnonzero(flat < count)
        order = real[np.argsort(flat[real], kind="stable")]
        sizes = np.bincount(flat[real], minlength=count)
        members = np.full((count, int(sizes.max(initial=1))), flat.size, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        members[flat[order], np.arange(len(order)) - starts[flat[order]]] = order
        self.members = torch.as_tensor(members, device=device)
        part = 1.0 / self.sizes
        part[count] = 0
        # The share of each weight in its class: the sum over a class is 1.
        self.part = part[self.ids].reshape(ids.shape)
        # The first weights of a neuron are larger if it reads few of its columns.
        free = np.maximum((ids >= 0).sum(axis=1), 1)
        fan = np.sqrt(ids.shape[1] / free)
        self.fan = torch.as_tensor(fan, dtype=torch.float32, device=device)

    def mean(self, values):
        """Return the table in which each weight is the mean of its class."""
        import torch

        flat = torch.cat([values.reshape(-1), values.new_zeros(1)])
        total = flat[self.members].sum(dim=1) / self.sizes[:-1].to(values.dtype)
        total = torch.cat([total, values.new_zeros(1)])
        return total[self.ids].reshape(self.shape)

    def first_of(self, values):
        """Return the table in which each weight is the first weight of its class."""
        chosen = values.reshape(-1)[self.first].clone()
        chosen[-1] = 0
        return chosen[self.ids].reshape(self.shape)


def _mass(table, tie=None, per_weight=False):
    """Return the sum of the sizes of the weights of a table, for the cost of the size of a
    weight. With shared weights (`tie`), a class counts one time: its weights have one value.
    With `per_weight`, each weight of a class counts. A weight of no class is 0."""
    if tie is None or per_weight:
        return table.abs().sum()
    return (table.abs() * tie.part).sum()


def _sited(layout, sites, name):
    """Return if the neurons of a group have sites: an inner group that is no group of a
    block of `Chain.plain`, or a group of the sites."""
    return (name in layout.made and name not in layout.plain) or name in sites.site


def _about(layout, sites, name, block=None, many=False):
    """Return the site and the kind of each neuron of a group (see `_ties`): -1 in both for a
    neuron with no weight, and -1 as the site of each neuron of a group with no sites. With
    `block`, the kind is the one that this block sees when it reads the group: a block of
    `alike` of the chain sees one kind of given neuron in a site.

    A given group whose neurons are in more than one site (`Sites`) has two tables (neurons,
    sites of a neuron). `many` says that the caller reads such tables: else this group is a
    `ValueError`."""
    chain, count, width = layout.chain, len(sites.spots), layout.width[name]
    if block is not None and layout.among(block, chain.alike) and name in sites.site:
        site, kind = _about(layout, sites, name)
        return site, np.where((kind >= 0) & (name not in layout.made), 0, kind)
    tight = {
        target
        for block in layout.blocks
        if layout.among(block, chain.tight)
        for target in block.targets
    }
    if name in layout.plain:
        # A neuron of a block of `plain` has no site: it is a kind of its own.
        return np.full(width, -1), np.arange(width)
    if name in layout.made:
        if not count or width % count:
            text = f"The group {name} has {width} neurons: this is no whole number of"
            raise ValueError(f"{text} neurons for each of the {count} sites.")
        index = np.arange(width)
        site, kind = index % count, index // count
        if name in tight:
            if layout.slots[name] < count:
                # No neuron of the group would have a weight.
                text = f"The group {name} of a block of `tight` has {layout.slots[name]}"
                raise ValueError(f"{text} places in the model: fewer than the {count} sites.")
            # A spare neuron of a block of `tight` has no weight.
            spare = kind >= layout.slots[name] // count
            site, kind = np.where(spare, -1, site), np.where(spare, -1, kind)
        return site, kind
    if name not in sites.site:
        return np.full(width, -1), np.arange(width)
    site, kind = np.asarray(sites.site[name]), np.asarray(sites.kind[name])
    if site.ndim == 2 and site.shape == kind.shape and len(site) == width:
        if not many or name not in layout.given:
            text = f"The neurons of the group {name} are in more than one site: only a block"
            raise ValueError(f"{text} with sites that is no block of `wide` or `alike` reads it.")
        ranked = np.sort(site, axis=1)
        if ((ranked[:, 1:] == ranked[:, :-1]) & (ranked[:, 1:] >= 0)).any():
            raise ValueError(f"A neuron of the group {name} is in one site two times.")
    elif site.shape != (width,) or kind.shape != (width,):
        raise ValueError(f"The sites do not have a number for each neuron of {name}.")
    if ((site < 0) != (kind < 0)).any() or site.max(initial=-1) >= count:
        raise ValueError(f"The sites of the group {name} are not sites of the chain.")
    return site, kind


def _ties(layout, sites, device):
    """Return the sharing of the weights of each table of a chain (`_Tie`), and two numbers
    for each line of the table of each inner block: its site, and its kind. Two neurons of
    an inner block with the same kind have the same weights in two sites.

    The class of a weight is: the group and the kind of the neuron that reads, the group and
    the kind of the neuron that it reads, and the offset between the positions of their
    sites. A block that is not in `wide` of the chain reads its own site only: each weight
    with another offset is 0. A weight of a block of `wide` with an offset above `reach` of
    the chain is 0. A neuron with no sites has the offset 0 to each neuron. For a block of
    `alike` of the chain, each given neuron of a site has the same kind.

    A given neuron can be in more than one site (`Sites`). A neuron that reads it has a
    weight for it if one of these sites is its own, and the kind of the given neuron is
    the one of this site. A block of `wide`, and a block with a neuron of no site, cannot
    read such a group: a `ValueError`.

    A group of inner neurons with a width of `kinds` times the number of sites has `kinds`
    neurons in each site: the neuron `i` is in the site `i % sites` and has the kind
    `i // sites`. Another width is a `ValueError`. In a block of `tight` of the chain, only
    the kinds that the model has places for have weights. A neuron of a block of `plain` of
    the chain has no site, and it is a kind of its own: in the two numbers of the lines, it
    counts as a neuron of the site 0.
    """
    import torch

    chain = layout.chain
    spots = _spots(sites)
    span = 2 * int(np.abs(spots).max()) + 1 if spots.size else 1
    names = list(layout.width)

    def joined(groups, bias, block=None, many=False):
        """Return the number of the group, the site, the kind, and if it has sites, for
        each neuron of some groups side by side. The threshold is one more neuron. With
        `block`, the kinds are those that the block sees. With `many`, the site and the
        kind are tables (neurons, the most sites of a neuron), with -1 in both where a
        neuron has fewer sites."""
        parts = [
            (names.index(name), *_about(layout, sites, name, block, many), name)
            for name in groups
        ]
        number = [np.full(len(site), index) for index, site, _, _ in parts]
        site = [site for _, site, _, _ in parts]
        kind = [kind for _, _, kind, _ in parts]
        placed = [np.full(len(site), _sited(layout, sites, name)) for _, site, _, name in parts]
        if bias:
            number.append(np.array([len(names)]))
            site.append(np.array([-1]))
            kind.append(np.array([0]))
            placed.append(np.array([False]))
        if many:
            most = max(1 if part.ndim == 1 else part.shape[1] for part in site)

            def table(part):
                part = part.reshape(len(part), -1)
                return np.pad(part, ((0, 0), (0, most - part.shape[1])), constant_values=-1)

            site, kind = [table(part) for part in site], [table(part) for part in kind]
        return tuple(np.concatenate(part) for part in (number, site, kind, placed))

    ties, apart, same = {}, {}, {}
    for block in layout.blocks:
        t_name, t_site, t_kind, t_placed = joined(block.targets, False)
        s_name, s_sites, s_kinds, s_placed = joined(block.sources, block.bias, block, True)
        if (s_kinds[:, 1:] >= 0).any() and (
            layout.among(block, chain.wide) or not t_placed.all()
        ):
            text = f"The block {block.name} reads a group whose neurons are in more than one"
            text = f"{text} site: it is a block of `wide`, or a neuron of it has no site."
            raise ValueError(text)
        both = t_placed[:, None] & s_placed[None, :]
        kinds = int(max(t_kind.max(initial=0), s_kinds.max(initial=0))) + 1
        if ((len(names) + 1) * kinds) ** 2 * (2 * span + 1) ** spots.shape[1] >= 2**62:
            # Two classes would get one number.
            raise ValueError("The positions of the sites are too far apart for the classes.")
        allowed = np.zeros((len(t_name), len(s_name)), dtype=bool)
        code = np.zeros(allowed.shape, dtype=np.int64)
        # One turn for each site that a neuron of a source can have: one turn if each
        # neuron is in one site. A reader has a weight for a neuron in the turn of the site
        # that is its own, so no weight has two turns.
        for s_site, s_kind in zip(s_sites.T, s_kinds.T, strict=True):
            fits = (t_kind >= 0)[:, None] & (s_kind >= 0)[None, :]
            mine = (t_name * kinds + np.maximum(t_kind, 0))[:, None] * (len(names) + 1)
            mine = (mine + s_name[None, :]) * kinds + np.maximum(s_kind, 0)[None, :]
            for dimension in range(spots.shape[1]):
                there = spots[np.maximum(s_site, 0), dimension][None, :]
                here = spots[np.maximum(t_site, 0), dimension][:, None]
                offset = np.where(both, there - here, 0)
                if not layout.among(block, chain.wide):
                    fits &= offset == 0
                elif chain.reach is not None:
                    fits &= np.abs(offset) <= chain.reach
                mine = mine * (2 * span + 1) + (offset + span)
            code = np.where(fits, mine, code)
            allowed |= fits
        ids = np.full(code.shape, -1, dtype=np.int64)
        values, inverse = np.unique(code[allowed], return_inverse=True)
        ids[allowed] = inverse.ravel()
        ties[block.name] = _Tie(ids, len(values), device)
        if block.name in layout.inner:
            if set(block.targets) & layout.plain:
                # The neurons with no sites are apart as the neurons of one site are.
                t_site = np.zeros_like(t_site)
            apart[block.name] = torch.as_tensor(t_site, dtype=torch.float32, device=device)
            _, sort = np.unique(t_name * kinds + t_kind, return_inverse=True)
            same[block.name] = torch.as_tensor(sort.ravel(), device=device)
    return ties, apart, same


def _grid_sites(layout, rows, columns):
    """Return the sites of a chain of the maze: a site is a cell of the grid, and its position
    is its row and its column. The grid is given: it does not come from the examples. Each
    given group and each group with a target with one neuron for each cell has the sites."""
    cell = np.arange(rows * columns)
    return _cell_sites(layout, np.stack([cell // columns, cell % columns], axis=1))


def _cell_sites(layout, spots):
    """Return the sites of a chain of the maze for the positions `spots` of the cells
    (cells, 2): a site is a cell. Each given group and each group with a target with one
    neuron for each cell has the sites."""
    cells = len(spots)
    cell = np.arange(cells)
    taught = [n for b in layout.blocks if b.name not in layout.inner for n in b.targets]
    names = [name for name in (*layout.given, *taught) if layout.width[name] == cells]
    site = dict.fromkeys(names, cell)
    return Sites(spots, site, dict.fromkeys(names, np.zeros(cells, dtype=np.int64)))


def _link_sites(layout, links, rows, columns):
    """Return the sites of a chain of the maze from the links of the ways of a lesson
    (`maze_answers.links`): a site is a cell, and its position is the row and the column
    that the links give it (`maze_answers.grid_of`). The rows and the columns of the model
    give no position. They are read for two checks: the links are for as many cells as the
    model has, and the grid of the links has as many rows and as many columns as the model.
    Links can be a grid of another form: those of a way through each of 12 cells are one
    line of 12 cells, and not the 3 rows and 4 columns of a model. With such sites the
    weights would be shared between the wrong cells. If the links are no grid, or a grid
    of another form than the model, the result is None and the reason."""
    if links is None:
        text = "The sites `links` of the maze come from the links of the ways of a lesson"
        raise ValueError(f"{text}, and none are given.")
    if len(links) != rows * columns:
        raise ValueError("The links are for another number of cells than the model has.")
    try:
        spots = maze_answers.grid_of(links)
    except maze_answers.NoGrid as error:
        return None, str(error)
    found = [int(spots[:, axis].max()) + 1 for axis in (0, 1)]
    if found != [rows, columns]:
        text = f"The links are a grid of {found[0]} by {found[1]} cells, and not of"
        return None, f"{text} {rows} by {columns}."
    return _cell_sites(layout, spots), None


# The sites that the order of the neurons of the model gives (`_counted_sites`), by task and
# name: the number of sites for the sizes of a model, and if the sites repeat in a group. The
# digits of a Sudoku repeat: the neuron i of a group with a neuron for each candidate is the
# digit i % side of its cell. The neurons of one cell of a Sudoku are side by side in such a
# group, and so are those of one variable of SAT.
COUNTED = {
    ("sudoku", "digits"): (lambda size: size.order**2, True),
    ("sudoku", "cells"): (lambda size: size.order**4, False),
    ("sat", "variables"): (lambda size: size.variables, False),
    ("sat", "clauses"): (lambda size: size.clauses, False),
}


def _counted_sites(layout, count, repeat):
    """Return sites that the order of the neurons of the model gives: `count` sites, with
    their numbers as their positions. With `repeat`, the neuron i of a group is of the site
    i % count, and its kind is i // count: the sites repeat. Else the neurons of a site are
    side by side: in a group with n neurons for each site, the neuron i is of the site
    i // n, and its kind is i % n. This is for the given groups and the groups with a
    target. A group whose number of neurons is no whole number of times `count` has no sites
    (`Sites`). The sites do not come from the examples: the order of the neurons is given.
    Fewer than 1 site is a `ValueError`.

    The function reads the number of the neurons of a group only. A group with a whole
    number of times `count` neurons in another order would get wrong sites: 81 neurons, one
    for each cell, with 9 digits as the sites. No chain of `SHARED_CHAINS` reads such a
    group: the hand-written weights of each of them have one value in each class of weights
    (`tests/test_inner.py`)."""
    if count < 1:
        raise ValueError("A chain has 1 site or more.")
    taught = [n for b in layout.blocks if b.name not in layout.inner for n in b.targets]
    site, kind = {}, {}
    for name in (*layout.given, *taught):
        width = layout.width[name]
        if width % count:
            continue
        index, each = np.arange(width), width // count
        site[name] = index % count if repeat else index // each
        kind[name] = index // count if repeat else index % each
    return Sites(np.arange(count)[:, None], site, kind)


# The groups of SAT that have sites with the sites "causes" (`_formula_sites`): those with
# a neuron for each literal, and those with a neuron for each cause of the answers. A
# person wrote these two lists, and the order of the neurons gives which neuron of a group
# is which literal or which cause. What the answers give is which literals are one site.
LITERAL_GROUPS = ("alive", "force", "false", "trail")
CAUSE_GROUPS = ("pick", "decide", "undecide")


def _formula_sites(layout, causes, variables):
    """Return the sites of a chain of SAT from the causes of the answers of a lesson
    (`sat_answers.causes`). A site is a cause: the literals of one variable. The causes are
    in the order of the smallest literal of each one, and the position of a site is its
    number in this order.

    - A group with a neuron for each literal (`LITERAL_GROUPS`): the neuron number i is the
      literal number i. It is of the site of the cause of this literal, and its kind is
      the place of the literal in the cause, the smaller literal first.
    - A group with a neuron for each cause (`CAUSE_GROUPS`): the neuron number n is of the
      cause number n, as the targets of the causes have it (`sat_answers.cause_roles`).
    - Each other group has no sites, whatever its number of neurons: a group with a neuron
      for each clause of a model with twice as many clauses as variables is no group of
      the literals.

    With the two literals of each variable as the causes, these are the sites "variables"
    of `_counted_sites` for these groups. Causes of another form are a `ValueError`: a
    literal is a whole number of a literal of the model, each literal of the model is in
    one cause, each cause has two literals, and there are as many causes as the model has
    variables. The form is checked before a literal is read as a number. A lesson with
    other causes fails before (`formula_causes`). A group of the two lists with another
    number of neurons than the literals or the causes is a `ValueError` too.
    """
    literals = 2 * variables
    causes = [list(cause) for cause in causes]
    reason = sat_answers.cause_form(causes, literals)
    if reason is None and (len(causes) != variables or {len(cause) for cause in causes} != {2}):
        reason = "A cause is a pair of literals, one for each variable of the model."
    if reason is not None:
        raise ValueError(f"The causes give no sites: {reason}")
    found = sorted(sorted(int(literal) for literal in cause) for cause in causes)
    of_site, of_kind = np.zeros(literals, dtype=np.int64), np.zeros(literals, dtype=np.int64)
    for number, cause in enumerate(found):
        of_site[cause] = number
        of_kind[cause] = np.arange(len(cause))
    taught = [n for b in layout.blocks if b.name not in layout.inner for n in b.targets]
    site, kind = {}, {}
    for name in (*layout.given, *taught):
        if name not in LITERAL_GROUPS and name not in CAUSE_GROUPS:
            continue
        count = literals if name in LITERAL_GROUPS else variables
        if layout.width[name] != count:
            text = f"The group {name} has {layout.width[name]} neurons, and the causes give"
            raise ValueError(f"{text} sites for {count}.")
        if name in LITERAL_GROUPS:
            site[name], kind[name] = of_site, of_kind
        else:
            site[name] = np.arange(variables)
            kind[name] = np.zeros(variables, dtype=np.int64)
    return Sites(np.arange(variables)[:, None], site, kind)


def _found_sites(layout, given, targets, ask, seed=0, device=None, samples=2):
    """Find the sites of a chain from its examples, with the steps 1 to 3 of `derive`: the
    conditions of each neuron with a target, the groups of these neurons, and the states with
    one group and with two groups alone. A group is a site. The position of a site is its
    number in the order of the groups, and the kind of a neuron is its number in its group:
    the neurons and the inputs of a group are in the order of the model.

    The chain must have one given group and one block with a target, with outputs and
    targets of 0 and 1: another chain is a `ValueError`. `ask` is the teacher (`teacher`).

    Return the sites, the examples with the states of step 3 at their end (the given outputs
    and the targets), and facts: `sites`, `asked` and `made`. If a step fails, the sites are
    None and the fact `failed` says why. The search also fails if the groups do not have
    the same number of neurons and of inputs, or if a given neuron is the input of no group:
    examples with a target in a part of the sites only give a part of the groups, and a
    given neuron of another site would then get no weight.
    """
    import torch

    taught = [block for block in layout.blocks if block.name not in layout.inner]
    if len(taught) != 1 or len(taught[0].targets) != 1 or len(layout.given) != 1:
        text = f"The chain {layout.chain.name} of {layout.task} does not have one given group"
        raise ValueError(f"{text} and one group with a target: its sites cannot be found.")
    (top,), source = taught, layout.given[0]
    device = trained._device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)

    inputs, goal = _zero_one(given[source], device), _zero_one(targets[top.name], device)
    facts = {"sites": 0, "asked": 0, "made": 0}

    def answer(states):
        states = states.cpu().numpy() if torch.is_tensor(states) else states
        facts["asked"] += len(states)
        return _zero_one(ask({source: states})[top.name], device)

    def end(failed):
        return None, given, targets, facts | {"failed": failed}

    def inputs_of(groups):
        either = (ones | zeros).cpu().numpy()
        found = [np.flatnonzero(either[group].any(axis=0)) for group in groups]
        every = np.concatenate(found)
        if len(np.unique(every)) < len(every) or not all(len(mine) for mine in found):
            return None
        return found

    ones, zeros, live = _conditions(inputs, goal, answer, generator, samples)
    groups = _groups(ones, zeros, live)
    if not groups:
        return end("No groups: no neuron has a target, or two neurons of a group can fire.")
    group_inputs = inputs_of(groups)
    if group_inputs is None:
        return end("An input is in two groups, or a group has no input.")
    states = torch.as_tensor(_alone(group_inputs, inputs.shape[1], rng), device=device)
    asked = answer(states)
    hits, times = _always(states, asked)
    if bool((times > 0)[~live].any()):
        return end("A state of step 3 gives a target to a neuron with no target in an example.")
    ones, zeros = ones & (hits == times[:, None]), zeros & (hits == 0)
    if _groups(ones, zeros, live) != groups:
        return end("The states of step 3 take away a condition that the groups need.")
    group_inputs = inputs_of(groups)
    if group_inputs is None:
        return end("An input is in two groups, or a group has no input.")
    if len({len(group) for group in groups}) > 1 or len({len(m) for m in group_inputs}) > 1:
        return end("The groups do not have the same number of neurons and of inputs.")
    if sum(len(mine) for mine in group_inputs) < inputs.shape[1]:
        return end("A given neuron is the input of no group.")
    facts |= {"sites": len(groups), "made": len(states)}
    aim = top.targets[0]
    site = {name: np.full(layout.width[name], -1) for name in (source, aim)}
    kind = {name: np.full(layout.width[name], -1) for name in (source, aim)}
    for number, (group, mine) in enumerate(zip(groups, group_inputs, strict=True)):
        site[aim][group], kind[aim][group] = number, np.arange(len(group))
        site[source][mine], kind[source][mine] = number, np.arange(len(mine))
    sites = Sites(np.arange(len(groups))[:, None], site, kind)
    more = {source: np.concatenate([np.asarray(given[source]), states.cpu().numpy()])}
    goals = {top.name: np.concatenate([np.asarray(targets[top.name]), asked.cpu().numpy()])}
    return sites, more, goals, facts


def _zero_one(values, device, part=65_536):
    """Return outputs or targets of 0 and 1 as a table of small whole numbers on a device.
    Another value is a `ValueError`: the searches for sites need outputs and targets of 0
    and 1."""
    import torch

    values = np.asarray(values)
    for begin in range(0, len(values), part):
        piece = values[begin : begin + part]
        if not ((piece == 0) | (piece == 1)).all():
            raise ValueError("The search for sites needs outputs and targets of 0 and 1.")
    return torch.as_tensor(values.astype(np.int8, copy=False), device=device)


def _cause_form(layout):
    """Return the block with a target and the name of the given group of a chain whose sites
    can be causes: one given group, and one block with a target that has one neuron.
    Another chain is a `ValueError`."""
    taught = [block for block in layout.blocks if block.name not in layout.inner]
    if len(taught) != 1 or len(taught[0].targets) != 1 or len(layout.given) != 1:
        text = f"The chain {layout.chain.name} of {layout.task} does not have one given group"
        raise ValueError(f"{text} and one group with a target: its causes cannot be found.")
    (top,), source = taught, layout.given[0]
    if layout.width[top.targets[0]] != 1:
        text = f"The chain {layout.chain.name} of {layout.task} does not have one neuron"
        raise ValueError(f"{text} with a target: its causes cannot be found.")
    return top, source


def _sites_of_causes(members, source, width):
    """Return the sites of causes: `members` (causes, neurons) has the given neurons of each
    cause, of the group `source` with `width` neurons. The number of a site is the number
    of its cause, and the kind of a given neuron in a site is its number among the neurons
    of the cause. A given neuron can be in more than one cause (`Sites`)."""
    most = int(np.bincount(members.ravel(), minlength=width).max())
    site = np.full((width, most), -1, dtype=np.int64)
    kind = np.full((width, most), -1, dtype=np.int64)
    filled = np.zeros(width, dtype=np.int64)
    for number, cause in enumerate(members):
        site[cause, filled[cause]] = number
        kind[cause, filled[cause]] = np.arange(len(cause))
        filled[cause] += 1
    return Sites(np.arange(len(members))[:, None], {source: site}, {source: kind})


def _cause_sites(
    layout, given, targets, ask, seed=0, device=None, walks=256, random=65_536
):
    """Find the sites of a chain with one neuron with a target that is 0 if each given neuron
    of some set is 0, and 1 else. Such a set is a **cause**, and each cause is a site. The
    neuron `sound` of Sudoku is 0 if a cell has no candidate, or if a row, a column or a box
    has no place for a digit: the candidates of the cell, and those of the digit in the
    cells of the row, the column or the box, are a cause.

    `ask` is the teacher (`teacher`). The search:

    1. The teacher must give 1 for the state with each given neuron at 1, and 0 for the
       state with each at 0. It also gives the targets of `random` random states: each
       has its own share of neurons at 1, from none to all. A cause that is 0 in no
       example, or only together with another cause, can be 0 alone in such a state.
    2. A walk starts at a state with a target of 0 in which no cause that is known so far
       is 0: an example or a random state. It goes through the given neurons that are 0 in
       a random order, and makes each of them 1 if the teacher still gives 0 then. The
       neurons that are 0 at the end are a cause, if the target has this form of rule:
       with one more of them at 1, the target is 1. This set is new, because the walk
       makes no neuron 0. `walks` walks go at one time (one or more: else a
       `ValueError`), and new walks start until each such state has a cause that is 0.
    3. The causes must give the target of each example and of each state that the teacher
       got in the steps 1 and 2, the states of the walks too: 0 if a cause is 0 in it, and
       1 else. The teacher must give 0 for the state with one cause at 0 and each other
       given neuron at 1, and 1 for this state with one neuron of the cause at 1.

    The number of a site is the number of its cause in the order of the neurons of the
    causes, and the kind of a given neuron in a site is its number among the neurons of
    the cause, in the order of the model. A given neuron can be in more than one cause
    (`Sites`).

    The chain must have one given group and one block with a target, with one neuron and
    with outputs and targets of 0 and 1: another chain is a `ValueError`. The examples are
    arrays of numpy, as `examples` gives them.

    Return the sites, the examples with the states of the last check of step 3 at their end
    (the given outputs and the targets), and facts: `sites`, `asked` and `made`. If a step
    fails, the sites are None and the fact `failed` says why. The search also fails if no
    example and no random state has a target of 0, if the causes do not have
    the same number of neurons, if a given neuron is in no cause, if there are more causes
    than places for inner neurons, or if an inner group does not have a whole number of
    neurons for each cause (`_ties`): the sites would not fit the model. The random states
    and the states of the walks do not join the examples. A cause can stay unknown if it
    is 0 alone in no example and in no random state: the search does not prove that it has
    each cause. For a target of another form, it has no sites if a state that the teacher
    got does not fit the sets that it found: it does not prove that the target has the
    form of the rule in the states that the teacher did not get.
    """
    import torch

    top, source = _cause_form(layout)
    if walks < 1:
        raise ValueError("The search for causes needs one walk or more at a time.")
    device = trained._device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = _zero_one(given[source], device)
    goal = _zero_one(targets[top.name], device).reshape(-1)
    width = inputs.shape[1]
    facts = {"sites": 0, "asked": 0, "made": 0}
    places = sum(layout.places(pool) for pools in layout.pools.values() for pool in pools)
    # Each state that the teacher got, with its answer: the check of step 3 reads them.
    told = []

    def answer(states):
        states = torch.as_tensor(states, device=device)
        facts["asked"] += len(states)
        result = _zero_one(ask({source: states.cpu().numpy()})[top.name], device).reshape(-1)
        told.append((states, result))
        return result

    def end(failed):
        return None, given, targets, facts | {"failed": failed}

    def off(states, causes, part=65_536):
        """Return, for each state, if a cause is 0 in it: each neuron of the cause is 0."""
        result = torch.zeros(len(states), dtype=torch.bool, device=device)
        members = causes.float()
        for begin in range(0, len(states) if len(causes) else 0, part):
            ones = states[begin : begin + part].float() @ members.T
            result[begin : begin + part] = (ones == 0).any(dim=1)
        return result

    ends = torch.ones((2, width), dtype=torch.int8, device=device)
    ends[1] = 0
    if answer(ends).tolist() != [1, 0]:
        text = "The neuron with a target is not 1 with each given neuron at 1"
        return end(f"{text}, and 0 with each at 0.")
    share = torch.rand((random, 1), device=device, generator=generator)
    probes = torch.rand((random, width), device=device, generator=generator) < share
    probes = probes.to(torch.int8)
    seen = answer(probes) if random else goal[:0]
    causes = torch.zeros((0, width), dtype=torch.bool, device=device)
    while True:
        first = torch.nonzero((goal == 0) & ~off(inputs, causes)).ravel()
        second = torch.nonzero((seen == 0) & ~off(probes, causes)).ravel()
        if not len(first) + len(second):
            break
        order = torch.randperm(len(first) + len(second), device=device, generator=generator)
        order = order[:walks]
        mine, other = order[order < len(first)], order[order >= len(first)] - len(first)
        states = torch.cat([inputs[first[mine]], probes[second[other]]])
        place = torch.arange(len(states), device=device)
        turns = torch.rand(states.shape, device=device, generator=generator).argsort(dim=1)
        for step in range(width):
            column = turns[:, step]
            rows = place[states[place, column] == 0]
            if len(rows):
                trial = states[rows].clone()
                trial[torch.arange(len(rows), device=device), column[rows]] = 1
                keep = answer(trial) == 0
                states[rows[keep], column[rows][keep]] = 1
        # Each round has a new set: the neurons that are 0 at the end of a walk are 0 at
        # its start, where no known cause is 0. So the limit of the places ends the rounds.
        causes = torch.unique(torch.cat([causes, states == 0]), dim=0)
        if len(causes) > places:
            return end("There are more causes than places for inner neurons.")
    if not len(causes):
        return end("No example and no random state has a target of 0: no walk can start.")
    # A state with a target of 0 has a cause that is 0: an example and a random state
    # after the last round, and a state of a walk because its walk ends at a set of
    # neurons that are 0 in it. So a state that does not fit has a target of 1.
    if not all(
        bool((off(states, causes) == (aim == 0)).all())
        for states, aim in [(inputs, goal), *told]
    ):
        return end("A cause is 0 in a state with a target of 1.")
    # The causes in the order of their neurons.
    found = sorted(np.flatnonzero(cause).tolist() for cause in causes.cpu().numpy())
    if len({len(cause) for cause in found}) > 1:
        return end("The causes do not have the same number of neurons.")
    members = np.array(found)
    if len(np.unique(members)) < width:
        return end("A given neuron is in no cause.")
    if any(layout.width[name] % len(members) for name in layout.made):
        return end("An inner group does not have a whole number of neurons for each cause.")
    # Step 3: one cause alone, and this state with one neuron of the cause at 1.
    alone = np.ones((len(members), 1 + members.shape[1], width), dtype=np.int8)
    alone[np.arange(len(members))[:, None], :, members] = 0
    one = np.arange(members.shape[1])
    alone[np.arange(len(members))[:, None], 1 + one[None, :], members] = 1
    alone = alone.reshape(-1, width)
    expected = np.ones((len(members), 1 + members.shape[1]), dtype=np.int8)
    expected[:, 0] = 0
    asked = answer(alone).cpu().numpy()
    if (asked != expected.reshape(-1)).any():
        return end("A state with one cause alone does not have the target of the causes.")
    facts |= {"sites": len(members), "made": len(alone)}
    sites = _sites_of_causes(members, source, width)
    more = np.asarray(given[source])
    more = {source: np.concatenate([more, alone.astype(more.dtype)])}
    goals = np.asarray(targets[top.name])
    goals = {top.name: np.concatenate([goals, asked.reshape(-1, 1).astype(goals.dtype)])}
    return sites, more, goals, facts


def _answer_sites(layout, given, targets, causes):
    """Return what `_cause_sites` returns, for causes that the answers of puzzles give
    (`answers.causes`): the teacher gets no question.

    A site is a cause, in the order of `causes`. The states with one cause alone join the
    examples, as in `_cause_sites`: for each cause, the state with each neuron of the cause
    at 0 and each other given neuron at 1, and this state with one neuron of the cause at
    1. Their targets come from the causes: 0 for the first state, and 1 for each other.

    The chain must have the form of `_cause_form`. The fact `asked` is 0. The sites are
    None, and the fact `failed` says why, if the causes do not have the same number of
    neurons, if a given neuron is in no cause, if there are more causes than places for
    inner neurons, or if an inner group does not have a whole number of neurons for each
    cause: the sites would not fit the model. With too few answers, a set of candidates
    has one candidate in each answer by chance, and the causes fail in one of these ways.
    """
    top, source = _cause_form(layout)
    width = layout.width[source]
    facts = {"sites": 0, "asked": 0, "made": 0}

    def end(failed):
        return None, given, targets, facts | {"failed": failed}

    places = sum(layout.places(pool) for pools in layout.pools.values() for pool in pools)
    if len(causes) > places:
        return end("There are more causes than places for inner neurons.")
    if len({len(cause) for cause in causes}) != 1:
        return end("The causes do not have the same number of neurons.")
    members = np.array(causes)
    if len(np.unique(members)) < width:
        return end("A given neuron is in no cause.")
    if any(layout.width[name] % len(members) for name in layout.made):
        return end("An inner group does not have a whole number of neurons for each cause.")
    alone, off = answers.alone_states(causes, width)
    facts |= {"sites": len(members), "made": len(alone)}
    more = np.asarray(given[source])
    more = {source: np.concatenate([more, alone.astype(more.dtype)])}
    goals = np.asarray(targets[top.name])
    goals = {top.name: np.concatenate([goals, (~off)[:, None].astype(goals.dtype)])}
    return _sites_of_causes(members, source, width), more, goals, facts


def _answer_numbers(random, few, order=None, puzzles=0):
    """Raise a `ValueError` if a training from answers has no state: `random` and `few` are
    the numbers of its random states and of its states with few candidates. With `order`,
    also if it has more puzzles than there are for a training (`answers.most_puzzles`)."""
    if random < 0 or few < 0 or random + few < 1:
        text = "A training from answers needs a random state or a state with few candidates"
        raise ValueError(f"{text}, and no number below 0.")
    most = None if order is None else answers.most_puzzles(order)
    if most is not None and puzzles > most:
        text = f"A training from answers has {most:,} puzzles at most for this size"
        raise ValueError(f"{text}: the first half of `data/train.csv`.")


def _answer_roles(
    order, quiz, grids, causes, random, few, start, part=100_000, first=None, choice=0
):
    """Return the roles of Sudoku (`ANSWER_ROLES`) in states made from the puzzles `quiz` and
    their answers `grids`, with the targets that `causes` give: `random` random states
    (`answers.random_states`, the seed `start + 1`) with random clues and a random guess
    (`answers.marks`, `start + 2`), and `few` states with few candidates (`sudoku_few`,
    `start + 3`), which need no puzzle.

    The roles are made for `part` states at a time, and for fewer if there are many causes:
    a table of `answers.cause_roles` has a number for each pair of a state and a cause, and
    with too few answers the search for the causes can return very many sets
    (`ANSWER_PAIRS`). The size of a part changes no number.

    With `first`, the class of cells in which a guess costs less (`answers.guess_costs`),
    the roles of the guess are there too (`GUESS_ROLES`, `answers.guess_roles`). With
    `choice`, this number of random states for the choice of the cell of a guess come after
    the other states (`answers.choice_states`, `start + 4`), with marks of their own: they
    are for a chain that learns the guess (`_answer_lesson`).
    """
    alive, _ = answers.random_states(quiz, grids, order, random, start + 1)
    recall, decide = answers.marks(len(alive), order, start + 2)
    states = {"alive": alive, "recall": recall, "decide": decide}
    if few:
        states = trained.joined(states, sudoku_few(few, order, start + 3))
    if choice:
        alive = answers.choice_states(choice, order, start + 4)
        recall, decide = answers.marks(len(alive), order, start + 4)
        states = trained.joined(states, {"alive": alive, "recall": recall, "decide": decide})
    flat = {name: np.asarray(table).reshape(len(table), -1) for name, table in states.items()}
    del states, alive, recall, decide
    part = max(1, min(part, ANSWER_PAIRS // max(1, len(causes))))
    pieces = []
    for begin in range(0, len(flat["alive"]), part):
        some = slice(begin, begin + part)
        roles = answers.cause_roles(
            flat["alive"][some], flat["recall"][some], flat["decide"][some], causes, order
        )
        pieces.append(trained._named({name: roles[name] for name in ANSWER_ROLES[3:]}))
    result = {"cand": flat["alive"], "recall": flat["recall"], "decide": flat["decide"]}
    result |= trained.joined(*pieces)
    if first is not None:
        result |= answers.guess_roles(flat["alive"], order, first)
    return trained._named(result)


def answer_states(size, puzzles, random, few, seed, causes=None, part=100_000):
    """Return the roles of Sudoku in the states of a training with no teacher, the causes of
    a conflict, and facts. Puzzles and their answers are the source
    (`answers.puzzles_of`): made-up puzzles with one answer for 16 cells, and puzzles of
    `data/train.csv` for 81 cells. No state comes from a search, and the role function of
    the teacher does not run.

    - The causes come from the answers of `puzzles` puzzles (`answers.causes`). With
      `causes`, the puzzles are those of a check (`fresh` of `answers.puzzles_of`) and the
      causes are the given ones.
    - The states (`_answer_roles`): `random` random states made from the puzzles and their
      answers (`answers.random_states`), with random clues and a random guess
      (`answers.marks`), and `few` states with few candidates (`sudoku_few`). The states
      with few candidates need no puzzle: they are random candidates. Without both
      kinds, a `ValueError`. The seeds are `seed + 1`, `seed + 2` and `seed + 3`, and with
      `causes` 5 more each: the states of a check are drawn again. A state of a check can
      still be a state of the training: many states with few candidates are alike, and so
      are many states of 16 cells. The states with few candidates have the seeds of those
      of the teacher (`states_of`): with the same numbers, the teacher has these same
      states among its own.
    - The roles come from the causes (`answers.cause_roles`), under the names of
      `ANSWER_ROLES`. The answers give which candidates share a cause. The sums that make
      the roles `naked` and `causes` from them are written by hand. Each table has the
      smallest type of whole numbers that has its numbers, as the roles of the teacher
      have.

    The facts have `states`, the number of the states. With no `causes`, they also have
    the facts of the search for the causes (`answers`, the number of the answers, is one
    of them), and `known`, which says if the causes are those that the rules of Sudoku
    give (`answers.known_causes`). This is a check: no training reads it. With `causes`,
    they have `answers` and `misfits`: the number of pairs of an answer of the check and a
    cause in which the answer does not have exactly one candidate of the cause.

    Too few answers for the search are an `answers.TooFew`.
    """
    order = size.order
    _answer_numbers(random, few, order, puzzles if causes is None else 0)
    quiz, grids = answers.puzzles_of(order, puzzles, seed, fresh=causes is not None)
    if causes is None:
        causes, facts = answers.causes(grids, order)
        facts |= {"known": causes == answers.known_causes(order)}
        start = seed
    else:
        facts = {"answers": len(grids), "misfits": answers.misfits(grids, causes, order)}
        start = seed + 5
    roles = _answer_roles(order, quiz, grids, causes, random, few, start, part)
    facts["states"] = len(roles["cand"])
    return roles, causes, facts


def states_of(task, size, searches, random, few, seed, directions=maze.DIRECTIONS):
    """Return the roles of a task in the states of a training: the states of the searches of
    `searches` made-up problems, `random` random states of `trained.py`, and `few` states with
    few causes: those of `sudoku_few` for Sudoku and those of `sat_few` for SAT. The maze has
    no such states: the search is in one cell in each state. `directions` is the order of
    the four directions of the search of the maze: that of the hand-written model, or the
    order of the cells for the check of a chain with the source "answers"
    (`maze.CELL_ORDER`)."""
    directions = tuple(directions)
    states = trained.search_states(task, size, searches, seed, directions=directions)
    if random:
        states = trained.joined(states, trained.random_states(task, size, random, seed + 2))
    if few and task == "sudoku":
        states = trained.joined(states, sudoku_few(few, size.order, seed + 3))
    if few and task == "sat":
        more = sat_few(few, size.variables, size.clauses, seed + 3)
        states = trained.joined(states, more)
    sizes = trained._sizes(task, size)
    if task == "maze":
        sizes = sizes | {"directions": directions}
    return trained.roles_of(task, states, sizes)


def examples(layout, roles):
    """Return the examples of a chain: the outputs of the given groups, and the targets of the
    blocks with a target. No role of an inner neuron goes into them."""
    given = {name: roles[name] for name in layout.given}
    targets = {}
    for block in layout.blocks:
        if block.name not in layout.inner:
            parts = [roles[block.value or name] for name in block.targets]
            targets[block.name] = np.concatenate(parts, axis=1)
    return given, targets


def later(name):
    """Return the name that the outputs of a given group in the second state have in the
    given outputs of the examples of two states (`two_states`)."""
    return ("late", name)


def _guess_of_two(first, second, size):
    """Return the guess of two states of a Sudoku (states, neurons): the smallest candidate,
    in the second state, of the cell that the first state picks."""
    side = size.order * size.order
    alive = np.asarray(second["cand"])
    alive = alive.reshape(len(alive), -1, side) > 0
    picked = (np.asarray(first["pick_pair"]) > 0) | (np.asarray(first["pick_open"]) > 0)
    return trained._digit(alive, picked).reshape(len(alive), -1).astype(np.int8)


def _answer_guess_of_two(first, second, size):
    """Return the guess of two states of a Sudoku for a chain with the source "answers"
    (states, neurons): the smallest candidate, in the second state, of the cell that the
    first state picks. The pick is the role `pick` of `answers.guess_roles`, which the cost
    of a search gives: the function reads no role of the teacher."""
    side = size.order * size.order
    alive = np.asarray(second["cand"])
    alive = alive.reshape(len(alive), -1, side) > 0
    guess = answers.guess_digit(alive, np.asarray(first["pick"]) > 0)
    return guess.reshape(len(alive), -1).astype(np.int8)


# The rule of the program for the target of a block in two states: a function of the roles of
# the first state, of the outputs of the given groups in the second state, and of the sizes.
# Only such a block can be in `late` of a chain.
TWO_STATES = {("sudoku", "branch"): _guess_of_two}
# The same for a chain with the source "answers": a rule that reads no role of the teacher.
ANSWER_TWO = {("sudoku", "branch"): _answer_guess_of_two}
# The given groups of the chain that the rule of a block is for. The rule of `branch` takes
# the pick neurons from the first state: they must be inner neurons, and not given ones.
TWO_GIVEN = {("sudoku", "branch"): ("cand",)}


def _rules_of_two(layout, source=None):
    """Return the table of the rules for two states of the chain of a layout: `ANSWER_TWO`
    for the source "answers", and `TWO_STATES` for the teacher. `source` is the source of
    the roles, if it is not that of the chain."""
    source = layout.chain.source if source is None else source
    return ANSWER_TWO if source == "answers" else TWO_STATES


def two_states(task, layout, roles, size, seed, part=50_000, source=None):
    """Return examples of two states for a chain with `Chain.late`: the given outputs and
    the targets, as `examples` gives them, one example for each state of `roles`.

    In the model, each block of a chain has a round of its own. A block of `late` reads a
    given group some rounds after the first block. While the search is not at rest, the
    given neurons change: the block then reads newer outputs than those that its inner
    neurons come from. The model needs the rule in these rounds too. The search of Sudoku
    makes a guess if the sum of the `branch` neurons and of two more conditions is large
    enough: two `branch` neurons at a time are a guess in a wrong round. An example of one
    state does not show this: weights can be right in each state, and wrong between two.

    An example of two states has the outputs of the given groups in a first state, for each
    block, and their outputs in a second state for the blocks of `late`: these have the name
    `later` of the group. The second state is the first one with some outputs of another
    example. Each example has its own share of them, from none to all. The target of a block
    of `late` is the rule of the program for the two states (`TWO_STATES`). `roles` has the
    roles of the first states.

    A chain with the source "answers" has the rules of `ANSWER_TWO`, and `roles` are then
    the roles of a lesson from answers (`_answer_lesson`). With `source`, the rules are
    those of this source: "teacher" is for the check of such a chain with the roles of the
    teacher.
    """
    taught = {block.name for block in layout.blocks if block.name not in layout.inner}
    rules, known = {}, _rules_of_two(layout, source)
    for name in layout.chain.late:
        # A name that is no block of the chain would give examples of one state only.
        if name not in taught or (task, name) not in known:
            text = f"The block {name} of {task} has no rule for two states"
            raise ValueError(f"{text}: it cannot be in `late` of a chain.")
        if tuple(layout.given) != TWO_GIVEN[task, name]:
            text = f"The rule of {name} for two states is for a chain with the given groups"
            raise ValueError(f"{text} {', '.join(TWO_GIVEN[task, name])} only.")
        rules[name] = known[task, name]
    if part < 1:
        raise ValueError("The examples of two states come in parts of 1 state or more.")
    rng = np.random.default_rng([seed, 2])
    given, targets = examples(layout, roles)
    given = {name: np.asarray(value) for name, value in given.items()}
    count = len(next(iter(given.values())))
    other = rng.permutation(count)
    second = {name: np.empty_like(value) for name, value in given.items()}
    for begin in range(0, count, part):
        piece = slice(begin, begin + part)
        share = rng.random((len(other[piece]), 1), dtype=np.float32)
        for name, value in given.items():
            mine = value[piece]
            new = rng.random(mine.shape, dtype=np.float32) < share
            second[name][piece] = np.where(new, value[other[piece]], mine)
    for name, rule in rules.items():
        # In parts too: the rule makes numbers for each candidate of each state.
        pieces = []
        for begin in range(0, count, part):
            piece = slice(begin, begin + part)
            first = {key: value[piece] for key, value in roles.items()}
            late = {key: value[piece] for key, value in second.items()}
            pieces.append(rule(first, late, size))
        targets[name] = np.concatenate(pieces) if pieces else rule(roles, second, size)
    return given | {later(name): value for name, value in second.items()}, targets


def _sums(layout, tables, values, ones, rest=0.0, generator=None):
    """Return the sum of each neuron with a target, for some examples. `values` has the outputs
    of the given groups. With `rest`, each inner neuron rests in an example with this
    probability: its output is 0 there."""
    import torch

    return _forward(layout, tables, values, ones, rest, generator)[1]


def _forward(layout, tables, values, ones, rest=0.0, generator=None):
    """Return the output of each group, the given ones and those of the inner neurons, and the
    sum of each neuron with a target (see `_sums`). A block of `late` of the chain reads the
    given groups of the second state, in examples that have one (`two_states`)."""
    import torch

    values, sums = dict(values), {}
    for block in layout.blocks:
        parts = [values[name] for name in block.sources]
        if block.name in layout.chain.late:
            parts = [values.get(later(name), values[name]) for name in block.sources]
        if block.bias:
            parts.append(ones)
        total = torch.cat(parts, dim=1) @ tables[block.name].T
        if block.name in layout.inner:
            output = torch.relu(total)
            if rest:
                awake = torch.rand(output.shape, device=output.device, generator=generator)
                output = output * (awake >= rest)
            for name, (begin, end) in layout.rows(block).items():
                values[name] = output[:, begin:end]
        else:
            sums[block.name] = total
    return values, sums


# A key of the targets of a chain that is no block: a table (examples, 1) with the factor of
# the error of each example. An example with a factor of 1 is a normal example. Each other
# example is a soft example (see `_errors`). A training and each check read the factors as
# float32 (`_batch`): a factor that is 1 there makes a normal example in each of them.
SOFT = "soft"


def _errors(layout, sums, targets):
    """Return the error of each sum. For a target of 0, only a sum above 0 is an error, as in
    `trained.learn`. A block with `linear` learns a sum with no relu.

    If the targets have the key `SOFT`, the error of each sum of an example is multiplied by
    the factor of the example. A soft example has a factor below 1: the training wants its
    target, and it does not need it. This is for a target that the chain cannot give in each
    such example. No check counts a soft example as a mistake (`_mistakes`, `wrong`)."""
    import torch

    errors = []
    for block in layout.blocks:
        if block.name not in layout.inner:
            total, goal = sums[block.name], targets[block.name]
            if block.linear:
                errors.append(total - goal)
            else:
                errors.append(torch.where(goal > 0, total - goal, torch.relu(total)))
    errors = torch.cat(errors, dim=1)
    if SOFT in targets:
        errors = errors * targets[SOFT]
    return errors


def _batch(given, targets, index, kind):
    import torch

    values = {name: value[index].to(kind) for name, value in given.items()}
    goals = {name: value[index].to(kind) for name, value in targets.items()}
    if SOFT in goals:
        # The factor of an example is its float32 number, in an exact check (float64) too:
        # an example is then soft in a training and in each check, or in none of them.
        goals[SOFT] = targets[SOFT][index].to(torch.float32).to(kind)
    some = next(iter(values.values()))
    return values, goals, some.new_ones((len(some), 1))


def _mistakes(layout, tables, given, targets, limit, kind, part):
    """Return which examples have a sum with an error above `limit`. An error that is no
    number is a mistake too. A soft example is no mistake (`SOFT`)."""
    import torch

    count = len(next(iter(given.values())))
    if any(len(value) != count for value in (*given.values(), *targets.values())):
        raise ValueError("The tables of the examples do not have the same number of examples.")
    lines = []
    with torch.no_grad():
        used = {name: value.to(kind) for name, value in tables.items()}
        for begin in range(0, count, part):
            piece = slice(begin, begin + part)
            values, goals, ones = _batch(given, targets, piece, kind)
            errors = _errors(layout, _sums(layout, used, values, ones), goals)
            far = ~(errors.abs() <= limit).all(dim=1)
            if SOFT in goals:
                far = far & (goals[SOFT] == 1).all(dim=1)
            lines.append(far)
    if not lines:
        return torch.zeros(0, dtype=torch.bool, device=next(iter(tables.values())).device)
    return torch.cat(lines)


def _part(tables):
    """Return a number of examples that a check can take at one time."""
    return max(500, 100_000_000 // max(max(table.shape) for table in tables.values()))


def _bound(layout, tables, given):
    """Return a number that no sum of a neuron is above, for these tables and these given
    outputs. The bound of an inner neuron is the bound of its output, which the next blocks
    read: thus the bound goes through the chain."""
    import torch

    high = {name: float(value.max()) if value.numel() else 0.0 for name, value in given.items()}
    most = 0.0
    for block in layout.blocks:
        table = tables[block.name].double().abs()
        # A block of `late` reads the outputs of the second state, where there is one.
        late = block.name in layout.chain.late
        tops = [high.get(later(name), high[name]) if late else high[name] for name in block.sources]
        parts = [
            table.new_full((layout.width[name],), top)
            for name, top in zip(block.sources, tops, strict=True)
        ]
        if block.bias:
            parts.append(table.new_ones(1))
        sums = table @ torch.cat(parts)
        most = max(most, float(sums.max()) if sums.numel() else 0.0)
        if block.name in layout.inner:
            for name, (begin, end) in layout.rows(block).items():
                high[name] = float(sums[begin:end].max()) if end > begin else 0.0
    return most


def wrong(layout, tables, given, targets, device=None):
    """Return the number of examples that tables of whole numbers get wrong: one or more of
    the neurons with a target do not have their target. The sums are exact: float64 holds each
    whole number below 2**53, and `_bound` checks that no sum of the chain can be so large. A
    table with a weight that is no number is a `ValueError` too. A soft example of the
    targets is never wrong (`SOFT`)."""
    import torch

    device = trained._device(device)
    used = {name: torch.as_tensor(table, device=device) for name, table in tables.items()}
    given = {name: torch.as_tensor(value, device=device) for name, value in given.items()}
    if not all(bool(torch.isfinite(table.double()).all()) for table in used.values()):
        raise ValueError("A weight of the tables is no number.")
    if not _bound(layout, used, given) < 2**52:
        raise ValueError("The numbers are too large for an exact check.")
    targets = {name: torch.as_tensor(value, device=device) for name, value in targets.items()}
    far = _mistakes(layout, used, given, targets, 0.5, torch.float64, _part(tables) // 2)
    return int(far.sum())


def _start(layout, init, device, generator):
    """Return random tables for the training. The weights of a block with a target from a
    given group start at 0. `learn` changes them for shared weights."""
    import torch

    tables = {}
    for block in layout.blocks:
        rows, columns = layout.shape(block)
        table = torch.zeros((rows, columns), device=device)
        if block.name in layout.inner:
            noise = torch.randn((rows, columns), device=device, generator=generator)
            table = noise * init / math.sqrt(columns)
        else:
            for name, (begin, end) in layout.columns(block).items():
                if name in layout.made:
                    noise = torch.randn((rows, end - begin), device=device, generator=generator)
                    table[:, begin:end] = noise * init / math.sqrt(end - begin)
        tables[block.name] = table.requires_grad_()
    return tables


def _readers(layout, block):
    """Return each use of a pool of an inner block: the pool, its lines, the block that reads
    it and its columns in the table of that block."""
    result = []
    for pool in layout.pools[block.name]:
        lines = layout.lines_of(block, pool)
        for reader in layout.blocks:
            columns = layout.columns_of(reader, pool)
            if columns is not None:
                result.append((pool, lines, reader, columns))
    return result


def _use(layout, tables, block):
    """Return the sum of the sizes of the output weights of each neuron of an inner block."""
    import torch

    table = tables[block.name]
    use = torch.zeros(len(table), device=table.device)
    for _, lines, reader, columns in _readers(layout, block):
        use[lines] += tables[reader.name][:, columns].abs().sum(dim=0)
    return use


def _clear(layout, tables, block, which):
    """Make each weight of some neurons of an inner block 0: the input weights and the output
    weights."""
    import torch

    table = tables[block.name]
    table[which] = 0
    for _, lines, reader, columns in _readers(layout, block):
        chosen = torch.as_tensor(columns, device=table.device)[which[lines]]
        tables[reader.name][:, chosen] = 0


def _flawed(layout, tables, near=0.1):
    """Return which inner neurons of each inner block have a weight that is not near a whole
    number: an input weight or an output weight."""
    import torch

    flawed = {}
    with torch.no_grad():
        for block in layout.blocks:
            if block.name not in layout.inner:
                continue
            table = tables[block.name]
            off = (table - table.round()).abs().amax(dim=1)
            for _, lines, reader, columns in _readers(layout, block):
                part = tables[reader.name][:, columns]
                lines = torch.as_tensor(lines, device=table.device)
                off[lines] = torch.maximum(off[lines], (part - part.round()).abs().amax(dim=0))
            flawed[block.name] = off > near
    return flawed


def _revive(layout, tables, init, generator, flawed=None, ties=None, kinds=None):
    """Give each inner neuron with no output weight new random weights, and each neuron of
    `flawed`. Return their number. With `ties`, the new weights of a neuron are larger if
    the neuron reads few of its columns (`_Tie.fan`): the caller then makes each class of
    weights one value again. `kinds` has the kind of each neuron of each inner block
    (`_ties`): a neuron then gets new weights only if no neuron of its kind has an output
    weight. A neuron at the border of a grid can have no neuron that reads it, and its
    weights are those of its kind in each other site."""
    import torch

    count = 0
    with torch.no_grad():
        for block in layout.blocks:
            if block.name not in layout.inner:
                continue
            table = tables[block.name]
            readers = _readers(layout, block)
            idle = _use(layout, tables, block) < SMALL
            if kinds is not None:
                kind = kinds[block.name]
                busy = torch.zeros(int(kind.max()) + 1, dtype=torch.bool, device=table.device)
                busy[kind[~idle]] = True
                idle = ~busy[kind]
            if flawed is not None:
                idle |= flawed[block.name]
            count += int(idle.sum())
            shape = (int(idle.sum()), table.shape[1])
            noise = torch.randn(shape, device=table.device, generator=generator)
            if ties is not None:
                noise = noise * ties[block.name].fan[idle][:, None]
            table[idle] = noise * init / math.sqrt(table.shape[1])
            for _, lines, reader, columns in readers:
                chosen = torch.as_tensor(columns, device=table.device)[idle[lines]]
                shape = (len(tables[reader.name]), len(chosen))
                noise = torch.randn(shape, device=table.device, generator=generator)
                if ties is not None:
                    noise = noise * ties[reader.name].fan[:, None]
                tables[reader.name][:, chosen] = noise * 0.01 * init / math.sqrt(len(columns))
    return count


# The largest whole number that the largest input weight of a neuron can be after `_scale`.
MOST = 4


def _unit(table, near=0.2):
    """Return the unit of each neuron of a table of input weights. The unit is the size of the
    largest weight divided by a whole number from 1 to `MOST`: the smallest one with which
    each weight of the neuron is nearer than `near` to a whole number of units. With no such
    number, the unit is the size of the largest weight.

    A neuron like relu(a + b + c - 2) needs it: its largest weight is 2 units."""
    import torch

    largest = table.abs().amax(dim=1)
    unit, found = largest.clone(), torch.zeros_like(largest, dtype=torch.bool)
    for number in range(1, MOST + 1):
        scaled = table * (number / largest.clamp(min=1e-12))[:, None]
        fits = ((scaled - scaled.round()).abs().amax(dim=1) < near) & ~found
        unit = torch.where(fits, largest / number, unit)
        found |= fits
    return unit


def _scale(layout, tables, block):
    """Divide the input weights of each neuron of an inner block by its unit (`_unit`), and
    multiply its output weights by it. No sum of a neuron with a target changes:
    relu(a * u) * v is relu(u) * (a * v) for a positive a.

    No input of a neuron is below 0. Thus a neuron with no input weight above 0 never fires:
    each weight of such a neuron becomes 0.

    A weight below `SMALL` counts as 0 here: the cost of the size of a weight keeps the weights
    of a neuron with no use near 0, and not at 0. Thus a neuron with no input weight above
    `SMALL` gets no unit and loses each weight. This is a choice of the training, and it can
    change a sum: the count of the wrong examples after the rounding shows if it did."""
    import torch

    with torch.no_grad():
        table = tables[block.name]
        small = table.abs().amax(dim=1) <= SMALL
        unit = torch.where(small, torch.ones_like(table[:, 0]), _unit(table))
        table /= unit[:, None]
        for _, lines, reader, columns in _readers(layout, block):
            tables[reader.name][:, columns] *= unit[lines][None, :]
        _clear(layout, tables, block, table.amax(dim=1) <= SMALL)


class _GiveUp(Exception):
    """A training of `learn` stops: too many examples are wrong (`give_up`)."""


def _scale_out(layout, tables, block, outputs, same=None, floor=0.15, near=0.2):
    """Divide the input weights of each neuron of an inner block by its unit, and multiply its
    output weights by it, as `_scale` does. Here the unit of a neuron comes from its outputs
    in some examples: its smallest clear output, which is the smallest one above the share
    `floor` of its largest output. Its outputs are then whole numbers if they are steps of
    one size: 0, 1, 2 for a neuron that counts. The unit of `_scale` has no such anchor: for
    a neuron with input weights that fit no whole numbers, it is the size of the largest
    weight, and the weights of the neurons that read the neuron are then fractions.

    The smallest output of a neuron can be 2 steps or more: its input weights are then
    halves in this unit. Thus the unit is the smallest clear output divided by a whole
    number from 1 to `MOST`: the smallest one with which each input weight is nearer than
    `near` to a whole number. With no such number, the unit is the smallest clear output.

    `outputs` has the output of each group for the examples (`_forward`). `same` has the
    kind of each line of each inner block (`_ties`): the neurons of a kind get one unit, from
    the outputs of all of them. A neuron that never fires keeps its weights: its unit is 1.
    A neuron with no input weight above `SMALL` loses each weight, as in `_scale`. With
    `same`, each of these choices is one for a kind: the neuron of a kind in a site at the
    border of a grid has fewer weights, and a choice of its own would give the classes of
    the weights two values."""
    import torch

    with torch.no_grad():
        table = tables[block.name]
        out = torch.cat([outputs[name] for name in block.targets], dim=1)
        kinds = torch.arange(len(table), device=table.device)
        if same is not None:
            kinds = same[block.name]
        count = int(kinds.max()) + 1 if len(kinds) else 0

        def largest(values):
            """Return the largest of some numbers of the lines of each kind, for each line."""
            most = torch.full((count,), -math.inf, device=table.device)
            return most.scatter_reduce_(0, kinds, values, reduce="amax")[kinds]

        top = torch.zeros(count, device=table.device)
        top.scatter_reduce_(0, kinds, out.amax(dim=0), reduce="amax")
        clear = torch.where(out > floor * top[kinds][None, :], out, math.inf).amin(dim=0)
        unit = torch.full((count,), math.inf, device=table.device)
        unit.scatter_reduce_(0, kinds, clear, reduce="amin")
        fires = (top > SMALL) & torch.isfinite(unit)
        unit = torch.where(fires, unit, torch.ones_like(unit))[kinds]
        # A neuron that never fires has no unit to divide.
        found = ~fires[kinds]
        for number in range(1, MOST + 1):
            scaled = table * (number / unit)[:, None]
            fits = (largest((scaled - scaled.round()).abs().amax(dim=1)) < near) & ~found
            unit = torch.where(fits, unit / number, unit)
            found |= fits
        unit = torch.where(largest(table.abs().amax(dim=1)) <= SMALL, torch.ones_like(unit), unit)
        table /= unit[:, None]
        for _, lines, reader, columns in _readers(layout, block):
            tables[reader.name][:, columns] *= unit[lines][None, :]
        _clear(layout, tables, block, largest(table.amax(dim=1)) <= SMALL)


def _join(layout, tables, block, keys):
    """Make one neuron of the neurons of a pool of an inner block with the same line in
    `keys`: the output weights of the first of them become the sum of the output weights of
    all of them, and the others get output weights of 0. Return which neurons stay."""
    import torch

    table = tables[block.name]
    stay = torch.ones(len(table), dtype=torch.bool, device=table.device)
    same = {}
    for pool, lines, reader, columns in _readers(layout, block):
        lines = torch.as_tensor(lines, device=table.device)
        if pool not in same:
            _, group = torch.unique(keys[lines], dim=0, return_inverse=True)
            first = torch.full((int(group.max()) + 1,), len(lines), device=table.device)
            order = torch.arange(len(lines), device=table.device)
            first.scatter_reduce_(0, group, order, reduce="amin")
            same[pool] = (group, first)
            stay[lines] = False
            stay[lines[first]] = True
        group, first = same[pool]
        columns = torch.as_tensor(columns, device=table.device)
        part = tables[reader.name][:, columns]
        total = torch.zeros((len(part), len(first)), device=table.device)
        total.index_add_(1, group, part)
        part = torch.zeros_like(part)
        part[:, first] = total
        tables[reader.name][:, columns] = part
    return stay


def _kinds(table, apart, same):
    """Return the lines of each kind of an inner block in the order of the sites (kinds,
    sites), or None if the kinds do not have one line in each site. `apart` and `same` have
    the site and the kind of each line (`_ties`): a line with the site -1 is of no kind."""
    import torch

    real = torch.nonzero(apart >= 0).ravel()
    order = real[torch.argsort(same[real] * (len(table) + 1) + apart[real].long())]
    kinds, sizes = torch.unique_consecutive(same[order], return_counts=True)
    if not len(kinds) or int(sizes.min()) != int(sizes.max()):
        return None
    return order.view(len(kinds), -1)


def _join_near(layout, tables, block, near=0.2, apart=None, same=None):
    """Make one neuron of the neurons of a pool of an inner block whose input weights are near
    the same whole numbers. Two such neurons can share one output weight as two halves, and
    the pull to whole numbers would make each half 0. The neurons that leave get weights of 0.
    A neuron with weights of 0 has no output and no gradient: it stays so.

    `apart` has a number for each neuron of each inner block: only neurons with the same
    number become one. With shared weights it is the site of the neuron (`_ties`): the
    neurons with no weight of two sites must not become one, because each site keeps the
    same neurons. With `same`, the kind of each line, two kinds become one in each site or in
    none: they must be near the same whole numbers in each site. A site at the border of a
    grid has fewer weights, and two kinds can differ only in the weights that it does not
    have. If they became one there, the classes of the weights would get the values of that
    site, and the two kinds would be wrong in each other site."""
    import torch

    with torch.no_grad():
        table = tables[block.name]
        whole = table.round()
        fits = (table - whole).abs().amax(dim=1) < near
        # A neuron that is not near whole numbers gets a line of its own.
        own = torch.arange(len(table), device=table.device, dtype=table.dtype)
        order = None
        if apart is not None and same is not None:
            order = _kinds(table, apart[block.name], same[block.name])
        if order is None:
            own = torch.where(fits, torch.full_like(own, -1), own)
            keys = [whole, own[:, None]]
        else:
            # The number of a set of kinds that are near the same whole numbers in each site.
            _, group = torch.unique(whole[order].flatten(1), dim=0, return_inverse=True)
            group = torch.where(fits[order].all(dim=1), group, -1 - order[:, 0])
            label = -1 - own
            label[order] = group.to(table.dtype)[:, None].expand(order.shape)
            keys = [label[:, None]]
        if apart is not None:
            keys.append(apart[block.name].to(table.dtype)[:, None])
        stay = _join(layout, tables, block, torch.cat(keys, dim=1))
        table[~stay] = 0


def _join_parts(layout, tables, block, apart=None, same=None, near=0.98):
    """Make one neuron of the neurons of an inner block that do one work in parts: their
    input weights have the same direction, and their output weights too. Two halves of a
    neuron are an example: each has a half of its input weights and the same output weights.
    A training in which the neurons rest makes such copies, and the rounding of a half gives
    other whole numbers than the rounding of the whole.

    The sum of relu(a * w) * (b * v) over such neurons is relu(sum(a * b) * w) * v. So the
    neuron with the largest output weights stays and keeps them: its input weights become the
    sum of the input weights of all of them, each times the size of its output weights as a
    share of the largest. The others get weights of 0. The direction is the same if the
    cosine of the two lines of weights is `near` or more.

    With `same`, the kind of each line (`_ties`), a kind is one neuron for each site, and the
    weights of all sites side by side are its line: two kinds become one in each site, or in
    none. `apart` has the site of each line. Return the number of neurons that left."""
    import torch

    with torch.no_grad():
        table = tables[block.name]
        device = table.device
        parts = []
        for _, lines, reader, columns in _readers(layout, block):
            part = torch.zeros((len(table), len(tables[reader.name])), device=device)
            part[torch.as_tensor(lines, device=device)] = tables[reader.name][:, columns].T
            parts.append(part)
        outs = torch.cat(parts, dim=1)
        kind = torch.arange(len(table), device=device) if same is None else same[block.name]
        site = torch.zeros(len(table), device=device)
        if apart is not None:
            site = apart[block.name]
        order = _kinds(table, site, kind)
        if order is None:
            return 0
        kinds = order[:, 0]
        ins, outs = table[order].flatten(1), outs[order].flatten(1)
        long_in, long_out = ins.norm(dim=1), outs.norm(dim=1)
        live = (long_in > SMALL) & (long_out > SMALL)
        unit_in = ins / long_in.clamp(min=1e-12)[:, None]
        unit_out = outs / long_out.clamp(min=1e-12)[:, None]
        close = (unit_in @ unit_in.T >= near) & (unit_out @ unit_out.T >= near)
        close &= live[:, None] & live[None, :]
        left = torch.zeros(len(kinds), dtype=torch.bool, device=device)
        gone = torch.zeros(len(table), dtype=torch.bool, device=device)
        for first in torch.argsort(long_out, descending=True).tolist():
            if left[first] or not live[first]:
                continue
            others = torch.nonzero(close[first] & ~left).ravel()
            others = others[others != first]
            if not len(others):
                continue
            share = (long_out[others] / long_out[first])[:, None, None]
            table[order[first]] += (table[order[others]] * share).sum(dim=0)
            left[others] = True
            left[first] = True
            gone[order[others].ravel()] = True
        _clear(layout, tables, block, gone)
        return int(gone.sum())


def _units(layout, tables, apart=None, sample=None, same=None, pinned=(), only=None):
    """Before the pull to whole numbers, for each inner block in the order of the rounds:
    give each neuron its unit (`_scale`), and make one neuron of the neurons that are near the
    same whole numbers (`_join_near`). The order is necessary. When neurons of a block become
    one, or when a neuron that never fires loses its weights, the input weights of the blocks
    that read them change, and thus their units.

    Then, against the order of the rounds: each weight of a neuron with no output weight
    becomes 0. Such a neuron changes no sum. Its input weights are output weights of the
    neurons that it reads: with them, a neuron of an earlier round could look in use, or look
    far from whole numbers. `apart` goes to `_join_near`.

    With `sample`, the given outputs and the ones of some examples, the unit of a neuron
    comes from its outputs (`_scale_out`, with `same`). A block of `pinned` then gets no
    unit: the limit of its output weights gave it one (`excite` of `learn`).

    With `only`, the name of an inner block, only this block gets its units, and no neuron
    with no output weight loses its weights: the blocks after it still learn."""
    import torch

    inside = [block for block in layout.blocks if block.name in layout.inner]
    for block in inside:
        if only is not None and block.name != only:
            continue
        if sample is None:
            _scale(layout, tables, block)
        elif block.name not in pinned:
            with torch.no_grad():
                outputs = _forward(layout, tables, *sample)[0]
            _scale_out(layout, tables, block, outputs, same)
        _join_near(layout, tables, block, apart=apart, same=same)
    if only is not None:
        return
    with torch.no_grad():
        for block in reversed(inside):
            _clear(layout, tables, block, _use(layout, tables, block) < SMALL)


def _settle(layout, tables, apart=None):
    """Make whole numbers of the tables of the training. For each inner block, in the order of
    the rounds: round the input weights of each neuron, and make one neuron of the neurons of
    a pool with the same input weights (`_join`). An inner neuron with a threshold weight
    above 0 and no other input weight has the same output in each state: its output weights
    go to the threshold weights of its readers. At the end, round each other weight. Return
    the number of neurons that became one with another neuron. With `apart`, only neurons
    with the same number in it become one (see `_join_near`)."""
    import torch

    joined = 0
    with torch.no_grad():
        for block in layout.blocks:
            if block.name not in layout.inner:
                continue
            table = tables[block.name]
            table.round_()
            keys = table
            if apart is not None:
                keys = torch.cat([table, apart[block.name].to(table.dtype)[:, None]], dim=1)
            joined += int((~_join(layout, tables, block, keys)).sum())
            if not block.bias:
                continue
            same = (table[:, :-1] == 0).all(dim=1) & (table[:, -1] > 0)
            for _, lines, reader, columns in _readers(layout, block):
                if reader.bias:
                    lines = torch.as_tensor(lines, device=table.device)
                    columns = torch.as_tensor(columns, device=table.device)[same[lines]]
                    value = table[lines, -1][same[lines]]
                    tables[reader.name][:, -1] += tables[reader.name][:, columns] @ value
                    tables[reader.name][:, columns] = 0
        for table in tables.values():
            table.round_()
    return joined


def _fold(layout, tables, block, ties=None, frozen=None):
    """Move the output of each neuron of an inner block that has the same output in each
    state to the thresholds of the neurons that read it: a neuron with a threshold weight
    above 0 and no other input weight. `_settle` does the same after the rounding of each
    weight. This is for the whole numbers in stages (`fold` of `learn`): the input weights
    of the block are whole numbers, and those of its readers are not yet.

    Such a neuron is a second threshold of its readers. With shared weights it is one in
    each site, and a reader with no site reads all of them: with 8 sites, each gives an
    eighth of this threshold. After the stage of the block, the threshold weight of the
    neuron is a whole number, and its output weight has the rest: with a threshold weight
    of 1, an eighth. The stage of the reader rounds an eighth to 0.

    The cost of the size of a weight counts a class of weights one time. With n sites and
    the output b of the neuron, a threshold of 1 costs b + 1 / (n b) this way: 2 / sqrt(n)
    at the least, which is 0.71 with 8 sites, and 1 as a threshold weight. In the training
    of the chain `conflict` of SAT that was looked at, b was 0.36 and the output weight
    0.347 (`experiments/shared_weights/README.md`).

    Nothing changes if a reader has no threshold, if a stage keeps a weight that would
    change (`frozen`), or if the weights would not be shared weights any more (`ties`): the
    readers of one class of threshold weights would get two values (a reader at the border
    of a grid reads fewer of these neurons), a threshold weight of a reader has no class, or
    a part of the neurons of a class of the block would lose their threshold weight. Return
    the number of neurons that lost their weights."""
    import torch

    with torch.no_grad():
        table = tables[block.name]
        if not block.bias:
            return 0
        same = (table[:, :-1] == 0).all(dim=1) & (table[:, -1] > 0)
        if not bool(same.any()):
            return 0
        changed = {}
        for _, lines, reader, columns in _readers(layout, block):
            if not reader.bias:
                return 0
            lines = torch.as_tensor(lines, device=table.device)
            columns = torch.as_tensor(columns, device=table.device)[same[lines]]
            value = table[lines, -1][same[lines]]
            new = changed.get(reader.name, tables[reader.name]).clone()
            kept = None if frozen is None else frozen.get(reader.name)
            if kept is not None and bool(kept[:, columns].any() | kept[:, -1].any()):
                return 0
            # The products in one order: two readers with the same weights get the same
            # sum, to the last digit.
            new[:, -1] += (new[:, columns] * value).sort(dim=1).values.sum(dim=1)
            new[:, columns] = 0
            changed[reader.name] = new
        cleared = table.clone()
        cleared[same] = 0
        if ties is not None:
            # Each weight of a class has one value, and a weight of no class is 0: this is
            # exact, and a small difference between two readers is a difference.
            if not torch.equal(ties[block.name].first_of(cleared), cleared):
                return 0
            for name, new in changed.items():
                if not torch.equal(ties[name].first_of(new), new):
                    return 0
        for name, new in changed.items():
            tables[name].copy_(new)
        table.copy_(cleared)
        return int(same.sum())


def _in_use(layout, tables):
    """Return which inner neurons are in use (see `_narrow`): a dictionary from each pool to
    a mask of its lines (`Layout.lines_of`). `tables` has whole numbers."""
    tables = {name: np.asarray(table) for name, table in tables.items()}
    able, heard = {}, {}
    for block in layout.blocks:
        if block.name in layout.inner:
            table = tables[block.name]
            able[block.name] = table[:, -1] > 0 if block.bias else np.zeros(len(table), bool)
            for name, (begin, end) in layout.columns(block).items():
                part = table[:, begin:end] > 0
                able[block.name] |= part[:, heard.get(name, slice(None))].any(axis=1)
            for name, (begin, end) in layout.rows(block).items():
                heard[name] = able[block.name][begin:end]
    result, live = {}, {}
    for block in reversed(layout.blocks):
        table = tables[block.name]
        live[block.name] = np.ones(len(table), dtype=bool)
        if block.name not in layout.inner:
            continue
        fires = able[block.name]
        live[block.name][:] = False
        for pool in layout.pools[block.name]:
            lines = layout.lines_of(block, pool)
            used = np.zeros(len(lines), dtype=bool)
            for reader in layout.blocks:
                columns = layout.columns_of(reader, pool)
                if columns is not None:
                    part = tables[reader.name][live[reader.name]][:, columns]
                    used |= np.abs(part).sum(axis=0) > 0
            used &= fires[lines]
            result[pool] = used
            live[block.name][lines] = used
    return result


def _roles(layout, tables, count, live):
    """Give kinds of inner neurons of a chain with `loose` their groups of the model.

    In the training of such a chain, some blocks read more groups than in the model, and
    some groups of the model are one pool. A neuron of such a pool then needs a group of
    the model, and a weight can be one that the model does not have: the reader has a group
    whose block of the model does not read the group of the neuron that it reads.

    `count` is the number of sites: the line `i` of a pool (`Layout.lines_of`) has the kind
    `i // count`. `live` has the kinds of each pool that need a group. Each group has as
    many of them as the model has places for it in a site. Return each choice of the
    groups, the one with the smallest sum of the sizes of the weights that the model does
    not have first: a dictionary from each such pool to the group of each of its kinds, the
    mask of these weights in each table, and their sum. Return None if a pool has more
    kinds than places. More than 10,000 choices are a `ValueError`.
    """
    strict = layout.model()
    names = list(layout.width)
    # If the model has weights from the neurons of a group to those of another one.
    allowed = np.zeros((len(names), len(names)), dtype=bool)
    for block in strict.blocks:
        for name in block.targets:
            for source in block.sources:
                allowed[names.index(name), names.index(source)] = True
    fixed = {pool for pools in strict.pools.values() for pool in pools}
    free = [pool for pools in layout.pools.values() for pool in pools if pool not in fixed]
    moving = {name for pool in free for name in pool}
    options, number = [], 1
    for pool in free:
        kinds = sorted(live[pool])
        slots = [name for name in pool for _ in range(layout.slots[name] // count)]
        if len(kinds) > len(slots):
            return None
        number *= math.perm(len(slots), len(kinds))
        if number > 10_000:
            raise ValueError("The pools of the chain have too many kinds for a choice of groups.")
        some = sorted(set(itertools.permutations(slots, len(kinds))))
        options.append([dict(zip(kinds, one)) for one in some])

    def groups(spans, size, given):
        """Return the number of the group of each line or column of a table, or -1 for one
        with no group: `spans` has the first one and the end of each group."""
        found = np.full(size, -1)
        for name, (begin, end) in spans.items():
            if name not in moving:
                found[begin:end] = names.index(name)
        for pool, chosen in given.items():
            if pool[0] in spans:
                index = np.concatenate([np.arange(*spans[name]) for name in pool])
                for kind, name in chosen.items():
                    found[index[kind * count : (kind + 1) * count]] = names.index(name)
        return found

    result = []
    for choice in itertools.product(*options):
        given = dict(zip(free, choice))
        bad, total = {}, 0.0
        for block in layout.blocks:
            table = np.asarray(tables[block.name])
            line = groups(layout.rows(block), table.shape[0], given)
            column = groups(layout.columns(block), table.shape[1], given)
            both = (line >= 0)[:, None] & (column >= 0)[None, :]
            bad[block.name] = both & ~allowed[np.maximum(line, 0)][:, np.maximum(column, 0)]
            total += float(np.abs(table)[bad[block.name]].sum())
        result.append((given, bad, total))
    return sorted(result, key=lambda one: one[2])


def _tighten(layout, tables, count):
    """Put the inner neurons of a chain with `loose` that are in use into the places of the
    model, as `_narrow` does for another chain. `tables` has whole numbers, and `count` is
    the number of sites. Each kind of neuron in use gets a group of the model (`_roles`).
    The tables are None if the neurons in use do not fit, or if each choice of groups has a
    weight that the model does not have: the numbers of the neurons in use are then those
    of the pools of the training."""
    found = _in_use(layout, tables)
    live = {
        pool: sorted({int(line) // count for line in np.flatnonzero(used)})
        for pool, used in found.items()
    }
    choices = _roles(layout, tables, count, live)
    if choices is None or choices[0][2] > 0:
        return None, {"+".join(pool): int(used.sum()) for pool, used in found.items()}
    # The neuron of the training in each place of each inner group: its group and its
    # number in the group, or None for a place with no neuron.
    origin = {name: [(name, place) for place in range(layout.width[name])] for name in layout.made}
    for pool, chosen in choices[0][0].items():
        old = [(name, place) for name in pool for place in range(layout.width[name])]
        new = {name: [] for name in pool}
        for kind, name in sorted(chosen.items()):
            new[name] += old[kind * count : (kind + 1) * count]
        for name in pool:
            origin[name] = new[name] + [None] * (layout.width[name] - len(new[name]))

    def index(names, spans):
        """Return the line or the column of a table of the training for each one of a
        table of the model: -1 is none. `spans` has the first one and the end of each
        group in the table of the training."""
        result = []
        for name in names:
            if name in layout.made:
                result += [-1 if one is None else spans[one[0]][0] + one[1] for one in origin[name]]
            else:
                result += range(*spans[name])
        return np.array(result, dtype=np.int64)

    strict = layout.model(layout.spare)
    home = {
        part.name: block
        for block in layout.blocks
        for part in layout.parts.get(block.name, [block])
    }
    result = {}
    for block in strict.blocks:
        for part in strict.parts.get(block.name, [block]):
            old = home[part.name]
            table = np.asarray(tables[old.name])
            lines = index(part.targets, layout.rows(old))
            columns = index(part.sources, layout.columns(old))
            if part.bias:
                columns = np.append(columns, table.shape[1] - 1)
            new = table[np.maximum(lines, 0)][:, np.maximum(columns, 0)]
            result[part.name] = new * (lines >= 0)[:, None] * (columns >= 0)[None, :]
    return _narrow(strict, strict.join(result))


def _narrow(layout, tables):
    """Put the inner neurons that are in use into the places of the model. `tables` has whole
    numbers. An inner neuron is in use if it can fire, and if it has an output weight to a
    neuron with a target or to an inner neuron in use. It can fire if it has an input weight
    above 0 from a given neuron, from the threshold, or from an inner neuron that can fire: no
    input of a neuron is below 0. A neuron that is not in use changes no sum. Return the
    tables with the form of the model and the number of inner neurons in use of each pool.
    The tables are None if a pool has more neurons in use than places.

    The check of "can fire" reads the signs of the weights only. A neuron with a weight above
    0 and a threshold that no input gets over counts as in use. The number is then too
    large, and a pool can seem too small for weights that fit it: the error is to the safe
    side.
    """
    tables = {name: np.asarray(table) for name, table in tables.items()}
    kept, in_use = {}, {}
    for pool, used in _in_use(layout, tables).items():
        in_use["+".join(pool)] = int(used.sum())
        order = np.concatenate([np.flatnonzero(used), np.flatnonzero(~used)])
        kept[pool] = order[: layout.places(pool)], used
    if any(in_use["+".join(pool)] > layout.places(pool) for pool in kept):
        return None, in_use
    narrow, result = layout.narrow(), {}
    for block in layout.blocks:
        old = tables[block.name]
        rows, columns = narrow.shape(block)
        # The old line of each new line and the old column of each new column, or -1.
        line, column = np.arange(rows), np.full(columns, -1)
        for name, (begin, end) in layout.columns(block).items():
            if name not in layout.made:
                column[slice(*narrow.columns(block)[name])] = np.arange(begin, end)
        if block.bias:
            column[-1] = old.shape[1] - 1
        for pool, (order, used) in kept.items():
            if narrow.columns_of(block, pool) is not None:
                here = layout.columns_of(block, pool)[order]
                column[narrow.columns_of(block, pool)] = np.where(used[order], here, -1)
            if pool in layout.pools.get(block.name, ()):
                here = layout.lines_of(block, pool)[order]
                line[narrow.lines_of(block, pool)] = np.where(used[order], here, -1)
        new = old[np.maximum(line, 0)][:, np.maximum(column, 0)]
        new = new * (line >= 0)[:, None] * (column >= 0)[None, :]
        result[block.name] = new.astype(np.int64)
    return result, in_use


def learn(
    layout,
    given,
    targets,
    steps=10_000,
    calm=2_000,
    harden=5_000,
    mend=None,
    cycles=4,
    batch=4096,
    rate=0.01,
    cost=1e-3,
    rest=0.1,
    again=1000,
    check=250,
    init=2.5,
    pull=1.0,
    seed=0,
    device=None,
    report=None,
    sites=None,
    late=0.0,
    excite=False,
    units="weights",
    stages=False,
    give_up=0.0,
    narrow=True,
    fade=0.0,
    ramp=None,
    quiet=0.01,
    pace=500,
    patience=3000,
    eps=1e-8,
    fold=False,
    inhibit=False,
    per_weight=False,
    below=False,
):
    """Train the blocks of a chain. Return the tables of whole numbers in the form of the model
    (a dictionary from the name of a block to its table), and facts of the training.

    `layout` has the spare neurons of the training. `given` and `targets` come from `examples`.
    The targets can have soft examples (`SOFT`): the loss has their error with their factor,
    and no check of the training counts them. The number of the examples that `give_up`
    compares with still counts them. The training has these parts (see the module text):

    1. Grow: `steps` steps with the cost `cost` of the size of a weight. In each example, each
       inner neuron rests with the probability `rest`. Each `again` steps, in the first 70% of
       the steps, the inner neurons with no output weight get new random weights: none
       from the step on at which the spare neurons can leave (`fade`).
    2. Calm: `calm` steps with the cost, and no neuron rests.
    3. Harden: `harden` steps with a pull of each weight to the nearest whole number, and no
       cost. The pull grows from a ten-thousandth of `pull`, by the same factor in each
       step: the step after the last one would have `pull`. Then each weight is rounded
       (`_settle`).
    4. If the whole numbers get an example wrong: the inner neurons that had a weight far from
       a whole number before the rounding get new random weights, and the parts 1 to 3 run
       again, the part 1 with `mend` steps: a half of `steps` if `mend` is None. This is a
       cycle. There are `cycles` cycles at most.

    Each `check` steps the training finds its mistakes, and a half of each batch then comes
    from them.

    With `sites` (`Sites`), the weights are shared: the method "shared". Each weight of a
    class of `_ties` has the same value. The gradient of a weight is then the mean of the
    gradients of its class, so the weights of a class stay the same in each step, and a class
    learns from each of its sites. The cost of the size of a weight and the pull count a
    class one time (see `per_weight` for the cost). New random weights are those of the
    first weight of each class, and
    only neurons of the same site become one neuron. The weight of a block of `Chain.alike`
    for the given neurons of a site stays at 0 or above: in tries with the chain `guess`
    of Sudoku, a training often made its rule with a counter whose output falls with the
    number of the candidates, and the two counters of the model cannot do the work of such
    a rule.

    With `late`, the first part 1 has no cost in this share of its steps: the cost then
    grows to `cost` in the share `ramp` of the steps, and None is the share of `late`
    again. With `excite`, a weight from an inner neuron
    to a neuron with a target stays from 0 to 1 in the parts 1 and 2, from the end of the
    first step on: a first random weight can be above 1. The cost then makes this weight 1
    and the input weights of the inner neuron small, and not the other way round: the output
    of the inner neuron gets the size that its reader needs.

    With `inhibit` too, the limit is from -1 to 1. A reader that an inner neuron turns off
    needs a weight below 0: `sound` of Sudoku is such a reader. The stages are those of
    `excite`. The limit is set at the end of each step, as that of `excite`: a first random
    weight, and the sum of the weights of neurons that become one, can be outside it until
    the next step. The limit says how large the weight can get, and the cost is smaller
    with a large weight here and small input weights of the inner neuron: in a try with
    `conflict` of Sudoku, most such weights were at -1 before the whole numbers, and some
    were nearer to 0. Without the limit, the whole numbers of the inner neurons come first
    and those of their reader last, with no weight that still learns. Two trainings of
    `conflict` of Sudoku were right in each example before this last stage and wrong
    after it. At its start, some inner neurons had a threshold weight of 2 to 4 and
    a weight in `sound` from -0.67 to -0.27, or the threshold weight of `sound` was near
    0.3: the nearest whole number of such a weight can be 0
    (`experiments/shared_weights/README.md`). `inhibit` without `excite` is a `ValueError`.

    With `per_weight`, the cost of the size of a weight counts each weight of a class, and
    not a class one time: a weight that n sites share costs n times as much, as n weights
    with no sharing do. In the tries with `conflict` of Sudoku, 6 of 18 trainings of the
    small model solved the chain with `inhibit` alone, and 14 with both options. In a
    training with `inhibit` alone, each neuron that finds a cell with no candidate had a
    threshold weight near 0.5, and small weights above 0 for the candidates of other
    cells: the whole numbers lost two of these neurons. A reason that fits, and that no
    run tested: these small weights did a part of the work of the threshold, and they were
    cheap. Each of them was one of the 4 weights of a class, and the threshold weight is a
    class of its own.

    With `below`, a weight of an inner neuron from a given neuron stays at 0 or below: a
    given neuron can only turn the inner neuron off. A first random weight, and a new one
    of an idle neuron (`again`), gets its size with the sign below 0, and the limit is set
    again at the end of each step. This is for a chain whose rule falls with no given
    neuron: `sound` of Sudoku is 0 if each candidate of a cause is 0 (`_cause_sites`), so a
    candidate that is 1 never makes a conflict. A block of `alike` that reads a given group
    with sites has the opposite limit for these weights, 0 or above: `below` in a chain
    with such a block is a `ValueError`.

    `units` says where the unit of a neuron of the part 3 comes from: "weights" is the unit
    of `_scale`, and "outputs" is the unit of `_scale_out`, from the outputs of the neuron in
    a part of the examples: each one of fewer than 100,000, and else one of each few, 50,000
    to 100,000 of them. With "outputs" and `excite`, an inner block that only blocks with a
    target read gets no unit: the limit gave its neurons their size. Shared weights need
    "outputs": another unit is a `ValueError`.

    With `stages`, the part 3 makes whole numbers of one set of weights after the other, and
    not of all at one time. A stage: give the neurons of an inner block their units, pull
    the weights of the stage for `harden` steps, round them, and keep them from then on. If
    an example is then wrong, `harden` more steps follow with no pull and no cost: the
    weights that are still free learn to work with the whole numbers. The stages are: each
    inner block in the order of the rounds, and then the blocks with a target. With
    `excite`, the limited weights and the inner blocks that only blocks with a target read
    come after the other inner blocks, the limited weights first. The limit then stays in
    each part, and the neurons of such a block that are near the same whole numbers become
    one before the stage of the limited weights. An inner neuron with a weight far from a
    whole number before the rounding of its stage gets new weights in a cycle.

    With `fold`, after the stage of an inner block that is not one of these last blocks, the
    output of each of its neurons that has the same output in each state goes to the
    thresholds of the neurons that read it (`_fold`). Such a neuron is a second threshold.
    With shared weights, a reader with no site reads one of them in each site, and each
    gives a part of the threshold: an eighth with 8 sites. With a threshold weight of 1
    after its stage, the output weight of the neuron is this eighth, and the stage of the
    reader rounds it to 0. The facts then have the number of the stages with such neurons
    (`folded`).

    With `give_up`, the training stops if more than this share of the examples is wrong at
    one of these times: when the cost has its whole size (`late`), at the end of a part 1
    in which the spare neurons left (`fade`), after the more steps of a stage, and after the
    last stage. The tables are then None, and the fact `stopped` says where it stopped: such
    a training seldom ends with whole numbers that are right. The first check is not at the
    end of the steps with no cost: in tries with the Sudoku of 81 cells, a training was
    wrong in most examples until the cost started. With `fade`, it is in the middle of the
    steps in which the spare neurons can leave: in a try with 81 cells, a training that
    was wrong in more examples when the cost had its whole size was right in each one
    4,000 steps later. The check of `fade` is not at the step in which the neurons have
    left: in tries, a training with 12% of wrong examples at this step had none at the end
    of the part.

    With `fade`, the spare neurons leave in the first part 1: the training starts with more
    neurons than the model has places for, and ends with those that fit. With shared
    weights, a kind of neuron leaves: the neurons of each site with the same weights. Else
    a kind is one neuron. The kinds can leave from the step on at which the cost has its
    whole size (`late` and `ramp`), or from 40% of the steps on: at a whole step, so with
    few steps the cost can have its whole size one step later. They leave one after the
    other, and only while the training is right: while the mean error of the last batches
    is `quiet` at most.

    The next kind to leave is one of a pool with more kinds than the model has places for:
    the one that the others miss the least. This is the kind with the smallest error of a
    part of the examples (one of each few, 50,000 to 100,000 of them) when each of its
    weights is 0. If this error is `quiet` at most, the kind leaves at once. Else its
    output is multiplied by a factor, and its weights do not change: the neurons that stay
    learn its work. The factor falls from 1 by 1/`pace` in each step in which the training
    is right, and it rises as fast in each step with a mean error above 2 `quiet`. At 0
    the kind has left: each of its weights is 0 from then on. A kind whose factor has no
    new lowest value in `patience` steps comes back, with the output that it then has, and
    another kind leaves in its place. A kind that came back can leave again when a kind
    has left, or when each kind came back. At the share `fade` of the steps, each kind
    that is still spare leaves at once: with `fade` 1, at the last of these steps.

    In a chain with `Chain.loose`, each kind that stays then gets its group of the model.
    Each choice of the groups has weights that the model does not have (`_roles`). The
    choice with the smallest error of the part of the examples when these weights are 0 is
    taken, and these weights leave as a kind does. They do not come back, and no other
    choice is taken: if the training does not stay right with a smaller factor, they leave
    at the end of the time. From the first step on at which a kind can leave, no idle
    neuron gets new random weights. The fact `left` has the number of the kinds that left
    at once (`at_once`: the weights of the choice of the groups count as a kind), with a
    factor (`slowly`) and at the end of the time (`forced`), how many times a kind came
    back (`back`), and the steps at which the first kind could leave and at which each
    kind had left (`first` and `last`, or None). The first kind can leave at the first
    step of this time at which the training is right, or at the end of the time.

    `eps` is the number of this name of the optimizer, Adam. It divides the step of a
    weight by the size of the last gradients of this weight: a weight with small gradients
    then moves as far as one with large gradients. With a larger `eps`, a weight with
    gradients below it moves less. The cost of the size of a weight has a small gradient:
    it then changes a weight more slowly than the error of the examples does.

    With `narrow` False, the tables are those of the training, with its spare neurons, and
    not those of the model: the whole numbers before the neurons with the same input weights
    become one. With shared weights, each class then has one value (for `widen`).

    The tables are None if the inner neurons in use do not fit into the places of the model.
    The facts say how many examples the whole numbers get wrong after each rounding (`rounds`:
    the last number is for the tables of the result, before the neurons go to their places:
    with `narrow` False, for the tables that the function returns),
    how many inner neurons had the input weights of another neuron of their pool after a
    rounding (`joined`: this counts the spare neurons with no weight too, and not the neurons
    that `_join_near` joined before) and how many are in use in each pool (`in_use`).
    A training that gives a weight that is no number is a `ValueError`.
    """
    import torch

    device = trained._device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    given = {name: torch.as_tensor(value, device=device) for name, value in given.items()}
    targets = {name: torch.as_tensor(value, device=device) for name, value in targets.items()}
    count = len(next(iter(given.values())))
    tables = _start(layout, init, device, generator)
    state = {"step": 0, "mean": 0.0, "mistakes": torch.zeros(0, dtype=torch.int64, device=device)}
    if units not in ("weights", "outputs"):
        raise ValueError(f"There is no unit `{units}`: `units` is `weights` or `outputs`.")
    if sites is not None and (units != "outputs" or not stages or cycles):
        # Else a choice is one for a neuron, and not for a kind: `_scale` gives each neuron
        # a unit of its own, `_units` takes the weights of a neuron with no output weight,
        # and `_settle` makes one neuron of two before a repair cycle. A neuron at the border
        # of a grid has fewer weights: the classes of the weights would then get the values
        # of one site.
        text = "With shared weights, the unit of a neuron comes from its outputs"
        raise ValueError(f"{text}, the whole numbers come in stages, and there is no cycle.")
    if layout.chain.loose and (sites is None or not fade or not narrow):
        text = "A chain with `loose` needs shared weights, spare neurons that leave (`fade`)"
        raise ValueError(f"{text}, and tables in the form of the model.")
    if layout.plain and fade:
        # `fade` counts the kinds of a site, and such a neuron is a kind of its own.
        raise ValueError("A chain with a block with no sites (`plain`) has no `fade`.")
    if inhibit and not excite:
        raise ValueError("`inhibit` is a limit of `excite`: the training needs `excite` too.")
    # The lowest value of a weight from an inner neuron to a neuron with a target.
    low = -1.0 if inhibit else 0.0
    ramp = late if ramp is None else ramp
    if late and not ramp > 0:
        raise ValueError("The cost grows in a share of the steps above 0 (`ramp`).")
    if fade and not (pace >= 1 and patience >= 1):
        raise ValueError("`pace` and `patience` are numbers of steps: 1 or more.")
    if fade and not (late + ramp if late else 0.4) < fade <= 1:
        raise ValueError("The spare neurons must leave after the cost has its whole size.")
    if fade and int(fade * steps) <= int((min(1.0, late + ramp) if late else 0.4) * steps):
        raise ValueError("The training has too few steps for the spare neurons to leave.")
    ties, apart, same = (None, None, None) if sites is None else _ties(layout, sites, device)
    # The groups that an inner block reads. An inner block that only blocks with a target
    # read gets its size from the limit of its output weights.
    read = {n for block in layout.blocks if block.name in layout.inner for n in block.sources}
    pinned = [
        block.name
        for block in layout.blocks
        if excite and block.name in layout.inner and not set(block.targets) & read
    ]
    sample = None
    if units == "outputs":
        some = torch.arange(0, count, max(1, count // 50_000), device=device)
        values, _, ones = _batch(given, targets, some, torch.float32)
        sample = (values, ones)
    # The columns of the weights from an inner neuron to a neuron with a target.
    limited = [
        (block.name, span)
        for block in layout.blocks
        if excite and block.name not in layout.inner
        for name, span in layout.columns(block).items()
        if name in layout.made
    ]

    # The columns of the weights of a block of `alike` from the given neurons of a site: such
    # a neuron counts them, so the weight is not below 0.
    counting = [
        (block.name, span)
        for block in layout.blocks
        if sites is not None and layout.among(block, layout.chain.alike)
        for name, span in layout.columns(block).items()
        if name not in layout.made and name in sites.site
    ]

    # The columns of the weights of an inner block from a given neuron: with `below`, such a
    # weight is not above 0.
    lowered = [
        (block.name, span)
        for block in layout.blocks
        if below and block.name in layout.inner
        for name, span in layout.columns(block).items()
        if name not in layout.made
    ]
    if lowered and counting:
        raise ValueError("A chain with a block of `alike` has no `below`: the limits differ.")

    def share():
        """Make one value of each class of shared weights again: the first one. The weights
        that have a limit of 0 start above it: with `inhibit`, their limit is -1. Those of
        `below` start below 0. A sum of the output weights of neurons that
        become one has no fixed order on a GPU: two sites can then differ a little. Each
        weight of a neuron that left stays 0 (`fade`)."""
        with torch.no_grad():
            for name, (begin, end) in limited:
                if not inhibit:
                    tables[name][:, begin:end].abs_()
            for name, (begin, end) in counting:
                tables[name][:, begin:end].abs_()
            for name, (begin, end) in lowered:
                tables[name][:, begin:end].abs_().neg_()
            if ties is not None:
                for name, tie in ties.items():
                    tables[name].copy_(tie.first_of(tables[name]))
            for name, mask in hold["out"].items():
                tables[name].masked_fill_(mask, 0.0)

    def mass(table, name):
        """Return the sum of the sizes of the weights of a table (`_mass`)."""
        return _mass(table, None if ties is None else ties[name], per_weight)

    # The weights that a stage keeps (`frozen`, with their values in `fixed`), the weights
    # that the part "harden" pulls (None is each weight), and the weights of the neurons that
    # left (`fade`): they stay 0.
    hold = {"frozen": {}, "fixed": {}, "pull": None, "out": {}}

    def away(masks):
        """Return the pull: the squared distance of some weights to whole numbers."""
        total = 0.0
        for name, table in tables.items():
            if masks is not None and name not in masks:
                continue
            far = (table - table.detach().round()) ** 2
            if ties is not None:
                far = far * ties[name].part
            total = total + (far if masks is None else far * masks[name]).sum()
        return total

    if ties is not None:
        with torch.no_grad():
            for name, tie in ties.items():
                tables[name] *= tie.fan[:, None]
    share()
    inside = [block for block in layout.blocks if block.name in layout.inner]
    whole = len(sites.spots) if sites is not None else 1
    # The leaving of the spare neurons (`fade`). `gone` has the lines of each inner block that
    # leave now, and `left` those that have left. `fading` has the weights of each table that
    # leave now: those of the neurons that leave, or weights that the model does not have
    # (`Chain.loose`).
    gone, fading = {}, {}
    left = {
        block.name: torch.zeros(len(tables[block.name]), dtype=torch.bool, device=device)
        for block in inside
    }
    # The state of the leaving: the factor of the outputs that leave now, its lowest value
    # and the steps since it had this value first, the kind that leaves now, the kinds that
    # came back since a kind left, if each pool has its places (`done`), and if each neuron
    # has its group of the model (`roles`).
    leaving = {"factor": 1.0, "low": 1.0, "since": 0, "kind": None, "tried": set()}
    leaving |= {"done": False, "roles": not layout.chain.loose}
    # The facts of the leaving: the kinds that left at once, that left slowly, that came
    # back, and that left at the end of the time, and the first and the last step of it.
    told = {"at_once": 0, "slowly": 0, "back": 0, "forced": 0, "first": None, "last": None}
    probe = None
    if fade:
        some = torch.arange(0, count, max(1, count // 50_000), device=device)
        probe = _batch(given, targets, some, torch.float32)

    def trial(masks):
        """Return the error of some examples with some weights at 0: `masks` has these
        weights of each table. The examples are one of each few, 50,000 to 100,000 of them."""
        with torch.no_grad():
            used = {
                name: table.masked_fill(masks[name], 0.0) if name in masks else table
                for name, table in tables.items()
            }
            values, goals, ones = probe
            error = _errors(layout, _sums(layout, used, values, ones), goals) ** 2
            return float(error.sum() / len(ones))

    def spare():
        """Return each kind of inner neuron that can leave now: its block, its lines and its
        name. It is a kind of a pool with more kinds than places that did not come back
        since a kind left."""
        result = []
        for block in inside:
            kinds = torch.arange(len(tables[block.name]), device=device)
            if same is not None:
                kinds = same[block.name]
            for pool in layout.pools[block.name]:
                lines = torch.as_tensor(layout.lines_of(block, pool), device=device)
                alive = torch.unique(kinds[lines][~left[block.name][lines]])
                if len(alive) > layout.places(pool) // whole:
                    for kind in alive.tolist():
                        result.append((block, kinds == kind, (block.name, kind)))
        if result and all(name in leaving["tried"] for _, _, name in result):
            # Each kind came back. The others have changed since: each can leave again.
            leaving["tried"].clear()
        return [one for one in result if one[2] not in leaving["tried"]]

    def roles():
        """Return each choice of the groups of the model for the kinds that stay
        (`Chain.loose`): the weights of each table that the model does not have with it."""
        plain = {name: table.detach().cpu().numpy() for name, table in tables.items()}
        live = {}
        for block in inside:
            for pool in layout.pools[block.name]:
                lines = torch.as_tensor(layout.lines_of(block, pool), device=device)
                kept = torch.nonzero(~left[block.name][lines]).ravel() // whole
                live[pool] = sorted(set(kept.tolist()))
        return [
            {name: torch.as_tensor(mask, device=device) for name, mask in bad.items()}
            for _, bad, _ in _roles(layout, plain, whole, live)
        ]

    def start(rows, more):
        """Let some neurons and some weights start to leave: `rows` has the lines of inner
        blocks, and `more` has weights of tables. These weights stay as they are."""
        masks = {name: torch.zeros_like(table, dtype=torch.bool) for name, table in tables.items()}
        with torch.no_grad():
            for block in inside:
                if block.name in rows:
                    out = rows[block.name]
                    gone[block.name] = out
                    masks[block.name][out] = True
                    for _, lines, reader, columns in _readers(layout, block):
                        chosen = torch.as_tensor(columns, device=device)[out[lines]]
                        masks[reader.name][:, chosen] = True
                    fading[block.name] = out[:, None].expand_as(tables[block.name]).clone()
            for name, mask in more.items():
                masks[name] |= mask
                fading[name] = fading[name] | mask if name in fading else mask.clone()
            hold["frozen"] = masks
            hold["fixed"] = {name: table.detach().clone() for name, table in tables.items()}
        leaving["factor"], leaving["low"], leaving["since"] = 1.0, 1.0, 0

    def faded(factor):
        """Return the tables with the output of each neuron that leaves times a factor:
        relu(a * f) is relu(a) * f for a factor that is not below 0. A weight that leaves
        with no neuron has the factor too."""
        return {
            name: table * torch.where(fading[name], factor, 1.0) if name in fading else table
            for name, table in tables.items()
        }

    def drop():
        """Make each weight that leaves now 0. These weights stay 0 from here on: the
        optimizer still has a direction for them."""
        with torch.no_grad():
            for block in inside:
                if block.name in gone:
                    _clear(layout, tables, block, gone[block.name])
                    left[block.name] |= gone[block.name]
            for name, mask in hold["frozen"].items():
                hold["out"][name] = mask | hold["out"][name] if name in hold["out"] else mask
        gone.clear()
        fading.clear()
        hold["frozen"], hold["fixed"] = {}, {}
        leaving["tried"].clear()
        share()

    def release():
        """Let the neurons that leave now come back: the others did not learn their work in
        time. Their outputs keep the size that they have now, and they learn again."""
        with torch.no_grad():
            for name, mask in fading.items():
                tables[name].mul_(torch.where(mask, leaving["factor"], 1.0))
        gone.clear()
        fading.clear()
        hold["frozen"], hold["fixed"] = {}, {}
        leaving["tried"].add(leaving["kind"])
        share()

    def advance(force=False):
        """Do one step of the leaving of the spare neurons (see `fade`). With `force`, each
        neuron that is still spare leaves now."""
        if fading:
            # The outputs that leave fall while the others do the work, and they come back
            # while the others are far from it.
            leaving["since"] += 1
            if state["mean"] <= quiet:
                leaving["factor"] -= 1.0 / pace
            elif state["mean"] > 2 * quiet:
                leaving["factor"] = min(1.0, leaving["factor"] + 1.0 / pace)
            if leaving["factor"] < leaving["low"]:
                leaving["low"], leaving["since"] = leaving["factor"], 0
            if leaving["factor"] <= 0.0 or force:
                told["slowly" if leaving["factor"] <= 0.0 else "forced"] += 1
                drop()
            elif leaving["since"] > patience and leaving["kind"] is not None:
                # Another kind leaves in its place.
                told["back"] += 1
                release()
            if not force:
                return
        if state["mean"] > quiet and not force:
            # The training is not yet right with the neurons that it has.
            return
        if told["first"] is None:
            told["first"] = state["step"]
        while not leaving["done"]:
            some = spare()
            fact = {"step": state["step"], "part": "leave"}
            if some:
                # The kind that the others miss the least leaves first.
                costs = [
                    trial({block.name: lines[:, None].expand_as(tables[block.name])})
                    for block, lines, _ in some
                ]
                best = min(range(len(some)), key=costs.__getitem__)
                block, lines, leaving["kind"] = some[best]
                start({block.name: lines}, {})
                fact |= {"block": block.name, "line": int(torch.nonzero(lines)[0])}
            elif not leaving["roles"]:
                # Each pool has its places: each kind that stays gets its group of the
                # model, and the weights that the model does not have leave.
                choices = roles()
                costs = [trial(masks) for masks in choices]
                best = min(range(len(choices)), key=costs.__getitem__)
                start({}, choices[best])
                leaving["roles"], leaving["kind"] = True, None
                fact |= {"block": "+".join(layout.chain.loose)}
            else:
                leaving["done"], told["last"] = True, state["step"]
                return
            at_once = costs[best] <= quiet
            if report is not None:
                report(fact | {"error": round(costs[best], 5), "at_once": at_once})
            if not at_once and not force:
                return
            # The others do not miss it: it leaves at once.
            told["at_once" if at_once else "forced"] += 1
            drop()

    def run(part, number, first, last, wait=0.0, leave=0.0):
        """Do `number` steps of a part. The rate goes from `first` to `last`. With `wait`,
        the cost of the size of a weight starts after this share of the steps. With `leave`,
        the spare neurons leave until this share of the steps (`fade`)."""
        if not number:
            return
        optimizer = torch.optim.Adam(list(tables.values()), lr=first, eps=eps)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, number, eta_min=last)
        # The steps in which the spare neurons leave.
        first_out, last_out = int((min(1.0, wait + ramp) if wait else 0.4) * number), 0
        seek = first_out
        if leave:
            last_out = int(leave * number)
            # The search has the first half of the time in which the neurons can leave.
            seek = (first_out + last_out) // 2
        for step in range(number):
            fresh = part == "grow" and again and step and step % again == 0
            # No new weights after the choice of the neurons that leave: their weights stay.
            if fresh and step <= 0.7 * number and not (last_out and step >= first_out):
                _revive(layout, tables, init, generator, ties=ties, kinds=same)
                share()
            used = tables
            if last_out and step >= first_out and not leaving["done"]:
                # At the end of their time, the neurons that are still spare leave at once:
                # with `fade` 1, at the last step.
                advance(force=step >= min(last_out, number - 1))
            if fading:
                used = faded(leaving["factor"])
            if wait and step == seek:
                # A kind that leaves now has the output of this step.
                check_up("the search", used)
            if state["step"] and state["step"] % check == 0:
                far = _mistakes(layout, used, given, targets, FAR, torch.float32, _part(tables))
                state["mistakes"] = torch.nonzero(far).ravel()
                if report is not None:
                    fact = {"step": state["step"], "part": part, "loss": round(state["mean"], 4)}
                    report(fact | {"mistakes": len(state["mistakes"])})
            index = torch.randint(count, (batch,), device=device, generator=generator)
            if len(state["mistakes"]):
                size, most = (batch // 2,), len(state["mistakes"])
                hard = torch.randint(most, size, device=device, generator=generator)
                index[: batch // 2] = state["mistakes"][hard]
            values, goals, ones = _batch(given, targets, index, torch.float32)
            resting = rest if part == "grow" else 0.0
            sums = _sums(layout, used, values, ones, resting, generator)
            error = (_errors(layout, sums, goals) ** 2).sum() / batch
            if part == "harden":
                # The cost of the size of a weight stops: it works against the pull, because
                # it makes the input weights of a neuron large and its output weights small.
                strength = pull * 1e-4 ** (1 - step / number)
                loss = error + strength * away(hold["pull"])
            elif part == "adapt":
                loss = error
            else:
                now = cost
                if wait:
                    # With `ramp` as `late`, this is the same number as before `ramp`.
                    grown = (step / (wait * number) - 1.0) * (wait / ramp)
                    now = cost * min(1.0, max(0.0, grown))
                loss = error + now * sum(mass(table, name) for name, table in tables.items())
            optimizer.zero_grad()
            loss.backward()
            if ties is not None:
                for name, tie in ties.items():
                    tables[name].grad = tie.mean(tables[name].grad)
            optimizer.step()
            schedule.step()
            with torch.no_grad():
                if part != "harden" or stages:
                    for name, (begin, end) in limited:
                        tables[name][:, begin:end].clamp_(low, 1.0)
                for name, (begin, end) in counting:
                    tables[name][:, begin:end].clamp_(min=0.0)
                for name, (begin, end) in lowered:
                    tables[name][:, begin:end].clamp_(max=0.0)
                for name, mask in hold["frozen"].items():
                    tables[name].copy_(torch.where(mask, hold["fixed"][name], tables[name]))
                for name, mask in hold["out"].items():
                    tables[name].masked_fill_(mask, 0.0)
            state["mean"] = 0.98 * state["mean"] + 0.02 * float(error.detach())
            state["step"] += 1
        if last_out:
            # The neurons that stay had the last steps of the part to learn the work.
            check_up("the fade")

    def check_up(where, used=None):
        """Stop the training if too many examples are wrong (`give_up`). A weight that is no
        number is a `ValueError` here too: the next training would not help. `used` has
        the tables of the step, if they are not those of the weights (`faded`)."""
        if give_up:
            used = tables if used is None else used
            far = _mistakes(layout, used, given, targets, FAR, torch.float32, _part(tables))
            if int(far.sum()) > give_up * count:
                if not all(bool(torch.isfinite(table).all()) for table in tables.values()):
                    raise ValueError("The training gave a weight that is no number.")
                raise _GiveUp(where, int(far.sum()))

    def stage(masks):
        """Pull some weights to whole numbers, round them and keep them. `masks` has the
        weights of each table of the stage: None is each weight of the table. Return which
        of them were far from a whole number before the rounding."""
        with torch.no_grad():
            for name, mask in masks.items():
                if mask is None:
                    masks[name] = torch.ones_like(tables[name], dtype=torch.bool)
        hold["pull"] = masks
        run("harden", harden, rate / 3, 0.0)
        hold["pull"], far = None, {}
        with torch.no_grad():
            for name, mask in masks.items():
                table = tables[name]
                far[name] = ((table - table.round()).abs() > 0.1) & mask
                table.copy_(torch.where(mask, table.round(), table))
                hold["frozen"][name] = mask | hold["frozen"].get(name, torch.zeros_like(mask))
                hold["fixed"][name] = table.detach().clone()
        free = any(
            name not in hold["frozen"] or not bool(hold["frozen"][name].all()) for name in tables
        )
        missed = _mistakes(layout, tables, given, targets, FAR, torch.float32, _part(tables))
        if report is not None:
            fact = {"step": state["step"], "part": "round", "loss": round(state["mean"], 4)}
            report(fact | {"mistakes": int(missed.sum()), "weights": sorted(masks)})
        if free and bool(missed.any()):
            state["mistakes"] = torch.nonzero(missed).ravel()
            run("adapt", harden, rate / 3, rate / 30)
        check_up("the stage of " + ", ".join(sorted(masks)))
        return far

    def harden_in_stages():
        """Make whole numbers of one set of weights after the other (see `stages`). Return
        which inner neurons had a weight far from a whole number before a rounding."""
        inside = [block for block in layout.blocks if block.name in layout.inner]
        flawed = {
            block.name: torch.zeros(len(tables[block.name]), dtype=torch.bool, device=device)
            for block in inside
        }

        def note(far):
            """An inner neuron is flawed if an input weight or an output weight was far."""
            for block in inside:
                if block.name in far:
                    flawed[block.name] |= far[block.name].any(dim=1)
                for _, lines, reader, columns in _readers(layout, block):
                    if reader.name in far:
                        lines = torch.as_tensor(lines, device=device)
                        flawed[block.name][lines] |= far[reader.name][:, columns].any(dim=0)

        for block in inside:
            if block.name not in pinned:
                _units(layout, tables, apart, sample, same, pinned, only=block.name)
                share()
                note(stage({block.name: None}))
                if fold and _fold(layout, tables, block, ties, hold["frozen"]):
                    # The stages keep the weights that they have now.
                    facts["folded"] = facts.get("folded", 0) + 1
                    for name in hold["fixed"]:
                        hold["fixed"][name] = tables[name].detach().clone()
        # The neurons of a block of `pinned` that are near the same whole numbers become one
        # before their output weights are whole numbers: a stage keeps its weights, so a
        # sum of two output weights could not stay after it. A sum above the limit of 1 does
        # not stay either: the next step cuts it to 1, and the training can then fail.
        for block in inside:
            if block.name in pinned:
                _units(layout, tables, apart, sample, same, pinned, only=block.name)
                facts["joined"] += _join_parts(layout, tables, block, apart, same)
        share()
        if limited:
            masks = {}
            for name, (begin, end) in limited:
                mask = masks.setdefault(name, torch.zeros_like(tables[name], dtype=torch.bool))
                mask[:, begin:end] = True
            note(stage(masks))
        for block in inside:
            if block.name in pinned:
                # Neurons that do one work in parts have the same output weights now, of 1:
                # they become one before the rounding of their input weights. The output
                # weights of a neuron that leaves are 0 from here on.
                facts["joined"] += _join_parts(layout, tables, block, apart, same)
                share()
                for name in hold["fixed"]:
                    hold["fixed"][name] = tables[name].detach().clone()
                note(stage({block.name: None}))
        # The last stage: each weight of a block with a target that no stage has yet.
        last = {}
        for block in layout.blocks:
            kept = hold["frozen"].get(block.name)
            if block.name not in layout.inner and (kept is None or not bool(kept.all())):
                last[block.name] = None if kept is None else ~kept
        if last:
            note(stage(last))
        hold["frozen"].clear()
        hold["fixed"].clear()
        return flawed

    facts = {"joined": 0, "rounds": []}

    def cycle_of():
        """Do the parts 2 and 3 of a cycle, and count the wrong examples. Return which
        inner neurons had a weight far from a whole number before the rounding."""
        run("calm", calm, rate / 3, rate / 30)
        if stages:
            flawed = harden_in_stages()
        else:
            _units(layout, tables, apart, sample, same, pinned)
            share()
            run("harden", harden, rate / 3, 0.0)
        if not all(bool(torch.isfinite(table).all()) for table in tables.values()):
            raise ValueError("The training gave a weight that is no number.")
        if not stages:
            flawed = _flawed(layout, tables)
        checked = tables
        if not narrow:
            # These tables are the result: the count of the wrong examples is theirs.
            checked = state["whole"] = {
                name: table.detach().round().cpu().numpy().astype(np.int64)
                for name, table in tables.items()
            }
        facts["joined"] += _settle(layout, tables, apart)
        with torch.no_grad():
            facts["rounds"].append(wrong(layout, checked, given, targets, device))
        return flawed

    try:
        run("grow", steps, rate, rate / 10, late, fade)
        for cycle in range(cycles + 1):
            flawed = cycle_of()
            if not facts["rounds"][-1] or cycle == cycles:
                break
            _revive(layout, tables, init, generator, flawed, ties)
            share()
            state["mistakes"] = state["mistakes"][:0]
            run("grow", steps // 2 if mend is None else mend, rate / 3, rate / 10)
    except _GiveUp as stop:
        where, mistakes = stop.args
        facts |= {"stopped": where, "mistakes": mistakes, "loss": round(state["mean"], 4)}
        facts |= {"left": told} if fade else {}
        return None, facts | {"in_use": {}}
    facts["loss"] = round(state["mean"], 4)
    facts |= {"left": told} if fade else {}
    if not narrow:
        return state["whole"], facts | {"in_use": {}}
    wide = {name: table.detach().cpu().numpy().astype(np.int64) for name, table in tables.items()}
    del tables
    if layout.chain.loose:
        narrow, facts["in_use"] = _tighten(layout, wide, len(sites.spots))
    else:
        narrow, facts["in_use"] = _narrow(layout, wide)
    return narrow, facts


def widen(layout, sites, tables, other, places):
    """Return the tables of a chain for another size of its task: for the layout `other`
    with the sites `places`. `tables` has whole numbers for the layout `layout` with the
    sites `sites`, and one value for each class of weights (`_ties`).

    The class of a weight does not name the size of the task: it is the groups and the kinds
    of its two neurons, and the offset between their sites. So each weight of the new tables
    gets the value of its class. A class that `tables` does not have gets 0. With a limit of
    the offsets (`reach` of a chain), a small grid has each class of a large one.

    Only the kinds of inner neurons in use go to the new tables, with the numbers from 0 on:
    `other` can have fewer spare neurons. A kind is in use if it can fire, and if it has an
    output weight to a neuron with a target or to a kind in use. A kind can fire if one of
    its neurons has an input weight above 0 from a given neuron, from the threshold or from
    a kind that can fire: no input of a neuron is below 0. Return None if a group of `other`
    has fewer neurons in a site than `tables` has kinds in use. The kinds of a group stay in
    their group: a pool of two groups can have a free place in the other group, and the
    result is None then too.

    A class with two values in `tables`, or with a value in a part of its weights only, is a
    `ValueError`: the tables do not have shared weights. So is a weight with an offset that
    the chain does not allow (`wide` and `reach`): `_ties` gives such a weight no class. So
    is a chain with a block with no sites (`Chain.plain`): the number of its kinds comes
    from the size. And so is a group that has sites in one of the two sizes only: the two
    sizes then do not have the same classes. With the sites that the order of the neurons
    gives (`_counted_sites`), this is a model with 1 clause: its one `sound` neuron counts
    as the neuron of the clause.
    """
    tables = {name: np.asarray(table) for name, table in tables.items()}
    chain = layout.chain
    if layout.plain or other.plain:
        raise ValueError("A chain with a block with no sites (`plain`) has one size only.")
    for name in sorted({name for b in layout.blocks for name in (*b.sources, *b.targets)}):
        if _sited(layout, sites, name) != _sited(other, places, name):
            text = f"The group {name} has sites in one of the two sizes only"
            raise ValueError(f"{text}: the two sizes do not have the same classes of weights.")

    def maps(layout, sites, groups, bias, block=None):
        """Return the neurons of some groups side by side: for each one its group, its kind
        and its site, and the places of each (group, kind, site). With `block`, the kinds
        are those that the block sees: some neurons of a site can then have one kind."""
        about, place = [], {}
        for name in groups:
            site, kind = _about(layout, sites, name, block)
            for one, sort in zip(site.tolist(), kind.tolist()):
                if sort >= 0:
                    place.setdefault((name, sort, one), []).append(len(about))
                about.append((name, sort, one))
        if bias:
            place[None, 0, -1] = [len(about)]
            about.append((None, 0, -1))
        return about, place

    # The kinds that can fire, from the first block to the last: a kind needs an input
    # weight above 0 from a given neuron, from the threshold or from a kind that can fire. A
    # neuron at the border of a grid can have no such weight: one neuron of the kind is
    # enough.
    able = {name: set() for name in layout.made}
    for block in layout.blocks:
        if block.name in layout.inner:
            lines, _ = maps(layout, sites, block.targets, False)
            columns, _ = maps(layout, sites, block.sources, block.bias, block)
            live = [name not in layout.made or sort in able[name] for name, sort, _ in columns]
            fires = ((tables[block.name] > 0) & np.array(live)[None, :]).any(axis=1)
            for (name, sort, _), one in zip(lines, fires, strict=True):
                if one and sort >= 0:
                    able[name].add(sort)
    # The kinds in use of each group of inner neurons, from the last block to the first.
    # Each neuron of a kind in use counts: also one that cannot fire in this grid.
    used = {name: set() for name in layout.made}
    for block in reversed(layout.blocks):
        table = tables[block.name]
        lines, _ = maps(layout, sites, block.targets, False)
        columns, _ = maps(layout, sites, block.sources, block.bias, block)
        keep = np.ones(len(table), dtype=bool)
        if block.name in layout.inner:
            keep = np.array([sort in able[name] and sort in used[name] for name, sort, _ in lines])
            for name in block.targets:
                used[name] = {sort for (n, sort, _), k in zip(lines, keep) if k and n == name}
        heard = np.abs(table[keep]).sum(axis=0) > 0
        for (name, sort, _), one in zip(columns, heard):
            if one and name in layout.made and sort >= 0:
                used[name].add(sort)
    number = {
        name: {sort: place for place, sort in enumerate(sorted(kinds))}
        for name, kinds in used.items()
    }
    count = len(places.spots)
    if any(len(kinds) > other.width[name] // max(count, 1) for name, kinds in number.items()):
        return None

    def spots_of(sites):
        spots = _spots(sites)
        return spots, {tuple(spot): index for index, spot in enumerate(spots.tolist())}

    (old_spots, old_where), (new_spots, new_where) = spots_of(sites), spots_of(places)
    if old_spots.shape[1] != new_spots.shape[1]:
        raise ValueError("The positions of the sites of the two sizes are not of one form.")

    def pairs(spots, where, line_of, column_of, key):
        """Return each (line, column) of a class in a layout."""
        reader, kind, source, sort, offset = key
        found = []
        for site in range(len(spots)) if offset is not None or reader[1] else [-1]:
            if offset is not None:
                there = [where.get(tuple((spots[site] + np.array(offset)).tolist()))]
            elif source[1]:
                there = range(len(spots))
            else:
                there = [-1]
            for line in line_of.get((reader[0], kind, site), ()):
                for one in there:
                    for column in column_of.get((source[0], sort, one), ()):
                        found.append((line, column))
        return found

    def placed(layout, sites, name):
        return _sited(layout, sites, name)

    result = {}
    for block in layout.blocks:
        table = tables[block.name]
        lines, line_of = maps(layout, sites, block.targets, False)
        columns, column_of = maps(layout, sites, block.sources, block.bias, block)
        values, seen = {}, {}
        for line, column in zip(*(part.tolist() for part in np.nonzero(table))):
            (reader, kind, here), (source, sort, there) = lines[line], columns[column]
            if kind < 0 or sort < 0:
                continue
            both = placed(layout, sites, reader) and source is not None
            both = both and placed(layout, sites, source)
            offset = tuple((old_spots[there] - old_spots[here]).tolist()) if both else None
            far = max((abs(step) for step in offset or ()), default=0)
            most = far if chain.reach is None else chain.reach
            if far and (block.name not in chain.wide or far > most):
                text = f"A weight of {block.name} has an offset between two sites"
                raise ValueError(f"{text} that the chain does not allow.")
            if kind not in number.get(reader, {kind: 0}):
                continue
            if sort not in number.get(source, {sort: 0}):
                continue
            sited = source is not None and placed(layout, sites, source)
            key = ((reader, placed(layout, sites, reader)), kind, (source, sited), sort, offset)
            if values.setdefault(key, int(table[line, column])) != table[line, column]:
                raise ValueError(f"A class of the weights of {block.name} has two values.")
            seen[key] = seen.get(key, 0) + 1
        new = np.zeros(other.shape(block), dtype=np.int64)
        _, new_line = maps(other, places, block.targets, False)
        _, new_column = maps(other, places, block.sources, block.bias, block)
        for key, value in values.items():
            if len(pairs(old_spots, old_where, line_of, column_of, key)) != seen[key]:
                text = f"A class of the weights of {block.name} has a value in a part of"
                raise ValueError(f"{text} its weights only.")
            reader, kind, source, sort, offset = key
            kind = number.get(reader[0], {kind: kind})[kind]
            sort = number.get(source[0], {sort: sort})[sort]
            for line, column in pairs(
                new_spots, new_where, new_line, new_column, (reader, kind, source, sort, offset)
            ):
                new[line, column] = value
        result[block.name] = new
    return result


def sites_of(
    task, size, layout, given, targets, seed=0, device=None, causes=None, links=None
):
    """Return the sites of a chain for the method "shared", the examples of its training (the
    given outputs and the targets) and facts.

    `Chain.sites` of the chain of the layout says where they come from. None is "found" for
    Sudoku and "grid" for the maze.

    - "found", for Sudoku: the sites come from the examples and from the teacher
      (`_found_sites`). The states that the search for sites makes join the examples. The
      facts say how many states the teacher got. If the search fails, the sites are None
      and the fact `failed` says why.
    - "causes", for Sudoku: the sites come from the examples and from the teacher too
      (`_cause_sites`), for a chain with one neuron with a target. A site is a set of given
      neurons: the target is 0 if each of them is 0. Of the states of this search, only
      those of its last check join the examples (a cause alone, and with one of its
      neurons at 1): the random states and the states of the walks do not. A search that
      fails has no sites, as with "found". With `causes`, the sites are these causes, which
      the answers of puzzles gave (`_answer_sites`): the teacher gets no question, and the
      states with a cause alone join the examples with the targets of the causes.
    - "grid", for the maze: a site is a cell of the grid (`_grid_sites`). The grid is given.
    - "links", for the maze: a site is a cell, and its row and its column come from
      `links`, the links of the ways of a lesson (`_link_sites`). The grid is not given.
      Links that are no grid give no sites: the sites are None and the fact `failed` says
      why. With no `links`, a `ValueError`: the teacher has none.
    - "digits" and "cells" for Sudoku, and "variables" and "clauses" for SAT: the order of
      the neurons of the model gives the sites (`COUNTED`, `_counted_sites`). It is given
      too. The cells are the sites that the search of "found" gives the chain `guess`.
      For SAT, "causes" with `causes`: a site is a cause of the answers of a lesson,
      which is the two literals of a variable (`_formula_sites`). No teacher has them.
      That search also makes states with one cell or two cells alone, which join the
      examples. With the cells as the sites no search runs: `train` makes these states
      for a chain that learns the guess from answers (`_alone_cells`).
    - "one": the chain is one site. Each neuron is then a kind of its own, and no two
      weights are shared: the training is gradient descent with the options of the method.
      A chain with blocks of `loose` has no such training: a `ValueError`.

    A name that the task does not have is a `ValueError`, and so is a task with no name.
    `causes` with the sites "found" is one too: that search asks the teacher. And a chain
    with the source "answers" (`Chain.source`) and the sites "causes" needs `causes`: the
    function does not ask the teacher in their place.
    """
    name = layout.chain.sites
    if name is None:
        name = {"sudoku": "found", "maze": "grid"}.get(task)
    if causes is not None and name == "found":
        raise ValueError("The search for the sites `found` asks the teacher.")
    if causes is None and layout.chain.source == "answers" and name in ("found", "causes"):
        text = f"The chain {layout.chain.name} of {task} has the source `answers`: its sites"
        raise ValueError(f"{text} come from the causes of the answers, and none are given.")
    if name == "one" and layout.chain.loose:
        # Each neuron is a kind of its own: the choice of the kinds has too many cases
        # (`_roles`).
        raise ValueError("A chain with blocks of `loose` has no training with one site.")
    if name == "one":
        sites = Sites(np.zeros((1, 1), dtype=np.int64), {}, {})
    elif (task, name) in COUNTED:
        count, repeat = COUNTED[task, name]
        sites = _counted_sites(layout, count(size), repeat)
    elif (task, name) == ("sudoku", "found"):
        ask = teacher(task, size, layout)
        return _found_sites(layout, given, targets, ask, seed, device)
    elif (task, name) == ("sudoku", "causes") and causes is not None:
        return _answer_sites(layout, given, targets, causes)
    elif (task, name) == ("sat", "causes") and causes is not None:
        sites = _formula_sites(layout, causes, size.variables)
    elif (task, name) == ("sudoku", "causes"):
        ask = teacher(task, size, layout)
        return _cause_sites(layout, given, targets, ask, seed, device)
    elif (task, name) == ("maze", "grid"):
        sites = _grid_sites(layout, size.rows, size.columns)
    elif (task, name) == ("maze", "links"):
        sites, reason = _link_sites(layout, links, size.rows, size.columns)
        if sites is None:
            return None, given, targets, {"failed": reason}
    elif name is None:
        raise ValueError(f"The task {task} has no sites for the method `shared`.")
    else:
        raise ValueError(f"The task {task} has no sites `{name}` for the method `shared`.")
    return sites, given, targets, {"sites": len(sites.spots)}


def _alone_cells(layout, sites, given, targets, order, first, seed):
    """Return the examples of a chain that learns the guess from answers with states of one
    cell alone and of two cells alone at their end, and the number of these states.

    In such a state one cell or two cells have candidates, and each other cell has none
    (`_alone`): the examples then show what each cell does to each other one. The search
    for the sites of the chain makes these states for the teacher (`_found_sites`), and
    they join its examples. Here the sites are the cells in the order of the model
    (`_counted_sites`), no teacher gets a question, and the targets are the roles of
    `answers.guess_roles` for the class `first`, as those of each other state.
    """
    (source,) = layout.given
    cells = [np.flatnonzero(sites.site[source] == spot) for spot in range(len(sites.spots))]
    states = _alone(cells, layout.width[source], np.random.default_rng(seed))
    more, goals = examples(layout, {source: states} | answers.guess_roles(states, order, first))

    def after(old, new):
        old = np.asarray(old)
        return np.concatenate([old, np.asarray(new).astype(old.dtype)])

    given = {name: after(value, more[name]) for name, value in given.items()}
    targets = {name: after(value, goals[name]) for name, value in targets.items()}
    return given, targets, len(states)


def late_sites(task, layout, sites, roles, given, targets, size):
    """Return the sites of a chain with a site for each neuron that has a target above 0 in
    examples of two states only, or None if such a neuron has no site.

    The search for sites reads examples of one state. A neuron of a block of `late` can
    have no target there: the largest digit is not the guess of a cell with 2 candidates or
    more. It then has no site and no weight. Between two states it has a target: the picked
    cell can have this one candidate. `given` and `targets` are the examples of
    `two_states` for the states of `roles`.

    The site of such a neuron is the site of the given neurons that it needs in the second
    state. In one example with its target, each given neuron of the second state that is 1
    goes to 0, one at a time, and the rule of the program (`TWO_STATES`, or `ANSWER_TWO` for
    a chain with the source "answers") says if the neuron keeps its target. The neurons
    without which it loses its target must have one site.

    The kind of the neuron is new. The new neurons of a site get the kinds after the
    largest kind of the group, in the order of the kinds of the given neurons that they
    need. Each site must get new neurons that need the same kinds, and no two of a site can
    need the same: else two neurons with one kind could have two works, and the result is
    None. A group with a target and with no sites stays as it is. Sites with a neuron in
    more than one site (`Sites`) are a `ValueError`: a new neuron gets one site.
    """
    if any(np.ndim(value) > 1 for value in sites.site.values()):
        raise ValueError("A chain with `late` has no neuron in more than one site.")
    site = {name: np.array(value) for name, value in sites.site.items()}
    kind = {name: np.array(value) for name, value in sites.kind.items()}
    for block in layout.blocks:
        if block.name not in layout.chain.late:
            continue
        rule = _rules_of_two(layout)[task, block.name]
        goal, begin = np.asarray(targets[block.name]) > 0, 0
        for aim in block.targets:
            if aim not in site:
                # A group with no sites: each of its neurons is one for all sites.
                begin += layout.width[aim]
                continue
            lost = np.flatnonzero(site[aim] < 0).tolist()
            needs = {}
            for neuron in lost:
                rows = np.flatnonzero(goal[:, begin + neuron])
                if not len(rows):
                    continue
                row, owners, needed = int(rows[0]), set(), set()
                for source in layout.given:
                    if source not in site:
                        continue
                    state = np.asarray(given[later(source)][row])
                    ones = np.flatnonzero(state > 0)
                    states = np.repeat(state[None], len(ones), axis=0)
                    states[np.arange(len(ones)), ones] = 0
                    first = {
                        name: np.repeat(np.asarray(value[row : row + 1]), len(ones), axis=0)
                        for name, value in roles.items()
                    }
                    second = {
                        name: np.repeat(np.asarray(given[later(name)][row])[None], len(ones), 0)
                        for name in layout.given
                    }
                    keeps = rule(first, second | {source: states}, size)[:, begin + neuron] > 0
                    owners |= set(site[source][ones[~keeps]].tolist())
                    needed |= {(source, int(sort)) for sort in kind[source][ones[~keeps]]}
                if len(owners) != 1 or -1 in owners:
                    return None
                site[aim][neuron], needs[neuron] = owners.pop(), tuple(sorted(needed))
            forms = set()
            # One number for a new kind in each site: after each kind that the group has.
            free = int(kind[aim].max(initial=-1)) + 1
            for number in range(len(sites.spots)):
                new = sorted((needs[n], n) for n in needs if site[aim][n] == number)
                for place, (_, neuron) in enumerate(new):
                    kind[aim][neuron] = free + place
                form = tuple(needed for needed, _ in new)
                if len(set(form)) < len(form):
                    return None
                forms.add(form)
            if len(forms) > 1:
                return None
            begin += layout.width[aim]
    return Sites(sites.spots, site, kind)


def _answer_form(task, chain, sizes, spare):
    """Raise a `ValueError` if a chain cannot have the source "answers" (`Chain.source`):
    it does not have the method "shared". A chain of SAT has the checks of `_formula_form`,
    and a chain of the maze those of `_maze_form`. For a chain of Sudoku: it has `small` or
    the sites "found",
    a block of its `late` has no rule for two states with no teacher (`ANSWER_TWO`), its
    sites are "causes" and it does not have the form of such a chain (`_cause_form`) or a
    block of `wide` reads its given group, it reads or learns a role that neither the
    answers nor the cost of a search give (`ANSWER_ROLES`, `GUESS_ROLES`), or its sites
    are none that `sites_of` has for Sudoku with no teacher."""
    start = f"The chain {chain.name} of {task} has the source `answers`"
    if chain.method != "shared":
        raise ValueError(f"{start}: it is for a chain with the method `shared`.")
    if task == "sat":
        return _formula_form(chain, sizes, spare)
    if task == "maze":
        return _maze_form(chain, sizes, spare)
    if chain.small is not None or chain.sites in (None, "found"):
        text = "with `small` or with the sites `found` needs the teacher"
        raise ValueError(f"{start}: a chain {text}.")
    for name in chain.late:
        if (task, name) not in ANSWER_TWO:
            text = f"the block {name} of `late` has no rule for two states"
            raise ValueError(f"{start}: {text} with no teacher.")
    layout = Layout(task, chain, sizes, spare)
    if chain.sites == "causes":
        _, source = _cause_form(layout)
        # A candidate is in more than one cause: a cell, a row, a column and a box. Once
        # the causes are there, the classes of the weights have no block of `wide` that
        # reads such a group (`_ties`). The error comes here, before the search.
        for block in layout.blocks:
            if source in block.sources and layout.among(block, chain.wide):
                text = f"{start}: the block {block.name} is a block of `wide`, and it reads"
                raise ValueError(f"{text} a group whose neurons are in more than one cause.")
    for name in _needed(layout):
        if name not in ANSWER_ROLES + GUESS_ROLES:
            raise ValueError(f"{start}: the answers do not give the role `{name}`.")
    # The errors of `sites_of` for the name of the sites, before a lesson is made.
    if chain.sites not in ("causes", "one") and (task, chain.sites) not in COUNTED:
        raise ValueError(f"The task {task} has no sites `{chain.sites}` for the method `shared`.")
    if chain.sites == "one" and chain.loose:
        raise ValueError("A chain with blocks of `loose` has no training with one site.")


def _needed(layout):
    """Return the roles that the examples of a chain have: its given groups, and the role
    of each group with a target."""
    needed = list(layout.given)
    for block in layout.blocks:
        if block.name not in layout.inner:
            needed += [block.value or name for name in block.targets]
    return needed


def _formula_form(chain, sizes, spare):
    """Raise a `ValueError` if a chain of SAT with the method "shared" cannot have the
    source "answers": it has `late`, `loose` with one site, or sites that neither the
    order of the neurons gives (`COUNTED`, or "one") nor the causes of the answers
    ("causes"), or it reads or learns a role that
    formulas and their answers do not give (`SAT_ANSWER_ROLES`). Such a chain can have
    `small`: the lesson of the small sizes comes from formulas and answers too."""
    start = f"The chain {chain.name} of sat has the source `answers`"
    if chain.late:
        raise ValueError(f"{start}: a chain of SAT has no rule for two states.")
    if chain.sites not in ("one", "causes") and ("sat", chain.sites) not in COUNTED:
        text = f"The task sat has no sites `{chain.sites}` for the method `shared`"
        raise ValueError(f"{text} and the source `answers`.")
    if chain.sites == "one" and chain.loose:
        raise ValueError("A chain with blocks of `loose` has no training with one site.")
    for name in _needed(Layout("sat", chain, sizes, spare)):
        if name not in SAT_ANSWER_ROLES:
            raise ValueError(f"{start}: the answers do not give the role `{name}`.")


def _maze_form(chain, sizes, spare):
    """Raise a `ValueError` if a chain of the maze with the method "shared" cannot have the
    source "answers": it has `late` or `loose`, its sites are not "grid", "links" or
    "one", or it reads or learns a role that mazes and their ways do not give
    (`MAZE_ANSWER_ROLES`). Such a chain can have `small`: the lesson of the small sizes
    comes from mazes and ways too."""
    start = f"The chain {chain.name} of maze has the source `answers`"
    if chain.late:
        raise ValueError(f"{start}: a chain of the maze has no rule for two states.")
    if chain.sites not in (None, "grid", "links", "one"):
        text = f"The task maze has no sites `{chain.sites}` for the method `shared`"
        raise ValueError(f"{text} and the source `answers`.")
    if chain.loose:
        raise ValueError(f"{start}: a chain of the maze with blocks of `loose` has none.")
    for name in _needed(Layout("maze", chain, sizes, spare)):
        if name not in MAZE_ANSWER_ROLES:
            raise ValueError(f"{start}: the answers do not give the role `{name}`.")


def _needs_guess(task, chain, sizes, spare):
    """Return if a chain with the source "answers" needs the roles of the guess
    (`GUESS_ROLES`): it reads or learns one of them, or it has `late`, whose rules for two
    states read the role `pick` (`ANSWER_TWO`). No chain of SAT does: the roles of its
    guess come from the causes."""
    if task != "sudoku":
        return False
    layout = Layout(task, chain, sizes, spare)
    return bool(chain.late) or any(name in GUESS_ROLES for name in _needed(layout))


@dataclasses.dataclass(frozen=True)
class Problems:
    """What a task gives the first half of a lesson with no teacher (`found_of`): problems
    with their answers, and a search that finds what the answers have in common.

    - `draw(count, size, seed)`: `count` problems and their answers, for the training.
    - `fresh(count, size, seed)`: other problems and their answers, for the test of the
      lesson with the seed `seed`.
    - `find(answers, size)`: what the answers have in common, and the facts of the
      search. Too few answers can be an `answers.TooFew`.
    - `known(found, size)`: if the found things are those that the rules of the task
      give, in any order of the causes. This is a fact of the lesson: nothing reads it.
    - `misfits(answers, found, size)`: how often an answer of the test does not fit the
      found things.
    - `unfit`: the text after this number, in the reason of a lesson that fails.
    - `counts(answers)`: more facts of the answers of the test.
    - `form(found, size)`: None, or the reason why the found things do not fit the model.
    - `teacher`: False if the teacher of the task of the model does not know these problems,
      because they have other rules. A training then has no check with the teacher, and
      no fact of it: the teacher would give targets of other rules.

    No function of these is the teacher: none says what a neuron must give in a state.
    """

    draw: object
    fresh: object
    find: object
    known: object
    misfits: object
    unfit: str
    counts: object = lambda solved: {}
    form: object = lambda found, size: None
    teacher: bool = True


def _pairs_form(causes, size):
    """Return None if the causes of the answers of formulas fit the model, and else the
    reason: each literal in one cause (`sat_answers.cause_form`), and as many causes as
    the model has neurons for a guess."""
    reason = sat_answers.cause_form(causes, 2 * size.variables)
    if reason is None and len(causes) != size.variables:
        reason = "There are not as many causes as neurons of a guess."
    return None if reason is None else f"{reason} The search for the causes needs more answers."


def _same_causes(found, known):
    """Return if two lists of causes are the same sets, in any order of the causes and of
    the members of a cause."""
    return sorted(sorted(cause) for cause in found) == sorted(sorted(cause) for cause in known)


def _way_links(ways, size):
    """Return the links of some ways, and their facts: the numbers of the ways and of the
    links."""
    found = maze_answers.links(ways, size.rows * size.columns)
    return found, {"answers": len(ways), "links": int(found.sum())}


# The problems of each task. Sudoku: the puzzles of the data or of a generator, with their
# answers, and the search for the causes. SAT: made-up formulas with an answer each, and
# the same search. The maze: made-up mazes with a way each, and the links of the ways. A
# function is found by its name when a lesson calls it.
_NEEDS = "do not fit: the search for the causes needs more answers."
PROBLEMS = {
    "sudoku": Problems(
        draw=lambda count, size, seed: answers.puzzles_of(size.order, count, seed),
        fresh=lambda count, size, seed: answers.puzzles_of(size.order, count, seed, fresh=True),
        find=lambda grids, size: answers.causes(grids, size.order),
        known=lambda found, size: _same_causes(found, answers.known_causes(size.order)),
        misfits=lambda grids, found, size: answers.misfits(grids, found, size.order),
        unfit=f"pairs of an answer of the puzzles of the test and a cause {_NEEDS}",
    ),
    "sat": Problems(
        draw=lambda count, size, seed: sat_answers.planted(count, size, seed),
        fresh=lambda count, size, seed: sat_answers.planted(count, size, seed + 5),
        find=lambda values, size: sat_answers.causes(values),
        known=lambda found, size: _same_causes(
            found, sat_answers.known_causes(size.variables)
        ),
        misfits=lambda values, found, size: sat_answers.misfits(values, found),
        unfit=f"pairs of an answer of the formulas of the test and a cause {_NEEDS}",
        form=_pairs_form,
    ),
    "maze": Problems(
        draw=lambda count, size, seed: maze_answers.planted(count, size, seed),
        fresh=lambda count, size, seed: maze_answers.planted(count, size, seed + 5),
        find=_way_links,
        known=lambda found, size: bool(
            np.array_equal(found, maze_answers.known_links(size.rows, size.columns))
        ),
        misfits=lambda ways, found, size: maze_answers.misfits(ways, found),
        unfit=(
            "steps of the ways of the mazes of the test are no links: the ways of the "
            "training are too few for each link."
        ),
        counts=lambda ways: {"steps": sum(len(way) - 1 for way in ways)},
    ),
}


def found_of(problems, size, count, seed):
    """Return the first half of a lesson with no teacher, the same steps for each task:
    `count` problems with their answers (`quiz`, `answers`), what the answers have in
    common (`found`), a fifth as many other problems for the test, and one or more
    (`fresh_quiz`, `fresh_answers`), the facts of the search with `known` (`facts`), and
    the facts of the test (`check`): the number of its answers, and of their `misfits`.

    `problems` has what the task gives (`Problems`). The second half of a lesson, the states
    and their targets, is another function for each task.

    The result has `failed` only, the reason, in three cases: the answers are too few
    for the search (`answers.TooFew`), an answer of the test does not fit the found
    things, or the found things do not fit the model. This check reads answers only.
    """
    quiz, solved = problems.draw(count, size, seed)
    try:
        found, facts = problems.find(solved, size)
    except answers.TooFew as error:
        return {"failed": str(error)}
    facts = facts | {"known": problems.known(found, size)}
    other_quiz, other = problems.fresh(max(1, count // 5), size, seed)
    check = {"answers": len(other)} | problems.counts(other)
    check["misfits"] = problems.misfits(other, found, size)
    if check["misfits"]:
        return {"failed": f"{check['misfits']} {problems.unfit}"}
    reason = problems.form(found, size)
    if reason is not None:
        return {"failed": reason}
    result = {"quiz": quiz, "answers": solved, "fresh_quiz": other_quiz, "fresh_answers": other}
    return result | {"found": found, "facts": facts, "check": check}


def _answer_lesson(size, puzzles, random, few, seed, most=None, guess=False, problems=None):
    """Return the examples of the chains of Sudoku with the source "answers", for `train`:
    `roles` (the roles of the states of the training), `fresh` (those of its test), `causes`
    and `facts` (those of `answer_states`, with those of the test under `check`).

    With `guess`, a count of the cost of a first guess says in which class of cells a guess
    costs less (`answers.guess_costs`, with the seed `seed`): a cell with 2 candidates, or
    a cell with more. The roles of the guess for this order of the classes are then among
    the roles (`GUESS_ROLES`, `answers.guess_roles`). The same count runs for the puzzles
    of the test, with the seed `seed + 5`: this is a check with other puzzles, and no
    teacher. So the count of the test of a seed starts from the random numbers of the
    count of the training of the seed 5 more, and at 16 cells the puzzles of the test
    are made with that seed too (`answers.puzzles_of`): two runs whose seeds differ by 5
    are not two runs that share nothing. The facts of both are under `guess` of the facts,
    those of the check under its `check`. If the count does not say which class costs less,
    or if the check gives another class, the roles of the guess are not there, and
    `no_guess` of the result has the reason: a chain that needs these roles then has no
    training (`_needs_guess`). It is so too if a cause has another number of candidates
    than a cell has digits, which too few answers can give: the plain search of the count
    is not for such causes, no count runs, and the facts have no `guess`. `first` of the
    result is the class, or None.

    With the roles of the guess and `GUESS_CHOICE` above 0, the lesson has random states
    for the choice of the cell of a guess too (`answers.choice_states`): this share of the
    number of its random states. The module has 0, so a lesson has none: the number is for
    a control (`experiments/answer_targets/README.md`, part 8, has the runs with and
    without these states). These states are the last ones of `roles` and of `fresh`, and
    they are for a chain that needs the roles of the guess: `states` of the facts is the
    number of the other states, which each chain of the lesson has, and `choice_states` of
    the facts of the count is the number of these.

    The test has a fifth as many states, and one state or more: random states made from a
    fifth as many other puzzles (`fresh` of `answers.puzzles_of`), and states with few
    candidates. Its targets come from the causes of the training. The states are those of
    `answer_states` for the training and for a check.

    The result has `failed` only, the reason, in three cases. No training of such a chain
    starts then, and no roles are made:

    - The answers are too few for the search for the causes (`answers.TooFew`).
    - An answer of the puzzles of the test does not have exactly one candidate of each
      cause. The causes are then no rules of the puzzles: with too few answers, a set of
      candidates has one candidate in each answer by chance. This check reads answers
      only, and no teacher.
    - There are more than `most` causes: the number of places for inner neurons, if each
      chain of the lesson has the causes as its sites.

    The puzzles, their answers, the causes and the first two checks are those of
    `found_of`, with the problems of Sudoku (`PROBLEMS`) or with `problems`.
    """
    order = size.order
    # The data has a number of puzzles: other problems do not have this limit.
    _answer_numbers(random, few, order if problems is None else None, puzzles)
    found = found_of(problems or PROBLEMS["sudoku"], size, puzzles, seed)
    if "failed" in found:
        return found
    quiz, grids, causes = found["quiz"], found["answers"], found["found"]
    other_quiz, other_grids = found["fresh_quiz"], found["fresh_answers"]
    facts, check = found["facts"], found["check"]
    if most is not None and len(causes) > most:
        return {"failed": "There are more causes than places for inner neurons."}
    first, more = None, {}
    if guess and {len(cause) for cause in causes} != {order * order}:
        # The plain search of the count is for causes of this size (`answers.search_tables`).
        text = "A cause has another number of candidates than a cell has digits:"
        more = {"no_guess": f"{text} the cost of a first guess has no count."}
    elif guess:
        first, cost = answers.guess_costs(quiz, grids, causes, order, seed)
        other, cost["check"] = answers.guess_costs(other_quiz, other_grids, causes, order, seed + 5)
        facts["guess"] = cost
        if first is None:
            text = "The cost of a first guess does not say in which class of cells"
            first, more = None, {"no_guess": f"{text} a guess costs less."}
        elif other != first:
            text = "The cost of a first guess in the puzzles of the test does not give"
            first, more = None, {"no_guess": f"{text} the class of the puzzles of the training."}
    # A fifth as many states for the test, and one state or more.
    less = [random // 5, few // 5]
    if not sum(less):
        less = [1, 0] if random else [0, 1]
    # The states for the choice of a guess come last, and only with the roles of the guess:
    # none with the share of the module, which is 0.
    choice = [0, 0]
    if first is not None:
        choice = [int(GUESS_CHOICE * random), int(GUESS_CHOICE * less[0])]
    roles = _answer_roles(
        order, quiz, grids, causes, random, few, seed, first=first, choice=choice[0]
    )
    fresh = _answer_roles(
        order, other_quiz, other_grids, causes, *less, seed + 5, first=first, choice=choice[1]
    )
    facts["states"], check["states"] = (
        len(states["cand"]) - more_states
        for states, more_states in zip((roles, fresh), choice, strict=True)
    )
    if first is not None:
        facts["guess"]["choice_states"], facts["guess"]["check"]["choice_states"] = choice
    result = {"roles": roles, "fresh": fresh, "causes": causes, "facts": facts | {"check": check}}
    return result | more | {"first": first}


def _keys(given):
    """Return a key for the given values of each example, as a list: two examples have the
    same key if each given neuron has the same value in both. A key is a hash of 16 bytes of
    the values (`hashlib.blake2b`), so two examples with other values have the same key
    with a chance that is far below one in 10**20."""
    tables = [np.asarray(given[name]) for name in sorted(given)]
    tables = [table.reshape(len(table), math.prod(table.shape[1:])) for table in tables]
    keys = []
    for begin in range(0, len(tables[0]), 65_536):
        part = [table[begin : begin + 65_536].astype(np.int64) for table in tables]
        rows = np.ascontiguousarray(np.concatenate(part, axis=1))
        keys += [hashlib.blake2b(row.tobytes(), digest_size=16).digest() for row in rows]
    return keys


def _formula_roles(size, quiz, values, causes, random, few, start):
    """Return the roles of SAT (`SAT_ANSWER_ROLES`) in states made from the formulas `quiz`
    and their answers `values`, with the targets that `causes` give: `random` states made
    from the formulas (`sat_answers.states`, the seed `start + 1`), and then `few` states
    with few causes (`sat_few`, `start + 4`), which need no formula: their counts of
    clauses are random numbers. The teacher makes its states of this kind with the seed
    `start + 3` (`states_of`): with another seed here, its check has other states.

    `sound` says what an answer is, and only the states that are made from formulas have
    it: this table has `random` lines, and each other one has a line for each state. The
    other targets come from the causes (`sat_answers.cause_roles`), and so do the pairs of
    the literals in `force` of the states that are made from formulas. The states with few
    causes are those of the trainings with the teacher: their generator has the variables
    of the model, and not the causes.
    """
    states, sound = sat_answers.states(quiz, values, size, random, start + 1, causes)
    if few:
        states = trained.joined(states, sat_few(few, size.variables, size.clauses, start + 4))
    names = ("alive", "force", "decide", "undecide")
    roles = sat_answers.cause_roles(*(states[name] for name in names), causes)
    return trained._named(states | roles | {"sound": sound[:, None]})


def formula_causes(size, formulas, seed, problems=None):
    """Return the made-up formulas of a lesson of SAT with their answers, and the causes of
    the answers: `quiz` and `values` (`formulas` formulas of `sat_answers.planted` with
    the seed `seed`), `fresh_quiz` and `fresh_values` (a fifth as many others for the test,
    with the seed `seed + 5`), `causes` (`sat_answers.causes` of the answers of the
    training), `facts` of the search, with `known` (the causes are the two literals of each
    variable: nothing reads it), and `check` (the number of the answers of the test and of
    their `misfits`).

    The result has `failed` only, the reason, in three cases:

    - The answers are too few for the search for the causes (`answers.TooFew`).
    - An answer of the formulas of the test does not have exactly one literal of each
      cause. This check reads answers only, and no teacher.
    - The causes do not have the form that the targets need: each literal in one cause,
      and as many causes as the model has neurons for a guess (`sat_answers.cause_form`).
      With too few answers, the search can return other sets.

    These are the steps of `found_of`, with the problems of SAT (`PROBLEMS`) or with `problems`.
    """
    found = found_of(problems or PROBLEMS["sat"], size, formulas, seed)
    if "failed" in found:
        return found
    result = {"quiz": found["quiz"], "values": found["answers"]}
    result |= {"fresh_quiz": found["fresh_quiz"], "fresh_values": found["fresh_answers"]}
    return result | {"causes": found["found"], "facts": found["facts"], "check": found["check"]}


def _formula_lesson(size, formulas, random, few, seed, problems=None):
    """Return the examples of the chains of SAT with the source "answers", for `train`:
    `roles` (the roles of the states of the training), `fresh` (those of its test), `causes`
    and `facts`, as `_answer_lesson` returns them for Sudoku.

    The formulas are made up, with an answer each: `formulas` of them for the training,
    and a fifth as many others for the test (`formula_causes`). A formula of the test can
    still be one of the training: many short formulas are alike. The causes come from the
    answers of the training. The states are those of `_formula_roles`: `random` states made
    from the formulas and their answers, and `few` states with few causes. The test has a
    fifth as many of each, with the targets of the causes of the training: one state made
    from a formula or more if the training has such a state, and one state or more in
    all. `states` of the facts is the number of the states, and `marked` the number of
    those with the target `sound`, which come first: a chain that learns `sound` has these
    states only (`train`). The facts of the test are under `check`.

    The result has `failed` only, the reason, if the answers give no causes for the
    targets (`formula_causes`). No training of such a chain starts then, and no roles are
    made.
    """
    _answer_numbers(random, few)
    found = formula_causes(size, formulas, seed, problems)
    if "failed" in found:
        return found
    causes, facts, check = found["causes"], found["facts"], found["check"]
    # A fifth as many states of each kind for the test. A lesson with a state made from a
    # formula has such a state in its test too: a chain that learns `sound` has no other
    # state. A lesson with no such state has a state with few causes in its test.
    less = [max(1, random // 5) if random else 0, few // 5]
    if not sum(less):
        less = [0, 1]
    roles = _formula_roles(size, found["quiz"], found["values"], causes, random, few, seed)
    places = size, found["fresh_quiz"], found["fresh_values"], causes
    fresh = _formula_roles(*places, *less, seed + 5)
    for told, states in ((facts, roles), (check, fresh)):
        told["states"], told["marked"] = len(states["alive"]), len(states["sound"])
    return {"roles": roles, "fresh": fresh, "causes": causes, "facts": facts | {"check": check}}


def _maze_roles(size, quiz, ways, found, random, start):
    """Return the roles of the maze (`MAZE_ANSWER_ROLES`) in states made from the mazes
    `quiz` and their ways, with the targets that `found` gives, which is what the steps of
    the ways of a training have in common (`maze_moves`): the states of
    `maze_answers.states` (the seed `start + 1`), and then `random` random states
    (`trained.maze_random`, `start + 4`), which need no maze: a random place of the search
    and random free cells. The teacher makes its states of this kind with the seed
    `start + 2` (`states_of`): with another seed here, its check has other states.

    The targets `enters` and `can_move` come from what the steps of the ways have in
    common (`maze_answers.move_roles`, with `found` of `maze_answers.moves`). The target
    `arrived` reads none of it: it is `arrive` of the state, which is the last cell of the
    way in a state of a way, and a random draw of `trained.maze_random` in a random state.
    The random states are those of the trainings with the teacher: their generator has
    the rows and the columns of the model for the number of the cells only, and no target
    of a move comes from it.
    """
    states = maze_answers.states(quiz, ways, start + 1)
    if random:
        more = trained.maze_random(random, size.rows, size.columns, start + 4)
        states = trained.joined(states, more)
    roles = maze_answers.move_roles(states["here"], states["free"], states["arrive"], found)
    return trained._named(states | roles)


def maze_links(size, mazes, seed, problems=None):
    """Return the made-up mazes of a lesson of the maze with their ways, and the links of
    the ways: `quiz` and `ways` (`mazes` mazes of `maze_answers.planted` with the seed
    `seed`), `fresh_quiz` and `fresh_ways` (a fifth as many others for the test, with the
    seed `seed + 5`), `links` (`maze_answers.links` of the ways of the training), `facts`
    (`answers`, the number of the ways, `links`, the number of the links, and `known`: the
    links are the pairs of two neighbors of the grid, which nothing reads), and `check`
    (the number of the ways of the test, of their steps and of their `misfits`).

    The result has `failed` only, the reason, if a step of a way of the test is no link:
    the ways of the training are then too few for each link. This check reads ways only,
    and no teacher. It does not see a link that no way of the test has either: such a
    lesson passes. The fact `known` is then False. It compares the links with the grid
    (`maze_answers.known_links`), so it knows the grid: it is a report, and it stops no
    lesson. A chain with the sites "links" then has no training for another reason: links
    with one missing are no grid (`maze_answers.grid_of`).

    These are the steps of `found_of`, with the problems of the maze (`PROBLEMS`) or with
    `problems`.
    """
    found = found_of(problems or PROBLEMS["maze"], size, mazes, seed)
    if "failed" in found:
        return found
    result = {"quiz": found["quiz"], "ways": found["answers"]}
    result |= {"fresh_quiz": found["fresh_quiz"], "fresh_ways": found["fresh_answers"]}
    return result | {"links": found["found"], "facts": found["facts"], "check": found["check"]}


def maze_moves(size, mazes, seed, problems=None):
    """Return the result of `maze_links` with what the steps of the ways of the training
    have in common, `moves` (`maze_answers.moves`): for each cell, the neurons of the state
    that were on in each step into the cell, and those that were on in none. The links are
    a part of it: the places of the search that a step into the cell had.

    The facts get `needs`, the number of the pairs of a cell and a neuron that was on in
    each step into the cell, and `rule`: what the steps have in common is the rule of the
    grid, that the search is in a neighbor and that the cell is free
    (`maze_answers.known_moves`), which nothing reads. With ways enough, `needs` is the
    number of the cells: for each cell, the neuron that says that it is free. The check
    gets `strays`: the number of the steps of the ways of the test that do not have each
    of these things.

    The result has `failed` only, the reason, if `maze_links` fails or if a step of a way
    of the test is such a step: the ways of the training are then too few. This check
    reads mazes and ways only, and no teacher. It is no proof that the rule is right: a
    lesson passes it with a rule that is too narrow if no step of the test shows it, as
    with few mazes, or with mazes that are all alike (`rule` is then False).
    """
    found = maze_links(size, mazes, seed, problems)
    if "failed" in found:
        return found
    common = maze_answers.moves(found["quiz"], found["ways"])
    known = maze_answers.known_moves(size.rows, size.columns)
    needs = int(sum(table.sum() for table in common["always"].values()))
    facts = found["facts"] | {"needs": needs, "rule": maze_answers.same_moves(common, known)}
    strays = maze_answers.misfit_steps(found["fresh_quiz"], found["fresh_ways"], common)
    if strays:
        text = f"{strays} steps of the ways of the mazes of the test do not have what the"
        text = f"{text} steps of the ways of the training have in common"
        return {"failed": f"{text}: the ways of the training are too few."}
    check = found["check"] | {"strays": strays}
    return found | {"moves": common, "facts": facts, "check": check}


def _maze_lesson(size, mazes, random, few, seed, problems=None):
    """Return the examples of the chains of the maze with the source "answers", for
    `train`: `roles` (the roles of the states of the training), `fresh` (those of its
    test), `links`, `moves` and `facts`, as `_formula_lesson` returns them for SAT.

    The mazes are made up, with a way each: `mazes` of them for the training, and a fifth
    as many others for the test (`maze_links`). A maze of the test can still be one of the
    training: many small mazes are alike. The links and what the steps into a cell have in
    common (`moves`) come from the ways of the training (`maze_moves`). The states are
    those of `_maze_roles`: the states of the ways, which are a state for each cell of a
    way and 48 for a way with more cells, and `random` random states. The test has the
    states of the ways of its mazes and a fifth as many random states, with the targets
    that the steps of the training give. `states` of the facts is the number of the
    states, and those of the test are under `check`. The maze has no states with few
    causes: `few` is not read.

    The result has `failed` only, the reason, if the ways are too few (`maze_moves`). No
    training of a chain of the maze starts then, and no roles are made. This holds for
    the chain `arrived` too, whose target does not come from the steps: the lesson is one
    for the chains of the maze.

    A lesson with a missing link that no way of the test has does not fail: `known` of
    its facts says so, and nothing reads it. The mazes come from a function that walks the
    rows and the columns of the grid (`maze_answers.planted`), and `known` and `rule`
    compare what the ways give with the grid. What reads the ways (`maze_answers.links`,
    `maze_answers.moves`) and what makes the targets (`maze_answers.move_roles`) get no
    row, no column and no table of neighbors.

    A grid of one row or of one column is a `ValueError`. A cell at an end of such a grid
    has one neighbor, and each step into it has more in common than a move needs: the
    place of the search, which is thus never free (`maze_answers.known_moves`). A random
    state of a lesson can have a free place, and its targets would then be other ones
    than those of the rule of a move.
    """
    del few
    if min(size.rows, size.columns) < 2:
        text = "A lesson of the maze with the source `answers` needs a grid with two rows"
        raise ValueError(f"{text} and two columns or more: a cell at an end has one neighbor.")
    found = maze_moves(size, mazes, seed, problems)
    if "failed" in found:
        return found
    common, facts, check = found["moves"], found["facts"], found["check"]
    roles = _maze_roles(size, found["quiz"], found["ways"], common, random, seed)
    places = size, found["fresh_quiz"], found["fresh_ways"], common
    fresh = _maze_roles(*places, random // 5, seed + 5)
    for told, states in ((facts, roles), (check, fresh)):
        told["states"] = len(states["here"])
    result = {"roles": roles, "fresh": fresh, "links": found["links"], "moves": common}
    return result | {"facts": facts | {"check": check}}


def _lesson_of(whole, layout, needs=False):
    """Return the lesson of one chain with the source "answers", from the lesson of its
    task (`_answer_lesson`, `_formula_lesson`, `_maze_lesson`): the states that have each
    role of the chain. A lesson with `failed` stays.

    - Sudoku: a chain that does not need the roles of the guess has the lesson without its
      last states, which are for the choice of a guess (`states` of the facts).
    - SAT: a chain that reads or learns `sound` has the states that are made from formulas
      (`marked` of the facts), which come first. Each other chain has each state.
    - The maze: each chain has each state.
    """
    if "roles" not in whole or needs:
        return whole
    key = "states"
    if layout.task == "sat" and "sound" in _needed(layout):
        key = "marked"
    counts = whole["facts"][key], whole["facts"]["check"][key]
    return whole | {
        name: {role: table[:count] for role, table in whole[name].items()}
        for name, count in zip(("roles", "fresh"), counts, strict=True)
    }


def _task_groups(model, task):
    """Return the groups of a task in a model for three tasks, by their short names."""
    first = f"{task}."
    return {
        name[len(first) :]: group
        for name, group in model.groups.items()
        if name.startswith(first)
    }


def _cost_form(task, chain, model, size):
    """Raise a `ValueError` if a chain cannot have the method "cost" in a model with the
    sizes `size` (`Chain`): it is no chain of Sudoku with the source "answers", its blocks
    are not those of the net of `relayed.py`, the model has no neurons of this net or no
    mark, its Sudoku has another order than the sizes say, or an option of it is no form
    of the loss and no number of `costed.NUMBERS` that a chain can have. Such a number is
    a whole number, 1 or more. The number `clear` is none of them: this training does not
    read it."""
    start = f"The chain {chain.name} of {task} has the method `cost`"
    if task != "sudoku" or chain.source != "answers":
        raise ValueError(f"{start}: it is for a chain of Sudoku with the source `answers`.")
    if sorted((*chain.inner, *chain.taught)) != sorted(block.name for block in trained.NET):
        raise ValueError(f"{start}: its blocks are those of the net of `relayed.py`.")
    form = relayed.form_of(_task_groups(model, task))
    if form is None:
        raise ValueError(f"{start}: the model has no neurons of this net.")
    if form.marks == 0:
        raise ValueError(f"{start}: the net of the model has no mark, and a training needs one.")
    if sizes_of(model, task)["cand"] != size.order**6:
        # The puzzles of the training are those of the order of the sizes.
        raise ValueError(f"{start}: the Sudoku of the model has another order than the sizes.")
    numbers = dict(chain.options)
    if numbers.pop("loss", costed.LOSSES[0]) not in costed.LOSSES:
        raise ValueError(f"{start}: its loss is one of {costed.LOSSES}.")
    for name, number in numbers.items():
        if name not in COST_NUMBERS:
            raise ValueError(f"{start}: it has no number `{name}`.")
        if isinstance(number, bool) or not isinstance(number, int | np.integer) or number < 1:
            raise ValueError(f"{start}: its number `{name}` is a whole number, 1 or more.")


def _cost_states(rule, puzzles, found, order, count, seeds, limit, workers=1):
    """Return `count` states at most (states, candidates), chosen at random with `seeds`:
    states in which a plain search of one of the puzzles with a rule makes a guess
    (`costed.states_of`)."""
    start = (found, order, limit, rule.score.lists(), None)
    _, kept = costed.states_of(puzzles, start, seeds, workers)
    drawn = np.random.default_rng([*seeds, 0]).permutation(len(kept))[:count]
    states = [kept[number] for number in drawn.tolist()]
    return np.array(states, dtype=bool).reshape(len(states), rule.graph.size)


def cost_wrong(rule, tables, form, states, width):
    """Return the number of the states in which a neuron of a block of the net has another
    output with the tables than the rule gives as a normal program (`relayed.Rule.roles`).
    The output of a neuron is the relu of the sum of its row for the outputs that the rule
    gives its sources. `width` is the number of the candidates of a cell.

    The check is for the neurons of the seven blocks of `relayed.BLOCKS`, which have a
    table. It needs the table of each of them, with a row for each neuron of the block and
    a column for each neuron that the block reads: other tables are a `ValueError`. It does
    not run the other neurons of the net, which have hand-written weights."""
    if set(tables) != set(relayed.BLOCKS):
        raise ValueError("The check needs the table of each block of the net, and no other.")
    wrong = 0
    for flat in states:
        roles = rule.roles(flat, width, form)
        roles |= {"cand": np.asarray(flat, dtype=np.int64), "one": np.int64(1)}
        for name, table in tables.items():
            targets, sources = relayed.BLOCKS[name]
            given = np.concatenate([np.ravel(roles[source]) for source in (*sources, "one")])
            wanted = np.concatenate([np.ravel(roles[target]) for target in targets])
            if table.shape != (len(wanted), len(given)):
                raise ValueError(f"The table of the block {name} has a wrong form.")
            if (np.maximum(table.times(given), 0) != wanted).any():
                wrong += 1
                break
    return wrong


def _cost_chain(size, model, chain, puzzles, seed, workers=1, device=None):
    """Train a chain with the method "cost" (`Chain`) for a model, and return its tables,
    or None, and its facts. `train` has the text.

    The puzzles and the causes are those of `_answer_lesson` with the same numbers: the
    `puzzles` puzzles of `answers.puzzles_of` with the seed, and the causes that their
    answers give. `costed.learned_rule` trains with them, with the options of the chain
    and with the numbers of the form of the model for `sends`, `marks` and `classes`.
    """
    order = size.order
    side = order * order
    form = relayed.form_of(_task_groups(model, "sudoku"))
    numbers = dict(chain.options)
    loss = numbers.pop("loss", costed.LOSSES[0])
    numbers |= {"sends": form.sends, "marks": form.marks, "classes": form.levels + 1}
    fact = {"form": dataclasses.asdict(form), "loss": loss}
    quiz, grids = answers.puzzles_of(order, puzzles, seed)
    try:
        found, told = answers.causes(grids, order)
    except answers.TooFew as error:
        return None, fact | {"failed": str(error)}
    # Each cause of the Sudoku, one time, in any order.
    known = sorted(sorted(cause) for cause in answers.known_causes(order))
    fact["answers"] = told | {"known": sorted(sorted(cause) for cause in found) == known}
    if not fact["answers"]["known"]:
        # The search of the model reads `can_branch` as "a cell has 2 or more candidates"
        # (`circuit.rules`): the net says this with the causes of the Sudoku only.
        text = "The answers give other causes than those of the Sudoku of the model:"
        return None, fact | {"failed": f"{text} the search of the model is for these."}
    places = (quiz, grids, found, order, seed, workers, device, None, loss)
    rule, facts = costed.learned_rule(*places, **numbers)
    fact |= {name: facts[name] for name in ("few_clues", "kinds", "turns")}
    if rule is None:
        return None, fact | {"failed": "A turn of the training kept too few states."}
    tables = relayed.tables(rule, form)
    fact["weights"] = {name: len(table.values) for name, table in tables.items()}
    # The states of the checks: of the puzzles of the training, and of other puzzles. With
    # puzzles that need too few guesses, both are puzzles with few clues, as in the turns.
    numbers = costed.NUMBERS | numbers
    other = answers.puzzles_of(order, max(1, puzzles // 5), seed, fresh=True)
    names = ("examples", "wrong_examples"), ("test_examples", "test_wrong_examples")
    sets = zip(names, ((quiz, grids), other), strict=True)
    for place, ((mine, wrong), (clues, filled)) in enumerate(sets):
        seeds = [seed, 43, place]
        if facts["few_clues"]:
            rng = np.random.default_rng([*seeds, 1])
            clues = answers.few_clues(np.asarray(filled), rng, *numbers["clues"])
        states = _cost_states(
            rule, clues, found, order, COST_CHECKS[place], seeds, numbers["limit"], workers
        )
        fact |= {mine: len(states), wrong: cost_wrong(rule, tables, form, states, side)}
    return tables, fact


def train(
    size,
    model,
    tasks=trained.TASKS,
    chains=CHAINS,
    searches=2000,
    random=100_000,
    few=100_000,
    spare=4,
    seed=0,
    report=None,
    progress=None,
    workers=1,
    problems=None,
    **options,
):
    """Train the chains of the tasks for a model with the sizes `size`. `model` is the model of
    `shared.build` for these sizes: the training takes the number of neurons of each group from
    it, and checks that no hand-written part reads an inner neuron (`obstacles`).

    The examples are the states of `states_of`: the states of `searches` made-up problems,
    `random` random states of a task and, for Sudoku and SAT, `few` states with few causes. A
    second set, a fifth as large and with another seed, is the test.

    Return the weights, a dictionary from (task, name of the block) to a table of whole
    numbers, for each block of each chain that the training solved, and the facts of each
    chain: a list of dictionaries. A chain is solved (`exact`) if its inner neurons fit into
    the places of the model and its tables give each training example exactly. A chain trains
    with its method (see `Chain`). `options` goes to `learn`. With no `cost` and no `steps`
    in it, a chain has its own. Of `options`, `build` and `derive` take only `device`.
    `derive` uses no spare neurons: the fact `spare` of its chain is the number of the run.
    A chain whose method says that it failed (the fact `failed`) is not solved.

    A chain with the source "answers" (`Chain.source`) gets its examples from puzzles and
    their answers (`_answer_lesson`, `answer_states`): `searches` is then the number of
    the puzzles, and `random` and `few` are the numbers of its states. Its test has a
    fifth as many states: `random // 5` states made from a fifth as many other puzzles,
    and `few // 5` states with few candidates, with the targets of the causes of the
    training. If both numbers are 0, it has one state: a random one if `random` is not 0,
    and else one with few candidates. The states of the test are drawn again, with other
    seeds: a state of the test can still be a state of the training. In the small model,
    about 3 of 10 have the candidates of a state of the training, which is all that the
    chain `conflict` reads, and about 2 of 10 have its clues and its guess too. The fact
    `answers` has the facts of the search for the causes,
    and under `check` those of the puzzles of the test. The facts `examples`,
    `wrong_examples` and those with `test_` count these examples. A chain whose sites are
    the causes also trains with the states of one cause alone (`_answer_sites`, the fact
    `made`): the causes give their targets too, and `wrong` of a training counts them. So
    `exact` reads examples whose targets the causes gave, and no example of the teacher.
    A chain with no inner block (`ANSWER_NAKED`) has no place for an inner neuron: its
    facts `in_use` and `places` are empty, and `spare` changes nothing.

    For a chain of SAT with this source, the lesson is that of `_formula_lesson`:
    `searches` made-up formulas with an answer each, `random` states made from them, and
    `few` states with few causes, which need no formula. The test has a fifth as many
    formulas and states. A chain that learns `sound` has the states that are made from
    formulas only (`marked` of the fact `answers`): no other state has this target, and
    such a chain with `random` at 0 is a `ValueError`. A chain with `small` trains with a
    lesson of the small sizes that is made in the same way (the fact `small_answers` has
    its facts), and the examples of the lesson of the model check its whole numbers
    (`widened`). A solved chain has three counts more: `test_seen`, `teacher_seen` and
    `teacher_test_seen` are the numbers of the examples of the test, of the teacher and of
    the test of the teacher whose given values an example of the lesson of the model has
    too (`_keys`). Such an example is no new state for the chain: a chain reads few
    neurons, and a small model has few states. The lesson fails, and no chain of it
    trains, if the answers are too few for the search for the causes, if an answer of the
    formulas of the test does not fit a cause, or if the causes are not one for each
    variable (`sat_answers.cause_form`).

    For a chain of the maze with this source, the lesson is that of `_maze_lesson`:
    `searches` made-up mazes with a way each, the states of the ways (a state for each
    cell of a way, and 48 for a way with more cells), and `random` random states, which
    need no maze. `few` is not read: the maze has no states with few causes. The test has
    a fifth as many mazes and random states. The fact `answers` has the number of the
    ways, the number of the links that they give (`links`), and `known`: the links are the
    pairs of two neighbors of the grid, which no training reads. A chain with `small`
    trains with a lesson of the small sizes that is made in the same way, as a chain of
    SAT, and a solved chain has the three counts of the examples that the lesson has too.
    The lesson fails, and no chain of it trains, if a step of a way of the mazes of the
    test is no link: the ways were then too few. The chains of the maze of one training
    have one source, and two sources are a `ValueError`: the teacher of the check has the
    order of the directions of the lesson, which is the order of the cells
    (`maze.CELL_ORDER`), and a chain of the teacher learns the order of the hand-written
    model.

    The first half of a lesson of this source is the same for each task (`found_of`):
    problems with their answers, what the answers have in common, and a check with other
    answers. `PROBLEMS` has the problems of each task. `problems` can give other ones: a
    dictionary from a task to a `Problems`, for the chains of the task with this source
    and a method other than "cost". Problems with other rules than the teacher of the task
    has (`Problems.teacher`) have no check with the teacher: the facts of such a chain
    have no `teacher_examples`, and a chain with `late` no `teacher_two_states`. A chain
    of Sudoku then has the fact `test_seen`: the number of the examples of the test whose
    given values an example of the lesson has too. The count is of the lesson: the examples
    that the sites of a chain add to its trainings (`_answer_sites`) are not among them.

    A chain that learns the guess gets its targets from the cost of a first guess in a
    plain search (`_answer_lesson` with `guess`, `answers.guess_costs`): the facts of this
    count are under `guess` of the fact `answers`. Its lesson has the states of the other
    chains. With `GUESS_CHOICE` above 0, which is for a control, random states for the
    choice of the cell of a guess come after them (`answers.choice_states`;
    `choice_states` of the facts of the count is their number, and `examples` counts
    them). With the cells as its sites, the chain also trains with states of one cell
    alone and of two cells alone (`_alone_cells`, the fact `made`). The count gives the
    targets of each of these states. Its examples of two states have the
    rule of `ANSWER_TWO`, with the states of the lesson as the first states, and those of
    its test have the states of the test of the lesson. If the count gives no order of
    the two classes of cells, such a chain has the fact `failed` and no training, and
    each other chain of the task trains.

    The teacher is a check after the training: the facts with `teacher_` count the
    examples of the teacher that the result gets wrong, and those of its test. For a
    chain with `late`, `teacher_two_states_wrong` counts the examples of two states of the
    teacher too: the states of its test, with its rule (`TWO_STATES`). It gives
    nothing to the training, and it does not choose the result. Its states are not all
    new to the chain: the states with few candidates of the teacher are those of the
    chain, with the same seeds, and only their targets are made in another way. The
    states of its searches and its random states are made in another way than the states
    of the chain. They are not all other states: a search of the teacher starts with each
    candidate alive, and some random states of the chain have each candidate alive too.
    Part 6 of `experiments/answer_targets/README.md` has the counts.

    Each such chain of a task has the fact `failed` and no training if the answers are
    too few for the search for the causes, or if an answer of the puzzles of the test
    does not have exactly one candidate of each cause (`_answer_lesson`). The states of
    the teacher are then not made if each chain of the task has this source. A chain that
    cannot have this source is a `ValueError` before any training (`_answer_form`), and
    so are numbers with no state for it, and more puzzles than the first half of the file
    has for 81 cells.

    The method "shared" has the options of `SHARED`, and a chain can have its own numbers
    for some of them (`Chain`): it does up to `tries` trainings, each with other random
    weights and the same examples, until one gives whole numbers that are right in each
    example and that fit the places of the model. The fact `tried` has the
    result of each of them. Its sites come from `sites_of`. A chain with `late` gets one
    example of two states more for each state of the training (`two_states`, the fact
    `two_states`), and its result has the number of test examples of two states that it
    gets wrong (`test_two_states_wrong`). A neuron with a target in these examples only
    gets its site from them (`late_sites`). A chain with `small` trains with
    the sizes of a smaller model and its own examples (the facts `small` and
    `small_examples`). The whole numbers of a training that are right in each of them go to
    the sizes of the model (`widen`): the fact `widened` is the number of examples of the
    model that they get wrong, and `wrong` of a training is then this number.
    `report` is a function that gets each dictionary when it is ready, and `progress` is one
    that gets the state of a training from time to time.

    A chain with the method "cost" (`Chain`) is for a model whose Sudoku has the net of
    `relayed.py` (`shared.build` with a form). The model has the neurons of the net before
    the training, and the training gives the blocks of the net their weights:

    - The puzzles are the `searches` puzzles of a lesson from answers, and the causes are
      those that their answers give (`_answer_lesson` has the same ones for the other
      chains of the task). No state of that lesson is an example of this chain.
    - `costed.learned_rule` learns a rule in turns. Its examples are states of plain
      searches of the puzzles. For a candidate of a state they measure the cost of a
      first guess: the number of the guesses of a search that starts with it. The target
      of the fit is the logarithm of this cost, and its loss counts how the candidates of
      one state differ (`costed.targets_of`, `costed.loss_of`). Gradient descent fits a
      net with floats. This net has the neurons of the blocks `sent` and `mark` and their
      inputs, and one set of weights for each kind of cause that the graph of the causes
      gives (`relayed.kinds_of`): the weights of a block are the same at each candidate.
      The weights then become whole numbers. `workers` is the number of the processes of
      its searches, and `device` of `options` is the device of the fit.
    - `relayed.tables` makes the table of each block from the rule: three blocks get the
      graph of the causes, and four the weights of the rule. The facts have the number of
      the weights of each block (`weights`), the form of the net of the model (`form`),
      the facts of the search for the causes (`answers`) and those of each turn (`turns`,
      with the score of each).
    - A check: in up to `COST_CHECKS[0]` states of searches with the rule (`examples`),
      each neuron of each of the seven blocks must have, with its table, the output that
      the rule gives as a normal program (`cost_wrong`, `wrong_examples`). The check does
      not run the neurons of the net with hand-written weights. The searches are of the
      puzzles of the training. If these need too few guesses, they are of puzzles with
      few clues made from the answers of the training, drawn again for the check, as in
      the turns. The same check runs in up to `COST_CHECKS[1]` states of searches of a
      fifth as many other puzzles (`test_examples`, `test_wrong_examples`).

    Such a chain is solved (`exact`) if the training gave a rule, each of the two checks
    has a state, and no state of either is wrong. Unlike for another chain, `exact` reads
    the second check too. The checks search again, with the rule of the last turn: no fit
    reads a check. A state of the first check can still be a state of a fit, as its
    puzzles are those of the training. The puzzles of the second check are other puzzles.
    This says less than for another chain. No example has a target that the rule could
    miss: the target of the fit comes from measured costs, and it is fitted, not met. The
    checks say that the tables are the rule of the training. How good the rule is, the
    number of the guesses that a search takes
    back says: `experiments/guess_inside` has the counts. The chain has the fact `failed`
    and no tables if the answers are too few for the search for the causes, if they give
    other causes than those of the Sudoku of the model (a check with `answers.known_causes`,
    which the training does not read: the search of the model is for these causes), or if a
    turn kept too few states. It has the fact `failed` and is not solved if a check has no
    state. It has no `spare`, no sites and no check with the teacher.
    """
    if searches < 1 or random < 0 or few < 0 or spare < 1:
        raise ValueError("A training needs 1 made-up problem or more, and 1 or more as `spare`.")
    tasks = tuple(tasks)
    for task in tasks:
        for chain in chains.get(task, ()):
            if chain.method not in METHODS:
                text = f"The chain {chain.name} of {task} has the method `{chain.method}`"
                raise ValueError(f"{text}: there is no such method.")
            if chain.source not in SOURCES:
                text = f"The chain {chain.name} of {task} has the source `{chain.source}`"
                raise ValueError(f"{text}: there is no such source.")
            if chain.method == "cost":
                _cost_form(task, chain, model, size)
                # A chain with this method has no state of a lesson: only its puzzles.
                _answer_numbers(1, 0, size.order, searches)
            elif chain.source == "answers":
                _answer_form(task, chain, sizes_of(model, task), spare)
                if task == "sudoku":
                    # The data has a number of puzzles: other problems do not.
                    limit = size.order if "sudoku" not in (problems or {}) else None
                    _answer_numbers(random, few, limit, searches)
                    continue
                if task == "maze":
                    # The ways give states: such a chain needs no random state.
                    continue
                _answer_numbers(random, few)
                marked = "sound" in _needed(Layout(task, chain, sizes_of(model, task), spare))
                if marked and not random:
                    text = f"The chain {chain.name} of {task} has the source `answers`: it"
                    text = f"{text} learns `sound`, which only the states made from formulas"
                    raise ValueError(f"{text} have, and `random` is 0.")
        sources = {chain.source for chain in chains.get(task, ())}
        if task == "maze" and len(sources) > 1:
            # The check with the teacher has the order of the directions of the lesson.
            text = "The chains of the maze have one source: a search from answers has"
            raise ValueError(f"{text} another order of the directions than the teacher.")
    learned, facts = {}, []
    for task in tasks:
        if not chains.get(task):
            # A task with no chain needs no example: the states of a task need much memory.
            continue
        number = trained.TASKS.index(task)
        for chain in chains.get(task, ()):
            if chain.method == "cost":
                # Hand-written neurons read the blocks of this chain: each neuron of them
                # has its place, and no two swap their places.
                continue
            found = obstacles(model, task, chain)
            if found:
                raise ValueError(f"The chain {chain.name} of {task} cannot be inner. {found[0]}")
        sizes = sizes_of(model, task)
        # The examples of the chains with the source "answers": the roles of the states of
        # the training and of the test, the causes, and facts. With too few answers, the
        # reason is under `failed`.
        mine = {}
        own = [
            chain
            for chain in chains.get(task, ())
            if chain.source == "answers" and chain.method != "cost"
        ]
        # Other problems than those of the task, and if the teacher knows them: it is
        # then the check of a chain after its training.
        given_by = (problems or {}).get(task)
        checked = given_by is None or given_by.teacher
        if own:
            # If each of these chains has the causes as its sites, more causes than places
            # for inner neurons end the lesson before its roles are made.
            most = None
            if all(chain.sites == "causes" for chain in own):
                layouts = [Layout(task, chain, sizes, spare) for chain in own]
                most = min(
                    sum(wide.places(pool) for pools in wide.pools.values() for pool in pools)
                    for wide in layouts
                )
            guess = any(_needs_guess(task, chain, sizes, spare) for chain in own)
            places = (size, searches, random, few, seed + 10 * number)
            if task == "sat":
                mine = _formula_lesson(*places, given_by)
            elif task == "maze":
                mine = _maze_lesson(*places, given_by)
            else:
                mine = _answer_lesson(*places, most, guess, given_by)
        # The states of the teacher: the examples of its chains, and the check of a chain
        # with the source "answers" after its training. They are made when a chain first
        # needs them: for a chain of the teacher before its training, and for a chain with
        # the source "answers" only when a training has given it weights to check. So no
        # training of such a chain runs after a call of the teacher for it, and a task
        # whose chains all have that source and give no weights asks no teacher. The time
        # to make them is the time of no chain: `seconds` of a chain is without it.
        whole, check_states = mine, {"seconds": 0.0}
        # The search of a maze from answers enters the first free neighbor in the order of
        # the cells: the teacher of its check has this order of the directions. Each other
        # check has the order of the teacher, which is no argument of its call.
        order = (maze.CELL_ORDER,) if task == "maze" and own else ()

        def teacher_states(task=task, number=number, told=check_states, order=order):
            if "roles" not in told:
                begun = time.monotonic()
                first = seed + 10 * number
                told["roles"] = states_of(task, size, searches, random, few, first, *order)
                told["fresh"] = states_of(
                    task,
                    size,
                    max(1, searches // 5),
                    random // 5,
                    few // 5,
                    first + 5,
                    *order,
                )
                told["seconds"] = time.monotonic() - begun
            return told["roles"], told["fresh"]

        for chain in chains.get(task, ()):
            start_time, before = time.monotonic(), check_states["seconds"]
            if chain.method == "cost":
                places = (size, model, chain, searches, seed + 10 * number)
                tables, more = _cost_chain(*places, workers, options.get("device"))
                fact = {"task": task, "chain": chain.name, "inner": list(chain.inner)}
                fact |= {"taught": list(chain.taught), "method": chain.method}
                fact |= {"source": chain.source} | more
                # Both checks must have a state, and no wrong one.
                counts = [fact.get(name) for name in ("examples", "test_examples")]
                wrong_ones = [fact.get(f"{name}wrong_examples") for name in ("", "test_")]
                fact["exact"] = tables is not None and all(counts) and not any(wrong_ones)
                if tables is not None and not all(counts):
                    fact["failed"] = "A check of the tables of the rule has no state."
                if fact["exact"]:
                    learned |= {(task, name): table for name, table in tables.items()}
                fact["seconds"] = round(time.monotonic() - start_time, 1)
                facts.append(fact)
                if report is not None:
                    report(fact)
                continue
            layout = Layout(task, chain, sizes, spare)
            # `lesson` has the examples of the training, and `test` those of its test. For
            # the source "answers", the examples of the teacher (`given`, `targets`) are
            # a check after the training only: they are made after it.
            from_answers = chain.source == "answers"
            roles = fresh = given = targets = None
            if not from_answers:
                roles, fresh = teacher_states()
                given, targets = examples(layout, roles)
            needs = from_answers and _needs_guess(task, chain, sizes, spare)
            # The lesson of this chain: a chain that needs the roles of the guess has none
            # if the count of the cost gave no order of the classes. Each other chain has
            # the lesson without its last states, which are for the choice of a guess.
            mine = whole
            if needs and "no_guess" in whole:
                mine = {"failed": whole["no_guess"], "facts": whole["facts"]}
            elif from_answers:
                mine = _lesson_of(whole, layout, needs)
            lesson, test = (given, targets), None
            if from_answers and "failed" not in mine:
                lesson, test = examples(layout, mine["roles"]), examples(layout, mine["fresh"])
            fact = {"task": task, "chain": chain.name, "inner": list(chain.inner)}
            fact |= {"taught": list(chain.taught), "spare": spare, "method": chain.method}
            fact |= {"source": chain.source}
            if from_answers and "facts" in mine:
                # The count of the cost of a guess is a fact of the chain that needs it.
                told = mine["facts"]
                if not needs:
                    told = {name: value for name, value in told.items() if name != "guess"}
                fact["answers"] = told
            if chain.method == "build":
                device = options.get("device")
                tables, more = build(layout, given, targets, seed, device, progress)
            elif chain.method == "derive":
                ask, device = teacher(task, size, layout), options.get("device")
                tables, more = derive(layout, given, targets, ask, seed, device, progress)
            elif chain.method == "shared":
                device = options.get("device")
                own = {"cost": chain.cost, "steps": chain.steps} | SHARED
                own |= {} if chain.rest is None else {"rest": chain.rest}
                own |= {} if chain.fade is None else {"fade": chain.fade}
                own |= {} if chain.tries is None else {"tries": chain.tries}
                own |= dict(chain.options) | options
                tries = own.pop("tries")
                fact |= {"cost": own["cost"], "steps": own["steps"]}
                if chain.late and chain.small is not None and chain.small != size:
                    text = f"The chain {chain.name} of {task} has `small` and `late`"
                    raise ValueError(f"{text}: there are no examples of two states for both.")
                if chain.loose and chain.small is not None and chain.small != size:
                    text = f"The chain {chain.name} of {task} has `small` and `loose`"
                    raise ValueError(f"{text}: a class of weights needs the blocks of the model.")
                # A chain with `small` trains with the sizes of a smaller model. `low` is the
                # layout of the training, and `tight` the one of the model: with the sites
                # `places`, it gets the weights of each class.
                low, (few_given, few_targets), first = layout, lesson, size
                tight, places, few_roles, checks = None, None, roles, (given, targets)
                # The links of the ways are the sites of a chain of the maze with the
                # sites "links": those of the lesson of the model, and for a chain with
                # `small` those of the lesson of the small sizes.
                links = mine.get("links") if from_answers and task == "maze" else None
                few_links = links
                # So are the causes of the answers for a chain of SAT with the sites "causes".
                pairs = mine.get("causes") if from_answers and task == "sat" else None
                few_pairs = pairs
                if chain.small is not None and chain.small != size:
                    first, tight = chain.small, layout.narrow()
                    little = shared.build(
                        first.rows, first.columns, first.variables, first.clauses, first.order
                    )
                    low = Layout(task, chain, sizes_of(little, task), spare)
                    fact["small"] = dataclasses.asdict(first)
                    numbers = (first, searches, random, few, seed + 10 * number)
                    if not from_answers:
                        few_roles = states_of(task, *numbers)
                    elif "failed" not in mine:
                        # The lesson of the small sizes comes from formulas and their
                        # answers too, or from mazes and their ways, with no teacher. A
                        # lesson that fails is the reason of the chain.
                        maker = _maze_lesson if task == "maze" else _formula_lesson
                        little_one = _lesson_of(maker(*numbers, (problems or {}).get(task)), low)
                        fact["small_answers"] = little_one.get("facts")
                        if "failed" in little_one:
                            mine = {"failed": little_one["failed"], "facts": mine["facts"]}
                        few_roles, few_links = little_one.get("roles"), little_one.get("links")
                        few_pairs = little_one.get("causes") if task == "sat" else None
                if tight is not None and not (from_answers and "failed" in mine):
                    few_given, few_targets = examples(low, few_roles)
                    # `checks`: the examples of the model, with the states that the search
                    # for its sites made. The weights of the small sizes must be right in
                    # each of them. For the source "answers" they are those of the lesson
                    # of the model.
                    whole_size = lesson if from_answers else (given, targets)
                    places, *checks, there = sites_of(
                        task, size, tight, *whole_size, seed, device, pairs, links
                    )
                    fact["small_examples"] = len(next(iter(few_given.values())))
                if from_answers and "failed" in mine:
                    sites, extra, goals, found = None, {}, {}, {"failed": mine["failed"]}
                else:
                    # The causes of the answers are the sites of a chain of Sudoku with
                    # the sites "causes", and those of a chain of SAT with these sites:
                    # for a chain with `small`, the causes of the lesson of the small sizes.
                    causes = mine["causes"] if from_answers and task == "sudoku" else few_pairs
                    sites, extra, goals, found = sites_of(
                        task, first, low, few_given, few_targets, seed, device, causes, few_links
                    )
                    if needs and sites is not None and chain.sites == "cells":
                        # The states that the search for the sites makes for the teacher.
                        extra, goals, made = _alone_cells(
                            low, sites, extra, goals, first.order, mine["first"], seed
                        )
                        found = found | {"made": made}
                if tight is not None and places is None and sites is not None:
                    # The model has no sites: the reason is the one of its search.
                    found = found | {"failed": there.get("failed", "The model has no sites.")}
                tables, more = None, {"rounds": [], "in_use": {}}
                tried = []
                ready = sites is not None and (tight is None or places is not None)
                if chain.late and ready:
                    # The examples of two states come after the search for sites: their
                    # targets do not come from the given outputs of one state. A neuron
                    # with a target in these examples only gets its site from them.
                    # The roles of the first states: those of the lesson of the chain.
                    firsts = mine["roles"] if from_answers else few_roles
                    pairs, aims = two_states(task, low, firsts, first, seed)
                    sites = late_sites(task, low, sites, firsts, pairs, aims, first)
                    if sites is None:
                        ready = False
                        text = "A neuron with a target in examples of two states only"
                        found = found | {"failed": f"{text} has no site."}
                    else:
                        extra = {
                            name: np.concatenate([extra[name if name in extra else name[1]], new])
                            for name, new in pairs.items()
                        }
                        goals = {name: np.concatenate([goals[name], aims[name]]) for name in goals}
                        fact["two_states"] = len(next(iter(aims.values())))
                # Each training has other random weights. The examples stay.
                for attempt in range(tries if ready else 0):
                    tables, more = learn(
                        low,
                        extra,
                        goals,
                        seed=seed + 1000 * attempt,
                        report=progress,
                        sites=sites,
                        narrow=tight is None,
                        **own,
                    )
                    count = more["rounds"][-1] if more["rounds"] else None
                    if tight is not None and tables is not None:
                        # The whole numbers of the small sizes, with the sizes of the model:
                        # `widened` is the number of examples of the model that they get
                        # wrong.
                        wide = widen(low, sites, tables, tight, places) if count == 0 else None
                        tables = None
                        if wide is not None:
                            count = more["widened"] = wrong(tight, wide, *checks, device)
                            tables, more["in_use"] = _narrow(tight, wide)
                    last = {"seed": seed + 1000 * attempt, "fits": tables is not None}
                    last |= {"wrong": count} if count is not None else {}
                    last |= {"stopped": more["stopped"]} if "stopped" in more else {}
                    tried.append(last)
                    if tables is not None and count == 0:
                        break
                # The examples of the trainings leave here: the states of a check with the
                # teacher, which are made below, then need no memory next to them.
                extra = goals = pairs = aims = None
                more |= found | ({"tried": tried} if ready else {})
                right = sum(one.get("wrong") == 0 for one in tried)
                if ready and not (tried and tried[-1]["fits"] and tried[-1].get("wrong") == 0):
                    text = f"None of {len(tried)} trainings gave whole numbers that are right"
                    more["failed"] = f"{text} in each example."
                    if right:
                        # Whole numbers that are right, with too many inner neurons in use.
                        text = f"{text} in each example and that fit the places"
                        more["failed"] = f"{text}: {right} gave whole numbers that are right."
            else:
                # `tries` is for the chains with the method "shared".
                own = {name: value for name, value in options.items() if name != "tries"}
                own = {"cost": chain.cost, "steps": chain.steps} | own
                tables, more = learn(layout, given, targets, seed=seed, report=progress, **own)
                fact |= {"cost": own["cost"], "steps": own["steps"]}
            # A chain with no lesson has no example of its own: the puzzles gave no causes.
            none = from_answers and "failed" in mine
            fact |= {"examples": 0 if none else len(next(iter(lesson[0].values()))), **more}
            # A training of a chain with `loose` that has no groups of the model for its
            # neurons has the numbers of the neurons in use of the pools of the training.
            model_places, training_places = (
                {
                    "+".join(pool): layout.places(pool)
                    for pools in kind.pools.values()
                    for pool in pools
                }
                for kind in (layout.narrow(), layout)
            )
            fits = set(fact.get("in_use", ())) <= set(model_places)
            fact["places"] = model_places if fits else training_places
            fact["exact"] = False
            if tables is not None:
                narrow, device = layout.narrow(), options.get("device")
                fact["wrong_examples"] = wrong(narrow, tables, *lesson, device)
                # The teacher checks a chain with the source "answers" after its training,
                # if it knows the problems of the lesson (`Problems.teacher`).
                told = from_answers and checked
                if from_answers:
                    # A chain of SAT or of the maze counts the examples of a check that
                    # the lesson has too. So does a chain of Sudoku with problems that
                    # the teacher does not know: the test is then its only check.
                    counted = task != "sudoku" or not checked
                    known = set(_keys(lesson[0])) if counted else None
                    # The training of the chain is over: its last examples leave.
                    lesson = few_given = few_targets = checks = None
                if told:
                    # The teacher makes its states now.
                    roles, fresh = teacher_states()
                    given, targets = examples(layout, roles)
                if told or not from_answers:
                    other = examples(layout, fresh)
                    test = other if test is None else test
                fact["test_examples"] = len(next(iter(test[0].values())))
                fact["test_wrong_examples"] = wrong(narrow, tables, *test, device)
                if told:
                    # The check with the teacher. `exact` below does not read it.
                    fact["teacher_examples"] = len(next(iter(given.values())))
                    fact["teacher_wrong_examples"] = wrong(narrow, tables, given, targets, device)
                    fact["teacher_test_examples"] = len(next(iter(other[0].values())))
                    fact["teacher_test_wrong_examples"] = wrong(narrow, tables, *other, device)
                if from_answers and known is not None:
                    # The examples of each check whose given values an example of the
                    # lesson has too: such an example is no new state for the chain.
                    seen = {"test_seen": test[0]}
                    if told:
                        seen |= {"teacher_seen": given, "teacher_test_seen": other[0]}
                    for name, some in seen.items():
                        fact[name] = sum(key in known for key in _keys(some))
                if chain.late and told:
                    # The check with the teacher: its states, and its rule for two states.
                    pair = two_states(task, narrow, fresh, size, seed + 1, source="teacher")
                    fact["teacher_two_states"] = len(next(iter(pair[0].values())))
                    fact["teacher_two_states_wrong"] = wrong(narrow, tables, *pair, device)
                if chain.late:
                    firsts = mine["fresh"] if from_answers else fresh
                    given, targets = two_states(task, narrow, firsts, size, seed + 1)
                    fact["test_two_states"] = len(next(iter(given.values())))
                    fact["test_two_states_wrong"] = wrong(narrow, tables, given, targets, device)
                tables = narrow.split(tables)
                fact["weights"] = {name: int(np.count_nonzero(t)) for name, t in tables.items()}
                # A method that says that it failed has no solved chain: weights of 0 can
                # be right in each example.
                fact["exact"] = fact["wrong_examples"] == 0 and "failed" not in more
                if fact["exact"]:
                    learned |= {(task, name): table for name, table in tables.items()}
            waited = check_states["seconds"] - before
            fact["seconds"] = round(time.monotonic() - start_time - waited, 1)
            facts.append(fact)
            if report is not None:
                report(fact)
    return learned, facts


# ---- The weights file and the script -----------------------------------------------------------


def inner_model(store, base, rows, columns, variables, clauses, order=3, form=None):
    """Return the model of `shared.build` for these sizes with learned weights in the place of
    the hand-written ones: the weights of the solved chains of `store`, and, for each other
    block, the weights of `base`, the store of `trained.py`. With `form`, the Sudoku of the
    model has the net of `relayed.py` with this form, the chains are those of `COST_CHAINS`,
    and the blocks of `base` that such a model does not have are left out
    (`trained.NO_NET`): the net has the weights of the rule with no weight if `store` has
    no chain `guess`. The block `naked` is a chain of its own there (`ANSWER_NAKED`): a
    store with each chain of the Sudoku of `COST_CHAINS` leaves no block of Sudoku to
    `base`. The blocks `writes` and `can_branch` of SAT are chains of their own there too
    (`ANSWER_FORMULAS`): a store with each chain of the SAT of `COST_CHAINS` leaves no
    block of SAT to `base`. So is the block `arrived` of the maze (`ANSWER_MAZE`). With no
    form these four blocks are in no chain, and a store that has one of them is an error.
    A store does not say which order of the four directions the search of its maze has:
    the tables of `moves` from a training with the ways of mazes give a search in the
    order of the cells (`maze.CELL_ORDER`).

    `store` is a store of `trained.save`. `trained.weights_of` checks that `base` has each
    block of each task for these sizes. A chain is in `store` with each of its blocks or with
    none of them: the table of a block that reads inner neurons fits only the places of the
    inner neurons of the same training. A part of a chain, and a block of no chain, are a
    `ValueError`.
    """
    size = shared.Sizes(order, rows, columns, variables, clauses)
    learned = trained.weights_of(base, size, net=form is not None)
    for task in trained.TASKS:
        blocks = store.get(trained.key(task, size), {})
        known = set()
        for chain in (CHAINS if form is None else COST_CHAINS)[task]:
            names = {*chain.inner, *chain.taught}
            known |= names
            if names & set(blocks) and not names <= set(blocks):
                raise ValueError(f"The store has only a part of the chain {chain.name} of {task}.")
        if set(blocks) - known:
            name = sorted(set(blocks) - known)[0]
            raise ValueError(f"The store has the block {name} of {task}, which is in no chain.")
        for block, table in blocks.items():
            learned[task, block] = table
    return wire(shared.build(rows, columns, variables, clauses, order, form), learned, size)


def solved(training, name):
    """Return the names of the blocks of the solved chains of the weights `name` in the facts
    of a training."""
    chains = training["weights"][name]["chains"]
    return {block for fact in chains if fact["exact"] for block in fact["inner"] + fact["taught"]}


def _line(fact):
    """Return the facts of the training of a chain as one line of text."""
    use = ", ".join(
        f"{count} of {fact['places'][pool]} {pool}"
        for pool, count in fact.get("in_use", {}).items()
    )
    start = f"{fact['task']} {fact['chain']}"
    method = fact.get("method")
    if method is not None and fact.get("source", "teacher") != "teacher":
        method = f"{method}, from {fact['source']}"
    start += f" ({method}): " if method is not None else ": "
    if "wrong_examples" not in fact and "failed" in fact:
        return f"{start}not solved, the method failed: {fact['failed']}, {fact['seconds']} s"
    if "wrong_examples" not in fact:
        return f"{start}not solved, more inner neurons than places ({use}), {fact['seconds']} s"
    text = (
        f"{start}{'solved' if fact['exact'] else 'not solved'}, "
        f"{fact['wrong_examples']} of {fact['examples']} examples wrong, "
        f"{fact['test_wrong_examples']} of {fact['test_examples']} test examples wrong, "
    )
    if fact.get("method") == "cost":
        # The examples are states of searches with the learned rule: in each, the tables
        # give each neuron of the net the output of the rule.
        weights = sum(fact["weights"].values())
        text += f"{len(fact['turns'])} turns, {weights} weights in the tables of the net, "
        text += f"{fact['failed']}, " if "failed" in fact else ""
        return text + f"{fact['seconds']} s"
    if "test_two_states" in fact:
        text += f"{fact['test_two_states_wrong']} of {fact['test_two_states']} test examples"
        text += " of two states wrong, "
    if "teacher_examples" in fact:
        # A chain with the source "answers": the examples above are its own, and the
        # teacher is a check.
        text += f"{fact['teacher_wrong_examples']} of {fact['teacher_examples']} examples and "
        text += f"{fact['teacher_test_wrong_examples']} of {fact['teacher_test_examples']} test"
        text += " examples of the teacher wrong, "
    if "teacher_two_states" in fact:
        text += f"{fact['teacher_two_states_wrong']} of {fact['teacher_two_states']} examples"
        text += " of two states of the teacher wrong, "
    # A chain with no inner block (`ANSWER_NAKED`) has no place for an inner neuron.
    text += f"inner neurons in use: {use}, " if fact.get("inner", True) else "no inner neuron, "
    text += f"{len(fact['rounds']) - 1} repair cycles, "
    text += f"{fact['seconds']} s"
    text += f", {len(fact['tried'])} trainings" if "tried" in fact else ""
    if "small" in fact:
        text += f", trained with the sizes of a smaller model ({fact['small_examples']} examples)"
    # A method that failed can have weights of 0 that are right in each example.
    return text + (f", the method failed: {fact['failed']}" if "failed" in fact else "")


def _show(fact):
    """Print the facts of the training of a chain, and the result of each training of a
    chain of the method "shared"."""
    print(_line(fact), flush=True)
    for one in fact.get("tried", ()):
        print(f"    {one}", flush=True)


# The three kinds of run of the script, with the chains and the files of each: "plain" is a
# run with no option for the chains, "shared" one with --shared, and "answers" one with
# --answers.
RUNS = {
    "plain": (CHAINS, (WEIGHTS_FILE, TRAINING_FILE, SUMMARY_FILE)),
    "shared": (SHARED_CHAINS, (SHARED_WEIGHTS_FILE, SHARED_TRAINING_FILE, SHARED_SUMMARY_FILE)),
    "answers": (
        ANSWER_CHAINS,
        (ANSWERS_WEIGHTS_FILE, ANSWERS_TRAINING_FILE, ANSWERS_SUMMARY_FILE),
    ),
}


def _kind(training):
    """Say which kind of run of the script the facts of a training are of (`RUNS`):
    "answers" if a chain has the source "answers", else "shared" if a chain has the method
    "shared", else "plain". None for facts with no chain. Each chain of `SHARED_CHAINS`
    and of `ANSWER_CHAINS` has the method "shared", and no chain of `CHAINS` has it. Only
    `ANSWER_CHAINS` has a chain with the source "answers". Facts with no source are from
    before the sources: they have the teacher. A part of the facts that does not have
    their form says nothing, and so does a chain whose method or source is no text: the
    other parts still count."""
    parts = training.get("weights") if isinstance(training, dict) else None
    methods, sources = set(), set()
    for part in parts.values() if isinstance(parts, dict) else ():
        chains = part.get("chains") if isinstance(part, dict) else None
        for fact in chains if isinstance(chains, list) else ():
            if isinstance(fact, dict) and "chain" in fact:
                method, source = fact.get("method", "descent"), fact.get("source", "teacher")
                if isinstance(method, str) and isinstance(source, str):
                    methods.add(method)
                    sources.add(source)
    if not methods:
        return None
    if "answers" in sources:
        return "answers"
    return "shared" if "shared" in methods else "plain"


def _run_of(path):
    """Say which kind of run of the script a file is of, if it is a file with the facts of
    a training (`_kind`). None for each other file, and for a file that cannot be read."""
    try:
        return _kind(json.loads(path.read_text())) if path.is_file() else None
    except (OSError, ValueError):
        return None


def _seen(there, mine):
    """Return the words for a run of the kind `there` in a message of a run of the kind
    `mine`: the option that it has, or the options that it does not have."""
    if there != "plain":
        return f"with --{there}"
    return "without --shared" if mine == "shared" else "without --answers and without --shared"


def _stored(weights_file, training_file, known=None):
    """Return the store of a weights file and the facts of its training, after a check. The
    facts of each model must have the chains of the options of the file, in their order, each
    with the method and the source that the chain has in `known`: the chains of each task of
    the run, and `CHAINS` with None. A chain of the method "shared" with `small` must have
    these sizes in its facts (a model whose own sizes of the task are these ones can have
    none), and another chain must have none. The store must have the blocks of the solved
    chains of the facts, and no other block. The facts of a solved chain must have the
    number of weights of each of its blocks, and each block must have this number. Files
    that do not fit are a `shared.WrongArgument`."""
    known = CHAINS if known is None else known
    training = json.loads(training_file.read_text())
    store = trained.load(weights_file) if weights_file.exists() else {}
    chains = training.get("options", {}).get("chains", {})
    for name, part in training.get("weights", {}).items():
        if [fact["chain"] for fact in part["chains"]] != list(chains.get(name.split("-")[0], [])):
            text = f"The facts of the weights `{name}` do not have the chains of the options of"
            raise shared.WrongArgument(f"{text} the file. Train again with --train.")
        if set(store.get(name, {})) != solved(training, name):
            text = f"The weights `{name}` of the weights file are not the solved chains of the"
            raise shared.WrongArgument(f"{text} file with the facts. Train again with --train.")
        task = name.split("-")[0]
        mine = {chain.name: chain for chain in known.get(task, ())}
        for fact in part["chains"]:
            # A file of facts from before the methods has gradient descent for each chain.
            chain, method = mine.get(fact["chain"]), fact.get("method", "descent")
            if chain is None or method != chain.method:
                text = f"The chain {fact['chain']} of `{name}` has the method `{method}` in"
                text += " the file with the facts, and"
                text += " no method" if chain is None else f" the method `{chain.method}`"
                raise shared.WrongArgument(f"{text} in the code. Train again with --train.")
            # Facts from before the sources have the teacher.
            source = fact.get("source", "teacher")
            if source != chain.source:
                text = f"The chain {fact['chain']} of `{name}` has the source `{source}` in"
                text += f" the file with the facts, and the source `{chain.source}`"
                raise shared.WrongArgument(f"{text} in the code. Train again with --train.")
            # `train` keeps the sizes of the small model of a chain. The model of these
            # sizes of the task has none in its facts, if its other sizes are these too.
            low = None
            if chain.method == "shared" and chain.small is not None:
                low = dataclasses.asdict(chain.small)
            if low is None:
                other = "small" in fact
            elif "small" in fact:
                other = fact["small"] != low
            else:
                other = name != trained.key(task, chain.small)
            if other:
                text = f"The chain {fact['chain']} of `{name}` did not train with the sizes"
                text += " of the small model that it has in the code."
                raise shared.WrongArgument(f"{text} Train again with --train.")
            counts = fact.get("weights", {}) if fact["exact"] else {}
            if fact["exact"] and set(counts) != {*fact["inner"], *fact["taught"]}:
                text = f"The facts of the chain {fact['chain']} of `{name}` do not have the"
                text += " number of weights of each block."
                raise shared.WrongArgument(f"{text} Train again with --train.")
            for block, count in counts.items():
                if np.count_nonzero(store[name][block]) != count:
                    text = f"The block {block} of `{name}` does not have the number of weights"
                    text += " of the file with the facts."
                    raise shared.WrongArgument(f"{text} Train again with --train.")
    if set(store) - set(training.get("weights", {})):
        text = "The weights file has weights that the file with the facts does not have."
        raise shared.WrongArgument(f"{text} Train again with --train.")
    return store, training


def small(seeds=SMALL_SEEDS, report=None, **options):
    """Train each chain of `CHAINS` for a small model, one time with each seed: a Sudoku of 16
    cells, a maze of 3 rows and 4 columns, and formulas with 5 variables (`SMALL_SIZES`).

    Return a store with the weights of the solved chains of the first seed, and a dictionary
    with the numbers of the trainings and the facts of each chain for each seed. `options`
    replaces numbers of `SMALL_TRAINING`, or goes to `learn`. `report` gets the seed and the
    facts of each chain when they are ready.

    A comparison of the methods is a part of the experiment: each chain with the method
    `build` or `derive` trains a second time with gradient descent, on the same examples. The
    facts of these trainings are in `descent` of each seed. Their weights are in no file.
    Gradient descent gets these examples only: `derive` also asks the teacher for the targets
    of states that it makes.
    """
    size = SMALL_SIZES
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    numbers, seeds = SMALL_TRAINING | options, list(seeds)
    others = {
        task: tuple(
            dataclasses.replace(chain, method="descent")
            for chain in CHAINS[task]
            if chain.method != "descent"
        )
        for task in trained.TASKS
    }
    store, runs = {}, []
    for number, seed in enumerate(seeds):
        tell = None if report is None else lambda fact, seed=seed: report(seed, fact)
        learned, facts = train(size, model, seed=seed, report=tell, **numbers)
        _, descent = train(size, model, chains=others, seed=seed, report=tell, **numbers)
        runs.append({"seed": seed, "chains": facts, "descent": descent})
        if number == 0:
            for (task, block), table in learned.items():
                store.setdefault(trained.key(task, size), {})[block] = table
    result = {"options": numbers, "sizes": dataclasses.asdict(size), "seeds": seeds}
    return store, result | {"runs": runs}


def _write(path, save):
    """Write a file in one step: `save` writes a second file, and this file then takes the
    place of the first one. A run that stops in the middle leaves the old file whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    save(part)
    part.replace(path)


def _write_json(path, value):
    _write(path, lambda part: part.write_text(json.dumps(value, indent=2) + "\n"))


def _run(arguments):
    """Do the work of the script with the arguments of `main`. A wrong argument is a
    `shared.WrongArgument`."""
    numbers = {name: getattr(arguments, name) for name in TRAINING}
    if numbers["searches"] < 1 or numbers["spare"] < 1:
        raise shared.WrongArgument("--searches and --spare must be 1 or more.")
    if min(numbers["random"], numbers["few"]) < 0:
        raise shared.WrongArgument("--random and --few must be 0 or more.")
    names = ("weights_file", "training_file", "summary_file", "base_file")
    names += ("small_file", "small_weights_file")
    paths = [(REPO_DIR / getattr(arguments, name)).resolve() for name in names]
    # The script writes a file with `.part` at the end of its name first. With --train, a
    # new file has `.new` at the end of its name until the comparison ends: it is written as
    # `.new.part` first.
    ends = ("", ".part", ".new", ".new.part")
    every = [path.with_name(path.name + end) for path in paths for end in ends]
    if len(set(every)) < len(every):
        text = "Two files of the script have the same name, or one has the name of another"
        raise shared.WrongArgument(f"{text} one with `.part` or `.new` at its end.")
    if arguments.answers and arguments.shared:
        text = "--answers is a run of its own, with the method `shared` in each chain:"
        raise shared.WrongArgument(f"{text} give it without --shared.")
    kind = "answers" if arguments.answers else "shared" if arguments.shared else "plain"
    if kind == "answers" and numbers["random"] + numbers["few"] < 1:
        text = "--answers makes the examples of Sudoku from --random and --few states:"
        raise shared.WrongArgument(f"{text} one of the two must be 1 or more.")
    if kind == "answers" and numbers["searches"] > answers.most_puzzles(3):
        text = "--answers takes its puzzles from the first half of `data/train.csv`:"
        text = f"{text} --searches must be {answers.most_puzzles(3):,} or less"
        raise shared.WrongArgument(f"{text}.")
    if arguments.small and kind != "plain":
        text = "--small trains the chains of `CHAINS` for a small model: it has no run"
        raise shared.WrongArgument(f"{text} with --{kind}.")
    # Each kind of run has files of its own (`RUNS`). A file that this run writes cannot
    # have the name of a file of another kind, with one of the ends or without it: the
    # name as it is given, and the name where a link goes.
    def named(names):
        found = set()
        for name in names:
            for end in ends:
                first = REPO_DIR / name
                found.add(first.with_name(first.name + end).resolve())
                found.add(first.resolve().with_name(first.resolve().name + end))
        return found

    mine = ("small_file", "small_weights_file")
    mine = mine if arguments.small else ("weights_file", "training_file", "summary_file")
    mine = [getattr(arguments, name) for name in mine]
    for other in RUNS:
        if other != kind and named(mine) & named(RUNS[other][1]):
            text = f"A file of this run has the name of a file of the run {_seen(other, kind)}"
            text += ", or this name with `.part` or `.new` at its end. Each kind of run has"
            raise shared.WrongArgument(f"{text} files of its own: give another name.")
    # Facts say which kind of run they are of. A run does not read the facts of another
    # kind of run, and it does not replace them: not as its file with the facts, not as
    # another file that it writes, and not as one of these with `.new` or `.part` at its
    # end, which a run that did not end leaves. Each other file says nothing: a weights
    # file, a summary, facts with no chain, and a file that cannot be read.
    for name in mine:
        for end in ends:
            there = _run_of((REPO_DIR / name).with_name((REPO_DIR / name).name + end))
            if there is not None and there != kind:
                text = f"The file `{name}{end}` has the facts of a run {_seen(there, kind)}."
                text += " A run without this option" if kind == "plain" else f" A run with --{kind}"
                text += " does not read it and does not replace it: give the files of a run of"
                text += " this kind, or"
                raise shared.WrongArgument(f"{text} names of files that are not there yet.")
    if arguments.small:
        store, result = small(report=lambda seed, fact: print(f"seed {seed}: {_line(fact)}"))
        _write(REPO_DIR / arguments.small_weights_file, lambda part: trained.save(part, store))
        _write_json(REPO_DIR / arguments.small_file, result)
        return
    # With --shared, each chain of `SHARED_CHAINS` trains: the method solves each of them at
    # the sizes of the comparison in the runs of `experiments/shared_weights`. With
    # --answers, each chain of `ANSWER_CHAINS` trains.
    known, each = RUNS[kind][0], kind != "plain" or arguments.all_chains
    chains = {
        task: tuple(c for c in known[task] if each or c.name in SCRIPT[task])
        for task in trained.TASKS
    }
    names = {task: [chain.name for chain in chains[task]] for task in trained.TASKS}
    options = numbers | {"chains": names}
    base_file = REPO_DIR / arguments.base_file
    if not base_file.exists():
        text = "There is no weights file of the trained rules. Make it with"
        raise shared.WrongArgument(f"{text} `python -m bdh_sudoku.backtracking.trained`.")
    base = trained.load(base_file)
    files = (REPO_DIR / arguments.weights_file, REPO_DIR / arguments.training_file)
    store, training = {}, {"options": options, "weights": {}}
    if files[0].exists() and not files[1].exists() and not arguments.train:
        text = "There is a weights file and no file with the facts of its training. The script"
        text += " does not write over these weights: give another weights file, or train each"
        raise shared.WrongArgument(f"{text} chain again with --train.")
    if files[1].exists() and not arguments.train:
        store, training = _stored(*files, known)
        if training.get("options") != options:
            text = "The file with the facts has the chains of a training with other numbers or"
            text += " with other chains. Give these numbers and chains, or train each chain"
            raise shared.WrongArgument(f"{text} again with --train.")
    # With --train, the new weights go to other files first. They replace the files of the
    # script when the comparison ends: a run that does not end leaves the old files.
    written = files
    if arguments.train:
        written = tuple(path.with_name(path.name + ".new") for path in files)
        for stale in written:
            stale.unlink(missing_ok=True)

    def make(rows, columns, variables, clauses, order=3):
        """Return the model for these sizes. Train the chains that the facts do not have."""
        size = shared.Sizes(order, rows, columns, variables, clauses)
        model = shared.build(rows, columns, variables, clauses, order)
        for task in trained.TASKS:
            name = trained.key(task, size)
            if name in training["weights"]:
                continue
            start_time = time.monotonic()
            learned, facts = {}, []
            if chains[task]:
                learned, facts = train(size, model, (task,), chains, report=_show, **numbers)
            if learned:
                store[name] = {block: weights for (_, block), weights in learned.items()}
            seconds = round(time.monotonic() - start_time)
            training["weights"][name] = {"seconds": seconds, "chains": facts}
            # The weights file changes only with new weights, or if there is none yet.
            if learned or not written[0].exists():
                _write(written[0], lambda part: trained.save(part, store))
            _write_json(written[1], training)
        try:
            return inner_model(store, base, rows, columns, variables, clauses, order)
        except ValueError as error:
            raise shared.WrongArgument(str(error)) from error

    # A model with weights that are not exact can run with no end: each run has a limit.
    summary = shared.compare(arguments, make, shared.ROUNDS)
    summary_file = REPO_DIR / arguments.summary_file
    staged = summary_file.with_name(summary_file.name + ".new")
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text(json.dumps(summary, indent=2) + "\n")
    # Each new file is whole now. Only then do they take the places of the old files: a
    # summary that cannot be written leaves the old weights with the old summary. The files
    # change their names one after the other: a run that stops between two of them leaves
    # files of two runs.
    if arguments.train:
        for new, final in zip(written, files, strict=True):
            new.replace(final)
    staged.replace(summary_file)


def main():
    # A file with no argument is the file of the run: with --shared and with --answers, a
    # run has its own.
    parser = shared.parser(__doc__.split("\n")[0], None)
    parser.add_argument("--weights-file")
    parser.add_argument("--training-file")
    help_text = "The weights file of `trained.py`, for the blocks of no solved chain."
    parser.add_argument("--base-file", default=trained.WEIGHTS_FILE, help=help_text)
    help_text = "Train each chain again. The files then have only the chains of this run."
    parser.add_argument("--train", action="store_true", help=help_text)
    help_text = "Train each chain of each task, and not only the chains of `SCRIPT`."
    parser.add_argument("--all-chains", action="store_true", help=help_text)
    help_text = "Train each chain of `SHARED_CHAINS`, with the method `shared`: a run with"
    parser.add_argument("--shared", action="store_true", help=f"{help_text} its own files.")
    help_text = "Train each chain of `ANSWER_CHAINS`: the method `shared`, and puzzles with"
    help_text += " their answers as the source of the chains of Sudoku. A run with its own"
    parser.add_argument("--answers", action="store_true", help=f"{help_text} files.")
    help_text = "Only do the experiment with a small model, with its own numbers and seeds."
    parser.add_argument("--small", action="store_true", help=help_text)
    parser.add_argument("--small-file", default=SMALL_FILE)
    parser.add_argument("--small-weights-file", default=SMALL_WEIGHTS_FILE)
    texts = {
        "searches": "The made-up problems of a task whose searches give states, and the"
        " puzzles of a chain with the source `answers`",
        "random": "The random states of a task",
        "few": "The states of a Sudoku and of SAT with few causes",
        "spare": "The factor of the spare neurons of an inner block",
        "seed": "The seed of the random numbers of the training",
    }
    for name, value in TRAINING.items():
        help_text = f"{texts[name]} ({value})."
        parser.add_argument(f"--{name}", type=int, default=value, help=help_text)
    parser.set_defaults(sample=SAMPLE)
    arguments = parser.parse_args()
    # With both options, the script refuses the run (`_run`): the names are those of a
    # run with --answers then.
    kind = "answers" if arguments.answers else "shared" if arguments.shared else "plain"
    names = ("weights_file", "training_file", "summary_file")
    for name, file in zip(names, RUNS[kind][1], strict=True):
        if getattr(arguments, name) is None:
            setattr(arguments, name, file)
    try:
        _run(arguments)
    except shared.WrongArgument as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
