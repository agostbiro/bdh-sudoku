# The formulas (SAT), trained from formulas and their answers

**Short result.** The model for three tasks solves a formula of SAT with a search inside the model.
It gives the variables the values that the clauses force, it guesses a value when no clause forces
one, and it takes a guess back after a conflict. Seven **blocks** of neurons of this search learn
their weights: a block is a set of neurons with the neurons that they read. Until now each training
of these blocks had a **teacher**: the rule function of the normal search program, which says in
each state of a search what each neuron must give.

Here the seven blocks train with no teacher. A training reads made-up formulas with an **answer**
each: values of the variables for which each clause is true. Two things come from them.

- **Which literals belong together.** A search reads the answers and finds the sets of literals of
  which each answer has exactly one true literal: the **causes**. It is the search that reads the
  answers of Sudoku, and it is not told what a variable is. For the formulas it finds the two
  literals of each variable, `x` and `not x`.
- **What an answer is.** A state of a search that has the answer of its formula inside is sound. A
  state that gives each variable a value is sound if these values are an answer, and only then.

The results:

- **Each block is solved each time.** The seven blocks are in four **chains**, the sets of blocks
  that one training solves together. Each chain is solved for each of 6 seeds at each of two sizes
  of the model, and for each of 6 more seeds of each size that no trial ran: 96 of 96 chains, with
  116 trainings. The whole numbers of a training are right in each example of its own, 0 of
  72,000,000 wrong, and in each example of its test, 0 of 14,400,000 (sections 4 and 6).
- **The teacher agrees.** The teacher is a check after a training. It makes states of its own, with
  the targets of its rule function: 0 of 108,721,644 examples are wrong. Most of them are states
  that the teacher draws at random, and the others are states of its searches. At the full size,
  34,647,794 of its 55,732,912 examples are new to their chain: no example of the training has the
  same values of the neurons that the chain reads. At the small size 7,251,920 of 52,988,732 are: a
  model with 5 variables has few states, so its checks say little that the training did not see
  (section 4).
- **The tables are the hand-written ones, but for one seed.** The 96 chains have 168 learned tables,
  and 166 of them are the table that a person wrote for the model, weight for weight. The 2 others
  are the table of the block `sound` of the seed 103 at each size: the same lesson of the small
  sizes and the same seed, trained two times. In a replay of these trainings the table has the
  weight -2 where the hand-written one has -1, and it gives the same output in each state (section
  6). The model with the learned tables of a seed makes the guesses of the normal program, in the
  same order, on each of 1,000 formulas of the comparison at the full size, for each of the 12 seeds
  (sections 5 and 6).
- **One chain often needs more than one training.** At the full size the first training solves
  `values` for 5 of the 12 seeds. The module trains a chain again, with the same examples, up to 8
  times, and one seed needed the 8 (sections 4 and 6). After one more failed training, this chain is
  not solved for that seed. So the 96 of 96 are a count of these seeds with these numbers, and no
  promise for another seed. A count with 30 more seeds for this chain alone had no seed that failed:
  30 of 30 at each size, with up to 5 trainings for a seed at the full size (section 7). A check
  with the small numbers of the tests on the processor, 3,000 steps and 25,000 states, has no log
  here: `values` was solved for 15 of its 16 seeds, and one seed failed each of its 8 trainings.
  Each other chain is solved at the first training of each seed.
- **Few answers are enough for the causes.** With 20 formulas or more, each of 40 draws gives the
  two literals of each of the 50 variables. A training here has 2,000 formulas (section 3).

What this does not do:

- **The clauses are not learned.** The model reads a formula as tokens and holds it in its synapses.
  A hand-written attention gives each clause its count of alive literals, and each literal the
  number of the clauses that force it. No training of this repository learns this part.
- **The answers replace one part of the rule for three of the four chains.** For `values`, `writes`
  and `can_branch`, the answers give which two literals are one variable. The sums that make the
  targets from these pairs are written by hand, and they are the rule of the teacher, written again
  with the causes in the place of the variables. Only `conflict` learns from a mark that names no
  rule, and a person chose which states have the mark.
- **The layout is by hand.** Which blocks there are, what each reads, which neurons are inner, the
  sites of the shared weights, the two kinds of states and their shares, and the settings of each
  chain are chosen by a person, with knowledge of the rules (section 8).
- **The search does not get better.** The learned tables give the outputs of the hand-written ones,
  so the model guesses the first variable with no value, as before. A guess that learns from the
  cost of a search, as the Sudoku of this repository has, is a later step.

## The words

- A **formula** is a list of clauses. A **clause** is a list of literals. A **literal** is a
  variable or its opposite. An **answer** gives each variable a value, true or false, so that each
  clause has a true literal. Example: the formula `(x1 or not x2) and (x2 or x3)` has the answer x1
  true, x2 true, x3 false. A formula can have more than one answer, or none.
- The **model** is a model of the BDH family: neurons with whole numbers as weights, and synapses
  that a Hebbian rule writes. It reads a formula as a stream of tokens and then searches for an
  answer, each step inside the model. The **normal program** (`sat.dpll`) is the same search as
  plain code: the comparisons run both.
- A **state** is what the rule neurons read in one round of a search. A literal is **alive** if the
  search has not made it false. `tight` has a number for each clause: 1 if the clause has one alive
  literal, which the clause then **forces** to be true, and 2 if it has none, which is a
  **conflict**. `force` has, for each literal of a variable with no value, the number of the clauses
  that force it. `decide` marks the variable of a guess, and `undecide` the variable of a guess that
  the search takes back. A state is **sound** if no clause has a conflict.
- A **block** is a set of neurons with the neurons that they read. Its weights are a **table**: one
  whole number for each pair of a neuron and a neuron that it reads. A **chain** is a set of blocks
  that one training solves together. An **inner neuron** is a neuron of a chain for which no example
  has a target: the training must find what it has to say from the targets at the end of the chain.
- A **site** is a part of the model that has the same weights as each other part of its kind. With
  the variables as the sites, a training learns the weights of one variable, and each variable gets
  them.
- The **teacher** is the rule function of the normal search program (`trained.sat_roles`). For each
  state it says what each rule neuron must give. It knows which two literals are one variable and
  what the count of a clause means.
- A **cause** is a set of literals of which each answer has exactly one true literal. A cause is
  **open** in a state if each of its literals is alive.
- The **hand-written** weights are the weights that a person wrote for the model before any
  training. They are the reference here: a learned table is compared with the hand-written one.
- A chain is **solved** if a training gives whole numbers that give each target of each example. A
  **seed** sets the random numbers of a run: the formulas, the states and the batches. A
  **training** is one descent of a chain. If it does not solve the chain, the next training follows
  with the same examples.
- The **small** model has formulas with up to 5 variables and 8 clauses. The **full** model has up
  to 50 variables and 240 clauses.

## 1. The seven blocks

The table has the seven blocks of the SAT of the model that learn, in the order of a round. The
numbers of the neurons and of the weights that are not 0 are those of the two sizes.

| Block | Chain | Reads | A neuron says | Neurons, full | Weights, full | Neurons, small | Weights, small |
|---|---|---|---|---|---|---|---|
| `free` | `values` | `alive` | its variable has no value yet (inner) | 50 | 150 | 5 | 15 |
| `force` | `values` | `free` | the variable of its literal has no value | 100 | 100 | 10 | 10 |
| `pick` | `values` | `free` | its variable is the first one with no value | 50 | 1,275 | 5 | 15 |
| `empty` | `conflict` | `tight` | its clause has no alive literal (inner) | 240 | 480 | 8 | 16 |
| `sound` | `conflict` | `empty` | no clause has a conflict | 1 | 241 | 1 | 9 |
| `writes` | `writes` | `force`, `decide`, `undecide` | how many reasons make its literal false now | 200 | 400 | 20 | 40 |
| `can_branch` | `can_branch` | `pick` | there is a variable for a guess | 1 | 50 | 1 | 5 |

That is 642 neurons with 2,696 weights at the full size, and 50 neurons with 110 weights at the
small size. The hand-written attention reads `free` through `force`: it gives a literal the number
of the clauses that force it only if its variable has no value. The search reads `pick` for its next
guess, `sound` for a conflict, and `can_branch` to know if a guess is left. The neurons of `writes`
are two groups of the same form: one makes a literal false, and one writes it to the trail of the
search, so that a guess can be taken back.

The chains `values` and `conflict` have an inner block each. No example has a target for the neurons
of `free` or of `empty`: the training gets the targets of `force` and `pick`, or of `sound`, and
must find the inner neurons itself. The blocks `writes` and `can_branch` were in no chain before
this experiment: their learned weights came from a training of one block with the teacher
(`trained.py`). They are chains with no inner neuron here.

## 2. A lesson with no teacher

A **lesson** is the set of the examples of the chains of one seed (`inner._formula_lesson`). No part
of it calls the teacher: the tests replace the rule function of the teacher with a function that
fails, and the lesson is still made.

- **The formulas.** A formula is made up with an answer (`sat_answers.planted`). The answer is drawn
  first, a random value for each variable. Each clause is then drawn again until the answer has a
  true literal in it. So no program solves a formula. A formula has a random number of the variables
  of the model, and up to 6 clauses for each of them, but no more than the model has. Each second
  formula has clauses of 3 different variables, if it has 3 variables or more: about a half of the
  formulas at the full size, and 3 of 10 at the small size. Each other formula has clauses of 1 to 4
  literals. A lesson has 2,000 formulas.
- **The causes.** The answers are a table: a line for each answer, a column for each literal, and a
  mark where the literal is true. The search of `answers.causes_of` reads this table and returns the
  causes. It is the search that reads the answers of Sudoku, where it finds the cells, the rows, the
  columns and the boxes. It is told the form of a cause only: exactly one of its members is true in
  each answer. For the formulas it returns one cause for each variable, with the two literals of the
  variable. A clause is no cause as a rule: an answer has one true literal or more in a clause, and
  not exactly one. The search reads the answers and no formula, so it returns no clause. One clause
  has the literals of a cause: a clause with a variable and its opposite, which a made-up formula
  can have.
- **The targets from the causes.** For `values`, `writes` and `can_branch`, sums over the causes
  give the targets (`sat_answers.cause_roles`). A cause is open if each of its literals is alive.
  `force` gets, for a literal, that its cause is open. `pick` gets the first open cause, and
  `can_branch` that there is one. A neuron of `writes` gets the number of the clauses that force the
  other literal of its cause, and 1 more for a guess: a guess makes the second literal of its cause
  false, and a guess that is taken back the first one. A person wrote these sums. They are the rule
  of the teacher, with the causes of the answers in the place of the variables.
- **What an answer is.** The target of `conflict` is the mark that a state is sound, and no sum over
  causes gives it. It comes from states of two kinds that are made from a formula and its answer
  (`sat_answers.states`). In the first kind the answer is inside: each literal that is true in the
  answer is alive, and each other literal is alive at random. Such a state is sound: no clause can
  have a conflict, because the true literal of the answer is alive in it. In the second kind each
  variable has a value. Such a state is sound if the values are an answer of the formula, and only
  then: this is what an answer is. 70% of these states are near the answer, with 1 to 5 variables
  changed, and the others have random values. A changed variable is one of those up to the largest
  variable of the formula: it can be a variable that no clause has, and then it changes no clause.
  No run compared this share with another one.
- **The states.** A lesson has 300,000 states of these two kinds, a half each, 150 for each formula.
  `tight` and `force` of such a state come from the formula and from its alive literals, as the
  attention of the model gives them (`trained.sat_state`). `force` of a literal is the number of the
  clauses that force it, and it counts only while the cause of the literal is open. The causes of
  the answers say which literals share a cause. That a clause forces a literal of an open cause only
  is written by hand: it is the rule that the blocks `free` and `force` learn in the chain `values`,
  and the chain `writes` reads these counts as given. 30% of the states have a guess, and 30% a
  guess that is taken back, for random variables. A lesson has 600,000 more states with few causes
  (`inner.sat_few`), which need no formula: few variables with no value, few clauses with a
  conflict, and random numbers for the counts of the clauses. They are the states of this kind of
  the trainings with the teacher, with the targets of the causes here. The chain `conflict` has the
  300,000 states of the first two kinds only: no other state has its mark. Each other chain has the
  900,000 states.
- **The test.** A fifth as many other formulas, 400, give a fifth as many states in the same way,
  with the targets of the causes of the training. Before a training starts, the lesson checks that
  each answer of the formulas of the test has exactly one true literal of each cause. If one does
  not, or if the causes are not one for each variable, no training starts and the chain fails with
  the reason. After that, the test changes no weight.
- **The check with the teacher.** After a training, the teacher makes two sets of states of its own,
  with its targets. The first set has the states of searches of 2,000 formulas that it makes up,
  300,000 random states, and 600,000 states with few causes, drawn with another seed than those of
  the lesson. The second set has a fifth as many of each, with other seeds. The whole numbers of the
  training must be right in each state of both sets. This check changes no weight, and a chain is
  solved without it. It is there to show a rule that fits the lesson and is still not the rule of
  the search. The numbers of the examples of the teacher in this text are those of both sets
  together. Most are states that the teacher draws at random: a seed has 1,080,000 of them at each
  size, next to 80,264 to 82,217 states of searches at the full size, and 23,614 to 24,248 at the
  small size, for the 12 seeds of the sections 2 to 6.

On the states of the first two kinds, the mark of the lesson and the target `sound` of the teacher
are the same in each state: a test checks this. This is no surprise. With a value for each variable,
"no clause has a conflict" and "the values are an answer" say the same. A state of a search can be
of neither kind: some variables have a value, and the answer of the formula need not be inside. No
such state has a mark in the lesson. The states of the teacher are not made in the two ways of the
lesson: its random states have random counts of the clauses and no formula, and its searches give
the states that a search comes to. The check says if the learned neurons are right in each of them.
No run counted how many states of the searches are of neither kind.

## 3. How many answers the search needs

The search for the causes needs answers enough. With too few, a literal can be true in no answer,
and the search has no result. Or two literals of two variables are true in turns by chance, and the
search returns sets that are no causes. The lesson finds both cases before a training: the first is
an error of the search, and for the second an answer of the formulas of the test does not fit a set,
or the sets do not have the form of one cause for each variable. The script `causes.py` counts this
for 40 draws of each number of formulas. No training runs. The test of a lesson has a fifth as many
formulas, and one or more.

The full size, 50 variables (`logs/causes_full.log`):

| Formulas | The two literals of each variable | A literal in no answer | An answer of the test does not fit | Sets of another form |
|---|---|---|---|---|
| 5 | 0 of 40 | 37 | 3 | 0 |
| 10 | 0 of 40 | 5 | 35 | 0 |
| 15 | 38 of 40 | 0 | 2 | 0 |
| 20 | 40 of 40 | 0 | 0 | 0 |
| 30 | 40 of 40 | 0 | 0 | 0 |
| 50 | 40 of 40 | 0 | 0 | 0 |

The small size, 5 variables (`logs/causes_small.log`):

| Formulas | The two literals of each variable | A literal in no answer | An answer of the test does not fit | Sets of another form |
|---|---|---|---|---|
| 1 | 0 of 40 | 40 | 0 | 0 |
| 2 | 0 of 40 | 39 | 1 | 0 |
| 4 | 0 of 40 | 20 | 17 | 3 |
| 6 | 20 of 40 | 2 | 14 | 4 |
| 8 | 35 of 40 | 1 | 3 | 1 |
| 10 | 39 of 40 | 0 | 1 | 0 |
| 15 | 40 of 40 | 0 | 0 | 0 |
| 20 | 40 of 40 | 0 | 0 | 0 |

From 20 formulas at the full size and from 15 at the small size, each of the 40 draws gives the two
literals of each variable. No draw of a log passed the checks with other sets. The check that reads
the pairs of the rules (`known`) is for these counts only: no training reads it.

## 4. The trainings

`train.py` trains the four chains for a seed with `inner.train`, the module that trains the rules of
the model for three tasks, with the chains `inner.ANSWER_FORMULAS`. The fit is on a graphics card.
Each chain has the method "shared": a descent with fractions, in which each site has the same
weights, and then whole numbers in stages. A chain is solved if the whole numbers give each target
of each example of the lesson.

The full size, the seeds 0 to 5 (`logs/train_full.log`):

| Chain | Solved | Trainings of each seed | Examples of a seed | Wrong, of all |
|---|---|---|---|---|
| `values` | 6 of 6 | 1, 1, 2, 2, 3, 5 | 900,000 | 0 of 5,400,000 |
| `conflict` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 300,000 | 0 of 1,800,000 |
| `writes` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 900,000 | 0 of 5,400,000 |
| `can_branch` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 900,000 | 0 of 5,400,000 |

The small size, the seeds 0 to 5 (`logs/train_small.log`):

| Chain | Solved | Trainings of each seed | Examples of a seed | Wrong, of all |
|---|---|---|---|---|
| `values` | 6 of 6 | 1, 1, 3, 1, 1, 1 | 900,000 | 0 of 5,400,000 |
| `conflict` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 300,000 | 0 of 1,800,000 |
| `writes` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 900,000 | 0 of 5,400,000 |
| `can_branch` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 900,000 | 0 of 5,400,000 |

The checks of these trainings change no weight. An example of a check is **new to the chain** if no
example of the training of the chain has the same values of each neuron that the chain reads. The
module counts this for each example (`test_seen`, `teacher_seen` and `teacher_test_seen` of the logs
have the examples that are not new).

The checks at the full size, the six seeds together:

| Chain | Test examples | Wrong | New to the chain | Examples of the teacher | Wrong | New to the chain |
|---|---|---|---|---|---|---|
| `values` | 1,080,000 | 0 | 1,071,250 | 6,966,136 | 0 | 6,910,384 |
| `conflict` | 360,000 | 0 | 294,544 | 6,966,136 | 0 | 6,190,413 |
| `writes` | 1,080,000 | 0 | 561,940 | 6,966,136 | 0 | 4,221,962 |
| `can_branch` | 1,080,000 | 0 | 0 | 6,966,136 | 0 | 0 |

The checks at the small size, the six seeds together:

| Chain | Test examples | Wrong | New to the chain | Examples of the teacher | Wrong | New to the chain |
|---|---|---|---|---|---|---|
| `values` | 1,080,000 | 0 | 0 | 6,624,099 | 0 | 0 |
| `conflict` | 360,000 | 0 | 8,405 | 6,624,099 | 0 | 1,451,353 |
| `writes` | 1,080,000 | 0 | 241,218 | 6,624,099 | 0 | 2,163,499 |
| `can_branch` | 1,080,000 | 0 | 0 | 6,624,099 | 0 | 0 |

- At the full size the 32 trainings of the six seeds have 8 that did not solve their chain: `values`
  has 8 (the module stopped 8 at a check, with more than a tenth of the examples far from their
  targets). The next training of the seed followed each of them, with the same examples. The first
  training of a seed solves `values` for 2 of the 6 seeds, and each other chain for each seed.
- At the small size the 26 trainings of the six seeds have 2 that did not solve their chain:
  `values` has 2 (the module stopped 1 at a check, with more than a tenth of the examples far from
  their targets, and 1 gave right whole numbers whose inner neurons did not fit the places of the
  model). The next training of the seed followed each of them, with the same examples. The first
  training of a seed solves `values` for 5 of the 6 seeds, and each other chain for each seed.
- **What the checks say.** At the full size, 13,821,750 of the 13,933,228 examples of the teacher of
  `values` are new to the chain, over the twelve seeds of this text, and 12,382,029 of 13,933,228 of
  `conflict`, with no wrong example. An example is new if no example of the lesson gives the neurons
  that the chain reads the same values: this does not say of which kind its state is. For `conflict`
  the lesson has a mark on two kinds of states only, and the states of the teacher are made in other
  ways (section 2). So the check says that the neurons give the mark of the teacher outside the
  lesson too, for the counts of the clauses that the teacher draws and for those of its searches.
  The neuron of `can_branch` reads the 50 neurons of `pick`, of which one fires or none: it has 51
  different inputs in all, and no example of a check is new. At the small size 0 of the 13,247,183
  examples of the teacher of `values` are new, and 2,925,376 of 13,247,183 of `conflict`: a model
  with 5 variables has few states. The trainings of the small size show that the method works there,
  and their checks show little more.
- **The chain `values` with the teacher.** In the runs with the teacher of
  `experiments/shared_weights/README.md`, the chain `values` needed 1, 1 and 2 trainings for the
  seeds 0, 1 and 2 at the full size, and the module stopped the first training of the seed 2 in the
  same stage. So this stop is not new with the lesson from answers. No run compared the two lessons
  for more seeds.
- **The sites.** A variable is a site of `values` and of `writes`, and a clause is a site of
  `conflict`: the order of the neurons of the model gives the sites, and no search. `can_branch` is
  one neuron. So at the full size a training of `values` learns the weights of one variable, and
  each of the 50 variables gets them. A neuron of `pick` also reads the `free` neurons of the other
  variables: the first of them with no value is the guess.
- **The chain `conflict` trains with the sizes of the small model.** At the full size its training
  has a lesson of the small sizes, 5 variables and 8 clauses, which is made in the same way from
  2,000 formulas of that size (300,000 examples). The weights of a clause are then put at each of
  the 240 clauses of the model, and the 300,000 examples of the lesson of the full size check them:
  they are the examples of the table. This is the setting of this chain in the trainings with the
  teacher too, and `experiments/shared_weights/README.md` has the runs behind it.
- **The time.** At the full size the four chains of a seed take 89 to 219 seconds together on one
  graphics card. The time of a chain has each of its trainings, also one that did not solve it, and
  its checks. For `conflict` it also has the making of the lesson of the small sizes. The time that
  makes the lesson of the full size and the states of the teacher is in no line of a log.

## 5. The model with the learned tables

For each seed, the script puts the seven learned tables in the place of the hand-written weights of
their blocks (`inner.wire`). Each other weight of the model is hand-written. The model is the one
whose Sudoku has the net of the module (`inner.NET_FORM`): the chains of `inner.COST_CHAINS` are for
this model. The script then compares the model with the normal program on the first 200 formulas of
each set of the comparison of the repository (`sat.SETS`, `shared.compare_formulas`). No set fits
the small model: its set has 200 mixed formulas with 5 variables and up to 8 clauses. The column of
the variables has the number of the variables of a formula of the set. The program gets the
variables of the model, 50 at the full size, for each set: when a search comes to a variable that no
clause has, the model guesses a value for it, and so does this program. So the lines of the sets
with fewer variables do not compare the model with a program that has the variables of the formula
only.

The full size (`logs/train_full.log`), the same counts for the hand-written model and for the
model of each of the six seeds:

| Set | Variables | Formulas | The model stopped | Same answer | Same guesses, in order |
|---|---|---|---|---|---|
| 3 literals | 10 | 200 | 200 | 200 | 200 |
| 3 literals | 20 | 200 | 200 | 200 | 200 |
| 3 literals | 30 | 200 | 200 | 200 | 200 |
| 3 literals | 50 | 200 | 200 | 200 | 200 |
| mixed | 12 | 200 | 200 | 200 | 200 |

The small size (`logs/train_small.log`), the same counts for each model too:

| Set | Variables | Formulas | The model stopped | Same answer | Same guesses, in order |
|---|---|---|---|---|---|
| mixed | 5 | 200 | 200 | 200 | 200 |

The counts are the same because the models are the same. For these six seeds, each learned table is
the hand-written one. The script changes edges of the graph `gx` of the model only, which has the
weights from a neuron to a neuron, and it compares this whole graph: each of its edges in the model
of a seed is an edge of the hand-written model with the same weight (`hand_edges` of the logs). So
this comparison measures nothing new about the search. It shows that the path from a lesson with no
teacher to a model that runs is whole: the tables go into the model, and the model stops with the
answer and the guesses of the normal program.

## 6. Six seeds that no trial ran

The form of the lesson was chosen with trials: the two kinds of states, the shares, and the numbers
of the states. The trials ran the seeds 0 to 5. So these seeds are no fair measure of how often a
training solves a chain. The seeds 100 to 105 ran once, with the code as it was after the last
choice: no trial and no test had made their formulas when the code was fixed.

The full size, the seeds 100 to 105 (`logs/fresh_full.log`):

| Chain | Solved | Trainings of each seed | Examples of a seed | Wrong, of all |
|---|---|---|---|---|
| `values` | 6 of 6 | 2, 1, 1, 2, 1, 8 | 900,000 | 0 of 5,400,000 |
| `conflict` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 300,000 | 0 of 1,800,000 |
| `writes` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 900,000 | 0 of 5,400,000 |
| `can_branch` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 900,000 | 0 of 5,400,000 |

| Chain | Test examples | Wrong | New to the chain | Examples of the teacher | Wrong | New to the chain |
|---|---|---|---|---|---|---|
| `values` | 1,080,000 | 0 | 1,071,416 | 6,967,092 | 0 | 6,911,366 |
| `conflict` | 360,000 | 0 | 295,583 | 6,967,092 | 0 | 6,191,616 |
| `writes` | 1,080,000 | 0 | 564,157 | 6,967,092 | 0 | 4,222,053 |
| `can_branch` | 1,080,000 | 0 | 0 | 6,967,092 | 0 | 0 |

The small size, the seeds 100 to 105 (`logs/fresh_small.log`):

| Chain | Solved | Trainings of each seed | Examples of a seed | Wrong, of all |
|---|---|---|---|---|
| `values` | 6 of 6 | 1, 1, 1, 2, 1, 1 | 900,000 | 0 of 5,400,000 |
| `conflict` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 300,000 | 0 of 1,800,000 |
| `writes` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 900,000 | 0 of 5,400,000 |
| `can_branch` | 6 of 6 | 1, 1, 1, 1, 1, 1 | 900,000 | 0 of 5,400,000 |

| Chain | Test examples | Wrong | New to the chain | Examples of the teacher | Wrong | New to the chain |
|---|---|---|---|---|---|---|
| `values` | 1,080,000 | 0 | 0 | 6,623,084 | 0 | 0 |
| `conflict` | 360,000 | 0 | 9,028 | 6,623,084 | 0 | 1,474,023 |
| `writes` | 1,080,000 | 0 | 240,908 | 6,623,084 | 0 | 2,163,045 |
| `can_branch` | 1,080,000 | 0 | 0 | 6,623,084 | 0 | 0 |

- At the full size the 33 trainings of the six seeds have 9 that did not solve their chain: `values`
  has 9 (the module stopped 7 at a check, with more than a tenth of the examples far from their
  targets, and 2 gave right whole numbers whose inner neurons did not fit the places of the model).
  The next training of the seed followed each of them, with the same examples. The first training of
  a seed solves `values` for 3 of the 6 seeds, and each other chain for each seed. The seed 105
  needed 8 trainings of `values`, and 8 is the most that the module runs for a chain: after one more
  training that fails, this chain is not solved.
- At the small size the 25 trainings of the six seeds have 1 that did not solve their chain:
  `values` has 1 (1 gave right whole numbers whose inner neurons did not fit the places of the
  model). The next training of the seed followed each of them, with the same examples. The first
  training of a seed solves `values` for 5 of the 6 seeds, and each other chain for each seed.
- Each model makes the guesses of the normal program on each formula of its comparison: 1,000 at the
  full size and 200 at the small size. At the full size the four chains of a seed take 87 to 326
  seconds together.
- **One table is not the hand-written one.** For 5 of these 6 seeds each table is the hand-written
  one again, and the model has the edges of the hand-written model. For the seed 103 the first
  training solves the chain `conflict`, and its table of `sound` is another one, at both sizes
  (`hand` of the logs). The logs of these runs say that the table is another one, and how many of
  its weights are not 0: 9 and 241, as many as the hand-written table has. They do not have the
  weights. `tables.py` runs the trainings of this seed again and shows the weights
  (`logs/tables_small.log`, `logs/tables_full.log`): the same seed on the same kind of device, and
  nothing else ties the weights of the replay to the first runs. In the replay, the neuron of
  `sound` has the weight -2 from each of the 8 or 240 neurons of `empty`, where the hand-written
  table has -1. Its weight from the neuron that is always on is 1 in both tables. The table of
  `empty` is the hand-written one: such a neuron gives 1 if its clause has no alive literal, and 0
  if not. So with both tables the neuron of `sound` gives 1 if no neuron of `empty` gives 1, and 0
  if one or more do. The output is the same in each state, and the weights are not. The two sizes
  are not two findings. Each of them runs a training of its own, but with the same examples: the
  chain trains with a lesson of the sizes of the small model at both sizes, with the same seed, and
  the full model then gets the weights of a clause at each of its 240 clauses. The model of this
  seed has other edges than the hand-written model (`hand_edges` of the logs is false).
- So the training does not always end at the weights that a person wrote. It ends at whole numbers
  that give each target of each example, and for this block more than one table does.

## 7. Thirty more seeds for the chain `values`

`values` is the one chain that often needs more than one training, and one of the 12 seeds above
needed the 8 trainings that the module runs at most. Twelve seeds say little about how often a seed
fails. So `train.py` trained this chain alone (`chains=values`) for 30 seeds more at each size, the
seeds 200 to 229. No trial, no test and no other run had made the lessons of these seeds before.
After the count the script changed in one place, which no run of the logs meets: it refuses an
argument that is there twice. With `chains`, the script makes the lesson of each chain as before and
trains the chains of the argument only. Two replays checked this, and their output is not among the
logs. For the seed 103 at the small size, the run of `values` alone gave the line of
`logs/fresh_small.log` again but for its seconds. And with the script as it is now, the seed 200 at
the small size gave the line of `logs/values_small.log` again but for its seconds.

| Size | Seeds | Solved | By the first training | Trainings of the seeds | Most trainings of a seed | Trainings in all |
|---|---|---|---|---|---|---|
| full | 30 | 30 of 30 | 17 of 30 | 17 with 1 training, 7 with 2 trainings, 4 with 3 trainings, 1 with 4 trainings, 1 with 5 trainings | 5 | 52 |
| small | 30 | 30 of 30 | 20 of 30 | 20 with 1 training, 7 with 2 trainings, 2 with 3 trainings, 1 with 4 trainings | 4 | 44 |

- **No seed failed.** The chain was solved for each of the 30 seeds at each size
  (`logs/values_full.log`, `logs/values_small.log`), with the same checks as above: 0 wrong examples
  of its own, of its test and of the teacher, and whole numbers that are those of the hand-written
  tables.
- **How many trainings a seed needs.** At the full size the first training solved 17 of the 30
  seeds, and at the small size 20. The seed with the most trainings needed 5 at the full size and 4
  at the small size, of 8 at most.
- **How a training fails.** Of the 22 trainings at the full size that did not solve the chain, the
  module stopped 15 at a check, with more than a tenth of the examples far from their targets, and 7
  gave right whole numbers whose inner neurons did not fit the places of the model. At the small
  size these are 5 and 9 of 14. The next training of the seed followed each of them, with the same
  examples. A training that the module stops has no count of wrong examples: its whole numbers are
  not checked. Each training that was not stopped had 0 wrong examples.
- **What 30 of 30 says.** Two sums show the size of the count. They take each seed as a draw of its
  own with the same chance to fail, which is not shown (the next point). If this chance were one in
  ten, 30 seeds with no failure would come up about 1 time in 24. So the count speaks against a
  share of failing seeds of a tenth or more. It does not speak against a share of some percent: with
  a chance of one in 40, 30 seeds have no failure about every second time. Neither sum says how
  likely a share is, given the count.
- **The 30 seeds are not 30 draws that share nothing.** They are 30 numbers in a row, and the
  lessons of two seeds can start from the same random numbers. The states with few causes of a seed
  and the states of one formula of the seed 3 more have the same generator (`inner.sat_few`,
  `sat_answers.states`). And the formulas of the test of a seed are made with the seed 5 more, as
  the formulas of the training of that seed are (`inner.formula_causes`): their answers are the
  first answers of that training, and their clauses are other ones. The two sizes have the same 30
  seeds, so they are two counts and not 60 seeds of one. And the count is for these numbers of
  states and steps: the check with the small numbers of the tests had a seed that failed (the short
  result).
- **The seconds of these two logs say little.** Other runs shared the graphics card.

## 8. What this changes, and what is still by hand

The project asks for one training method that gives a model the rules of a task from examples, with
no step that a person designs for the task. Two limits stand in the way. This part says where each
stands for the formulas after this experiment.

**Limit 1: a teacher gives the targets.**

- **Moved: no state and no target of a training of the SAT of the model comes from the teacher.**
  With the chains of `inner.COST_CHAINS`, each of the seven blocks trains from formulas and their
  answers. The Sudoku of the same model has this since the run of `experiments/guess_inside`. The
  teacher stays as a check after a training.
- **For `conflict`, the rule is not given, and the choice of the states is.** Its lesson has a mark
  on two kinds of states, and the mark says what an answer is. The training finds that a clause with
  no alive literal is a conflict, and that one such clause is enough: 8 or 240 inner neurons with no
  target, and one neuron that reads them. It is then right in the states of searches too, which have
  no mark in the lesson. Which states get a mark is a choice with knowledge of the rule. A state
  with some values and no answer inside has no mark: the search of the model sees no conflict there
  while each clause has an alive literal, and a mark "not sound" for it would teach another rule.
- **For `values`, `writes` and `can_branch`, a part of the rule is still given.** The answers give
  which two literals are one variable. The sums that make the targets are by hand: that a variable
  has no value while both of its literals are alive, that the guess is for the first such variable
  and makes its first literal true, that a clause forces a literal only while its variable has no
  value, and that a forced literal makes the other literal of its cause false. These three chains
  learn weights for a rule that a person wrote down as targets. The teacher is gone, and the
  knowledge of the rule is not.
- **The clauses are outside.** The search for the causes cannot find a clause, and no training
  learns to read one. The attention that counts the alive literals of a clause is hand-written.
- **The maze had the teacher then.** Its chain was the last chain of the model with the net that
  had the teacher. A later experiment, `experiments/maze_ways`, trains it from mazes and their ways
  out.

**Limit 2: people choose the layout.**

- **Not moved.** The blocks, the groups that each block reads, which neurons are inner, and the
  number of the places for them are those of the hand-written model.
- The sites are chosen by hand: the variables, the clauses, or one site. The order of the neurons of
  the model gives them. For the Sudoku of the model the causes of the answers give the sites of one
  chain: here they do not. A later experiment, `experiments/sites_from_data`, takes the variables
  from the causes of the answers.
- The lesson is designed with knowledge of the task: the two kinds of states of `conflict`, the
  share of the states near an answer, the numbers of the changed variables, the states with few
  causes, and the numbers of the formulas and of the states.
- The settings of `values` and `conflict` are those that earlier runs with the teacher found: the
  smaller sizes for the training of `conflict` and its option `fold`, the weights of `pick` across
  the variables, the cost and the steps. None of them was changed for this experiment, and none was
  searched again with no teacher.
- The settings of `writes` and `can_branch` are new choices of this experiment. With the teacher,
  each of the two is a block that trains alone, with 3,000 steps and a cost of 0.0001 for the size
  of a weight (`trained.learn`). As chains they have the numbers of a chain with no setting of its
  own: 10,000 steps, a cost of 0.001, the stages of the method with shared weights, and up to 8
  trainings. A variable is a site of `writes`. No run compared these choices with others.
- The form of a cause is told to the search: a set of which each answer has exactly one member.

**What a next step can be.**

- **A guess that learns.** The model guesses the first variable with no value. A plain search can
  measure what a first guess costs, and a descent can fit a score to it, as the Sudoku of the model
  has it. The block `pick` reads only which variables have no value, so it can hold a fixed order
  and no more: a guess that reads the clauses needs new neurons.
- **The maze with no teacher.** It has no answers of the form that the search for the causes reads,
  so it needs another source for its targets.
- **The layout from the data.** Limit 2 is open for each task.

## 9. How to run

Each command runs in the dev container, in this folder. `run.sh` writes the output of a script to a
log of `logs/`, with the command as its first line. `runs.sh` has the runs of the ten logs in their
order: about 68 minutes for the first six with one graphics card and 16 threads, some minutes more
for the next two, and about an hour for the two of the count of section 7.

```bash
./run.sh causes_full causes.py size=full counts=5,10,15,20,30,50 draws=40
./run.sh train_full train.py size=full seeds=0,1,2,3,4,5 device=cuda compare=200 threads=16
```

The docstring of each script has its arguments and the meaning of each key of a line. `tables.py`
shows the weights of each learned table that is not the hand-written one. The tests of
`tests/test_formula_answers.py` run `train.py` and `causes.py` with small numbers on the processor,
and `tables.py` with made-up trainings. One of them checks the numbers of this text against the
logs.

The eight logs of the sections 1 to 6 are those of the first runs, with the code as it was before a
review. The two logs of section 7 are later: section 7 says what changed after them. The review
changed the code in five places. A run of a model in the comparison has a limit of rounds
(`shared.ROUNDS`). A lesson with an odd number of states for a formula has both kinds of states. The
test of a lesson with a state of a formula has such a state too. The states get the pairs of the
literals of `force` from the causes of the answers. And the scripts refuse a lesson with no state of
a formula. None of these changes a line of the runs of the logs. A replay with the code after the
review gave each line again, but for its seconds: the six seeds of `train_small`, the seeds 0 and 1
of `train_full`, and `tables_small`. The seeds 100 to 105 did not run again with `train.py`, but for
the chain `values` of the seed 103 at the small size (section 7).
