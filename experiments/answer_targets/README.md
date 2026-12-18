# Tries: the rules of Sudoku from puzzles and answers, with no teacher

These scripts are tries. `tests/test_answer_targets.py` tests their functions and reads their
logs. The package has taken a part of them. The functions for the puzzles, the search for the
causes and the roles that the causes give are in `bdh_sudoku.backtracking.answers`, and the
script `answers.py` of this folder takes them from there. With them, `inner.py` trains the
two rule chains of Sudoku with no example of the teacher: a chain can have puzzles and their
answers as its source (`Chain.source`), and the script of the module has the option
`--answers` ([part 6](#6-the-module-with-puzzles-and-answers-as-the-source)). The targets
that come straight from the answer of a puzzle stay tries, with one small change in the
package: a training of `inner.learn` can have soft examples (`inner.SOFT`, see
[Targets of the answer of a puzzle](#1-targets-of-the-answer-of-a-puzzle)). Part 7 is a
measurement and no training: a plain search with other rules of the guess
([part 7](#7-the-guess-what-the-answers-say-and-what-the-cost-of-a-search-says)). In the last
part the third chain of Sudoku, `guess`, has this source too: a count of the cost of a
search gives its target one thing, and the package has this count
([part 8](#8-the-chain-guess-with-no-teacher-the-order-of-its-cells-from-the-cost-of-a-search)).

## The question

The rule neurons of the model get their weights from gradient descent (`inner.py`, the
method "shared"). That training has two limits:

1. **A teacher gives the targets.** The teacher is the rule function of a normal search
   program (`trained.sudoku_roles`). It says what a rule neuron must give in a state of a
   search, and it knows the rows, the columns and the boxes of a Sudoku. The original model
   of the project learns from puzzles and their answers only.
2. **People choose the layout.** The neurons that learn together, the neurons that share
   their weights, the examples and the settings are chosen by hand, with knowledge of the
   rules. The chain `conflict` of Sudoku also asks the teacher about 380,000 states before
   its training at 81 cells, to find the neurons that share weights.

The tries here ask six things. The first three and the last two are about the first limit,
and the fourth is about the second:

- Can the targets of the chain `conflict` of Sudoku come from puzzles and their answers, with
  no teacher?
- Can the neurons that share weights come from the answers, with no question to the teacher?
- Can the other rule chain of Sudoku, `writes`, learn in the same way?
- Which hand-made choices does the training of the chain `conflict` need?
- Can puzzles and their answers give the guess of the search, the target of the third chain
  of Sudoku?
- Can this chain learn with a target that no teacher gives?

## Words

- A **state** of a search says which digits are still candidates of each cell. A
  **candidate** is one digit in one cell. The small model has 16 cells and 64 candidates.
  The model of the comparison has 81 cells and 729 candidates.
- The chain **`conflict`** has one neuron with a target, `sound`: it must be 1 in a state
  with no conflict, and 0 in a state with a conflict. Its inner neurons (`empty_cell` and
  `no_place`) have no targets. For the teacher, a conflict is a cell with no candidate, or a
  row, a column or a box with no place for a digit.
- A **cause** of a conflict is a set of candidates: if each of them is 0, the state has a
  conflict. The causes of the teacher are the candidates of a cell, and the candidates of
  one digit in a row, in a column or in a box: 64 causes with 16 cells, and 324 with 81.
- A **site** is a set of neurons that does the work of one place. In a training, each site
  has the same weights. The chain of the module has the causes as its sites.
- A training is **solved** if its whole numbers are right in each normal example of its own
  examples, and fit the places of the model. A solved training gives **the rule of the
  teacher** if its whole numbers are also right in each example of the teacher: the states
  and the targets that `inner.train` makes for this chain. Right means the exact output:
  `sound` is 1 in a state with no conflict, and 0 else. A training with targets from
  answers does not get these examples. The tables count this for the solved trainings only.
- **The normal search program** is the program of the teacher. In some runs it also gives
  states: the states of its searches of the puzzles. It makes them with its rules of
  Sudoku, so such a run is not free of the rules. The text says for each run if it has
  these states.
- An **alarm** is a conflict of a result in a state that has none.

## The results in short

1. **The answers of puzzles give the causes of a conflict.** A search reads a list of
   answers and nothing else. It returns the sets of candidates of which each answer has
   exactly one. In each run with 150 to 2,000 answers of 81 cells (4 numbers of answers, 3
   seeds each), these were the 324 causes of the teacher: the 81 cells, and each digit in
   each row, column and box. The search is not told what a row or a box is. It is told the
   form of a cause
   ([part 2](#2-the-causes-of-a-conflict-from-answers-alone)).
2. **With these causes, the chain `conflict` learns the rule of the teacher with no target
   of the teacher.** The causes are the neurons that share weights, and they give the
   targets. 18 of 18 trainings in the small model and 12 of 12 at 81 cells are right in
   each example of the teacher. In these runs the normal search program still gives a part
   of the states: those of its searches of the puzzles. In the runs with no state of a
   search it gives nothing to a training, and the counts are the same: 18 of 18 and 12 of
   12. The module asks the teacher about 380,000 states for these sites at 81 cells, and
   these trainings ask nothing. A model with the tables of each of the 24 trainings at 81
   cells ran 1,000 puzzles of `data/train.csv`: each run ended with a correct grid, with
   the answer of the hand-written model, and with its numbers of guesses, of guesses taken
   back and of rounds of the search
   ([part 3](#3-trainings-with-the-causes-of-the-answers)).
3. **Targets that come straight from the answer of each puzzle work less well.** A state
   that still has the answer has no conflict, and a wrong end has one. These runs have
   states of searches, and soft examples with the weight 0.1. With the causes as the
   sites, 18 of 18 trainings in the small model gave the rule of the teacher. At 81 cells,
   19 of 24 did, and 11 of 12 with the weight 0.3. With a digit as a site, 17 of 18
   trainings in the small model were solved with a weaker rule: no alarm in the checks,
   and fewer conflicts than the teacher. In 15 of the 17, the inner neurons read rows and
   columns only
   ([part 1](#1-targets-of-the-answer-of-a-puzzle)).
4. **The second rule chain, `writes`, learns with no state and no target of the teacher.**
   Its states are random, with no state of a search. Its targets are numbers that a
   hand-written rule makes from the causes: the answers give which candidates share a
   cause, and the rule is that of the teacher. For each of 3 seeds in the small model and
   3 at 81 cells, the first training is right in each example of the teacher. A model at
   81 cells with both learned rule chains, each trained with no state of a search, ran
   1,000 puzzles with the answers and the counts of the hand-written model
   ([part 4](#4-the-chain-writes-with-the-causes-of-the-answers)).
5. **The way of the search comes from the teacher in the parts 1 to 6.** The third chain,
   `guess`, picks the cell and the digit of a guess. Its target has no row, no column and no
   box, and no answer says which cell a guess is for. The result 8 is a measurement of
   other rules of the guess in a plain search, and the result 9 is a training of the chain
   with no teacher.
6. **The counts of `conflict` fall without some choices of the layout, and not without
   its numbers.** A run has 18 trainings in the small model with the examples of the
   teacher, and the chain of the module solved 18 of 18. With no shared weights of the
   causes, 2 of 18 trainings solved the chain. With no limit of the weights to `sound`, 10
   of 18 did. With the four numbers of the method in the place of those of the chain (the
   rate, the cost, the steps, and no new weights for idle neurons), 18 of 18 did. With one
   kind of states less in the examples, 18 of 18 did too. Four of the runs have a copy at
   81 cells, with 12 trainings in a run: the chain of the module solved 12 of 12, with no
   limit of the weights to `sound` 5 of 12 did, with no limit of the weights for the
   candidates 8 of 12, and with the four numbers of the method 12 of 12
   ([part 5](#5-the-layout-one-hand-made-choice-less)).
7. **The module now trains the chains of Sudoku this way.** A chain of `inner.py` can have
   puzzles and their answers as the source of its examples. The teacher is then a check
   after the training, and it does not choose the result. With the states of the module, the
   first training solved each of the two rule chains for each of 6 seeds in the small model
   and for each of 3 seeds at 81 cells, with no wrong example of the teacher. The third
   chain, `guess`, has this source too: the result 9 is about it. In the run of the module
   at 81 cells, the two rule chains have the weights of its run with the teacher: the tables
   of `conflict` are the same number for number, and the 2,187 inner neurons of `writes`
   have the same weights in other places. Not each state of a check is new to a chain: the
   states with few candidates of the teacher are those of the chain, and in the small model
   about 3 of 10 states of the test of a chain have the candidates of a state of its
   training
   ([part 6](#6-the-module-with-puzzles-and-answers-as-the-source)).
8. **In a plain search, a guess from the digit of the answer makes the search longer, and a
   guess from the cost of a search makes it shorter.** This is a measurement with a plain
   search. No neuron learns here, so it does not say that a chain can learn such a rule. The
   search has the rules that the causes give, and it ran 6,000 puzzles of 81 cells with each
   of 12 rules of the guess. For the chain `guess` as it is, the answers say "a cell with
   few candidates", which the rule of the teacher has. In a state in which each digit of the
   answer is still a candidate, a candidate of a cell with n candidates is the digit of the
   answer in exactly 1 of n cases, and it must be so. A rule that reads more, the numbers of
   the candidates of the four causes of a candidate, can guess the candidate that is most
   often the digit of the answer. In such states it is right in 60% of its guesses, and the
   rule of the teacher in 49%. The searches of this rule still take back 46% more guesses
   than those of the teacher. A search can count the cost of a first guess itself. A rule
   from a table of these costs takes back 48% fewer guesses than the rule of the teacher.
   The rule of the teacher is in this table: it makes the states and the other guesses of
   the counting searches, and a cost is compared with the cost of its guess. With random
   guesses in its place, the rule from the table takes back 47% fewer. The rule of the
   teacher with the cells in a random order takes back 23% fewer. The chain `guess` of the
   model cannot make the rules from a table: it reads the candidates of one cell
   ([part 7](#7-the-guess-what-the-answers-say-and-what-the-cost-of-a-search-says)).
9. **At 81 cells the chain `guess` learns its rule with no target of the teacher, and the
   rule is that of the teacher again.** A plain search with the causes as its rules and with
   random guesses counts what a first guess costs in two classes of cells: a cell with 2
   candidates, and a cell with more. At 81 cells a guess costs less in a cell with 2
   candidates, in each count of 3 seeds. The targets of the chain are the guesses of this
   order. It is the order of the search program, and no part of the training reads the rule
   of that program. The chain was solved for each of 3 seeds, by its fifth, ninth and
   seventh training, and each result is right in each example of the teacher. That is 3 of
   21 trainings. With the teacher, 7 of 12 trainings solved the chain, and no run tests why
   fewer do here. The whole model with the three learned chains of Sudoku ran the 191,600
   puzzles of the sample of the comparison, and a model with the chain of each of the two
   other seeds ran 1,000 puzzles: each run ended as the run of the hand-written model. The
   search does not get shorter, since the rule is the same. The cost chooses between two
   orders only: the two classes, the order of the cells in a class and the smallest digit
   are chosen by hand. At 16 cells the count is that of puzzles with few clues, and it gives
   the other order. None of 36 trainings solved the chain with it. With the order of the
   search program by hand, each of 6 seeds was solved, in 12 trainings. In a count of whole
   numbers up to 12, two counters of the form of the training have the kinds of cells of one
   of the two orders only. The training of the teacher has random states that are made by
   hand for the choice of a guess. The lesson here has none: a control with them solved the
   chain by the seventh and the fourth training of 2 seeds, against the ninth and the
   seventh without them
   ([part 8](#8-the-chain-guess-with-no-teacher-the-order-of-its-cells-from-the-cost-of-a-search)).

## 1. Targets of the answer of a puzzle

`answers.py` makes targets with no rule of Sudoku. It needs a puzzle that has one answer, and
the answer.

- A state **fits** the answer if the digit of the answer is a candidate in each cell. Then
  the state has no conflict: the target of `sound` is 1.
- A state is **inside** the puzzle if each of its candidates is a candidate of the puzzle: a
  cell with a clue has its clue only. A state inside the puzzle that does not fit the answer
  is **dead**: a grid that fits it would be a second answer of the puzzle. The target of
  `sound` is 0.
- Each other state has no target, and it is no example.

A dead state does not always show that it is dead. A cell has the candidates 3 and 7, and the
answer is 7. The state with 3 alone in this cell is dead, and each cell still has a
candidate. The neuron `sound` reads the inner neurons of one round: it cannot find each dead
state. So the dead states are of two kinds:

- An **end** is a state in which no cell has two or more candidates: the search can make
  no guess there. A dead end always shows that it is dead. It has a cell with no
  candidate, or it is a full grid that is not the answer: such a grid has a digit twice in
  a row, a column or a box, because the puzzle has one answer. A dead end is a normal
  example.
- Each other dead state is a **soft** example. Its squared error counts with a weight below
  1 in the loss (`soft`), and no check of the training counts it as a mistake
  (`inner.SOFT`: a key of the targets with a factor for each example).

The states are random states made from the answers (`answers.random_states`), and the states
of the searches of the normal program for these puzzles (`answers.search_states`). The
program gives states there, and no target. It runs with its rules of Sudoku, so the runs of
this part are not free of the rules: [part 3](#3-trainings-with-the-causes-of-the-answers)
has runs with no state of a search. For 16 cells the puzzles are made up, and each has one
answer (`answers.unique_puzzles`). For 81 cells they are puzzles of the first half of
`data/train.csv`. No script reads `data/test.csv`.

**The puzzles of the check.** A result is also checked with states of other puzzles
(`fresh` in a line of a log). For 81 cells they are puzzles of the second half of
`data/train.csv`. For 16 cells they are made up with another seed. Three things make this
check weaker than a check with new puzzles and new draws:

- For the seeds 0, 1 and 2, none of the 400 puzzles of the check is one of the 2,000
  puzzles that `answers.py` gives to a training. A run with the targets of the teacher
  (`small_teacher`, and the runs of part 5) trains with the puzzles of the module, which
  are others: for the seed 0, one of the 400 puzzles of the check is among them.
- At 16 cells the answers are not new: the answers of the 2,000 puzzles of a seed are 96
  different grids, and each answer of a puzzle of the check is one of them.
- The states of the check are no draws of their own in a run with the targets of the
  answer or of the causes. `rate.py` makes the random states of the check with the seed
  of the random states of such a training, for the other puzzles, and it picks the states
  of a long search with the seed of the training too. So a state of the check can be a
  state of the training. A run with the targets of the teacher has the states of the
  module, which are made with other seeds.

**The examples of the small model.** For each seed, 2,000 puzzles give about 307,000 states.
For the seed 0: 107,124 states fit the answer, 121,991 are dead ends, and 78,009 are other
dead states. The teacher is a check of these targets, for each seed: it has no conflict in
a state that fits the answer, and a conflict in each dead end. In 70,883 of the 78,009 other
dead states (91%) the teacher has a conflict too. So with 16 cells most dead states show
that they are dead.

**Trainings with a digit as a site.** The setting is the try of
`experiments/shared_weights` in which a digit of a cell is a site (`chain.sites=digits
chain.plain=empty_cell chain.cost=1e-4 chain.steps=30000 rate=0.003 again=1000 inhibit=True
per_weight=True`). With the targets of the teacher, 14 of 18 trainings solved the chain
there. Each run here has 18 trainings in the small model: 6 for each of 3 seeds.

| Targets | Solved | Of these, the rule of the teacher | Where the others stopped | Log |
|---|---|---|---|---|
| the teacher | 14 of 18 | 14 | 2 in the stage of `empty_cell`, 2 in the stage of `no_place` | `small_teacher` |
| the answer, soft examples with the weight 0.1 | 17 of 18 | 0 | 1 in the stage of `no_place` | `small_soft0.1` |
| the answer, soft examples with the weight 1 | 0 of 18 | 0 | 11 in the search, 1 in the stage of `no_place`, 6 in the stage of `sound` | `small_soft1` |
| the answer, no soft example | 0 of 18 | 0 | 18 in the stage of `no_place` | `small_soft0` |

The first line is the run of the other folder again, with this script: the same 14 of 18.

With the weight 0.1, a solved training has a rule with no alarm in the checks, and it
finds fewer conflicts than the rule of the teacher:

- No solved training gave an alarm: not in an example of the teacher, and not in a state
  of a puzzle of the check that fits its answer.
- Each of the 17 has a conflict in each dead end of the puzzles of the check.
- Each of the 17 misses 20,175 to 23,722 conflicts of the teacher, in about 315,500
  examples of the teacher.
- In the dead states of the puzzles of the check that are no ends, a training has a
  conflict in 93.0% to 96.2% as many states as the teacher has. The log has the two counts
  apart: it does not say in how many states both have a conflict.
- Each of the 17 has 32 inner neurons in use. `look.py` names the candidates that an inner
  neuron reads with a weight that is not 0, and the kind of cause that they are. It does
  not read the thresholds. In 15 trainings, 16 neurons read the candidates of a digit in
  a row, and 16 those of a digit in a column: no neuron reads a cell, and none reads a
  box. One training has 16 neurons for rows, 12 for columns and 4 with another set of
  candidates. One has 12 for rows, 16 for columns and 4 for boxes. The script counts the
  neurons of a kind: it does not check that 16 neurons read 16 different rows.

No solved training misses a dead end of its examples or of the check. In 15 of them the
inner neurons read rows and columns only: for these dead ends, that was enough. In these
runs, the soft examples with the weight 0.1 gave no neuron for a cell, and neurons for
boxes in one training. With the weight 1, and with no soft example, no training gave whole
numbers that are right. No run says why.

## 2. The causes of a conflict from answers alone

The chain of the module finds its sites, the causes, by asking the teacher
(`inner._cause_sites`): 81,936 to 82,740 states in the small model, and 377,438 to 380,650
at 81 cells (`experiments/shared_weights/README.md`). `answers.causes` finds them with no
teacher. It reads a list of answers and nothing else: no puzzle, no row, no column, no box.

**The idea.** Each answer has exactly one digit in a cell, and exactly one place for a digit
in a row, in a column and in a box. So each answer has exactly one candidate of each cause of
the teacher. The search turns this around: a cause is a set of candidates of which each
answer has exactly one. If each candidate of such a set is 0 in a state, no answer of the
list fits the state.

**The search.** It is a search for each exact cover of the answers:

1. Take an answer with no chosen candidate. A cause has exactly one of the candidates of
   this answer, so try each of them in turn. The search takes the answer with the fewest
   candidates that are still free.
2. A chosen candidate takes away each answer that has it. It also takes away each candidate
   that is in one answer with it: a cause does not have two candidates of one answer.
3. When no answer is left, the chosen candidates are a cause. When an answer has no free
   candidate, the search goes back.

Each set comes once: the order of the answers gives the order of its candidates.

**Too few answers.** With few answers, a set can have one candidate in each of them by
chance, and the search returns more sets than the puzzle has causes. A check with other
answers shows it: an answer that the search did not get must have exactly one candidate of
each set (`answers.misfits`). If a candidate is in no answer, the search stops and says that
it needs more answers.

`causes.py` runs the search with some numbers of answers, for 3 seeds. `known` says that the
result is the list of the causes of the teacher (`answers.known_causes`, which has the rows,
the columns and the boxes for this check only). The check with other answers uses the
answers of 400 puzzles of the check. Two puzzles can have the same answer, so `fresh_same`
counts how many of the 400 are answers of the search too. At 81 cells none is, in each of
the 18 runs. At 16 cells the made-up answers are 96 different grids: with 10 answers the
search got 38 to 61 of the 400, and with 2,000 answers each of them.

| Size | Answers | Seeds with the causes of the teacher | The other seeds |
|---|---|---|---|
| 16 cells | 10 | 0 of 3 | a candidate in no answer |
| 16 cells | 20 | 0 of 3 | 85 sets, 402 sets, a candidate in no answer |
| 16 cells | 30 | 2 of 3 | 65 sets |
| 16 cells | 50, 100, 200 and 2,000 | 3 of 3 |  |
| 81 cells | 50 | 0 of 3 | a candidate in no answer |
| 81 cells | 100 | 2 of 3 | a candidate in no answer |
| 81 cells | 150, 200, 500 and 2,000 | 3 of 3 |  |

- With each tested number of answers from 150 at 81 cells, and from 50 at 16 cells, each of
  the 3 seeds gave the 64 or the 324 causes of the teacher, and no other set. These are 3
  samples for each number, and no proof for each sample: 150 answers with the same digit
  in the first cell leave candidates in no answer.
- Each result with other sets fails the check with other answers: 2,323, 76,359 and 168
  pairs of a set and an answer do not fit. Each result with the causes of the teacher
  passes it.
- With 2,000 answers, 320 pairs of candidates are in no answer together at 16 cells, and
  10,206 at 81 cells. These are the pairs of candidates that share a cause.
- The made-up answers of 16 cells are few: the 2,000 answers of a seed are 96 different
  grids. The 2,000 answers of 81 cells are 2,000 different grids of `data/train.csv`.

The lines come from `logs/causes_small.log` and `logs/causes_full.log`.

**What the search is told.** It is not told the rows, the columns and the boxes. It is told
the form of the rule: a conflict is a set of candidates that are all 0, and each answer has
exactly one candidate of such a set. A person chose this form. The search does not find a
rule of another form, such as a sum: for a puzzle with such a rule it returns the sets of
its own form only, the cells for example.

**Other rules.** `other_rules.py` runs the search with the answers of puzzles of 4 by 4 cells
that have other rules. Each grid has each digit once in each row and in each column, and
once in each region of a list. The answers are all such grids (`logs/other_rules.log`).

| Regions of the puzzle | Answers | Sets of the search | Their kinds |
|---|---|---|---|
| none | 576 | 48 | 16 cells, 16 rows, 16 columns |
| the 4 boxes of Sudoku | 288 | 64 | 16 cells, 16 rows, 16 columns, 16 regions |
| 4 regions of another shape | 96 | 228 | 16 cells, 16 rows, 16 columns, 16 regions, 164 others |
| the 4 boxes and the 2 diagonals | 48 | 112 | 16 cells, 16 rows, 16 columns, 24 regions, 40 others |

- With no box in the rules, the search returns no box. With regions of another shape, it
  returns these regions.
- A puzzle with few answers has other sets too. Each answer has exactly one candidate of
  such a set: the set follows from the rules, and a person would not write it as a rule.
- The search returns each set of its form. A set that holds in each Sudoku of 81 cells
  holds in the 2,000 answers of a seed too. So the 324 causes are all sets of this form of
  the Sudoku of 81 cells.

## 3. Trainings with the causes of the answers

The chain is the chain of the module (`inner.SHARED_CHAINS`), with its settings: the causes
are the sites, and the two inner blocks learn as one block. Two things change:

- **The sites** are the causes of `answers.causes`, from the answers of the 2,000 puzzles of
  the seed (`sites_from=answers`). The search with the teacher does not run.
- **The targets** come from the answers too, in one of two ways. With `labels=causes`, the
  target of `sound` is 0 if a cause of the answers is 0 in the state, and 1 else: no state
  needs a puzzle, and no example is soft. The states with one cause alone join the
  examples, as in the module (5 for a cause in the small model, and 10 at 81 cells). With
  `labels=answers`, the targets are those of [part 1](#1-targets-of-the-answer-of-a-puzzle),
  with soft examples of the weight 0.1.

The teacher gives no target to a training, and the search for the sites asks it nothing.
In a run with states of searches, the normal search program gives these states: it runs
the searches of the puzzles with its rules of Sudoku. In a run with no state of a search,
it gives nothing to a training. After a training, the teacher is the check: `inner.train`
makes its own examples of the teacher for the chain (about 315,500 in the small model, and
965,874 for the seed 0 at 81 cells), and the result must be right in each of them.

**The small model.** 18 trainings in a run: 6 for each of 3 seeds.

| Targets | States of searches | Solved | Of these, the rule of the teacher | Where the others stopped | Log |
|---|---|---|---|---|---|
| the causes of the answers | yes | 18 of 18 | 18 |  | `small_causes` |
| the causes of the answers | no | 18 of 18 | 18 |  | `small_causes_no_searches` |
| the answer of the puzzle, soft examples with the weight 0.1 | yes | 18 of 18 | 18 |  | `small_answers_cause_sites` |

In the run with no states of searches, the normal search program gives nothing: a training
reads puzzles and their answers only. Each of the 54 trainings has 64 inner neurons in use.
The first and the third run kept their tables. In each of these 36 trainings, `look.py`
counts 16 neurons that read a cell, 16 a row, 16 a column and 16 a box. Each cause has the
same weights in these runs, so that is one neuron for each cause.

With a digit as a site, the targets of the answer of the puzzle gave neurons for the rows
and the columns in 15 of 17 solved trainings (part 1). With a cause as a site, the same
targets gave the rule of the teacher in each of the 18 trainings. A reason that fits, and
that no run tests: each cause has the same weights, so what the neurons of the rows learn
holds for the boxes and the cells too. The two settings differ in more than the sites: here
the two inner blocks learn as one block, an inner neuron reads the candidates of its cause
only, and the limits of the weights are others.

**Other weights of the soft examples.** The same run as the third line, with another weight
of the soft examples (`soft`):

| Weight | Solved | Of these, the rule of the teacher | Where the others stopped | Log |
|---|---|---|---|---|
| 0: no soft example | 0 of 18 | 0 | 18 in the stage of `empty_cell+no_place` | `small_answers_cause_sites_soft0` |
| 0.03 | 18 of 18 | 18 |  | `small_answers_cause_sites_soft0.03` |
| 0.1 | 18 of 18 | 18 |  | `small_answers_cause_sites` |
| 0.3 | 18 of 18 | 18 |  | `small_answers_cause_sites_soft0.3` |
| 1 | 0 of 18 | 0 | 6 in the search, 4 in the stage of `sound`, 8 with wrong examples | `small_answers_cause_sites_soft1` |

- With each of the three tested weights from 0.03 to 0.3, each of the 18 trainings gave the
  rule of the teacher.
- The two ends of the table are other tests, and not only another number. With no soft
  example, the examples are the states that fit the answer and the dead ends: the other
  dead states are not there. No training gave whole numbers for the inner neurons.
- With the weight 1, each dead state is a normal example, and a mistake in it counts. The
  rule of the teacher is not right in a dead state in which no cause is 0, so a training
  with this rule is not solved by the count of this text. The 8 trainings that ran to the
  end have 7,126 wrong examples for the seed 0, and 7,060 and 7,048 for the others: the
  number of the dead states of the seed in which the teacher has no conflict. Each of the
  8 is right in each example of the teacher. The log does not say which examples are
  wrong. The column of the table counts solved trainings, so it has 0 for this run. The
  10 others stopped before.

**81 cells.** 12 trainings in a run: 4 for each of 3 seeds. The answers are those of 2,000
puzzles of the first half of `data/train.csv` for each seed.

| Targets | States of searches | Solved | Of these, the rule of the teacher | Where the others stopped | Log |
|---|---|---|---|---|---|
| the causes of the answers | yes | 12 of 12 | 12 |  | `full_causes` |
| the causes of the answers | no | 12 of 12 | 12 |  | `full_causes_no_searches` |
| the answer of the puzzle, soft examples with the weight 0.1 | yes | 9 of 12 | 9 | 1 in the search, 2 in the stage of `empty_cell+no_place` | `full_answers_cause_sites` |
| the same with the seeds 3, 4 and 5 | yes | 10 of 12 | 10 | 2 in the search | `full_answers_cause_sites_more` |
| the same with the weight 0.03 (`soft=0.03`) | yes | 1 of 12 | 1 | 11 in the stage of `empty_cell+no_place` | `full_answers_cause_sites_soft0.03` |
| the same with the weight 0.3 (`soft=0.3`) | yes | 11 of 12 | 11 | 1 in the search | `full_answers_cause_sites_soft0.3` |

- Each of the 55 solved trainings has 324 inner neurons in use, and it is right in each of
  the 964,758 to 966,509 examples of the teacher of its seed.
- The first three runs kept their tables. In each of these 33 trainings, `look.py` counts
  81 neurons that read a cell, 81 a row, 81 a column and 81 a box: one neuron for each
  cause, as each cause has the same weights. The other three runs kept no table.
- The search for the causes asks the teacher nothing. The search of the module asks it
  about 377,438 to 380,650 states for these sites.
- A solved training took 72 to 147 seconds on the graphics card, with the checks: 78 to
  124 seconds in the first two runs, which had the card alone.
- With the targets of the answer of the puzzle and the weight 0.1, 19 of the 24 trainings
  of 6 seeds are solved, and each of the 19 has the rule of the teacher.
- In these runs, the count changes with the weight of the soft examples at 81 cells, and
  not in the small model. With 0.3, 11 of 12 trainings are solved. With 0.03, 1 of 12 is:
  the 11 others gave no whole numbers for the inner neurons, as the trainings with no soft
  example in the small model. In the small model with the causes as the sites, each of
  the three weights gave 18 of 18. No run has a weight between 0.3 and 1, and each run
  has 3 seeds.
- Fewer dead states show that they are dead at 81 cells: the teacher has a conflict in
  81,740 of the 153,728 dead states of the seed 0 that are no ends (53%, and 91% with 16
  cells). So a soft example pulls `sound` to 0 more often in a state in which no cause is
  0. No run says that this is why trainings stopped.

**Runs of the model.** `model_run.py` puts the tables of a solved training into the model
for three tasks, in the place of the hand-written weights of the three blocks of the chain,
and runs 1,000 puzzles of the second half of `data/train.csv`. No training gets these
puzzles. For each of the 33 solved trainings of the first three lines of the table, each
of the 1,000 runs stopped with a correct grid, with the answer of the hand-written model
for Sudoku alone, and with its number of guesses and of guesses taken back. The rounds are
the same after the reading of the puzzle: the model for three tasks starts its search 84
rounds later than the model for Sudoku alone (`shared.reading_rounds`), and the script
compares the rounds with these 84 added. It compares these numbers, and not each guess of
a run. A run has 58.15 guesses and takes back 55.38 of them on average: the search needs
the chain in these puzzles. The lines come from `logs/run_full_causes_no_searches.log`,
`logs/run_full_causes.log` and `logs/run_full_answers_cause_sites.log`. The solved
trainings of the last three lines of the table kept no table, and have no run of the
model. No run of the model has the tables of the small model for `conflict` alone: in the
1,000 made-up puzzles of 16 cells of `model_run.py` the search takes back no guess
(`logs/run_small_rules.log`), so such a run says little of the chain.

## 4. The chain `writes` with the causes of the answers

The chain `conflict` is one of three chains of Sudoku. The second rule chain is `writes`: it
removes candidates. The teacher gives its targets too: the number of the causes that remove
a candidate (`causes` of `trained.sudoku_roles`). Its inner neurons are the hidden singles:
a candidate that is the last place of its digit in a row, a column or a box. A training
also reads the given neurons `naked`: a candidate that is the last one of its cell.

**The roles from the causes.** `answers.cause_roles` computes these numbers from the causes
of the answers. It knows which causes are cells: the number of a candidate says its cell.
It does not know which of the other causes is a row.

- A candidate is **single** in a cause if it is alive and no other candidate of the cause
  is. `naked` is single in the cause of the cell. The sum of the three `hidden` groups is
  the number of the other causes in which the candidate is single.
- The target of a candidate is a sum over the other candidates. For each one that shares
  a cause of no cell with it: the number of the causes in which that one is single. For
  each other candidate of its cell: the number of the causes of no cell in which that one
  is single, and 1 more if it is a clue, and 1 more if it is the guess.

The answers give the causes: which candidates share one. The sums are written by hand. They
are the rule of the teacher (`trained.sudoku_roles`), with the causes of the answers in the
place of the rows, the columns and the boxes. A cell counts in another way than the other
causes there, and so it does here. So the targets of `writes` need no row, no column and no
box from a person, and they do need the rule for a single, a clue and a guess.

`causes.py` with `roles=1` compares these roles with the roles of the teacher in the states
of a training of the module: states of searches with clues and guesses, random states, and
states with few candidates.

| Size | States of a seed | States in which a role differs |
|---|---|---|
| 16 cells | 26,438 to 26,504 | 0 for `sound`, `naked`, the sum of `hidden`, and `causes` |
| 81 cells | 31,251 to 31,572 | 0 for each of the four |

So in these states, what the teacher knows of the rows, the columns and the boxes is in the
causes of the answers.

**Trainings.** `writes.py` trains the chain `writes` of the module, with its sites (a digit
of a cell). The teacher gives no state and no target, and the normal search program gives
no state:

- The causes come from the answers of the 2,000 puzzles of a seed.
- The states are random (`answers.write_states`): states made from the puzzles and their
  answers, with random clues and guesses, and states with few random candidates
  (`inner.sudoku_few`). No state comes from a search.
- The targets and the outputs of `naked` come from the causes, with the hand-written sums.

`inner.train` runs up to 4 trainings for a seed, until one is right in each example of its
own. Then it checks the result with the examples of the teacher that it makes for the
chain, and with other examples of the teacher (the test examples).

| Size | Seed | Trainings | Wrong examples of the teacher | Wrong test examples | Inner neurons in use |
|---|---|---|---|---|---|
| 16 cells | 0 | 1 | 0 of 315,483 | 0 of 63,059 | 192 |
| 16 cells | 1 | 1 | 0 of 315,601 | 0 of 63,081 | 192 |
| 16 cells | 2 | 1 | 0 of 315,469 | 0 of 63,109 | 192 |
| 81 cells | 0 | 1 | 0 of 965,874 | 0 of 192,566 | 2,187 |
| 81 cells | 1 | 1 | 0 of 964,758 | 0 of 193,101 | 2,187 |
| 81 cells | 2 | 1 | 0 of 965,122 | 0 of 193,355 | 2,187 |

For each of the 6 seeds, the first training solved the chain: it is right in each example of
its own, in each example of the teacher, and in each test example.

- **The small model.** A training has 300,000 examples of its own, and took 37 to 41
  seconds on the graphics card.
- **81 cells.** A training has 900,000 examples of its own, and took 26 to 29 minutes,
  alone on the graphics card.
- A training has 192 inner neurons in use in the small model and 2,187 at 81 cells: 3 for
  each candidate, the number of the places of the model for them. No script looks at what
  these neurons read.

**Runs of the model with both chains.** `writes.py` puts the tables of `conflict` of one
training of the same seed into its file (`join`): the first training of the run with the
targets of the causes (`small_causes`, `full_causes`). `model_run.py` then runs the model
with the learned tables of both rule chains, 5 blocks, on 1,000 puzzles. For each of the 3
files of each size, each of the 1,000 runs stopped with a correct grid, with the answer of
the hand-written model, and with its number of guesses, of guesses taken back and of
rounds after the reading of the puzzle, as in part 3: 84 rounds at 81 cells and 19 at 16
cells (`logs/run_small_rules.log`, `logs/run_full_rules.log`).

The teacher gives nothing to a training of `writes`, and it still chooses which tables are
kept: `inner.train` returns the tables of a training only if they are right in each example
of the teacher, and `writes.py` saves a file only then. For each of the 6 seeds the first
training passed, so no table was left out.

- At 16 cells the puzzles are made up. A run has 2.08 guesses on average and takes back
  none: these runs test `writes`, and they say little of `conflict`.
- At 81 cells the puzzles are those of part 3: 58.15 guesses a run on average, and 55.38
  taken back.
- The tables of `conflict` of these files come from trainings with states of searches.
  `logs/run_full_rules_no_searches.log` has the model at 81 cells with the tables of
  `conflict` of the run with no state of a search (`full_causes_no_searches`). No training
  of the two rule chains of this model got a target of the teacher or a state of a search.
  The counts are the same: 1,000 of 1,000 runs for each of the 3 files.

**The teacher that is left.** The third chain of Sudoku is `guess`. It has one block with a
target, `branch`: the smallest candidate of the cell that the search picks. This cell is
the first cell with 2 candidates, or the first open cell if there is none. The teacher
computes the target from the candidates of each cell, with no row, no column and no box
(`trained.sudoku_roles`). The counts and the picks before it are inner blocks, with no
target. The target is the way of the search, and not a rule of Sudoku: for a puzzle with
one answer, another order of the guesses gives the same answer. No training here takes this
target from answers. [Part 7](#7-the-guess-what-the-answers-say-and-what-the-cost-of-a-search-says)
measures, with a plain search, what the answers and the cost of a search say about a guess.

## 5. The layout: one hand-made choice less

The chain `conflict` of the module has hand-made choices (`inner.SHARED_CHAINS`):

- **The sites.** The causes are the sites: each cause has the same weights, and an inner
  neuron reads the candidates of its own cause only. The search with the teacher finds
  them.
- **Two limits of the weights.** After each step, a weight from an inner neuron to `sound`
  is set to the range from -1 to 1 (`excite` with `inhibit`), and a weight of an inner
  neuron for a candidate to 0 or below (`below`). With `below`, such a weight also starts
  at 0 or below: at the first step, and when an idle neuron gets new weights. A run
  without `below` has neither the limit nor this start.
- **Four numbers.** The rate 0.003, the cost 0.0001, 30,000 steps, and new weights for the
  idle inner neurons each 1,000 steps (`again`). The method has the rate 0.01, the cost
  0.001, 10,000 steps and no new weights.
- **Three kinds of states.** The states of searches, random states, and states with few
  candidates.

`layout.sh` takes one choice away in each run, and counts the trainings that still solve the
chain. A run has 18 trainings in the small model: 6 for each of 3 seeds. The states and the
targets are those of the teacher (`labels=teacher`). The runs of `layout.sh` in the table
are on the processor, with 4 threads. The script has one more run, with 6 trainings on the
graphics card (`layout_no_below_card`, see below the table). In three cases a run changes
more than its one choice:

- **The states with one cause alone.** The search of the module for the sites adds 320
  states with one cause alone to the examples. In the runs with other sites (the lines 2
  to 4 of the table) this search does not run, and the examples do not have these states.
- **The limit of the weights to `sound`.** The option `excite` keeps these weights from 0
  to 1, and `inhibit` makes the range -1 to 1. `excite` does three more things
  (`inner.learn`): the inner neurons get their size from the limit and not from their
  outputs, the weights to `sound` become whole numbers before those of the inner neurons
  and not after them, and inner neurons that do one work in parts become one
  (`_join_parts`: their input weights have the same direction, and their output weights
  too). The run with no limit has neither option, so it has none of the three: its count
  is for all of them together, and not for the limit alone. Neurons that are near the same
  whole numbers still become one in this run (`_join_near`). The run with `inhibit=False`
  alone keeps the weights from 0 to 1. An inner neuron of this chain can only fall with a
  candidate (`below`), so `sound` could then only fall with a candidate too, and the rule
  needs the opposite: no training can give it. This run is in the table as a check, and
  not as a choice less.
- **The kinds of states.** In the last three lines, the examples of the gradient descent
  lack one kind of states. The search for the sites ran before, with each kind.

| Change | Solved | Of these, the rule of the teacher | Where the others stopped | Log |
|---|---|---|---|---|
| None: the chain of the module | 18 of 18 | 18 |  | `layout_base` |
| The sites come from the answers, with no question to the teacher (`sites_from=answers`) | 18 of 18 | 18 |  | `layout_sites_answers` |
| A digit of a cell is a site, with the setting of part 1 (`chain.sites=digits`), on the graphics card | 14 of 18 | 14 | 2 in the stage of `empty_cell`, 2 in the stage of `no_place` | `small_teacher` |
| One site: no two neurons have the same weights (`chain.sites=one`) | 2 of 18 | 2 | 6 in the search, 4 in the stage of `empty_cell+no_place`, 5 in the stage of `sound`, 1 with wrong examples | `layout_no_sites` |
| No limit of the weights to `sound` (`inhibit=False`, `excite=False`) | 10 of 18 | 10 | 8 in the stage of `sound` | `layout_no_limit` |
| The weights to `sound` from 0 to 1, and not from -1 to 1 (`inhibit=False`) | 0 of 18 | 0 | 18 in the search | `layout_no_inhibit` |
| No limit of the weights for the candidates (`below=False`) | 13 of 18 | 13 | 3 in the search, 1 in the stage of `sound`, 1 with too many neurons | `layout_no_below` |
| The rate of the method (`rate=0.01`) | 18 of 18 | 18 |  | `layout_rate` |
| The cost of the method (`chain.cost=0.001`) | 18 of 18 | 18 |  | `layout_cost` |
| The steps of the method (`chain.steps=10000`) | 18 of 18 | 18 |  | `layout_steps` |
| No new weights for the idle neurons (`again=0`) | 18 of 18 | 18 |  | `layout_no_again` |
| These four numbers of the method at a time (`rate=0.01`, `chain.cost=0.001`, `chain.steps=10000`, `again=0`) | 18 of 18 | 18 |  | `layout_plain` |
| No states with few candidates (`teacher_few=0`) | 18 of 18 | 18 |  | `layout_no_few` |
| No random states (`teacher_random=0`) | 18 of 18 | 18 |  | `layout_no_random` |
| No states of searches (`teacher_searches=0`) | 18 of 18 | 18 |  | `layout_no_searches` |

What the counts say, for these 3 seeds in the small model:

- **The sites.** With the causes as the sites, 18 of 18 trainings solved the chain, also
  with the sites of the answers and no question to the teacher. With one site, 2 of 18
  did. With a digit of a cell as a site, 14 of 18 did, in a setting that many tries of
  `experiments/shared_weights` found for these sites. These runs also change what an
  inner neuron can read: with the causes as the sites, it reads the candidates of its
  own cause only.
- **The limit of the weights to `sound`.** With no limit and neither option, 10 of 18
  trainings solved the chain: the 8 others stopped in the stage of `sound`. This run also
  lacks the other things that `excite` does. With the weights from 0 to 1, each of the 18
  trainings stopped in the search for whole numbers, as expected.
- **The limit of the weights for the candidates.** Without it, 13 of 18 trainings solved
  the chain. The earlier run of `experiments/shared_weights` without the limit
  (`logs/rate_conflict_causes_small_not_below.log` there, 5 of 6) has the examples and
  the seeds of the first 2 trainings of each seed of this run, on the graphics card. The
  run `layout_no_below_card` has these 6 trainings on the graphics card again, and each
  has the result of the earlier run. On the processor, in the run of the table, 2 of the
  6 trainings with these seeds solved the chain. These are other trainings: a training
  makes its random numbers on its device (`inner.learn`), and a seed gives other numbers
  on the processor than on the graphics card. So the first weights and the order of the
  examples differ. The processor also has 4 threads. No run tells these differences
  apart, and 2 and 5 of 6 can come from the random numbers alone.
- **The four numbers.** With the rate, the cost and the steps of the method and no new
  weights for the idle neurons, one at a time and all four at a time, 18 of 18 trainings
  solved the chain.
- **The kinds of states.** Without the states of searches, without the random states, or
  without the states with few candidates in the examples, 18 of 18 trainings solved the
  chain. The run `small_causes_no_searches` of part 3 has no state of a search at all, in
  the search for the sites too, and it has 18 of 18.

**At 81 cells.** `layout_full.sh` repeats four of the runs at 81 cells. A run has 12
trainings: 4 for each of 3 seeds. The states and the targets are those of the teacher, and
the search with the teacher finds the sites, as in the module. The runs are on the graphics
card. The examples are those of the module for this size, and their mix is not that of the
small model: the states of the searches of 2,000 puzzles at both sizes, 300,000 random
states and 600,000 states with few candidates at 81 cells, and 200,000 and 100,000 in the
small model.

| Change | Solved | Of these, the rule of the teacher | Where the others stopped | Log |
|---|---|---|---|---|
| None: the chain of the module | 12 of 12 | 12 |  | `full_layout_base` |
| No limit of the weights to `sound` (`inhibit=False`, `excite=False`) | 5 of 12 | 5 | 7 in the stage of `sound` | `full_layout_no_limit` |
| No limit of the weights for the candidates (`below=False`) | 8 of 12 | 8 | 1 in the search, 1 in the stage of `empty_cell+no_place`, 2 in the stage of `sound` | `full_layout_no_below` |
| These four numbers of the method at a time (`rate=0.01`, `chain.cost=0.001`, `chain.steps=10000`, `again=0`) | 12 of 12 | 12 |  | `full_layout_plain` |

What the counts say, for these 3 seeds at 81 cells:

- **The chain of the module.** 12 of 12 trainings solved the chain. The earlier run of
  `experiments/shared_weights` (`logs/rate_conflict_causes_full.log` there, 12 of 12) is
  no second measurement. It has the same examples and the same random numbers at the
  start: these are the same 12 trainings.
- **The limit of the weights to `sound`.** With no limit and neither option, 5 of 12
  trainings solved the chain. The 7 others stopped in the stage of `sound`, as the 8 of
  the small model did. This run also lacks the other things that `excite` does.
- **The limit of the weights for the candidates.** Without it, 8 of 12 trainings solved
  the chain. The earlier run of `experiments/shared_weights` without it
  (`logs/rate_conflict_causes_full_not_below.log` there, 4 of 6) has the first 2 trainings
  of each seed of this run, with the same results. So the run here adds 6 trainings to
  that run, and 4 of these 6 solved the chain.
- **The four numbers.** With the rate, the cost and the steps of the method and no new
  weights for the idle neurons, 12 of 12 trainings solved the chain.
- **Not at 81 cells.** No run of this part has other sites at 81 cells, one number of the
  method alone, one kind of states less, or the check with `inhibit=False` alone.

Each solved training of the two tables has the rule of the teacher. The measurement has
one chain, 3 seeds, and one choice less at a time, apart from the four numbers. A
difference such as 13 and 18 of 18, or 8 and 12 of 12, can come from the seeds. The two
tables are no comparison of the two sizes alone: the runs of `layout.sh` in the first table
are on the processor and the runs of the second table on the graphics card, and the mix of
the examples differs. The counts say nothing of two other choices less at a time.

## 6. The module with puzzles and answers as the source

The package has taken the search for the causes of part 2 and the targets of the causes of
parts 3 and 4. A chain of `inner.py` says where its examples come from (`Chain.source`): the
teacher, or puzzles and their answers. With the source "answers", `inner.train` makes the
examples of the chain itself (`inner.answer_states`), and the causes of the answers are the
sites of `conflict` (`inner._answer_sites`). The two rule chains of Sudoku have this source
in `inner.ANSWER_CHAINS`, and the script of the module trains this set of chains with the
option `--answers`. The third chain of Sudoku, `guess`, has this source too: part 8 has its
targets, its states and its runs, and this part is about the two rule chains.

Five things differ from the tries of the parts above:

- **No script puts its examples in the place of those of the module.** `rate.py` replaces
  the examples and the sites of its chain while `inner.train` runs, and `writes.py` replaces
  the examples. Here `inner.train` makes them from the puzzles, and `module.py` only calls
  it.
- **The teacher is a check, and it does not choose.** A chain is solved if its whole numbers
  are right in each of its own examples, which the answers gave, and fit the places of the
  model. After that, `inner.train` counts the examples of the teacher that the result gets
  wrong, and it keeps the tables whatever this count is. In `writes.py`, the tables were
  kept only if the count was 0.
- **Both chains have the same states.** They are random states made from the puzzles and
  their answers, with random clues and a random guess, and random states with few candidates
  (`inner.sudoku_few`): 200,000 and 100,000 in the small model, and 300,000 and 600,000 at
  81 cells. The module has these numbers for the states of a chain of the teacher too. No
  state comes from a search. The runs of `conflict` of part 3 had no states with few
  candidates, so the counts of this chain are a new measurement here. The chain `conflict`
  also trains with the states of one cause alone, as in part 3: 320 states at 16 cells and
  3,240 at 81, with targets of the causes.
- **The test of a chain is drawn again.** It has a fifth as many states of each kind, drawn
  with other seeds than the states of the training. In the tries above, the states of the
  check had the seeds of the states of the training. Not each state of a test is new to the
  chain: the counts are below. The random states of the test are made from 400 puzzles of
  their own. At 81 cells, the puzzles of a training are of the first half of
  `data/train.csv` and those of its test are of the second half, so no puzzle is in both. At
  16 cells they are made with another seed: for the 6 seeds of the table, 3 of the 2,400
  puzzles of a test are puzzles of its training too, and each answer of a test is among the
  96 grids of its training (part 1). The states with few candidates need no puzzle: they are
  random candidates.
- **A chain has no training if the causes fail a check with other answers.** Each answer of
  the puzzles of the test must have exactly one candidate of each cause. If one does not,
  the answers were too few, and `inner.train` gives the chain no training. This check reads
  answers only. In the runs of part 2, a result of the search had such a misfit exactly if
  its sets were not the causes of the teacher.

`module.py` trains both chains for a seed, with one training for a chain. A seed has its own
puzzles, its own states and its own first weights.

| Model | Chain | Seeds | Solved by the first training | With no wrong example of the teacher |
| --- | --- | --- | --- | --- |
| 16 cells | `writes` | 6 | 6 | 6 |
| 16 cells | `conflict` | 6 | 6 | 6 |
| 81 cells | `writes` | 3 | 3 | 3 |
| 81 cells | `conflict` | 3 | 3 | 3 |

Logs: `module_small.log` and `module_full.log`. The log of 81 cells has the seeds 1 and 2.
The seed 0 at this size is the run of the module with `--answers`, and the table counts it
from the facts of that run (`results/inner/answers_training.json`): `module.py` with this
seed would do the same two trainings again.

In each of these 18 trainings, the search found the causes of the teacher, 64 at 16
cells and 324 at 81, and each answer of the puzzles of the test had exactly one candidate of
each cause. A training has 300,000 examples of its own at 16 cells and 900,000 at 81, and
its test has a fifth as many. The examples of the teacher are those that `inner.train`
makes for a chain of the teacher with the same numbers: states of the searches of 2,000
made-up puzzles, random states and states with few candidates. They are 315,469
to 315,854 examples at 16 cells and 964,758 to 965,874 at 81
cells. The test of the teacher has 63,059 to 63,230 examples at 16
cells and 192,566 to 193,355 at 81. No training got one of them wrong.

**States of a check that the training had.** The states of a check are drawn again, with
other seeds or by other functions. That does not make each of them a new state: a state
with few candidates comes again often, and so does a state of 16 cells. A state that the
training had is no new test of a chain. `repeats.py` counts them, in two ways. A state has
the candidates of a state of the training: the chain `conflict` reads the candidates only.
Or it has its clues and its guess too: the chain `writes` reads the three.

| Model | States of a check | Number | With the candidates of a state of the training | With its clues and its guess too |
| --- | --- | --- | --- | --- |
| 16 cells | The test of a chain: states made from other puzzles | 40,000 | 11,225 to 11,456 | 6,761 to 7,079 |
| 16 cells | The test of a chain: states with few candidates | 20,000 | 6,823 to 7,011 | 4,915 to 5,119 |
| 16 cells | The teacher: its states with few candidates | 100,000 | 100,000 | 100,000 |
| 16 cells | The teacher: its other states | 215,469 to 215,854 | 7,606 to 7,710 | 3,680 to 3,766 |
| 16 cells | The test of the teacher: its other states | 43,059 to 43,230 | 1,524 to 1,594 | 726 to 801 |
| 81 cells | The test of a chain: states made from other puzzles | 60,000 | 10 to 11 | 5 to 9 |
| 81 cells | The test of a chain: states with few candidates | 120,000 | 13,984 to 14,283 | 9,880 to 10,128 |
| 81 cells | The teacher: its states with few candidates | 600,000 | 600,000 | 600,000 |
| 81 cells | The teacher: its other states | 364,758 to 365,874 | 1,979 to 2,010 | 40 to 52 |
| 81 cells | The test of the teacher: its other states | 72,566 to 73,355 | 388 to 399 | 5 to 14 |

Logs: `repeats_small.log`, with the 6 seeds of the table above, and `repeats_full.log`, with
the seeds 0, 1 and 2. A cell of the table has the smallest and the largest count of the
seeds. The seed 0 at 81 cells has the states of the run of the module.

- **At 81 cells, nearly each state made from other puzzles is new.** In the run of the
  module, 11 of the 60,000 have the candidates of a state of the training, and 5 have its
  clues and its guess too.
- **The states with few candidates are not all new.** 14,283 of the 120,000 of the test of
  that run have the candidates of a state of the training, and 10,128 have its clues and its
  guess too. A state with no candidate, or with one or two, comes again often.
- **The states with few candidates of the teacher are those of the chain, state for state.**
  The two have the same seeds: 100,000 of the examples of the teacher at 16 cells and
  600,000 at 81 are states of the training, and the 20,000 and 120,000 of its test are those
  of the test of the chain. Only their targets are made in another way: by the rule function
  of the teacher, and from the causes.
- **Most other states of the teacher are new.** They come from its searches and from its own
  random draws. In the run of the module, 1,979 of these 365,874 states have the candidates
  of a state of the training, and 1,898 of those have each candidate alive: a search starts
  with this state, and some random states of the training have each candidate alive too. 40
  of the 365,874 have its clues and its guess too. So the teacher checks the chain
  `conflict` in about 364,000 states that its training did not have, and the chain `writes`
  in nearly each of the 365,874.
- **At 16 cells a test says less.** 18,084 to 18,327 of the 60,000 states of the test of a
  chain have the candidates of a state of its training: about 3 of 10. 11,676 to 12,146 have
  its clues and its guess too: about 2 of 10.

**The run of the module.** The script of the module with the options `--answers` and
`--train` trains the six chains of the model of the comparison, each with the method
"shared": the three chains of Sudoku with the source "answers", and the three other chains
with the teacher. Without `--train`, the script trains only the chains that the saved files
of `results/inner/` do not have: with the files of the repository it trains none, and it
runs the comparison with the saved weights. In the saved run each chain was solved: the
chain `guess` by its fifth training (part 8), the chain of the maze by its second, and each
other chain by its first. The model with these weights then ran the sample of the comparison
of the module: 5% of the puzzles of `data/train.csv`, and 5% of each set of mazes and of
formulas. It solved each of the 191,600 puzzles, and each run ended as the run of the
hand-written model for Sudoku alone. In the 2,000 puzzles whose guesses the comparison
reads, each guess was the guess of the program. The runs of the model of parts 3 and 4 had
1,000 puzzles. The 100 mazes of 31 by 31 of the sample have a second model, for which the
chain of the maze trains again, also solved by its second training: the first model runs the
other 11,000 mazes.

**The weights of the two rule chains are those that the teacher gives.** The run of the
module with `--shared` trains the same six chains with the same seeds, and with the teacher
as the source of each chain. 19 of the 23 tables of weights of the two runs are the same,
number for number. 13 of them are the tables of the three chains of the teacher, which are
the same trainings again. 3 are the tables of `conflict`, and 3 are tables of `guess`:
`counters`, `kinds` and `branch`. The 4 tables that differ are the 2 of `writes` and the 2
pick tables of `guess`. Each of the 2,187 inner neurons of `writes` has the weights of an
inner neuron of the run with `--shared`: 45 are in the same place, and the others are in
another place. The table that reads these neurons reads each of them in its new place, and
it has no other difference. So from puzzles and their answers, the two rule chains learn the
rule that the teacher teaches, weight for weight.

**The chain `guess` has other weights in two tables.** `pick_pair` has its weights in the
places of the run with `--shared`, and 1,029 of its 3,240 weights below 0 are -2 where that
run has -1. `pick_open` has 81 such weights, and it has no weight in 604 places where that
run has -1. Both tables are right in each example of the chain and of the teacher (part 8).
So the model is not the model of the run with `--shared`: it has 270,129 weights between its
neurons, and that model has 270,733. The comparison is a test of this model. Each of its
counts is the count of that run.

**Puzzles of the training in the sample.** The sample of the comparison is drawn from the
whole file. 96 of the 2,000 puzzles of the training are among its 191,600 puzzles, and 3 of
them are among the 2,000 whose guesses are compared. No puzzle of `data/test.csv` is read.

## 7. The guess: what the answers say, and what the cost of a search says

In the parts above, the third chain of Sudoku, `guess`, has the target of the teacher: the
first cell with 2 candidates, or the first open cell if there is none, and its smallest digit
([part 4](#4-the-chain-writes-with-the-causes-of-the-answers)). This part asks if puzzles
and their answers can give a guess with no teacher. It is a measurement: it trains no
neuron, and it does not run the model. `guess.py` runs a plain search with other rules of
the guess, and it counts the guesses that the search takes back. So a result here is the
count of a rule in a plain program. It does not say that a chain of the model can learn the
rule.

**The search.** It has the two rules of the model, from the causes that the search of part 2
finds in the answers of the puzzles of the training. A candidate that is the last of a cause
takes away each candidate that shares a cause with it, and a cause with no candidate is a
conflict. With no conflict and nothing to take away, the search makes a guess. At a conflict
it takes its last guess back. With the rule of the teacher it makes the guesses of the
normal search program: a test compares the two, guess by guess. A seed has 2,000 puzzles of
the first half of `data/train.csv` for the training, and 2,000 puzzles of the second half
for the check. The log has 3 seeds: the counts of a rule below are those of the 6,000
puzzles of the check. Two seeds have 2 puzzles of the check in common, so 5,994 of them are
different puzzles. Each search of each rule ended with the answer.

**Words.** A state **fits the answer** if each digit of the answer is a candidate in it. A
guess is **right** if its state fits the answer and it is the digit of the answer: the
search of a puzzle with one answer does not take such a guess back, and a puzzle of the file
has one answer. After a wrong guess that the search has not taken back, the state does not
fit the answer: no guess leads to the answer there, and the search must find a conflict.
With the rule of the teacher, the searches of the puzzles of the training made 33,603 of
their 348,610 guesses in a state that fits the answer: about 1 of 10. The **features** of a
candidate are the numbers of the candidates of its four causes: that of its cell, then those
of its digit in its row, its column and its box, in rising order. The search does not know
which cause is a row. So (2, 2, 3, 5) is a candidate of a cell with 2 candidates whose digit
has 2 places in one of the three other causes, 3 in another and 5 in the third.

### The first try: a rule from the digit of the answer

**For the chain as it is, the answers say only how many candidates a cell has.** The inner
neurons of `guess` read the number of the candidates of a cell. In a state that fits the
answer, a candidate of a cell with n candidates is the digit of the answer in exactly 1 of n
cases: such a cell has one candidate that is the digit of the answer. This must be so, and
the counts of the script only check it: 78,319 of 156,638 with 2 candidates, 190,719 of
572,157 with 3 and 165,904 of 663,616 with 4 (the seed 0, the states that fit the answer in
which the search makes a guess). In a state that does not fit the answer it is not so, and
the script does not count there. The block `branch` reads the digits of the cell too, and it
takes the smallest candidate. This is a measurement: the smallest candidate is the digit of
the answer as often as another one, in 39,195 of the 78,319 cells with 2 candidates of the
seed 0 (50.0 to 50.2% by seed), and in 33.3 to 33.5% of the cells with 3. So for this chain
the answers say "a cell with few candidates", which the rule of the teacher has. They do not
say which candidate of the cell, by its place among the candidates of the cell. The script
does not count the shares for each digit.

**With more to read, a rule is right more often, and its search is longer.** The table
`answers` has the share of the right candidates for each list of features that 20 or more
candidates have: 381 to 387 rows. Among the rows with 200 or more candidates, the largest
shares are near 0.6. One of them is the row (2, 2, 2, 2): 0.60 to 0.61, with 19,509 to
20,800 candidates. The rule `answers` guesses the candidate with the largest share of the
table. In the states that fit the answer it is right in 60% of its guesses, and the rule of
the teacher in 49%. Its searches take back 46% more guesses than those of the teacher. This
rule also guesses in other cells than the rule of the teacher. The rule `answers_digit` has
the cell of the teacher, and it takes the candidate of this cell with the largest share. It
is right in 55% of its guesses, and its searches take back 15% more guesses than those of
the teacher (+14.9 to +15.2% by seed).

**Where the rule loses.** The rule `answers_if_fits` is the rule `answers` in a state that
fits the answer, and the rule of the teacher in each other state. No model can run it: it
reads the answer. Its searches still take back 11% more guesses than those of the teacher.
So a part of the loss is in the states that do not fit the answer, where no guess leads to
the answer. The other part is in the states that fit it: there the rule makes fewer wrong
guesses, and each wrong guess costs more. The last column of the table has this cost: the
guesses taken back over the wrong guesses in a state that fits the answer. A guess that the
search takes back is such a wrong guess or a guess under one, so this is the mean number of
guesses that one wrong guess costs. It is 19.2 for the rule of the teacher and 25.6 for
`answers_if_fits`. The run does not test why. A guess: a candidate that looks right takes
longer to show a conflict when it is wrong.

### The second try: a rule from the cost of a search

**The table of the costs.** A search can count its own guesses. The script draws random
states in which the search of a puzzle of the training makes a guess (7,965 to 8,114 states
for a seed). In each state, each of 24 random candidates at most is the first guess of a
search of its own. This search starts at the state, and it ends with an answer or with no
guess left to take back. The cost of the candidate is the number of the guesses of this
search. The table `costs` has, for each list of features that 20 or more of these candidates
have (211 to 215 rows from 190,921 to 194,508 candidates), the mean of the logarithm of this
cost over the cost with the guess of the teacher as the first guess. Below 0 is cheaper than
the guess of the teacher. The mean is -0.13 to -0.12 for the candidates of a cell with 2
candidates, and 0.17 to 0.18 for those of a cell with 3.

**What the table takes from the teacher and from the answers.** The count asks no teacher
for a target, and it does not read the answer of the puzzle of the state. Still, it is not
free of the answers and of the teacher. The two rules of the counting search are the causes,
which come from the answers of the puzzles of the training. And the rule of the teacher is
in the table `costs` in three places: it makes the guesses of the searches that give the
states, it makes each later guess of a counting search, and its guess is the one that a cost
is compared with. So the table `costs` is one step that makes the rule of the teacher
better. The table `costs_random` is the same table with the rule `random` in these three
places. This rule guesses a random candidate of a cell with more than one candidate. No rule
of the teacher is in this table (7,987 to 8,090 states, 228 to 232 rows from 191,619 to
194,097 candidates).

**A rule from such a table takes back fewer guesses.** The rule `cost` guesses the candidate
with the smallest value of the table `costs`, the first of them. Its searches take back 48%
fewer guesses than those of the teacher (44 to 52% by seed). It is right about as often as
the rule of the teacher (48% and 49%), and a wrong guess costs 11.2 guesses and not 19.2.
The rule `cost_random` does the same with the table `costs_random`. Its searches take back
47% fewer guesses than those of the teacher (42 to 50% by seed). The rule `random` itself,
from which this table is made, takes back 3.6 times the guesses of the teacher.

**What the cheap candidates have.** In each of the 8 best rows of the table `costs` of each
seed, the digit of the candidate has 2 places in one of its three other causes, and in 15 of
these 24 rows its cell has 2 candidates. In each of the 24 best rows of the table
`costs_random`, a cause of the candidate has 2 candidates: its cell in 19 rows, and one of
its three other causes in 19. The rule `removes` is a rule of this kind that is written by
hand. It looks at the candidates that have a cause with the fewest candidates, 2 or more,
and it guesses the one that shares a cause with the most candidates: this guess takes away
the most. Its searches take back 41% fewer guesses. It is right in 40% of its guesses only,
and a wrong guess of it costs 10.0 guesses. The guesses that a search takes back are its
wrong guesses in a state that fits the answer, times the cost of each. So the share of the
right guesses alone does not order these rules, and the cost of a wrong guess alone does
not: a wrong guess of the rule `random` costs 31.5 guesses, fewer than one of the rule
`answers` (33.6), and the rule `random` makes more of them.

**The order of the cells.** The rule of the teacher takes the first cell in the order of the
cells of the grid, row by row. With the cells column by column (`column`), the count does
not change (-0.1%). With the cells in a random order that does not change (`shuffled`,
another order for each seed), the searches take back 23% fewer guesses. No run tests why.
The first cell with the fewest candidates (`fewest`) changes little (-2.6%), and so does the
first cause with the fewest candidates (`cause`, -4.0%).

| Rule of the guess | Guesses taken back | Against the teacher | By seed | Right guesses | Taken back for a wrong guess |
| --- | --- | --- | --- | --- | --- |
| `teacher`: the rule of the teacher | 328,631 |  |  | 49% | 19.2 |
| `column`: the same, the cells column by column | 328,308 | -0.1% | -0.7 to +0.8% | 49% | 19.3 |
| `shuffled`: the same, the cells in a random order | 252,573 | -23.1% | -24.5 to -22.0% | 48% | 15.3 |
| `random`: a random candidate | 1,176,915 | +258.1% | +252.0 to +265.8% | 29% | 31.5 |
| `fewest`: the first cell with the fewest candidates | 319,940 | -2.6% | -3.5 to -1.8% | 49% | 19.1 |
| `cause`: the first cause with the fewest candidates | 315,562 | -4.0% | -5.1 to -3.0% | 50% | 19.2 |
| `removes`: the candidate that takes away the most | 194,486 | -40.8% | -45.1 to -37.1% | 40% | 10.0 |
| `answers`: the table of the answers | 480,640 | +46.3% | +38.2 to +56.1% | 60% | 33.6 |
| `answers_if_fits`: this table where the state fits the answer | 366,109 | +11.4% | +7.1 to +18.1% | 60% | 25.6 |
| `answers_digit`: this table for the digit, in the cell of the teacher | 377,935 | +15.0% | +14.9 to +15.2% | 55% | 25.7 |
| `cost`: the table of the costs | 169,727 | -48.4% | -51.8 to -44.1% | 48% | 11.2 |
| `cost_random`: the table of the costs with random guesses | 174,043 | -47.0% | -50.0 to -42.3% | 49% | 11.7 |

The count of the guesses taken back is the sum of the 3 seeds. "Right guesses" is the share
of the right guesses among the guesses in a state that fits the answer.

**16 cells.** The puzzles of the small model are made up. None of the 400 puzzles of a seed
(200 of the training and 200 of the check) needs a guess, with each of 3 seeds: the two
rules solve them. So the small model cannot measure a rule of the guess, and the log of 16
cells has no number of a search.

**What this means for the chain `guess`.** In this plain search, a rule from the digit of
the answer makes the search longer, and a rule from the cost of a search makes it shorter.
No neuron learns one of them here, so the measurement does not say that a chain can learn
the second, and the count is one of guesses of a program and not of rounds of the model. The
chain `guess` of the model reads the count of the candidates of a cell, and it takes the
first cell of a kind: it cannot make the rule `cost` or the rule `removes`, which read the
three other causes of a candidate too. A chain for such a rule needs neurons that count the
candidates of each cause, a score for each candidate, and a pick of the best score. This is
not built. The rule `shuffled` is the rule of the teacher with the cells in another order,
and no run tried it in the model.

## 8. The chain `guess` with no teacher: the order of its cells from the cost of a search

Part 7 measured rules of the guess in a plain search, and it trained nothing. This part
trains the chain `guess` of the model with no target of the teacher. What the chain reads
does not change: the candidates of one cell at a time. So it cannot hold the rules of part 7
that take back half as many guesses: they read the three other causes of a candidate too. A
count of the cost of a search gives the target of the chain one thing: the class of cells
that a guess is for first.

**Words.** The chain tells two **classes** of cells apart: a cell with 2 candidates
(`pair`), and a cell with more than 2 (`more`). An **order** names the class that comes
first. With an order, the guess is the smallest candidate of the first cell of the first
class. If this class has no cell, it is the smallest candidate of the first cell of the
other class (`answers.guess_roles`). With the order `pair`, this is the rule of the normal
search program, so the targets are those of the teacher. The **cost** of a first guess in a
state is the number of the guesses of a search that starts at the state with this guess,
makes each later guess at random, and ends with an answer or with no guess left to take
back.

**The count** (`answers.guess_costs`). A plain search with random guesses runs for 200 of
the puzzles of a training. Its rules are the causes that the answers of the puzzles give, as
in part 7. The count keeps each state in which a search makes a guess and which has cells of
both classes, and it draws 400 of them at most. In each of these states, 6 random candidates
of each class at most are the first guess of a search of its own. The gap of a state is the
mean of the logarithm of the cost for its cells with 2 candidates, less this mean for its
cells with more. The order is `pair` if the mean of the gaps is below 0 by more than 3 times
its error, and `more` if it is above 0 by as much. Else the count gives no order, and the
chain has no training. A mean of the gaps within 1e-9 of 0 gives no order either, with each
error (`answers.TIE`): the means of equal costs can differ by the rounding of their sums.
The count reads the puzzles and the causes, and at 16 cells the answers in the place of the
puzzles (see below). It asks no teacher. No rule of the teacher makes a guess in it: the
table `costs` of part 7 has such guesses, and this count has random ones. The two classes
and the numbers of the count are chosen by hand (`answers.GUESS`): the four numbers above
(200, 400, 6 and 3), a limit of 20,000 guesses for a search, 30 states as the least for a
result, and the chance of a clue in a puzzle with few clues.

`classes.py` makes the count as a lesson of the module makes it: for the 2,000 puzzles of a
training, and with another seed for the 400 puzzles of its test. Then it checks the order in
whole searches: a plain search of each puzzle of the test, once with each order as the rule
of each guess. It trains nothing.

**81 cells: a cell with 2 candidates first.** The gap is below 0 for each of 3 seeds, in
both counts. By the mean of the logarithms, a first guess in a cell with 2 candidates costs
about 0.6 times as many guesses as one in a cell with more. The counting searches of the 200
puzzles of a count made 37,588 to 47,124 guesses, and a count has 4,773 to 4,790 first
guesses in 400 states. No search of a first guess ended at the limit of 20,000 guesses. The
whole searches say the same: with `more` first, the searches of the 400 puzzles make 68 to
81% more guesses. 352 to 363 of the 400 puzzles need a guess. The order of the count is the
order of the rule of the search program.

| Seed | Gap, puzzles of the training | Gap, puzzles of the test | Order | Guesses with `pair` first | Guesses with `more` first |
| --- | --- | --- | --- | --- | --- |
| 0 | -0.52 ± 0.02 | -0.50 ± 0.02 | `pair` | 26,381 | 47,822 |
| 1 | -0.46 ± 0.02 | -0.49 ± 0.02 | `pair` | 25,641 | 43,122 |
| 2 | -0.49 ± 0.02 | -0.49 ± 0.02 | `pair` | 24,241 | 41,593 |

**16 cells: a cell with more candidates first, in puzzles with few clues.** A made-up puzzle
of 16 cells with one answer needs no guess (part 7): the counting searches of the 200
puzzles made none, with each seed. The count then runs for puzzles with few clues, which it
makes from the answers of the training: a puzzle has a random chance from 10 to 30%, and
each cell of its answer stays a clue with this chance. Most of these puzzles have more than
one answer. So at 16 cells the count reads the answers, and the puzzles of the training add
nothing to it. With these puzzles the gap is above 0: a first guess in a cell with 2
candidates costs about 1.3 times as many guesses as one in a cell with more. The counting
searches of a count made 458 to 527 guesses, and a count has 3,160 to 3,805 first guesses in
295 to 352 states. The whole searches say the same: with `more` first, the searches of 400
such puzzles make 21% fewer guesses than with `pair` first, the order of the search program.
347 to 358 of the 400 puzzles need a guess, and the searches of a seed take back 0 to 10
guesses in all: nearly each guess in such a puzzle leads to one of its answers. So the two
kinds of puzzles give two orders. No run tests why.

| Seed | Gap, puzzles of the training | Gap, puzzles of the test | Order | Guesses with `pair` first | Guesses with `more` first |
| --- | --- | --- | --- | --- | --- |
| 0 | +0.26 ± 0.01 | +0.27 ± 0.01 | `more` | 1,230 | 967 |
| 1 | +0.27 ± 0.01 | +0.27 ± 0.01 | `more` | 1,219 | 964 |
| 2 | +0.25 ± 0.01 | +0.28 ± 0.01 | `more` | 1,155 | 916 |

A gap is the mean of the gaps of the states and its error. The guesses are those of the
searches of the 400 puzzles of the test, and at 16 cells of 400 puzzles with few clues made
from their answers.

**The training.** In the module, the chain `guess` now has puzzles and their answers as its
source, as the two rule chains have (`inner.ANSWER_CHAINS`,
[part 6](#6-the-module-with-puzzles-and-answers-as-the-source)). Its targets are the guesses
of the order of the count. The block `branch` reads the candidates some rounds after the
counters, so the chain also has examples of two states, as with the teacher: the cell of the
guess comes from the first state and the digit from the second. The rule for them reads no
role of the teacher (`inner.ANSWER_TWO`). The sites of the chain are the cells, which the
order of the neurons gives. They are the sites that the search with the teacher finds for
this chain: a test compares the two. A lesson makes the count twice, for the puzzles of the
training and for those of its test. If one count gives no order, or the two orders differ,
the chain has no training. After a training the teacher checks the result with its own
examples, also with its examples of two states. It does not choose: a chain is solved if its
whole numbers are right in each of its own examples and fit the places of the model.

**The states of the lesson.** The chain has the states of the two rule chains: random states
made from the puzzles and their answers, and random states with few candidates. It has no
state of a search. It also has states with one cell alone and with two cells alone, in which
each other cell has no candidate: 263,898 at 81 cells and 2,048 at 16. The method makes such
states for the sites of a chain. With the teacher, the search for the sites makes them, and
they join the examples. The chain `conflict` of part 6 has the states of one cause alone in
the same way. Here the sites are the cells, no search runs, and the module makes the states
for the cells (`inner._alone_cells`). A cell of such a state has a number of candidates, and
which digits they are is random. The target of each state of the lesson is the guess of the
order of the count.

**81 cells: the chain learns the rule of the teacher, with no teacher.** The order of the
count is `pair` for each seed, so the targets are those of the rule of the search program. A
training has 900,000 examples of one state, as many examples of two states, and the 263,898
states with cells alone. Its test has a fifth as many examples of one state and of two
states. A chain has up to 24 trainings for a seed, each with other first weights, as with
the teacher. The chain was solved for each of the 3 seeds: the table has the training that
solved it. Each solved result is right in each example of its training and of its test. Then
it is right in each example of the teacher: 964,758 to 965,874 examples of one state,
192,566 to 193,355 of its test, and as many examples of two states, made from the states of
this test. So 3 of 21 trainings solved the chain. The 18 others stopped 11 in the search for
whole numbers, 6 when the spare neurons left and 1 after the whole numbers of the counters.
With the teacher, 7 of 12 trainings at 81 cells solved the chain in the runs of
`experiments/shared_weights`. So in these runs fewer of the trainings from answers solved
it, and no run tests why.

| Seed | Solved by its training | Examples of the teacher | Wrong | Its examples of two states | Wrong | Model run: right, and same run |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 5 | 965,874 | 0 | 192,566 | 0 | 191,600 of 191,600 |
| 1 | 9 | 964,758 | 0 | 193,101 | 0 | 1,000 of 1,000 |
| 2 | 7 | 965,122 | 0 | 193,355 | 0 | 1,000 of 1,000 |

Logs: `module_guess_full.log`, with the seeds 1 and 2, and `run_full_guess.log`. The seed 0
is the run of the module with `--answers` (`results/inner/answers_training.json`):
`module.py` with this seed would do the same trainings again. A model run of a seed puts the
five tables of the learned chain into the hand-written model and runs 1,000 puzzles of the
second half of `data/train.csv`: each run ended with a correct grid, with the answer of the
hand-written model, and with its numbers of guesses, of guesses taken back and of rounds
(58.15 guesses and 55.38 guesses taken back for a puzzle). For the seed 0, the whole model
of the run with `--answers` ran the 191,600 puzzles of the sample of the comparison: each
run ended as the run of the hand-written model, and in the 2,000 puzzles whose guesses the
comparison reads, each guess was the guess of the program.

**A control: states for the choice of a guess.** The teacher's training of the chain has
random states that are made by hand for the rule of a guess: the half of its random states.
One or two random cells of such a state are open, with 2 candidates or with 3 or more, and
no cell before the first of them is open (`answers.choice_states`). The lesson here has none
of them. `module_guess_full_choice.log` has the trainings of the seeds 1 and 2 again with
150,000 such states in the lesson (`choice=0.5`), and with the same first weights. The other
states of the lesson are the same states, and their examples of two states are drawn again:
the second state of such an example comes from another state of the lesson, drawn among all
of them. The chain was solved by the seventh and the fourth training, against the ninth and
the seventh without these states: 2 of 11 trainings with them, and 2 of 16 without. Each
result with them is right in each example of the teacher too. So the chain is solved both
ways. With these states it was solved sooner for both seeds, and 2 seeds are too few to say
that they help. The lesson stays without them: it then has no state that is made by hand for
the rule of a guess, and it costs some more trainings in these runs. The control was made on
a guess: that the states of a lesson seldom show a late cell with 2 candidates after many
cells with more, and that a training fails for this. No log tests this guess, and the
control does not show it.

**16 cells: no training solves the chain with the order of the count.** The order of the
count is `more` for each of 6 seeds. A training has 300,000 examples of one state, as many
examples of two states, and the 2,048 states with cells alone. A seed has 6 trainings here:
none of the 36 solved the chain. They stopped 29 when the spare neurons left and 7 in the
search for whole numbers. `order.py` is the control: the same chain, with the same states
and the same first weights, and the order `pair` by hand in the place of the order of the
count. With up to 24 trainings for a seed, it solved the chain for each of the 6 seeds, with
12 trainings in all (3, 3, 2, 1, 1 and 2 for the seeds 0 to 5). Each solved result is right
in each example of the teacher: 315,469 to 315,854 of one state and 63,059 to 63,230 of two
states. A model with the tables of each of these seeds ran 2,000 made-up puzzles of 16 cells
with 10 to 45% of the cells as clues: each run ended with a correct grid and as the run of
the hand-written model, with 2.09 guesses for a puzzle. So the lesson is enough for the
chain, and the order `more` is what it does not learn. With the teacher, 15 of 36 trainings
of the small model solved the chain (`experiments/shared_weights`).

Logs: `module_guess_small.log`, `order_small_pair.log` and `run_small_guess_pair.log`.

**Which order two counters can hold.** The chain has the blocks of the hand-written rule. A
cell has two counters and two kinds. A counter has one weight for the candidates of its cell
and a bias, and a kind reads the two counters. The first pick block reads one kind of each
cell, and the second reads both. So the first class of an order needs a kind of its own: 1
for a cell of this class, and 0 for each other cell. The second pick block needs a kind that
is 1 for a cell of the other class, and 0 for a cell with fewer than 2 candidates.
`classes.py` counts the pairs of counters that have both kinds, with whole numbers up to 4
and up to 12. These limits are those of the count: the training has no largest weight. The
training keeps the weight of a counter for the candidates of its cell at 0 or above (the
counters are a block of `alike`): such a counter is not larger for a cell with fewer
candidates. With such counters and numbers up to 4, 6 pairs of counters have the kinds of
`pair` first, at both sizes: the first of them is the hand-written rule. No pair has the
kinds of `more` first, at both sizes, also with numbers up to 12. A counter with a weight
below 0 is not larger for a cell with more candidates, and it is 0 from some number of them
on. With such counters too, numbers up to 4 give 1 pair of counters for `more` first, at
both sizes: a counter that is 3 less the number of the candidates, and 0 from 3 candidates
on, and a counter that is 1 for each cell. With numbers up to 12 there are 15 such pairs at
16 cells and 12 at 81. The count is for one form of the two kinds and for these numbers: it
is no proof that counters of the training cannot hold the order `more`. It fits the
trainings, and no run tests if it is why they stop: no training ran with a counter whose
weight can be below 0.

**What this means.** At 81 cells the chain `guess` learns its rule with no target of the
teacher: the answers give the causes, a plain search with the causes gives the cost of a
guess, and the cost gives the order of the two classes. The rule that it learns is the rule
of the search program again, so the model makes the same guesses, and its search does not
get shorter. The cost chooses between two orders only. The two classes, the order of the
cells in a class, the smallest digit and the blocks of the chain are chosen by hand, and in
a count two counters of the form of the training hold one of the two orders only. Where the
cost gives the other order, in puzzles of 16 cells with few clues, the chain does not learn
it. The rules of part 7 that take back half as many guesses need another chain, which is not
built.

## What these tries do not show

- **The form of a cause is chosen by a person.** The search is told that a cause is a set
  of candidates of which each answer has exactly one. It finds the cells, the rows, the
  columns and the boxes, and it is not a search for rules of any form. It does not find a
  sum as a rule, or a clause of SAT: an answer of SAT has one or more true literals in a
  clause, and not exactly one. For such a puzzle it returns only the sets of its own form.
- **The states of searches come from the normal search program.** It makes them with its
  rules of Sudoku. The runs of part 1, the two runs of part 3 with targets of the causes
  and states of searches, and each run of part 3 with the targets of the answer have them.
  The two runs of part 3 with no state of a search, and the runs of `writes`, do not.
- **The rule for the targets of `writes` is written by hand.** The answers give which
  candidates share a cause. How a single, a clue and a guess remove candidates is the
  rule of the teacher, written again with these causes (part 4).
- **The cost of a search gives the chain `guess` one choice of two.** The count of part 8
  says which of two classes of cells comes first. The two classes, the order of the cells
  in a class and the smallest digit are chosen by hand: they are those of the search
  program. At 81 cells the chain then learns the rule of the teacher again. No part of its
  training reads that rule, and the search of the model does not get shorter. Part 7
  measures rules of the guess that take back about half as many guesses in a plain search.
  No chain here learns one of them: they read more than the candidates of one cell.
- **In a count, two counters of the form of the training hold one of the two orders.** At 16
  cells the count of the cost gives the other order, a cell with more than 2 candidates
  first, and no training solved the chain with it. With the order of the search program by
  hand, each of 6 seeds was solved within 3 trainings (part 8). The blocks are those of the
  hand-written rule: two counters and two kinds for a cell, and a first pick block that
  reads one kind. The training keeps the weight of a counter for the candidates of its cell
  at 0 or above. A count of whole numbers up to 12 finds two such counters with the kinds of
  `pair` first, and none with those of `more` first. With a counter whose weight can be
  below 0 it finds them for `more` first too, with numbers up to 4. The count is for one
  form of the kinds and for these numbers. It is no proof, and no run tests if this is why
  the trainings stop: no training ran with such a counter. So in the small model the chain
  does not learn from the cost of a search.
- **Most trainings of the chain `guess` from answers give no result.** At 81 cells 3 of 21
  trainings solved the chain, and with the teacher 7 of 12 did. A seed has up to 24
  trainings, and each of the 3 seeds was solved. No run tests why fewer trainings are
  solved. The control with states that are made by hand for the choice of a guess solved the
  chain by the seventh and the fourth training of its 2 seeds, against the ninth and the
  seventh: 2 seeds are too few to say that these states help, and the lesson has none of
  them.
- **The count of the cost has one setting.** Its numbers are chosen by hand, and no run has
  another setting: 200 puzzles, 400 states, 6 first guesses of a class in a state, 3 errors for
  an order and a floor of 1e-9 for the mean of the gaps, the limit of a search, the least number
  of states, and the chance of a clue at 16 cells. A size has 3 seeds in the log of the count.
  The later guesses of a counting search are random, so the cost is not that of a search with
  the rule of the order in each guess: the whole searches of `classes.py` have this rule, with
  400 puzzles for a seed. At 16 cells the count is for made-up puzzles with few clues, most of
  which have more than one answer: a puzzle with one answer needs no guess there. No run tests
  why these puzzles give the other order. The count of the test of a seed starts from the random
  numbers of the count of the training of the seed 5 more, and at 16 cells its puzzles are made
  with that seed too. With the seeds 0 to 5 of the small model, the test of the seed 0 and the
  training of the seed 5 are such a pair: these 6 seeds are not 6 runs that share nothing. The
  logs at 81 cells have the seeds 0 to 2, and no such pair.
- **The measurement of the guess is a plain search, and its cost is not that of the model.**
  Part 7 counts the guesses that a plain program takes back. It does not count the rounds of
  the model, and a chain of the model for another rule of the guess would need more neurons,
  and maybe more rounds for a guess. Nothing trains on the cost of a search there, so part 7
  does not show that a chain can learn it as a target. A table of the costs is one step: the
  later guesses of its searches are those of the teacher, or random ones for the table
  `costs_random`, and no second table comes from the searches of the rule `cost`. The count
  does not read the answer of the puzzle of a state, and the rules of its searches are the
  causes, which come from the answers of the puzzles of the training. A row of a table has
  20 or more candidates, so some rows are means of few numbers. The features of a candidate
  are chosen by hand. The puzzles of the check are other puzzles of the file of the
  training, and the counts say nothing about easier puzzles: the made-up puzzles of 16 cells
  need no guess. No run tests why a random order of the cells is cheaper than the order of
  the grid.
- **The layout is still hand-made.** Which blocks are inner, what a block reads, the causes
  as the sites, the two limits of the weights and the number of spare neurons are chosen
  by hand. Part 5 measures some of these choices for one chain, with the examples of the
  teacher: the sites in the small model only, and the two limits of the weights at both
  sizes.
- **The targets of the answer need one more number.** The weight of the soft examples is a
  new hand-made choice. In the small model with the causes as the sites, each of the three
  tested weights (0.03, 0.1 and 0.3) gave the rule of the teacher in each training. With a
  digit as a site and the weight 0.1, no solved training had the rule of the teacher. At
  81 cells, with the causes as the sites, the counts differ: 1 of 12 trainings with 0.03,
  19 of 24 with 0.1, and 11 of 12 with 0.3.
- **Exact on examples is no proof.** A result is checked with the examples of the teacher.
  At 81 cells, some results are also checked with runs of the model on 1,000 puzzles of
  `data/train.csv`: the 33 trainings of `conflict` that kept their tables, and the 3
  trainings of `writes`, one for a seed. The small model has no such check: the tables of
  `writes` of 3 seeds, with those of `conflict` of 3 trainings, ran on made-up puzzles in
  which the search takes back no guess. No script reads `data/test.csv`.
- **The teacher still chooses which tables of `writes` are kept.** A training gets no
  target of the teacher. After it, `inner.train` returns the tables only if they are right
  in each example of the teacher, and `writes.py` saves a file only then. For each of the
  6 seeds the first training passed, so no table was left out. In a run of `rate.py` with
  `save`, each solved training of `conflict` keeps its tables: the check with the teacher
  runs before, and it does not choose. In the module, the teacher chooses for no chain
  with the source "answers" (part 6).
- **The check with other puzzles is weak.** In a run with the targets of the answer or of
  the causes, its states are made with the seeds of the states of the training, for other
  puzzles. At 16 cells its answers are among the answers of the training (part 1).
- **A check of the module has states of the training.** The test of a chain of the module
  is drawn with seeds of its own, and the teacher makes its states in another way. Still,
  not each state of these checks is new to the chain (part 6). The chain `conflict`
  reads the candidates of a state, and `writes` reads the clues and the guess too, so
  fewer states come again for `writes`. At 16 cells about 3 of 10 states of a test have
  the candidates of a state of its training, and about 2 of 10 have its clues and its
  guess too. The answers of a test are among those of the training there. At 81 cells
  nearly each state made from other puzzles is new: 11 of 60,000 in the run of the
  module have the candidates of a state of the training. About 14,000 of the 120,000
  states with few candidates of its test have them, and about 10,000 have the clues and
  the guess too. 600,000 of the 965,874 states of the teacher at 81 cells are the states
  with few candidates of the chain again. The check with the teacher adds about 364,000
  states that the training of `conflict` did not have.
- **The numbers of trainings are small.** A run of `rate.py` has 12 or 18 trainings with 3
  seeds of puzzles, and a run of `writes.py` has 3, one for a seed. A count such as 9 of
  12 says little about the true share, and a difference such as 13 and 18 of 18 can come
  from the seeds.
- **A reason in this text is a guess if no run tests it.** The text says so in each place.
  The runs count trainings. They do not show why a training stops.
- **The puzzles of 16 cells are made up.** A program with the rules of Sudoku makes them and
  their answers, as a person makes a set of puzzles. The 2,000 answers of a seed are 96
  different grids, and the puzzles of the check have the same grids as answers.
- **The package uses a part of this.** The module has the search for the causes and the
  targets of the causes, for the two rule chains of Sudoku (part 6), and the count of the
  cost of a guess for the third chain (part 8). The targets of the
  answer of part 1 and the runs of the layout of part 5 are tries only: their scripts put
  their examples and their sites in the place of those of the module while a try runs.
  Without the option `--answers`, the script of the module, its saved results and its
  notebook have the teacher for each chain.
- **The run of the module is one run.** Part 6 has one run of the whole model at 81 cells,
  and two more seeds for each chain alone. For the two rule chains, its comparison with the
  programs is no new test: their weights are those of the run with the teacher, with inner
  neurons in other places. For the chain `guess` it is one: two of its tables have other
  whole numbers.

## Files

- `answers.py`: the puzzles, the states, the targets of the answer, the search for the
  causes, and the sites, the examples and the roles that the causes give. The functions
  that the module uses too are in the package (`bdh_sudoku.backtracking.answers`), and
  this script takes them from there: the puzzles, the random states, the search for the
  causes, and the roles from the causes.
- `rate.py`: trains the chain `conflict` of Sudoku some times, with targets of the answer, of
  the causes or of the teacher, and checks each result. It is
  `experiments/shared_weights/rate.py` with other examples.
- `writes.py`: trains the chain `writes` of Sudoku with states and targets from the causes of
  the answers.
- `causes.py`: runs the search for the causes with some numbers of answers, and compares the
  roles that the causes give with the roles of the teacher.
- `other_rules.py`: runs the search for the causes with the answers of small puzzles that
  have other rules.
- `model_run.py`: runs the model with saved tables on puzzles, and compares each run with
  the hand-written model.
- `look.py`: names the causes that the inner neurons of saved trainings read.
- `module.py`: trains chains with the source "answers" of the module, with `inner.train` as
  it is, one seed after the other: the two rule chains, or with `chains=guess` the chain
  `guess`. The key `choice` is for a control of this chain: the share of states for the
  choice of a guess in its lesson.
- `classes.py`: makes the count of the cost of a first guess in the two classes of cells of
  the chain `guess`, as a lesson of the module does, and runs a plain search with each
  order of the classes. It trains nothing, and it does not run the model.
- `order.py`: the control of `module.py` for the chain `guess`. It trains the chain with an
  order of the two classes that is given by hand, in the place of the order of the count.
- `repeats.py`: counts the states of the checks of these trainings that are states of the
  training too. It trains nothing.
- `guess.py`: runs a plain search with 12 rules of the guess, with the causes of the answers,
  and counts the guesses that the search takes back. It trains nothing, and it does not
  run the model.
- `table.py`: prints the counts of each log of `rate.py`.
- `run.sh`: runs a script and writes a log whose first line is the command. `runs.sh`: the
  runs of the parts 1 to 4 and of the parts 6 to 8. `layout.sh`: the runs of
  [the layout](#5-the-layout-one-hand-made-choice-less) in the small model, and its run
  of 6 trainings on the graphics card. `layout_full.sh`: its four runs at 81 cells.
- `logs/`: the logs of the runs of this text. The runs write the tables of solved trainings
  to `tables/`, which is not in the repository: the files of 81 cells are large.

## Run

In the dev container, from this folder. The trainings use the graphics card if there is
one. `layout.sh` runs on the processor: its last run needs the graphics card, and the
script leaves this run out if there is none. `data/train.csv` must be there for the runs
at 81 cells.

```bash
./runs.sh small
```

```bash
./runs.sh module
```

```bash
./runs.sh repeats
```

```bash
./runs.sh guess
```

```bash
./runs.sh classes
```

```bash
./runs.sh guess_chain
```

```bash
./runs.sh guess_chain_full
```

```bash
./runs.sh guess_control
```

```bash
./run.sh small_causes labels=causes sites_from=answers seeds=0,1,2 save=tables/small_causes
```

```bash
PYTHONPATH=../../src python causes.py size=full counts=100,200,500,2000 seeds=0,1,2 roles=1
```

```bash
PYTHONPATH=../../src python model_run.py tables/small_causes puzzles=1000
```

```bash
python table.py
```

The first line of each log in `logs/` is the command of its run.
