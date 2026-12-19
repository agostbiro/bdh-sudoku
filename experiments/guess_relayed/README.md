# A score for the guess with a layout from the graph of the causes

**Short result.** `experiments/guess_learned` has a score for the guess of the search that gradient
descent learns. A person still chose the layout of its net: what a candidate reads (the number of
the candidates of each of its four causes), and which causes share their weights (the cell alone,
and the row, the column and the box together). Here the layout comes from the **graph of the
causes**: the candidates, the causes, and which candidate is in which cause. A rule that knows no
cell, no row and no box says which causes are of one **kind**, and the causes of one kind share
their weights. A candidate reads the causes that it is in. In a second form of the net it also
**hears** what the other candidates of its causes send: one step further in the graph. A program
writes the net into the model as neurons, as before.

The measure is the number of the guesses that a plain search takes back: fewer is better. The table
has the mean of six trainings of three turns, each on the 2,000 puzzles of its check (section 4). On
the same puzzles, the learned score of `guess_learned` has a mean of 52,173, and the four classes
that a person chose 55,505. A training makes one number small: its **loss**, which says how far the
costs of the net are from the costs that searches measure. The trainings ran with two forms of the
loss.

| Net | First loss | Second loss |
|---|---|---|
| Control: layout by hand, reads only | 67,550 | 51,330 |
| Layout from the graph, reads only | 58,730 | 47,951 |
| Layout from the graph, also hears | 27,881 | 25,658 |

Two bars were stated before the trainings ran. The net that reads only was to be no worse than the
learned score of `guess_learned`. The net that also hears was to be below the net that reads only,
as a mean and in 5 of the 6 trainings or more.

- **With the first loss, the first bar is missed and the second is met.** The net that reads only
  has +12.6% against the learned score, and it is behind in 6 of the 6 trainings. The net that also
  hears is below it in 6 of the 6 trainings, by 52.5% as a mean.
- **The fault was in the loss.** The control has the layout that a person chose, with the steps of
  this training: with the first loss it has +29.5% against the learned score, which has the same
  layout. The first loss takes the logarithm of the cost of one search, and it counts each state the
  same. The second loss takes the logarithm of a mean cost, as `guess_learned` does, and it counts a
  state by the number of the kinds of candidates that it has (section 3). It was chosen after the
  first results, with the puzzles of the check of the seed 0 only, and the same two bars were stated
  again before its trainings ran.
- **With the second loss, both bars are met.** The net that reads only has a mean of 47,951, 8.1%
  fewer guesses taken back than the learned score, and it is ahead in 6 of the 6 trainings. The net
  that also hears has 25,658: it is below the net that reads only in 6 of the 6 trainings, by 46.5%
  as a mean.
- **With the same loss, the layout from the graph is ahead of the layout by hand:** by 13.1% with
  the first loss and by 6.6% with the second, for the nets that read only. The layout says which
  causes share their weights, and also which candidates of a state a turn tries as one group: the
  two nets differ in both (section 5).
- **The net that also hears takes back 50.8% fewer guesses than the learned score of
  `guess_learned`** with the second loss, and 46.6% fewer with the first.

The puzzles of the check of the seed 0 chose numbers and the second loss. So a last run has other
puzzles: 19,450 puzzles of the second half of `data/train.csv` that no training and no search of a
check or of a choice of this experiment or of `experiments/guess_learned` read, and with which no
choice of either was made (section 6). One model run of `guess_learned` had 2,021 of them. The run
was made once, after the choices. On these puzzles the four classes take back 554,016 guesses, the
six learned scores of `guess_learned` 490,255 to 543,466, and the six nets that also hear, with the
second loss, 234,346 to 265,348: 52.1% to 57.7% fewer than the four classes, and 45.9% to 55.8%
fewer than the learned score of the same seed.

The model was run with the nets of three trainings (section 7): nets that also hear, with the second
loss. It has 80,172 neurons with each of them. On the same 19,450 puzzles, each of its runs ends
with a correct grid that has the clues, and it takes back 53.5% to 57.7% fewer guesses than the
model with the four classes. It takes back as many guesses as the plain search with its score, for
each of the three nets, and for each of the first 2,000 puzzles it makes, guess by guess, the
guesses of that search.

At 16 cells, on puzzles with few clues, the nets that also hear need 36.0% to 38.2% fewer guesses
than the four classes (section 8).

A person still chooses the form of the net and of the training, and no part of this training runs
inside the model. Section 9 has the list.

## The words

- A **candidate** is one digit in one cell that the search has not removed. A **state** says which
  candidates are alive. 81 cells have 729 candidates.
- The **search** removes candidates with two rules until nothing changes. Then it makes a **guess**:
  one candidate becomes the only one of its cell. If a conflict shows later, the search **takes the
  guess back**: the state before the guess comes again, without this candidate. The number of the
  guesses taken back says how long a search is.
- A **cause** is a set of candidates of which the answer has exactly one: the candidates of one
  cell, or the places of one digit in one row, in one column or in one box. 81 cells have 324
  causes, and each candidate is in four of them. The causes come from puzzles and their answers
  (`answers.causes`), with no table of the rows, the columns and the boxes.
- The **graph of the causes** has each candidate and each cause, and joins a cause with its
  candidates. It says nothing else: not which cause is a cell or a box.
- The **kind** of a cause is a number that a rule gives it from the graph alone (section 1). The
  causes of one kind share their weights.
- A candidate is **open** if it is alive and each of its causes has 2 or more candidates: it can be
  a guess. Two open candidates of a state are in one **group** if they read the same (section 2).
- The **cost** of a first guess in a state is the number of the guesses of a search that starts at
  the state with this guess, and ends with a full grid or with no guess left to take back. The
  training measures it. The **cost of the score** is the number that the net gives a candidate.
- A **turn** is one round of the training: searches, measured costs, a fit. The searches of a turn
  guess with the score of the turn before.
- The **rule of the present model** (`circuit.build(3)`): the first cell with 2 candidates, or the
  first cell with more if no cell has 2. The **four classes** are those of `choice.py`: a person
  chose them. The **learned score** is that of `experiments/guess_learned`.
- A **teacher** is the rule function of the normal search program. No training of this folder reads
  it.

## 1. The layout from the graph

| | `experiments/guess_learned` | Here |
|---|---|---|
| Which causes share their weights | By hand: the cell alone, and the row, the column and the box together | The kinds that a rule finds in the graph |
| What a candidate reads | By hand: the number of the candidates of each of its four causes | The number of the candidates of each cause that it is in, added for each kind |
| What comes from further away | Nothing | In the second form: what the other candidates of its causes send |
| The weights | Gradient descent | Gradient descent |
| The neurons of the model | A program writes them from the weights | The same |

**The kinds** (`relayed.kinds_of`). At first, two causes are of one kind if they have the same
number of candidates. For Sudoku that is one kind: each cause has 9. Then a turn gives each cause a
sign: its kind, and for each cause that shares a candidate with it, how many candidates they share
and the kind of that cause. Causes with the same sign are of one kind, and the turns end when no
turn makes more kinds. This is the colour refinement of a graph. Example: a cause of a cell shares 1
candidate with each of 27 causes. The places of a digit in a row share 1 candidate with 18 causes,
and 3 candidates with each of 3 causes: the places of the digit in the three boxes of the row. The
places of a digit in a box share 1 candidate with 9 causes and 3 candidates with each of 6 causes.
So the first turn makes three kinds, and no later turn makes more:

- the 81 causes of the cells,
- the 162 causes of the rows and of the columns,
- the 81 causes of the boxes.

The rows and the columns are one kind, because the graph is the same with the rows and the columns
exchanged. The rule knows no cell, no row and no box. It gives the same kinds for the causes in
another order. For a Latin square (a Sudoku with no boxes) it finds one kind: there the cells, the
rows and the columns look the same in the graph. Each training finds its causes from the answers of
its puzzles, and each of the trainings here finds the 324 causes of the rules of Sudoku and these
three kinds.

## 2. The net

`relayed.Rule` is the rule of the guess as a normal program, and `relayed.wire` gives the model its
neurons. For one candidate, with K kinds (3 for Sudoku):

1. **Counters.** A cause with n candidates has 8 counters, one for each k from 2 to 9: n - k + 1, or
   0 if this is below 0. The counters have no weight that is learned.
2. **What the candidate reads:** 8 numbers for each kind. For each k, the sum of the counter k of
   its causes of this kind. For Sudoku that is 24 numbers: the counters of its cell, the sums for
   its row and its column, and the counters of its box.
3. **What the candidate sends** (second form only): 16 numbers. Each one is a sum of what it reads
   with weights, plus a bias, or 0 if this is below 0. A candidate that is not open sends 0.
4. **What a cause relays:** the sum of what its candidates send.
5. **What the candidate hears:** for each kind, the sum of what its causes of this kind relay. So it
   hears of the causes of the other candidates of its own causes. Example: the digit 5 in a cell
   hears, through its row, of each open candidate that is a 5 in this row, and with it of how many
   candidates the cell, the column and the box of that candidate have.
6. **Marks.** A mark is a sum of what the candidate reads and hears with weights, plus a bias, or 0
   if this is below 0. The fit starts with 48 marks.
7. **Cost and levels.** The cost is a sum of the marks with weights. 15 rising levels cut the cost
   into 16 classes, as in `guess_learned`.

The guess is the first open candidate of the best class that an open candidate has. Each weight is a
whole number, and no sum of the rule is above 2**52 in size, so the model and a normal program get
the same guess. **The net that reads only** has no step 3 to 5: its marks read 24 numbers. **The net
that also hears** has each step: its marks read 24 + 3 x 16 = 72 numbers.

In the model, a candidate has neurons for what it sends, for its marks and for its levels, and a
cause has neurons for its counters and for what it relays. The guess has its last change 11 rounds
after a change of the candidates, 3 rounds later than with the score of `guess_learned`: the search
of this model waits 3 rounds longer for a rest. The rest of the search and its memory in the
synapses do not change.

## 3. The training

`costed.learned_rule` runs 3 turns. A turn, with the numbers of `costed.NUMBERS`:

1. A search runs for each of 1,000 puzzles of the seed, chosen at random: the same puzzles in each
   turn. In the first turn its guesses are random. In a later turn they are those of the score of
   the turn before. Each state in which a search makes a guess is kept.
2. In 8,000 of the kept states, chosen at random, candidates are the first guess of a search. The
   later guesses of such a search are as in step 1. Up to 6 candidates of each group of a state are
   tried: a rare kind of candidate is tried too.
3. Gradient descent fits the weights of the net, in 12,000 steps with the rule of Adam, each step
   with 1,024 states. Each tried candidate has a **target** and a **share**. The **loss** of a state
   is the sum, over its tried candidates, of the share times the square of: the cost that the net
   gives the candidate, less its target. This difference first loses its mean in the state. A state
   has a number of its own, which says how hard it is, so only the differences of the candidates of
   one state count.
4. The weights become whole numbers, each layer with a scale of its own.
5. 15 levels cut the cost into 16 classes. The costs of the open candidates of the states are first
   put into about 512 bins, and a bin counts as its largest cost. The levels are those that lose
   least against a class for each bin.

**The two forms of the loss** (`costed.targets_of`).

| | First loss (`loss=state`) | Second loss (`loss=group`) |
|---|---|---|
| The target of a tried candidate | The logarithm of the cost of its search | The same, plus a number of its group. With it, the mean of the targets of a group is the logarithm of the mean cost of the group |
| The share of a tried candidate | 1 by the number of the tried candidates of its state | 1 by the number of the tried candidates of its group |
| What counts the same | Each state | Each group of each state. A state counts by the number of its groups |

The first loss has two faults.

- **It takes the logarithm of single costs.** The cost of one search has a long tail: a few searches
  are very long. Example: a candidate with the costs 2 and 200 has a mean cost of 101, and a search
  pays the mean. The mean of the two logarithms is the logarithm of 20. So the first loss takes a
  candidate whose costs spread much for cheaper than it is.
- **It counts each state the same.** A state early in a search has many groups, and a guess there
  decides most of the cost of the search. With the first loss it counts as much as a late state with
  two groups.

For a net that reads only, each candidate of a group gets the same cost. Its second loss is then the
loss of the targets of `guess_learned` (the logarithm of the mean cost of each pattern of a state,
with each pattern of a state counted once), with the groups in the place of the patterns, plus a
number that does not depend on the net: the spread of the targets inside the groups. With the layout
by hand, the groups are the patterns of `guess_learned`. With the layout from the graph, the box is
a kind of its own, and a pattern is one group or more (section 5). Inside a group, the differences
of the targets are those of the logarithms of the costs, so a net that hears can fit them.

The training reads the puzzles and the causes that their answers give. It reads no teacher. Its
searches are plain searches, written by hand. A search stops at 20,000 guesses: no search of these
runs reached this limit. The puzzles of a seed, the searches of its first turn and the puzzles of
its check are those of `experiments/guess_learned` with the same seed. So two trainings here with
the same seed, the same net and two losses have the same costs in their first turn.

**Another training than in `guess_learned`.** That training gives each pattern of four numbers one
value, as a table, and fits the net to the table. With a net that hears, two candidates that read
the same can have other costs: there is no table. So here the net is fitted to the costs of the
tried candidates themselves.

**Choices.** Each choice was made with searches of the puzzles of the check of the seed 0, and these
runs are not in this folder. Before the trainings, with a first form of the code: the first loss,
the number of the classes, and the number of the steps of a fit (3,000 or 12,000). After the
trainings with the first loss: the second loss, among three forms, with fits to recorded costs of
searches of the seed 0. The numbers of the puzzles, of the states, of the tried candidates and of
the marks are those of `guess_learned`. No run compared other numbers of what a candidate sends.

The first turn of a training keeps 187,282 to 209,722 states. A later turn of a net that also hears,
with the second loss, keeps 14,295 to 25,221: its searches are shorter. The 108 turns of the six
logs ran 107,877,212 searches of a first guess. The table has the part of the loss that a fit takes
away, in the turns 1 and 2, against a net that gives each candidate the same cost. A fit takes away
a small part of the loss: the cost of one search has much chance in it.

| Net | First loss | Second loss |
|---|---|---|
| Control: layout by hand, reads only | 10.6% to 11.6% | 8.2% to 9.3% |
| Layout from the graph, reads only | 11.1% to 12.3% | 9.4% to 10.3% |
| Layout from the graph, also hears | 15.1% to 18.8% | 12.6% to 15.0% |

The whole numbers change the loss of a turn by 0.03% at most. Against a class for each bin of step
5, the 16 classes lose 0.00273 at most as a mean of the states of a turn, as a logarithm of a cost.
This number is for the bins, and each bin of a state counts once: no run measured it for each cost
of each candidate.

## 4. 81 cells: the puzzles of the checks, and the two bars

`train.py` runs the training with 6 seeds. A seed reads 2,000 puzzles of the first half of
`data/train.csv`, and it searches 2,000 puzzles of the second half with the score of each turn: the
puzzles of its check. Each search ends with one digit in each cell and with no conflict: with the
causes of the seed, a correct grid with the clues. The table has the guesses taken back with the
score of the last turn. The learned score is that of the last turn of the same seed in
`experiments/guess_learned/logs/train_full.log` and `train_more.log`, on the same puzzles.

| Rule | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean |
|---|---|---|---|---|---|---|---|
| Present model | 111,320 | 105,807 | 111,504 | 102,699 | 104,035 | 109,528 | 107,482 |
| Four classes | 58,567 | 54,818 | 55,749 | 53,578 | 53,529 | 56,790 | 55,505 |
| Learned score (`guess_learned`) | 53,111 | 54,386 | 53,342 | 48,265 | 52,994 | 50,940 | 52,173 |
| First loss: control | 71,857 | 66,329 | 67,787 | 63,947 | 65,844 | 69,534 | 67,550 |
| First loss: reads only | 60,120 | 57,796 | 59,478 | 58,022 | 56,193 | 60,770 | 58,730 |
| First loss: also hears | 31,068 | 29,088 | 26,284 | 27,948 | 25,856 | 27,043 | 27,881 |
| Second loss: control | 50,805 | 53,414 | 50,069 | 50,966 | 49,931 | 52,796 | 51,330 |
| Second loss: reads only | 46,838 | 47,925 | 49,935 | 46,990 | 48,464 | 47,552 | 47,951 |
| Second loss: also hears | 27,300 | 25,717 | 23,744 | 26,450 | 24,803 | 25,934 | 25,658 |

The control has the layout by hand and reads only (section 5). The two other nets have the layout
from the graph.

- **The first loss: the first bar is missed, the second is met.** The net that reads only has +12.6%
  against the learned score as a mean, and it is behind in 6 of the 6 trainings. The net that also
  hears is below the net that reads only in 6 of the 6 trainings, by 52.5% as a mean.
- **The second loss: both bars are met.** The net that reads only has a mean of 47,951, 8.1% fewer
  guesses taken back than the learned score, and it is ahead in 6 of the 6 trainings. The net that
  also hears has 25,658: it is below the net that reads only in 6 of the 6 trainings, by 46.5% as a
  mean.
- **The net that also hears against the learned score:** 50.8% fewer guesses taken back with the
  second loss, and 53.8% fewer than the four classes. With the second loss the net that also hears
  takes back 8.0% fewer guesses than with the first, as a mean, and fewer in 6 of the 6 trainings.
- **Two trainings differ by several percent.** Among the six nets that also hear, with the second
  loss, the worst takes back 15.0% more guesses than the best one. The score of the turn 1 takes
  back fewer guesses than that of the last turn in 2 of the 6 trainings with the second loss, and in
  3 of 6 with the first. The bars are for the last turn: no run chose a turn with puzzles of a
  check.

The means of the turns:

| Net | Turn 0 | Turn 1 | Turn 2 |
|---|---|---|---|
| First loss: control | 72,680 | 68,162 | 67,550 |
| First loss: reads only | 67,298 | 59,944 | 58,730 |
| First loss: also hears | 42,414 | 28,943 | 27,881 |
| Second loss: control | 67,007 | 52,600 | 51,330 |
| Second loss: reads only | 62,189 | 48,843 | 47,951 |
| Second loss: also hears | 41,026 | 26,126 | 25,658 |

The puzzles of the check of the seed 0 chose numbers of the training and the second loss (section
3), so the column of the seed 0 is no fair measure. The trainings with the second loss ran after the
first results were known. Section 6 has puzzles with which no choice was made.

## 5. The control: the layout by hand with this training

The first bar compares two things at a time: the layout and the training. `train.py` with
`kinds=cell` is a control with the layout of `guess_learned` and the steps of the training of
section 3 (`logs/train_cell.log` and `logs/group_cell.log`). Its net reads only, and its kinds are
chosen by hand as in `guess_learned`: the causes of a cell are one kind, and each other cause is of
a second kind (`relayed.cell_kinds`). So its marks read the 16 numbers that the net of
`guess_learned` reads.

**The layout changes two things together.** It says which causes share their weights. It also says
the groups of a turn: a group has the open candidates of a state that read the same, and a turn
tries up to 6 candidates of each group. With the layout by hand, the groups are the patterns of
`guess_learned`. With the layout from the graph, a pattern is split where the boxes differ. So the
control tries fewer candidates. In the first turn of the seed 0, the two have the same 8,000 states,
and the control has 1,069,813 first guesses where the layout from the graph has 1,101,892. With the
second loss, the targets and the shares of a net are those of its own groups. No run has the weights
of one layout with the groups of the other.

- **The first loss was the weaker training.** With the same layout, the control has +29.5% against
  the learned score as a mean (67,550 and 52,173).
- **The second loss.** With the second loss the control has a mean of 51,330: -1.6% against the
  learned score, where the first loss has +29.5%. It takes back fewer guesses than the learned score
  in 4 of the 6 trainings.
- **With the same steps of the training, the layout from the graph is ahead.** The net that reads
  only takes back 13.1% fewer guesses than the control with the first loss, and 6.6% fewer with the
  second. It is ahead in 6 of the 6 trainings with the first loss, and in 6 of 6 with the second.
  The graph gives the boxes weights and groups of their own, and the layout by hand does not. The
  runs do not say how much of the difference each of the two gives.

The training of `guess_learned` and the training here with the second loss still differ: that one
fits a net to a table of the values of the patterns, and this one fits a net to the costs
themselves. No run here has the net that reads the kinds of the graph with the training of
`guess_learned`, which is possible for a net that reads only.

## 6. 81 cells: puzzles with which no choice was made

`logs/fresh.log` has searches with the score of the last turn of each training on another draw of
puzzles of the second half of the file: 20,000 puzzles, chosen at random with another seed, less the
550 that are in one of the two draws of the searches of `experiments/guess_learned` or are puzzles
of a check of one of the six seeds. That leaves 19,450 puzzles. No training and no search of a check
or of a choice of this experiment or of that one read them, and no choice of either was made with
them: the run was made once, after the choices. One run of that experiment did read 2,021 of them,
and they are not left out: its last model run (`experiments/guess_learned/logs/model_full.log`),
which has 199,391 puzzles of the second half. That run compared the model with the plain search of
its score, and no choice of this experiment was made with it. The rule of the present model takes
back 1,048,234 guesses, and the four classes 554,016. The table has the guesses taken back, and in
brackets the difference to the four classes.

| Score | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---|---|---|---|---|
| Learned score (`guess_learned`) | 490,255 (-11.5%) | 525,348 (-5.2%) | 530,359 (-4.3%) | 490,844 (-11.4%) | 543,466 (-1.9%) | 490,280 (-11.5%) |
| First loss: control | 674,249 (+21.7%) | 649,062 (+17.2%) | 673,024 (+21.5%) | 650,971 (+17.5%) | 659,993 (+19.1%) | 668,082 (+20.6%) |
| First loss: reads only | 572,735 (+3.4%) | 564,563 (+1.9%) | 570,984 (+3.1%) | 569,772 (+2.8%) | 571,341 (+3.1%) | 566,860 (+2.3%) |
| First loss: also hears | 291,778 (-47.3%) | 278,145 (-49.8%) | 265,367 (-52.1%) | 276,083 (-50.2%) | 251,648 (-54.6%) | 273,092 (-50.7%) |
| Second loss: control | 478,638 (-13.6%) | 517,551 (-6.6%) | 500,785 (-9.6%) | 521,595 (-5.9%) | 507,217 (-8.4%) | 509,057 (-8.1%) |
| Second loss: reads only | 446,936 (-19.3%) | 459,023 (-17.1%) | 470,829 (-15.0%) | 464,900 (-16.1%) | 477,667 (-13.8%) | 449,166 (-18.9%) |
| Second loss: also hears | 257,477 (-53.5%) | 250,335 (-54.8%) | 234,346 (-57.7%) | 261,641 (-52.8%) | 242,790 (-56.2%) | 265,348 (-52.1%) |

- **The nets that also hear, second loss:** 52.1% to 57.7% fewer guesses than the four classes, and
  45.9% to 55.8% fewer than the learned score of the same seed. Each of the six takes back fewer
  guesses than each of the six learned scores. The worst of the six takes back 13.2% more than the
  best one.
- **The nets that read only, second loss:** 6 of the 6 take back fewer guesses than the learned
  score of the same seed, and 6 of the 6 fewer than the four classes. With the first loss: 0 and 0
  of the 6.
- **The two losses:** the second loss takes back fewer guesses than the first in 6 of the 6
  trainings for the net that also hears, in 6 of 6 for the net that reads only, and in 6 of 6 for
  the control.
- **The layouts:** the net that reads only takes back fewer guesses than the control of the same
  seed in 6 of the 6 trainings with the second loss, and in 6 of 6 with the first.

## 7. The model with a net that also hears

`model.py` builds the model with the score of the last turn of a seed (`circuit.build(3, score=...)`
with a `relayed.Rule`) and runs it on the 19,450 puzzles of section 6. It also runs the present
model and the model with the four classes (`logs/model_full.log`). The scores are those of the nets
that also hear, with the second loss, of the seeds 0 to 2: no run has the model with a score of the
seeds 3 to 5, with a net that reads only, or with a net of the first loss. The model with a net is
large and its runs are slow, so the run has these puzzles and not the 200,000 of `guess_learned`.

| Model | Neurons | Edges | Guesses taken back | Rounds | Active outputs |
|---|---|---|---|---|---|
| present | 12,178 | 243,700 | 1,048,234 | 64,713,775 | 3.18% |
| four classes | 17,204 | 294,817 | 554,016 | 37,231,083 | 4.06% |
| net of the seed 0 | 80,172 | 4,861,469 | 257,477 | 21,206,435 | 6.07% |
| net of the seed 1 | 80,172 | 4,867,301 | 250,335 | 20,746,914 | 5.22% |
| net of the seed 2 | 80,172 | 4,870,217 | 234,346 | 19,719,941 | 5.69% |

- **Each answer is right.** Each of the 19,450 runs of each model stops by itself with a grid that
  is a correct Sudoku and has the clues.
- **The model makes the guesses of the plain search.** For the first 2,000 puzzles, the script
  compares each guess and each guess taken back with the plain search that guesses with the score
  (`costed.rule_search`): the same for 2,000 of 2,000 puzzles, for each of the three scores. And for
  all 19,450 puzzles, the model takes back 257,477, 250,335 and 234,346 guesses with the three
  scores: the numbers of the plain searches of section 6.
- **Fewer guesses and fewer rounds.** Against the model with the four classes: 53.5% to 57.7% fewer
  guesses taken back, and 43.0% to 47.0% fewer rounds. Against the present model: 75.4% to 77.6%
  fewer guesses taken back.
- **More neurons.** The model has 4.7 times the neurons of the model with the four classes, and the
  model with a learned score of `guess_learned` has 44,351 to 49,454 neurons. A candidate has 16
  neurons for what it sends, 48 for its marks and 15 for its levels, and a cause has 8 counters and
  16 neurons for what it relays. The last column has the share of the neurons with an output above 0
  in a round, as a mean of the runs.

## 8. 16 cells

A made-up puzzle of 16 cells with one answer needs no guess. So the training runs for puzzles with
few clues, made from the answers of the puzzles of the seed, as in `guess_learned`: most such
puzzles have many answers, a search ends with the first full grid that it finds, and few of its
guesses are taken back. So the table has the guesses of the 2,000 puzzles of a check, with the score
of the last turn of a net that also hears (`logs/train_small.log` and `logs/group_small.log`). The
graph of the causes of 16 cells has three kinds too: 16 causes of cells, 32 of rows and columns, and
16 of boxes.

| Seed | Present model | Four classes | Learned score (`guess_learned`) | First loss | Second loss |
|---|---|---|---|---|---|
| 0 | 5,825 | 5,110 | 3,468 | 3,180 | 3,270 |
| 1 | 6,004 | 5,312 | 3,537 | 3,283 | 3,282 |
| 2 | 6,033 | 5,305 | 3,561 | 3,285 | 3,294 |

With the second loss the nets need 36.0% to 38.2% fewer guesses than the four classes, and 5.7% to
7.5% fewer than the learned score of the same seed. With the first loss: 37.8% to 38.2% and 7.2% to
8.3%. The second loss needs fewer guesses than the first in 1 of the 3 trainings: at 16 cells it is
no better.

`logs/model_small.log` has the model with the three scores of the first loss, on 2,000 made-up
puzzles. It has 7,727 neurons with each of them, and the model with the four classes 1,744. Each run
of each model ends with a correct grid, and the model makes the guesses of the plain search with its
score for 2,000 of 2,000 puzzles. It needs 35.2% to 35.4% fewer guesses than the model with the four
classes. No run has the model of 16 cells with a score of the second loss.

## 9. What is by hand, and what is open

Two limits of the trained models of this repository are the measure here: a teacher gives the
targets, and people choose the layout with knowledge of the rules.

- **No teacher, as before.** The targets are costs that plain searches measure, from puzzles and
  their answers. This part is the same as in `guess_learned`.
- **From the graph now: which causes share their weights.** A rule finds the kinds, and it would
  find them for another task whose rules are causes.
- **From the graph now: what a candidate reads and hears.** It reads the causes that it is in, and
  it hears through them. No line of the net says "cell", "row" or "box", and none says "four".
- **Still by hand: the form of the net.** Counters of a cause, one step of hearing and no second
  one, the numbers to send, the marks, a sum, and levels. The measurements say that the one step
  helps. No run has a second step.
- **Still by hand: the frame.** The form of a cause (a set of candidates with exactly one in the
  answer), the plain search that measures a cost, the order of the candidates in a class, the
  examples (states of searches, and which candidates are tried), the form of the loss and of the
  levels, the way to whole numbers, and the numbers of `costed.NUMBERS`.
- **Still outside the model: the training.** Gradient descent runs on a net outside the model, and a
  program writes the neurons from the weights. A training that runs in the model itself is not here.
  `experiments/guess_inside` has the next step: the model has the neurons of the net first, and the
  module of the inner neurons trains the guess and gives the model its weights. The descent there
  still runs on a copy of the net.
- **Open: the loss.** The second loss was chosen among three forms with the puzzles of one check. No
  run here compares more forms with more puzzles.
- **Open: the spread.** Two trainings differ by several percent, and the last turn is not always the
  best one (section 4). No run here has more turns, more states or a mean of some scores.
- **Open: more puzzles for the model.** No run here has the model with a net that hears on more than
  19,450 puzzles, or on each of the 3,831,994 puzzles of `data/train.csv`.

## 10. How to run

`runs.sh` has the runs of the logs of this folder, in their order. `run.sh` runs one script and
writes its output to a log whose first line is the command. The scripts say their arguments and the
lines of their output at their top. The runs are in the dev container. The fit of a training is on
the graphics card, and each search and each run of the model is on the processor.

```
./run.sh group_hear train.py size=full seeds=0,1,2,3,4,5 loss=group workers=20 device=cuda
./run.sh fresh searches.py \
    logs=group_hear,group_read,group_cell,train_hear,train_read,train_cell \
    learned=train_full,train_more seed=2 skip=1000:20000,1001:20000 workers=40
./run.sh model_full model.py log=group_hear seeds=0,1,2 seed=2 \
    skip=3,4,5,1000:20000,1001:20000 puzzles=20000 compare=2000 threads=24
```

A run of `train.py` with no argument `loss` has the first loss: the logs `train_*.log` are of such
runs. The run `fresh` has `seed=2` for another draw, and `skip=1000:20000,1001:20000`: the two draws
of `experiments/guess_learned`, which are those of a check with the seeds 1000 and 1001. The run
`model_full` has the same puzzles: its `skip` also has the seeds 3 to 5, whose scores it does not
run. Two fits with the same seed on two machines do not give the same numbers exactly, so another
machine gives other scores than those of the logs.
