# A learned score for the guess

**Short result.** The model of `experiments/guess_causes` chooses its guess with four classes of
candidates, and a person chose them. The count of `experiments/guess_turns` makes classes from
patterns, and a person chose the form of a pattern and its cap. Here gradient descent learns a
**score**: a small net that reads how many candidates each of the four causes of a candidate has,
and gives the candidate a cost. No class is given, and no cap. 15 levels cut the cost into 16
classes, and the guess is the first candidate of the best class that a candidate of the state has. A
program writes the net into the model as neurons, so the model makes this guess itself.

A training reads puzzles of the first half of `data/train.csv`, and each measure is on puzzles of
its second half. Six trainings, each with other puzzles, are measured on 19,645 puzzles that no
training and no check of this experiment read, and with which no choice of it was made. A plain
search with the score of the last turn takes back 501,573, 529,130, 533,944, 492,501, 543,961 and
495,907 guesses. The four classes that a person chose take back 553,396, and the rule of the present
model 1,079,043. So the learned scores take back 1.7% to 11.0% fewer guesses than the four classes,
and 49.6% to 54.4% fewer than the rule of the present model. Each of the 6 trainings is ahead of the
four classes. The scores of two trainings differ by several percent, so one training does not say
how large the gain is.

An earlier draw of 19,955 puzzles gives the same picture: the three first trainings take back 4.2%
to 9.8% fewer guesses than the four classes, and three more trainings, on 19,898 of these puzzles,
-11.0%, -2.2% and -10.7% against them. The form of the loss was chosen with this draw, so it is no
fair measure of the chosen form: the puzzles above are another draw. On the earlier draw, the
counted classes of `experiments/guess_turns` take back 1.1% to 5.4% more than the four classes.

The model was run with the scores of the three first trainings. It has 44,351, 47,267 and 49,454
neurons for them. The model with the four classes has 17,204, and the present model 12,178. On
199,391 puzzles that no training read, each run of each model ends with a correct grid that has the
clues. The model with a learned score takes back 4.4% to 10.6% fewer guesses than the model with the
four classes, and it needs 5.1% to 10.0% fewer rounds. For each of the first 2,000 puzzles it makes,
guess by guess, the guesses of the plain search with its score.

At 16 cells, on puzzles with few clues, the learned scores need 32.1% to 33.4% fewer guesses than
the four classes.

A person still chose what the net reads: the number of the candidates of each of the four causes.
Section 9 has the list.

## The words

- A **candidate** is one digit in one cell that the search has not removed. A **state** says which
  candidates are alive.
- The **search** removes candidates with two rules until nothing changes. Then it makes a **guess**:
  one candidate becomes the only one of its cell. If a conflict shows later, the search **takes the
  guess back**: the state before the guess comes again, without this candidate. The number of the
  guesses taken back says how long a search is.
- A **cause** is a set of candidates of which the answer has exactly one: the candidates of one
  cell, or the places of one digit in one row, in one column or in one box. Each candidate is in
  four causes: that of its cell, and three others. The causes come from puzzles and their answers
  (`answers.causes`), with no table of the rows, the columns and the boxes.
- The **pattern** of a candidate has four numbers: the number of the candidates of its cell, and the
  numbers of the candidates of its three other causes, in rising order. Example: the digit 5 is a
  candidate of a cell with 2 candidates. Its row has 2 places left for a 5, its column has 3, and
  its box has 6. The pattern is `2:236`. Here a pattern has no cap: 81 cells have 960 patterns. The
  score gives two candidates with one pattern the same cost.
- The **cost** of a first guess in a state is the number of the guesses of a search that starts at
  the state with this guess, and ends with a full grid or with no guess left to take back. The
  training measures it. The **cost of the score** is the number that the net gives a candidate.
- A **turn** is one round of the training: searches, measured costs, a fit. The searches of a turn
  guess with the score of the turn before.
- The **rule of the present model** (`circuit.build(3)`): the first cell with 2 candidates, or the
  first cell with more if no cell has 2.
- The **four classes** are those of `choice.py`, in the order that the count of
  `experiments/guess_causes` gave. A person chose them.
- A **teacher** is the rule function of the normal search program. No training of this folder reads
  it.

## 1. The score

`scored.Score` is the net. For one candidate:

1. **Counters.** A cause with n candidates has 8 counters, one for each k from 2 to 9: n - k + 1, or
   0 if this is below 0. So the counter k is above 0 if the cause has k candidates or more. The
   counters have no weight that is learned.
2. **What the net reads:** 16 numbers. The 8 counters of the cell of the candidate, and for each k
   the sum of the counter k of its three other causes. The three other causes share their weights:
   the cost does not depend on which of them is the row, the column or the box.
3. **Marks.** A mark is a sum of the 16 numbers with weights, plus a bias, or 0 if this is below 0.
   The fit starts with 48 marks.
4. **Cost.** The cost is a sum of the marks with weights. Each weight is a whole number.
5. **Levels.** 15 rising levels cut the cost into 16 classes. The class of a candidate is the number
   of the levels that its cost is above.

The guess is the first candidate of the best class that a candidate of the state has: the first in
the order of the cells, and then of the digits. `scored.wire` gives the model neurons for each step:
counters for each cause, marks and levels for each candidate, and neurons that pick the first
candidate of the best class. The search and its memory in the synapses do not change. A level costs
one neuron for each candidate, so a class for each cost would be a model with far more neurons.

## 2. The training

`learned.learned_score` runs 3 turns. A turn, with the numbers of `learned.NUMBERS`:

1. A search runs for each of 1,000 puzzles of the seed, chosen at random: the same puzzles in each
   turn. In the first turn its guesses are random. In a later turn they are those of the score of
   the turn before. Each state in which a search makes a guess, and which has candidates of 2 or
   more patterns, is kept.
2. In 8,000 of the kept states, chosen at random, up to 6 candidates of each pattern are the first
   guess of a search. The later guesses of such a search are as in step 1. A state gives each of its
   patterns a **target**: the logarithm of the mean of these costs.
3. Each pattern gets a **value**: the least squares answer of target = number of the state + value
   of the pattern. A state has a number of its own, which says how hard it is. So a value says how
   much a pattern costs against the other patterns of the same states.
4. Gradient descent fits the weights of the net to the values, in 64,000 steps with the rule of
   Adam. The loss is the mean square of value less cost. A pattern counts with the number of its
   states, and one number more for each pattern does not count.
5. The weights become whole numbers. The largest weight of a mark becomes 256, and its weights and
   its bias are rounded. The weights of the cost are fitted again for the rounded marks, and rounded
   with a unit of 1,048,576 for a cost of 1: a cost of the whole numbers is about 1,048,576 times a
   cost of the fit. A mark that is the same for each pattern is left out: it says nothing about two
   candidates.
6. The 15 levels are those that lose least against a class for each cost: in each state, the mean
   cost of the patterns in the class of the cheapest one, less the cost of the cheapest one.

The training reads the puzzles and the causes that their answers give. It reads no teacher. Its
searches are plain searches, written by hand. A search stops at 20,000 guesses: no search of these
runs reached this limit.

In the 9 turns of the three trainings (`logs/train_full.log`): the first turn keeps 186,582 to
202,000 states, and a later turn 27,662 to 36,135. The states of a turn have 445 to 486 of the 960
patterns. The turns ran 8,727,660 searches of a first guess. The loss is 0.017 to 0.096 for a net
that gives each pattern one cost, 0.00038 at most after the fit, and 0.00040 at most with whole
numbers. 23 to 32 of the 48 marks are left. Against a class for each cost, the 16 classes lose
0.00021 at most as a mean of the states of a turn, as a logarithm of a cost. No log has the largest
loss of one state.

## 3. 81 cells: the puzzles of the checks

`train.py` runs the training with 3 seeds. A seed reads 2,000 puzzles of the first half of
`data/train.csv`, and it searches 2,000 puzzles of the second half with the score of each turn: the
puzzles of its check. The answers of the puzzles of each seed give 324 causes, and they are the
causes of the rules of Sudoku. Each search ends with one digit in each cell and with no conflict:
with these causes, a correct grid with the clues. No search compares it with the answer of the file.
The table has the guesses taken back.

| Seed | Rule | Marks | Guesses taken back | Against the four classes |
|---|---|---|---|---|
| 0 | present model | | 111,320 | +90.1% |
| 0 | four classes | | 58,567 | |
| 0 | turn 0 | 27 | 67,462 | +15.2% |
| 0 | turn 1 | 31 | 56,364 | -3.8% |
| 0 | turn 2 | 23 | 53,111 | -9.3% |
| 1 | present model | | 105,807 | +93.0% |
| 1 | four classes | | 54,818 | |
| 1 | turn 0 | 32 | 66,948 | +22.1% |
| 1 | turn 1 | 31 | 54,501 | -0.6% |
| 1 | turn 2 | 27 | 54,386 | -0.8% |
| 2 | present model | | 111,504 | +100.0% |
| 2 | four classes | | 55,749 | |
| 2 | turn 0 | 27 | 62,570 | +12.2% |
| 2 | turn 1 | 29 | 51,890 | -6.9% |
| 2 | turn 2 | 30 | 53,342 | -4.3% |

The choices of this experiment were made with searches of these puzzles: the target, the form of the
loss, the numbers of the marks and of the steps, the whole numbers and the levels. So these numbers
are no fair measure. The next sections have other puzzles.

## 4. 81 cells: puzzles that no training read

`searches.py` searches 19,955 other puzzles of the second half of the file with the score of each
turn of each seed. They are 20,000 puzzles, chosen at random, less the 45 that are also puzzles of a
check of the seeds 0 to 2: the puzzles of the same section of `experiments/guess_turns`. No training
of this experiment read them. 57 of them are puzzles of a check of the seeds 3 to 5, and one choice
was made with them: the form of the loss (section 5). Section 6 has puzzles with neither. Other
experiments of this repository read some of them: `experiments/guess_causes/logs/model_all.log` has
a run of each puzzle of the file. Each search ends with a correct grid, as above. The rule of the
present model takes back 1,087,032 guesses, and the four classes 565,560. The table has the guesses
taken back with the learned scores, and in brackets the difference to the four classes
(`logs/searches_full.log`).

| Score | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Turn 0 | 649,020 (+14.8%) | 671,628 (+18.8%) | 658,245 (+16.4%) |
| Turn 1 | 551,070 (-2.6%) | 538,671 (-4.8%) | 537,673 (-4.9%) |
| Turn 2 | 510,377 (-9.8%) | 535,778 (-5.3%) | 541,702 (-4.2%) |
| Counted classes, cap 4 (`guess_turns`) | 595,859 (+5.4%) | 571,942 (+1.1%) | 586,392 (+3.7%) |

`logs/train_more.log` has three more trainings, with the seeds 3, 4 and 5, and
`logs/searches_more.log` the searches with the score of their last turn. The puzzles are the 19,955
less the 57 that are puzzles of a check of these seeds: 19,898 puzzles. The rule of the present
model takes back 1,083,967 guesses of them, and the four classes 563,957.

| Score | Seed 3 | Seed 4 | Seed 5 |
|---|---|---|---|
| Turn 2 | 501,668 (-11.0%) | 551,537 (-2.2%) | 503,661 (-10.7%) |

- **With the learned score, each of the 6 trainings is ahead of the four classes.** The three
  trainings of the first table take back 4.2% to 9.8% fewer guesses with their last score. The three
  of the second table: -11.0%, -2.2% and -10.7% against the four classes.
- **The later turns give better scores.** The score of the turn 0 comes from searches that guess at
  random after the first guess, and it takes back 14.8% to 18.8% more guesses than the four classes.
  In 2 of the 3 trainings the turn 2 takes back fewer guesses than the turn 1.
- **Two trainings differ by several percent.** The three trainings of the first table read other
  puzzles and are measured on the same ones. The score of one seed takes back 6.1% more guesses than
  that of another seed. And in 1 of them the last turn is no better than the turn before it. So one
  training does not say how large the gain is, and a difference of this size between two forms of
  the training is not a result.

## 5. A control: states near the best pattern

The guess of a state is a candidate of its best class: one of its cheaper patterns. So a first form
of the loss gave a state more weight for a pattern whose value is near the best value of the state:
no more than 0.05 above it. `train.py` with `near=50` runs this form: such a state counts 51 times
for the pattern. The table has the guesses taken back with the score of the last turn on the 19,955
puzzles (`logs/searches_full_near.log`).

| Loss | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Each state counts the same (`near=0`) | 510,377 (-9.8%) | 535,778 (-5.3%) | 541,702 (-4.2%) |
| States near the best pattern count more (`near=50`) | 577,478 (+2.1%) | 584,944 (+3.4%) | 556,873 (-1.5%) |

In 3 of the 3 trainings the form with `near=50` takes back more guesses than the simple form, and 2
of its 3 trainings are behind the four classes. The trainings of one form differ by several percent
too, so three trainings do not say how large the difference of the two forms is. The runs show no
gain from the more complex loss, and the training has the simple one.

On the puzzles of the checks of section 3, the form with `near=50` takes back more guesses in 2 of
the 3 trainings. The simple form became the form of the training with the table above. So the 19,955
puzzles chose between two forms, and they are no fair measure of the form that they chose. The next
section has one.

## 6. 81 cells: puzzles that no choice was made with

`logs/fresh_full.log` and `logs/fresh_more.log` have searches with the score of the last turn of
each of the six trainings on another draw of puzzles of the second half of the file: 20,000 puzzles,
chosen at random with another seed, less the 355 that are in the draw of section 4 or are puzzles of
a check of one of the six seeds. That leaves 19,645 puzzles. No training and no check of this
experiment read them, and no choice of it was made with them: the two runs were made once, after the
choices. The rule of the present model takes back 1,079,043 guesses, and the four classes 553,396.

| Score | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---|---|---|---|---|
| Turn 2 | 501,573 (-9.4%) | 529,130 (-4.4%) | 533,944 (-3.5%) | 492,501 (-11.0%) | 543,961 (-1.7%) | 495,907 (-10.4%) |

Each of the 6 trainings is ahead of the four classes: they take back 1.7% to 11.0% fewer guesses.
For each training, the difference to the four classes is within 0.9 points of that on the puzzles of
section 4. So the gain is no effect of the choice of the loss with those puzzles.

## 7. The model with a learned score

`model.py` builds the model with the score of the last turn of each seed (`circuit.build(3,
score=...)`) and runs it on 199,391 puzzles of the second half of the file: 200,000 puzzles, chosen
at random, less the 609 of the checks of the seeds 0 to 2. No training of this experiment read them.
It also runs the present model and the model with the four classes (`logs/model_full.log`). The runs
are for the scores of the seeds 0 to 2: no run has the model with a score of the seeds 3 to 5.

| Model | Neurons | Edges | Guesses taken back | Rounds | Active outputs |
|---|---|---|---|---|---|
| present | 12,178 | 243,700 | 10,707,303 | 661,215,721 | 3.18% |
| four classes | 17,204 | 294,817 | 5,612,364 | 377,860,253 | 4.05% |
| score of the seed 0 | 44,351 | 1,175,623 | 5,018,225 | 340,109,455 | 3.92% |
| score of the seed 1 | 47,267 | 1,323,610 | 5,297,361 | 354,185,175 | 4.23% |
| score of the seed 2 | 49,454 | 1,426,399 | 5,364,928 | 358,439,925 | 4.49% |

- **Each answer is right.** Each of the 199,391 runs of each model stops by itself with a grid that
  is a correct Sudoku and has the clues.
- **The model makes the guesses of the plain search.** For the first 2,000 puzzles, the script
  compares each guess and each guess taken back with the plain search that guesses with the classes
  of the score (`patterns.rule_search`): the same for 2,000 of 2,000 puzzles, for each of the three
  scores.
- **Fewer guesses and fewer rounds.** Against the model with the four classes: 4.4% to 10.6% fewer
  guesses taken back, and 5.1% to 10.0% fewer rounds. Against the present model: 49.9% to 53.1%
  fewer guesses taken back.
- **More neurons.** The model has 2.6 to 2.9 times the neurons of the model with the four classes:
  marks and levels for each of the 729 candidates. The last column has the share of the neurons with
  an output above 0 in a round, as a mean of the runs.

## 8. 16 cells

A made-up puzzle of 16 cells with one answer needs no guess. So the training runs for puzzles with
few clues, made from the answers of the puzzles of the seed. Each puzzle has a chance of its own,
from 10% to 30%, and each of its cells is a clue with this chance: most such puzzles have many
answers. The puzzles of the check are 2,000 puzzles with few clues, made in the same way with other
random numbers. The clues of the two are drawn apart, and a puzzle can be in both: one with no clue
is such a puzzle. No run counts these puzzles. A search ends with the first full grid that it finds,
and few of its guesses are taken back. So the table has the guesses (`logs/train_small.log`).

| Seed | Present model | Four classes | Turn 0 | Turn 1 | Turn 2 |
|---|---|---|---|---|---|
| 0 | 5,825 | 5,110 | 3,476 | 3,468 | 3,468 |
| 1 | 6,004 | 5,312 | 3,537 | 3,556 | 3,537 |
| 2 | 6,033 | 5,305 | 3,561 | 3,561 | 3,561 |

The learned scores need 32.0% to 33.4% fewer guesses than the four classes, from the first turn on.
The model with a learned score has 3,548, 3,676 and 3,932 neurons for the three scores, and the
model with the four classes 1,744. On 2,000 made-up puzzles (`logs/model_small.log`), where each
puzzle has a chance of its own from 10% to 45% and each of its cells is a clue with this chance,
each run of each model ends with a correct grid, and the model with a learned score makes the
guesses of the plain search with its score for 2,000 of 2,000 puzzles. It needs 28.8% to 28.9% fewer
guesses than the model with the four classes.

## 9. What is by hand, and what is open

- **By hand: what the net reads.** The net reads the number of the candidates of each of the four
  causes of a candidate, as counters, and the three other causes share their weights. The causes
  themselves come from the answers. The net does not find which numbers of a state to read.
- **By hand: the frame.** The plain search that measures a cost, the order of the candidates in a
  class, the form of the target and of the loss, the way to whole numbers and to levels, and the
  numbers of `learned.NUMBERS`.
- **Learned:** the weights of the marks and of the cost, and with them which candidates are in one
  class and the order of the classes.
- **The cost is measured by plain searches, and not by the model.** A search of the training starts
  in a state of a search with a first guess that is given, and its later guesses are random or those
  of the score of the turn before. No run compares the model with such a search. The runs of section
  7 compare the model with a plain search that starts at the clues of a puzzle and guesses with the
  score of the model: the same guesses for 2,000 of 2,000 puzzles, for each of three scores. A
  training that runs the model itself is not here.
- **Two trainings differ by several percent.** Section 4 has the size, and the trainings of section
  5 show it too. No run here has more turns, more states, a mean of some scores, or a choice of the
  best turn with puzzles of a check.
- **Each puzzle of the file.** No run here has the model with a learned score on each of the
  3,831,994 puzzles of `data/train.csv`.

## 10. How to run

`runs.sh` has the runs of the logs of this folder, in their order. `run.sh` runs one script and
writes its output to a log whose first line is the command. The scripts say their arguments and the
lines of their output at their top. Each run is on the processor, in the dev container.

```
./run.sh train_full train.py size=full seeds=0,1,2 workers=40
./run.sh searches_full searches.py log=train_full puzzles=20000 workers=40
./run.sh model_full model.py log=train_full puzzles=200000 compare=2000
```

The runs of section 6 have `seed=1` for another draw, and `skip=3,4,5,1000:20000`: the checks of
three more seeds, and the 20,000 puzzles of the draw with the seed 0, which is that of a check with
the seed 1000.
