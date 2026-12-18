# The classes of the guess from a count in turns

**Short result.** The model that chooses its guess with the four causes of a candidate
(`experiments/guess_causes`) has four classes of candidates, and a person chose them. Here a count
makes the classes. It gives each candidate a pattern: the number of the candidates of each of its
four causes. It measures what a first guess with each pattern costs, and it puts the patterns in the
order of this cost. A pattern starts a new class if the count is sure that it costs more than a
pattern of the class so far. The count runs in turns: after the first turn, its searches guess with
the classes of the turn before.

On 19,955 puzzles of the second half of `data/train.csv`, which no count and no check of this
experiment read, the classes of the last turn take back 595,859, 571,942 and 586,392 guesses: three
counts, each with other puzzles. The four classes that a person chose take back 565,560, and the
rule of the present model 1,087,032. So the counted classes take back 1.1% to 5.4% more guesses than
the four classes, and 45.2% to 47.4% fewer than the rule of the present model. They do not beat the
four classes.

Two more results. The classes of the first turn alone, whose searches guess at random, take back
31.7% to 32.8% more guesses than the four classes: in each of the three counts, the later turns give
better classes. And the patterns of these counts have numbers up to 4. With numbers up to 6, two of
the three counts take back 1.1% to 1.3% more guesses than the four classes, and one takes back 14.9%
fewer.

At 16 cells, on puzzles with few clues, the counted classes need 29.9% to 33.0% fewer guesses than
the four classes.

No model has these classes. This experiment has plain searches only, which are written by hand, and
no training by gradient descent ran here.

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
  numbers of the candidates of its three other causes, in rising order. A number above the **cap**
  counts as the cap. Example: the digit 5 is a candidate of a cell with 2 candidates. Its row has 2
  places left for a 5, its column has 3, and its box has 6. With the cap 4, the pattern of this
  candidate is `2:234`, and the 4 stands for 4 or more. With the cap 4 there are 30 patterns.
- A **rule** of the guess is a list of **classes**, the best first. A class is a list of patterns.
  The guess is the first candidate of the best class that a candidate of the state has: the first in
  the order of the cells, and then of the digits.
- The **cost** of a first guess in a state is the number of the guesses of a search that starts at
  the state with this guess, and ends with an answer or with no guess left to take back.
- The **rule of the present model** (`circuit.build(3)`): the first cell with 2 candidates, or the
  first cell with more if no cell has 2. As classes: each pattern of a cell with 2 candidates, then
  each other pattern.
- The **four classes** are those of `choice.py`, in the order that the count of
  `experiments/guess_causes` gave: `both`, `cell`, `place`, `open`. A person chose them.
- A **teacher** is the rule function of the normal search program. No count of this folder reads it.

## 1. The count

`patterns.counted_classes` runs 4 turns. A turn, with the numbers of `patterns.NUMBERS`:

1. A search runs for each of 1,000 puzzles. In the first turn its guesses are random. In a later
   turn they are those of the classes of the turn before. Each state in which a search makes a
   guess, and which has candidates of 2 or more patterns, is kept.
2. In 8,000 of the kept states at most, chosen at random, up to 6 candidates of each pattern are the
   first guess of a search. The later guesses of such a search are as in step 1. A state gives each
   of its patterns the mean of the logarithm of these costs.
3. Each pattern gets a **value**: the least squares answer of mean = number of the state + value of
   the pattern. A state has a number of its own, which says how hard it is. So a value says how much
   a pattern costs against the other patterns of the same states. A pattern that fewer than 30
   states have gets no value, and a state with fewer than 2 of the other patterns counts no more.
4. The patterns are put in the order of their values. The first one starts a class. Each next
   pattern is compared with each pattern of the last class, in the states that have both, if 30
   states or more have both. It starts a new class if the count is sure that it costs more than one
   of them: the mean of the differences is more than 3 times its error. Else it is in the last
   class. A pattern with no value is in no class: the rule has it in its last class.

The error is that of a mean of states that do not depend on each other. Many states of a count come
from one search, so the rule of 3 errors is a rule of thumb: it does not say how sure a class is for
other puzzles. The count reads the puzzles and the causes that their answers give. It reads no
teacher. A search stops at 20,000 guesses: no search of these runs reached this limit.

## 2. 81 cells: the puzzles of the checks

`count.py` runs the count with 3 seeds. A seed reads 2,000 puzzles of the first half of
`data/train.csv`, and it searches 2,000 puzzles of the second half with the classes of each turn:
the puzzles of its check. The answers of the puzzles of each seed give 324 causes, and they are the
causes of the rules of Sudoku. Each search ends with one digit in each cell and with no conflict:
with these causes, a correct grid with the clues. No search compares it with the answer of the file.
The table has the guesses taken back (`logs/count_full.log`).

| Seed | Rule | Classes | Guesses taken back | Against the four classes |
|---|---|---|---|---|
| 0 | present model | 2 | 111,320 | +90.1% |
| 0 | four classes | 4 | 58,567 | |
| 0 | turn 0 | 15 | 77,706 | +32.7% |
| 0 | turn 1 | 16 | 61,008 | +4.2% |
| 0 | turn 2 | 19 | 62,261 | +6.3% |
| 0 | turn 3 | 17 | 61,459 | +4.9% |
| 1 | present model | 2 | 105,807 | +93.0% |
| 1 | four classes | 4 | 54,818 | |
| 1 | turn 0 | 14 | 73,312 | +33.7% |
| 1 | turn 1 | 16 | 59,483 | +8.5% |
| 1 | turn 2 | 16 | 55,536 | +1.3% |
| 1 | turn 3 | 17 | 56,224 | +2.6% |
| 2 | present model | 2 | 111,504 | +100.0% |
| 2 | four classes | 4 | 55,749 | |
| 2 | turn 0 | 15 | 71,166 | +27.7% |
| 2 | turn 1 | 14 | 56,057 | +0.6% |
| 2 | turn 2 | 15 | 57,998 | +4.0% |
| 2 | turn 3 | 14 | 58,026 | +4.1% |

The first turn keeps 193,668 to 214,065 states of its 1,000 searches, which guess at random. A later
turn keeps 28,743 to 39,085: the searches with classes are much shorter. The 12 turns ran 7,708,197
searches of a first guess. Each turn has each of the 30 patterns in a class.

The choices of this experiment were made with searches of these puzzles: the cap, the number of the
turns, and the rule that ends a class. So these numbers are no fair measure. The next section has
puzzles that no count and no check of this experiment read.

## 3. 81 cells: puzzles that no count read

`searches.py` searches 19,955 other puzzles of the second half of the file with the classes of each
turn of each seed. They are 20,000 puzzles, chosen at random, less the 45 that are also puzzles of a
check. No count of this experiment read them, and no choice of it was made with them. Other
experiments of this repository read some of them: `experiments/guess_causes/logs/model_all.log` has
a run of each puzzle of the file, and the checks of `experiments/answer_targets` have other puzzles
of the second half. Each search ends with a correct grid, as above. The rule of the present model
takes back 1,087,032 guesses, and the four classes 565,560. The table has the guesses taken back
with the counted classes, and in brackets the difference to the four classes.

| Classes | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Cap 4, turn 0 | 746,283 (+32.0%) | 744,826 (+31.7%) | 751,316 (+32.8%) |
| Cap 4, turn 1 | 596,448 (+5.5%) | 599,973 (+6.1%) | 574,711 (+1.6%) |
| Cap 4, turn 2 | 606,212 (+7.2%) | 566,079 (+0.1%) | 594,676 (+5.1%) |
| Cap 4, turn 3 | 595,859 (+5.4%) | 571,942 (+1.1%) | 586,392 (+3.7%) |
| Cap 3, turn 3 | 684,080 (+21.0%) | 687,083 (+21.5%) | 739,899 (+30.8%) |
| Cap 6, turn 3 | 572,940 (+1.3%) | 481,067 (-14.9%) | 571,676 (+1.1%) |

- **The later turns give better classes.** The classes of the turn 0 come from searches that guess
  at random after the first guess. At 81 cells, in each of the three counts, one more turn takes
  most of the difference to the four classes away, and the turns after it change little. A likely
  cause, which no run here tests alone: a first guess that is cheap before random guesses is not the
  cheapest before the guesses of a good rule. A turn changes the states of the count and its later
  guesses together.
- **The counted classes with the cap 4 do not beat the four classes.** Each of the three counts is
  behind them, by 1.1% to 5.4%.
- **The cap counts.** With the cap 3 a pattern says only if a cause has 2 candidates or more than 2,
  and the classes take back 21.0% to 30.8% more guesses than the four classes. The four classes read
  no more than this of a cause, so the cap 3 could give them: the count does not find them. With the
  cap 6 a turn has 171 to 174 patterns. Two of its three counts take back 1.1% to 1.3% more guesses
  than the four classes, and one takes back 14.9% fewer.
- **One count says little about a few percent.** The three counts read other puzzles and are
  measured on the same ones. With the cap 6, the classes of one seed take back 19% more guesses than
  those of another seed. So a difference of a few percent between two rules of this table is not a
  result.

## 4. 16 cells

A made-up puzzle of 16 cells with one answer needs no guess. So the count runs for puzzles with few
clues, made from the answers of the puzzles of the seed. Each puzzle has a chance of its own, from
10% to 30%, and each of its cells is a clue with this chance: most such puzzles have many answers.
The puzzles of the check are 2,000 puzzles with few clues, made in the same way with other random
numbers. A Sudoku of 16 cells has 288 answers only, so a check has answers that a count has too. The
clues of the two are drawn apart, and a puzzle can be in both: one with no clue is such a puzzle. No
run counts these puzzles. A search ends with the first answer that it finds, and few of its guesses
are taken back. So the table has the guesses (`logs/count_small.log`).

| Seed | Present model | Four classes | Turn 0 | Turn 1 | Turn 2 | Turn 3 |
|---|---|---|---|---|---|---|
| 0 | 5,825 | 5,110 | 3,680 | 3,597 | 3,506 | 3,582 |
| 1 | 6,004 | 5,312 | 3,580 | 3,613 | 3,607 | 3,607 |
| 2 | 6,033 | 5,305 | 3,604 | 3,552 | 3,589 | 3,552 |

The counted classes need 28.0% to 33.0% fewer guesses than the four classes, from the first turn on.
Their best classes are not those of 81 cells: in each of the three counts, the pattern `4:444` is in
one of the two best classes of the last turn. It is a cell with 4 candidates whose other causes have
4 candidates too. A likely cause, which the logs do not show for this pattern alone: in a puzzle
with many answers, such a guess is seldom wrong. The first two of the four classes (`both`, `cell`)
have candidates of a cell with 2 candidates only. The answers of the puzzles of each seed give 64
causes, and they are the causes of the rules of the Sudoku of 16 cells.

## 5. The classes of a count

The 17 classes of the last turn of the seed 0 at 81 cells, the best first:

| Class | Patterns |
|---|---|
| 0 | `2:234`, `2:244` |
| 1 | `2:233`, `3:244` |
| 2 | `4:244`, `3:234` |
| 3 | `2:223`, `2:224`, `4:234` |
| 4 | `3:233`, `2:344`, `2:444` |
| 5 | `2:222`, `2:334` |
| 6 | `2:333` |
| 7 | `4:233` |
| 8 | `3:223`, `3:224` |
| 9 | `3:222` |
| 10 | `4:224`, `4:223`, `4:222` |
| 11 | `3:344` |
| 12 | `3:334`, `3:333` |
| 13 | `3:444`, `4:344` |
| 14 | `4:444` |
| 15 | `4:334` |
| 16 | `4:333` |

The best patterns have a cell with 2 candidates and exactly one other cause with 2 candidates: the
class `both` of the four classes. This count cuts it into two classes: it puts `2:233` behind
`2:234` and `2:244`. The three counts agree on the first patterns: in each one, `2:234` and `2:244`
are in the best class of the last turn.

## 6. What is by hand, and what is open

- **By hand:** the form of a pattern and its cap, the plain search, the order of the candidates in a
  class, the rule that ends a class, and the numbers of the count. The causes come from the answers.
- **The classes are in no model.** `circuit.build` keeps the four classes of `choice.py`. A model
  with counted classes needs neurons that read the numbers of a pattern.
- **The value of a pattern comes from means of logarithms of costs.** A state gives each of its
  patterns the mean of the logarithms of its costs. The value is what the pattern adds to these
  means in the least squares answer, with the mean of the values at 0. A rule is measured by the sum
  of its guesses taken back, where a long search counts more than in such a mean. No count of this
  folder has another mean.
- **The count does not beat the choice of a person at the cap 4.** At 81 cells it gives classes that
  are a few percent behind, with no class given to it. A score that gradient descent learns, with no
  cap, is in `experiments/guess_learned`.

## 7. How to run

`runs.sh` has the runs of the logs of this folder, in their order. `run.sh` runs one script and
writes its output to a log whose first line is the command. The scripts say their arguments and the
lines of their output at their top. Each run is on the processor, in the dev container.

```
./run.sh count_full count.py size=full seeds=0,1,2 workers=24
./run.sh searches_full searches.py log=count_full puzzles=20000 workers=24
```
