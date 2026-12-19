# BDH Sudoku

This project trains a [Dragon Hatchling (BDH)](https://pathway.com/research/bdh-explainer) model on
the [Sudoku Extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme) dataset. It has a
Python package with the BDH implementation and notebooks for data exploration, error analysis and
interpretability. Scripts train and score the models.

This is an independent project. It is not affiliated with Pathway.

## Main result

The best model has an accuracy of 98.26% on the Sudoku Extreme test set after 2,048 steps. The
accuracy is the ratio of solved test puzzles to all test puzzles. The model solves a puzzle only if
all digits of its answer are correct.

The best model has 8,192 neurons and 2 layers. The weights of the best model are in the Hugging Face
repo [agostbiro/bdh-sudoku](https://huggingface.co/agostbiro/bdh-sudoku).

## Quick start

The project first did a basic hyperparameter search with models of 1, 2 and 4 layers. After that, it
continued the winner in a final run. The steps below train and score these models.

The project needs Docker, the NVIDIA Container Toolkit, the `devcontainer` command and GNU Make. It
also needs an NVIDIA graphics processing unit (GPU) with 16 GB of memory and native bf16 (bfloat16).
Run `make` on the host. The scripts of the project run in the dev container.

### 1. Make the dev container

```bash
make container
```

### 2. Download the data

This command downloads `train.csv` (about 719 MB) into the folder `data/` and tests its checksum:

```bash
make data
```

### 3. Make the split

This command makes a training set and two validation sets (selection and confirmation):

```bash
make split
```

### 4. Train the search models

This command starts the training script in the background. The script does the three search runs
with 1, 2 and 4 layers, one after another. The section [Training script](#training-script) tells how
to stop and restart it.

```bash
make train
```

### 5. Monitor the jobs

This command shows the status and the last messages each 30 seconds. Push Ctrl+C to stop the
display. The section [Training script](#training-script) tells what the status means.

```bash
make monitor
```

### 6. Score the search models

After the search, this command scores the three models on the selection set. The section
[Scores](#scores) tells how to find the winner.

```bash
make score ARGS=selection
```

### 7. Do the final run

This command continues the winner from update 50,000. The example uses the model with 2 layers.

```bash
make train CONFIG=configs/final_2.json
```

### 8. Score the final model

```bash
make score ARGS="selection final_2/named/update_00125000.pt"
```

The section [Scores](#scores) gives the next steps: the choice and the freeze of the official model
and its scores. The section [Results](#results) gives the commands that make the results and run the
results notebook.

## Environment

The dev container is the only supported setup. The [quick start](#quick-start) tells what it needs
and how to make it.

- `.devcontainer/devcontainer.json` gives the base image with its digest. It also gives the exact
  version of Python. `.devcontainer/devcontainer-lock.json` gives the digest of each dev container
  feature.
- `requirements.in` gives the direct packages. `requirements.lock` gives the version and the hashes
  of each package, also of the indirect packages.
- The package compiles a small C program with `gcc`. The Python feature installs `gcc` in the
  container.

This command makes a new container and installs the packages. If there is an old container of
this folder, the command first removes it.

```bash
make rebuild
```

After a change of `requirements.in`, this command makes `requirements.lock` again:

```bash
make lock
```

After a change of `requirements.lock` or of the container config, make a new container.

## Data and split

The project uses the dataset
[sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme), revision
`58942f96baeb572ca3127e2a9e9c70f330783d6b`. The exploration and the split use only `train.csv`. The
[quick start](#quick-start) has the command that downloads this file.

The split command in the [quick start](#quick-start) explores the data and makes the split. The
module `bdh_sudoku.split` describes the sets and has the rule and the draw.

The [data notebook](notebooks/data.ipynb) has the data exploration and the split. It reads
`train.csv` and the files in `data/split/`. This command runs the notebook from top to bottom in a
new kernel and saves its outputs:

```bash
make data-notebook
```

## Model

The module `bdh_sudoku.model` has the model and describes its calculation. The model uses the layers
of BDH-GPU from the initial [The Dragon Hatchling: The Missing Link between the Transformer and
Models of the Brain](https://arxiv.org/abs/2509.26507) paper.

It is not the exact BDH-GPU model of the paper. In the paper, a token reads only earlier tokens. In
this model, each cell reads all other cells.

The paper's model keeps a state of fixed size for each layer, from token to token. This model keeps
no such state. Between the steps, it keeps only two vectors for each cell: the current vector and
the first vector. A step uses 1, 2 or 4 layers. Each layer calculates its linear attention again
from the current vectors of all cells. As in the paper, all layers use the same weights. Thus the
number of parameters is the same with each layer count.

The model has 8,192 neurons. This gives it a number of parameters that is similar to
[TRM](https://arxiv.org/abs/2510.04871), the Tiny Recursive Model. The model has 6,317,056
parameters. That is 1.26 times TRM-MLP (5,028,866) and 0.93 times TRM-Att (6,828,034). To keep the
project short, this project did not test other sizes.

## Training

The module `bdh_sudoku.train` has the trainer. It describes the config files, the runs, the stops
and the files of a run. The folder `configs/` has these config files:

- `search_1.json`, `search_2.json` and `search_4.json` are for the search runs with 1, 2 and 4
  layers. Each run has 62,500 updates.
- Each of the files `final_1.json`, `final_2.json` and `final_4.json` continues one search run. The
  final run starts from the checkpoint at update 50,000 and ends at update 125,000.

This table has the main training settings.

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, betas 0.9 and 0.999, weight decay 0.1, gradient norm limit 1.0 |
| Learning rate | 0.001. It increases linearly for 1,000 updates and stays constant to update 50,000 (search runs) or update 100,000 (final run). After that, it decreases linearly toward 0.0001 at the end of the run. The last update uses 0.000100072 (search runs) or 0.000100036 (final run). |
| Averaged weights | Exponential moving average (EMA), decay `min(0.999, (1 + t) / (10 + t))`. `t` is the number of complete updates before this update. All scores use these weights. |
| Batch | 256 puzzles (4 groups of 64) |
| Number format | bf16 (bfloat16) autocast and `torch.compile` |
| Dropout | 0 |
| Data | Each use of a puzzle gets a new random Sudoku symmetry. The project permits no other augmentation. |

A run needs the GPU, `data/train.csv` and the split in `data/split/`. The trainer makes sure that
the split has the checksums in `bdh_sudoku.split`. For the runs of this project, use the training
script below. It also monitors the GPU and counts the time. This command starts one run with no
monitor:

```bash
make train-one CONFIG=configs/search_1.json
```

If a run stopped early and has a checkpoint, use the same command with `RESUME=1`. The run continues
from its last checkpoint.

### Training script

The module `bdh_sudoku.run_training` has the training script. It does the three search runs, one
after another, and it monitors the GPU. For each run, the script finds the last checkpoint. If the
run has no checkpoint, the run starts from its beginning. If the last checkpoint has all updates of
the run and its last progress score, the script skips the run. If not, the script uses `--resume`,
and the run continues from the last checkpoint. The trainer repeats the updates after this
checkpoint and a progress score that the stop interrupted. If all runs are complete, a new start
changes nothing, and the exit code is 0. Only one copy of the script can run at a time.

Steps 4 and 5 of the [quick start](#quick-start) have the commands that start the script in the
background and show its status. Some seconds after each start, make sure that the state is `running`
and the time is new. If the state is different or the time is old, read `runs/monitor/output.log`.
This file has the error messages of the script and the output of the trainer. During a run and its
stop, the script replaces the status file about each 15 seconds. If its state is `running` and its
time is more than 2 minutes old, the script is not active. The status file has only the active
warnings. The file `runs/monitor/messages.log` has all warnings.

After a stop, use the start command again, with no `USED_HOURS`. For a final run, give its config
file in `CONFIG`, for example `make train CONFIG=configs/final_2.json`.

This command stops the script and its run:

```bash
make stop
```

The script sends SIGTERM to the trainer and waits for its checkpoint. After that, the state is
`stopped`.

All jobs together can use 168 GPU hours. The script saves the total time in `runs/total_hours.json`,
and it stops a job before this limit. If other GPU jobs used time before the first run, give
this time for the first start. For 2 hours, use `make train USED_HOURS=2`. After that, the file has
this time. Do not give the time again. If the script cannot read the file, it stops with an error.
It does not start again from 0. During a job, the total also has a reserve of 195 seconds. If the
script dies during a job, the total can be up to about 195 seconds too high. If the trainer also
does not stop in 180 seconds, the total can be too low.

The temperature limits of the script are for the GPU of this project. The limit of this GPU is
88 °C. Thus `WARM` is 10 °C below this limit, and `HOT` is 3 °C below it. Before the first start on
a different GPU, use this command:

```bash
make gpu-limit
```

The sum of the two values is the limit of the GPU. If it is not 88 °C, change `WARM` and `HOT` in
the module to the same distances below the new limit. The script does not read the Xid errors of the
GPU driver, because the container cannot read the kernel log.

### Scores

The module `bdh_sudoku.score` has the functions for all scores. If all 81 digits of its answer are
correct, the model solves the puzzle. The progress scores are preliminary.

The module `bdh_sudoku.evaluate` has the evaluation script. It describes all scores, their files and
the freeze of the official model. If the training script is active, the evaluation script cannot
start. After the three search runs, this command scores their models on the selection set. It runs
in the background, as the training script does:

```bash
make score ARGS=selection
```

The status and the messages are in the same files as for the training script. After the last job is
complete, start the next job. After a stop, use the same command again. The results are in
`runs/scores/`, and Git ignores this folder.

The file `runs/monitor/messages.log` gives the number of solved random puzzles of each score. The
search model with the most solved random selection puzzles is the winner. If two models are equal,
the model with fewer layers wins. If the final model solves at least as many random selection
puzzles as the winner, it is the official model. If not, the search model of the winner is the
official model.

After the selection score of the final model, the jobs come in this order. For a background job,
give its arguments in `ARGS`, as in the command above. The examples use the model with 2 layers.

1. `make score ARGS="training search_2/named/update_00062500.pt"` scores the winner on 5,000
   training puzzles. If the final model is the official model, also use
   `make score ARGS="training final_2/named/update_00125000.pt"`.
2. `make freeze SCORE=NAME` freezes the official model in the foreground. `NAME` is the folder of
   its selection score in `runs/scores/`, for example `selection_final_2_125000_run1`.
3. `make freeze-analysis` saves the error analysis of the official model.
4. `make score ARGS=repeat`, `make score ARGS=confirmation`, `make score ARGS=symmetry` and
   `make score ARGS=more_passes` score the frozen model, one after another.
5. The official test is the last score. The project owner must approve it. After the approval,
   `make test-data` downloads
   [`test.csv`](https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/test.csv)
   into `data/`. Then `make score ARGS='test --approved "YYYY-MM-DD PERSON"'` does the test.
6. The section [Results](#results) gives the commands that make the public results and run the
   results notebook.

## Results

The module `bdh_sudoku.results` makes the public results from the files in `runs/`, `train.csv` and
the split. It uses only the central processing unit (CPU) and starts no training and no score. The
module describes the rules of the choice, the decisions of the project owner and the freeze of the
analysis code. This command saves the results in `results/`:

```bash
make results
```

The [results notebook](notebooks/results.ipynb) shows the results and the error analysis. This
command runs the notebook from top to bottom in a new kernel and saves its outputs:

```bash
make results-notebook
```

## Interpretability study

The [interpretability notebook](notebooks/interpretability.ipynb) shows the interpretability study
of the official model. The study asks six questions about how the model solves Sudoku puzzles. It
compares the official model with an untrained model of the same design. It uses only puzzles of the
final training set. The files in `results/interpretability/` are the public summaries of the study.
They have only values over sets of puzzles.

The GPU jobs write private job folders in `runs/interp/`. They need the dataset, the GPU, the
frozen official model and its training score. Steps 1 and 2 of the section [Scores](#scores) make
the training score and the freeze. Each job uses the lock and the GPU monitor of the training
script. The first command starts all jobs in the background, and `make monitor` shows their status.
Start the analysis only after the message "All study jobs are complete." The analysis makes the
public summaries on the CPU. The last command runs the notebook and saves its outputs:

```bash
make interpretability-jobs
make interpretability-analysis
make interpretability-notebook
```

The module `bdh_sudoku.interpretability.jobs` describes the jobs. The module
`bdh_sudoku.interpretability.summary` describes the summaries.

After the study, an exploratory test set y = 0 for the y neurons that are silent or rare. The
module `bdh_sudoku.interpretability.y_off` describes it. It needs the job folders of the study.
Its GPU jobs write private job folders in `runs/interp_extra/y_off/`. The first command starts them
in the background. Start the second command only after the message "All conditions are complete."
The second command writes the summary `results/interpretability/y_off.json`:

```bash
make interpretability-y-off
make interpretability-y-off-summary
```

The GPU jobs of the published summaries ran with the job code of commit f30fe67. At that commit,
the module had the path `src/bdh_sudoku/interp/`. The file `study.json` gives the checksums of
that job code. If the job folders come from that commit, the job script tells you to do job J0
again.

## Rule-based copy study

The [rule-based copy notebook](notebooks/rule_copy.ipynb) tests whether simple Sudoku rules explain
how the official model changes its answer grid from one step to the next. It compares a hard copy,
a soft copy and a small decision tree (fit on a grid-disjoint half of the sample) against two
baselines ("keep the current answer" and "second choice"). It uses only puzzles of the final
training set. The pre-registered measurement plan is in
[docs/rule_copy_plan.md](docs/rule_copy_plan.md), and the public summaries are in
`results/rule_copy/`. They contain only values over sets of puzzles.

The trace job writes private files in `runs/rule_copy/` and uses the lock and GPU monitor of the
training script when run on a GPU host:

```bash
make rule-copy-jobs
make rule-copy-analysis
make rule-copy-notebook
```

The module `bdh_sudoku.rule_copy.jobs` describes the trace job. The module
`bdh_sudoku.rule_copy.summary` describes the public summaries. The exploratory module
`bdh_sudoku.rule_copy.probabilistic` has the independent, human-readable probabilistic Sudoku rule
copy (2-layer BDH-inspired step transition rules, dual-memory standalone solver, and purely parallel
continuous reflection model). You can run the standalone solver directly without PyTorch or model
weights:

```bash
python -m bdh_sudoku.rule_copy.probabilistic --file data/train.csv --limit 10
```

## Backtracking model

The [backtracking notebook](notebooks/backtracking.ipynb) shows a second model. It is a model of
the BDH family that solves a Sudoku with a backtracking search inside the model. Nobody trained
it: the module `bdh_sudoku.backtracking.circuit` writes each weight. The last four parts of this
section have other rules for its guess. In the last two of them gradient descent learns the rule,
and a program still writes the rest of the model. This part of the project does
not use the split, the trained models or the rules of the official test. It never reads
`test.csv`. The parts of the search that know nothing about Sudoku are in
`bdh_sudoku.backtracking.parts` (see "Maze model" below).

- The state is the output of each neuron and one matrix of synapses. One round has four lines:
  the input over a graph of neurons, linear attention on the synapses, the gated output and the
  Hebbian rule. `bdh_sudoku.backtracking.kernel` has these lines.
- The model reads the puzzle as a sequence of 81 tokens, one token in each round. A token is the
  digit of a cell, 0 for an empty cell. Nothing outside the model sets a neuron. The Hebbian rule
  writes each clue to a synapse in the round of its token, and the token of the last cell starts
  the search.
- The memory of the search is in the synapses: the clues, the removed candidates, the list of
  what each level of the search removed, the guesses and the current level. At each rest of the
  search, the outputs of all neurons can be set to 0 and the model goes on from the synapses.
- The model stops by itself: when the grid is full, a round does not change the state. The model
  has no limit of rounds.
- The model has 12,178 neurons. It solves all 3,831,994 puzzles of `train.csv`. The model has no
  learned weights, thus each of these puzzles is a test puzzle for it.

The model reads a token in the way of the trained model of this project, with some differences:

| | Trained model | Backtracking model |
|---|---|---|
| Token | The digit of a cell, 0 for an empty cell | The same |
| Vector of a token | Digit embedding plus cell embedding | The same |
| Size and numbers | 256 learned numbers, then a LayerNorm | 28 whole numbers that a program wrote, no LayerNorm |
| From the vector to the neurons | A matrix and a ReLU, in each layer, on the current vector of each cell | A matrix (the encoder) and a ReLU, one time for each token |
| Time | All 81 tokens at the same time, one set of neuron activity for each cell | One token in each round, one set of neurons for the whole grid |
| How the cells meet | Attention between the cells in each layer | Each token with a digit writes a synapse, and the search reads the synapses |
| Later input | The vectors of the tokens are added again after each step | No input after the last token |

The activity of a token is added to the output y of the neurons and not to their input x. With
empty synapses, each gate of this model is closed, and an input to x could not start anything.

This command runs the model on all puzzles of `train.csv`. It uses only the CPU, with a fast form
of the round in C (`kernel.c`) that gives the same numbers. The script gives each puzzle a limit
of 4,000,000 rounds, so that it ends in a known time. It writes the result of each puzzle to
`runs/backtracking/train.npz` and the public summary to `results/backtracking/summary.json`:

```bash
make backtracking
```

This command runs the notebook. The notebook reads the public summary. It also runs the model on
some puzzles and compares the forms of the round:

```bash
make backtracking-notebook
```

The module `bdh_sudoku.backtracking.search` has the same search as a normal program. The tests
use it to check each guess of the model.

### A guess from the four causes of a candidate

The model above makes its guess in the first cell with 2 candidates. `circuit.build` can make a
second form of the model, with an order of the classes of `bdh_sudoku.backtracking.choice`. This
form chooses its guess with a rule that reads the four causes of each candidate: its cell, and
the places of its digit in the row, in the column and in the box. A cause with exactly 2
candidates is a pair, and the rule has four classes of candidates, by the pairs among the four
causes of a candidate. The classes are chosen by hand. Their order comes from a count over
puzzles and their answers (`answers.choice_costs`). The count runs plain searches with random
guesses, whose rules are the causes that the answers give, and it reads no teacher. 6 of 6
counts at 81 cells give the same order. A program writes the weights of the new neurons from
this order: no training ran. The search, its memory in the synapses and its timing do not
change. This form has 17,204 neurons. On 199,391 puzzles of the second half of `train.csv`, it
takes back 28.15 guesses for a puzzle and the model above 53.70 (47.6% fewer), it needs 42.9%
fewer rounds, and each answer is right. In a run of 1,992 puzzles with each of the 24 orders of
the classes, the model with this order takes back the fewest guesses. On each of the 3,831,994
puzzles of `train.csv`, this form ends with a right answer. The notebook, `make backtracking`
and the models of the later sections (the maze, SAT and the three tasks) use the model above.
`experiments/guess_causes/README.md` has the rule, the count and the runs.

### Classes of the guess from a count in turns

A person chose the four classes of the rule above. `bdh_sudoku.backtracking.patterns` lets a
count make the classes. It gives each candidate a pattern: the number of the candidates of each
of its four causes, up to a cap of 4. It measures what a first guess with each pattern costs,
and it puts the patterns in the order of this cost: a pattern starts a new class if the count is
sure that it costs more than a pattern of the class so far. The count runs in turns: after the
first turn, its searches guess with the classes of the turn before. It reads puzzles and their
answers, and no teacher. On 19,955 puzzles of the second half of `train.csv` that no count and
no check of this part read, the classes of three counts take back 1.1% to 5.4% more guesses than
the four classes, and 45.2% to 47.4% fewer than the rule of the model above. The classes of the
first turn alone, whose searches guess at random, take back 31.7% to 32.8% more than the four
classes. No model has the counted classes: this part has plain searches only, and no training
ran. `experiments/guess_turns/README.md` has the count and the runs.

### A learned score for the guess

The classes above come from a person, or from a count of patterns whose form a person chose.
`bdh_sudoku.backtracking.scored` has a small net that gives each candidate a cost. The net reads
how many candidates each of the four causes of the candidate has: no class is given, and no cap.
`bdh_sudoku.backtracking.learned` sets its weights by gradient descent, in turns, from the costs
of first guesses that plain searches measure. It reads puzzles and their answers, and no
teacher. `circuit.build(3, score=...)` writes the net into the model as neurons, so the model
makes the guess itself. On 19,645 puzzles of the second half of `train.csv` that no training and
no check of this part read, and with which no choice of it was made, plain searches with the
last scores of six trainings take back 1.7% to 11.0% fewer guesses than the four classes: each
of the six is ahead, and the scores of two trainings differ by several percent. The model was
run with the scores of three of the trainings, and has 44,351 to 49,454 neurons with them. On
199,391 puzzles that no training read, each of its runs ends with a correct grid that has the
clues, and it takes back 4.4% to 10.6% fewer guesses than the model with the four classes. A
person still chose what the net reads. `experiments/guess_learned/README.md` has the training
and the runs.

### A layout of the net from the graph of the causes

A person chose what the net above reads, and which causes share their weights.
`bdh_sudoku.backtracking.relayed` takes this layout from the graph of the causes: the candidates,
the causes, and which candidate is in which cause. A rule that knows no cell, no row and no box says
which causes are of one kind, and the causes of one kind share their weights: for Sudoku it finds
the cells, the rows with the columns, and the boxes. A candidate reads the causes that it is in, and
in a second form of the net it also hears what the other candidates of its causes send.
`bdh_sudoku.backtracking.costed` sets the weights by gradient descent, in turns, from the costs of
first guesses that plain searches measure, with no teacher. Two bars were stated before the
trainings ran: the net that reads only was to be no worse than the learned score above, and the net
that also hears was to be better than the net that reads only. With a first form of the loss, the
first bar is missed (+12.6% guesses taken back, as a mean of six trainings on the puzzles of their
checks) and the second is met. A control with the layout by hand says that the fault was in the
loss. With a second form of the loss, chosen after these results, both bars are met: the net that
reads only takes back 8.1% fewer guesses than the learned score above, as a mean of six trainings on
the puzzles of their checks, and the net that also hears takes back 50.8% fewer than the learned
score. On 19,450 puzzles of the second half of `train.csv` with which no choice of this part or of
the part above was made, and which no training and no search of a check of either read, plain
searches with the six nets that also hear take back 52.1% to 57.7% fewer guesses than the four
classes, and 45.9% to 55.8% fewer than the learned score above of the same seed. `circuit.build(3,
score=...)` writes such a net into the model as neurons. The model was run with three of the nets
and has 80,172 neurons. On the same puzzles, each of its runs ends with a correct grid that has the
clues, and it takes back 53.5% to 57.7% fewer guesses than the model with the four classes. A person
still chooses the form of the net and of the training, and the training runs outside the model: the
next part moves it into the module of the inner neurons. `experiments/guess_relayed/README.md` has
the layout, the training and the runs.

### The guess as a chain of the module of the inner neurons

The training of the net above ran outside the model, and a program built a model around each trained
net. Now the model for three tasks has the neurons of the net before a training, in a fixed form:
for each candidate 16 numbers to send, 48 marks and 15 levels. It has 89,139 neurons, against 21,145
with no net, and with no score its guess is the first open candidate. The module of the inner
neurons (below) trains the guess as one more chain of Sudoku, with a new method `cost`. The method
runs the training of `costed` with the puzzles and the answers of the chain, makes a table of
weights for each of the seven blocks of the net (`relayed.tables`), and checks in states of searches
that each neuron of these blocks has, with its table, the output of the learned rule. `inner.wire`
then puts the tables into the model: a training changes weights of the model, and no neuron. Three
bars and one comparison were stated before the runs. For each of six seeds, the training in the
module gives the score of the training above with the same seed, number for number: these are the
same trainings, and no new measure of the rule. No state of a check is wrong (0 of 3,600). On the
2,000 puzzles of the check of each seed, the model with the tables ends each run with a correct grid
that has the clues, and for each puzzle it makes, guess by guess, the guesses of the plain search
with the learned rule: it takes back 25,658 guesses as a mean of the six seeds. For the seed 0, the
model with the net takes back 162,796 guesses before its training and 27,300 after it, and the model
with no net takes back 111,320. The same counts hold with the learned weights of a saved run for the
other chains. One more run of the module trains the chains of Sudoku together, from 2,000
puzzles and their answers, for the seed 0: the model with its tables takes back the same 27,300
guesses. The search of a model with the net waits 3 rounds longer at each rest. On 3,000 mazes and
1,000 formulas, each model with the net still has the answer and each move or guess of the normal
programs, and the mean of the rounds of a run of a set is 5.0% to 19.4% higher. This part changes
where the weights of the guess come from. A person still chooses the form of the net, the numbers of
its neurons, and the numbers and the loss of the training. `experiments/guess_inside/README.md` has
the trainings and the runs.

### The block `naked` of Sudoku from puzzles and answers

The Sudoku of the model with the net has 13 blocks that learn: a block is a set of neurons with the
neurons that they read. The chains `writes`, `conflict` and `guess` have 12 of them. The last one,
`naked`, says that a candidate is the only one of its cell: the answer neurons read it, and so do
the neurons that remove candidates. Its learned weights still came from a training with the teacher,
the rule function of the normal search program (`trained.py`), and the model of the run above had
its hand-written weights. It is now a fourth chain of the module (`inner.ANSWER_NAKED`). It has no
inner neuron: each of its neurons has a target in each example. Its states are those of the two rule
chains: random states made from puzzles and their answers, and states with few candidates, which
need no puzzle. Its target comes from the causes that the answers give: the candidate is alive, and
no other candidate of the cause of its cell is. No two weights are shared: at 81 cells each of its
729 neurons can read each of the 729 candidates, and the training finds the 9 that it needs.

The chain is solved for each of 6 seeds at 16 cells and for each of 6 seeds at 81 cells: the
training gives whole numbers that are right in each example of its own (0 of 6,480,000 wrong at each
size) and in each example of the teacher (0 of 6,592,327 and 0 of 6,951,161), which is a check after
the training: its states with few candidates are those of the training again. Each time the table is
the hand-written one, weight for weight. At 16 cells the first training of a seed solves the chain.
At 81 cells it does for 3 of the 6 seeds: the module stopped 5 trainings at its first check, with
more than a tenth of the examples far from their targets, and the next training of the seed
followed, with other random batches of the same examples: 2, 2 and 4 trainings for the three other
seeds. In a control with no such stop, the first training solves the chain for each of the 6 seeds:
for this chain the stop comes too early. One run of the module trains the four chains together, for
the seed 0 at 81 cells and for three seeds at 16 cells. At 81 cells, the model with the tables of
the 13 blocks takes back the same 27,300 guesses on the 2,000 puzzles of its check, and it makes,
guess by guess, the guesses of the plain search.

So no state and no target of a training of this Sudoku comes from the teacher. Still by hand: the
sum that makes the target from the causes, in which the numbers of the candidates say which cause is
a cell, and each choice that the parts above name. The chain is for the model with the net. In the
model with no net, the blocks `naked` and `can_branch` of Sudoku are in no chain, and their learned
weights are still those of a training with the teacher. The formulas and the maze have chains
with no teacher since later steps: the parts "The formulas from formulas and their answers" and
"The maze from mazes and their ways out" below have them. Section 5 of
`experiments/guess_inside/README.md` has the runs.

## Maze model

The [maze notebook](notebooks/maze.ipynb) shows a third model. It is a model of the BDH family
that finds the way out of a maze with a depth-first search inside the model. Nobody trained it.
It answers one question: do the parts of the search of the backtracking model work on a second
task?

- The module `bdh_sudoku.backtracking.parts` has the parts that know nothing about a task: the
  start of a run, the facts in the synapses, the stack of levels, the detector of a rest and the
  stop. The backtracking model and the maze model call the same code.
- The module `bdh_sudoku.backtracking.maze` adds the maze. The four neighbor relations of the
  grid are edges of the graph, and the walls close them. A move is a guess that opens a level,
  and a dead end takes the move back.
- The model reads the maze as a sequence of tokens, one token in each round: free, wall, start
  or goal for each cell. The same code runs the rounds of the two models (`kernel.py` and
  `kernel.c`).
- The function `maze.escape` is the same search as a normal program. The model makes the same
  moves in the same order on all 222,000 random mazes of the comparison. 40,421 of these mazes
  have no way out. The grids have from 8 by 8 to 31 by 31 cells, and the models have from 1,621
  to 24,046 neurons.
- A model for a large grid also walks each smaller maze: the smaller maze goes into a corner of
  the grid, with walls around it.
- The way of the model is not always the shortest way. It is the way of a depth-first search
  that tries the directions in the order up, right, down, left.

This command compares the model with the program on the 222,000 mazes. It uses only the CPU and
writes the counts to `results/maze/summary.json`:

```bash
make maze
```

This command runs the notebook. The notebook reads the counts. It also runs the model on some
mazes and compares the forms of the round:

```bash
make maze-notebook
```

## SAT model

The [SAT notebook](notebooks/sat.ipynb) shows a fourth model. It is a model of the BDH family
that solves a SAT problem with a backtracking search inside the model. Nobody trained it. The
models for Sudoku and for the maze read a grid: each token has a fixed place, and the relations
between the cells are weights of the graph. The SAT model answers one question: does the same
search work with none of the two?

- The model reads a formula as a stream of tokens, one token in each round: the literals of
  each clause, a token that closes the clause, and a token for the end. A token has no place.
  The model counts the clauses by itself, and a stream can have any length.
- The weights are the same for each formula. No weight says which literal is in which clause.
  While the model reads, the Hebbian rule writes the formula to the synapses: a synapse for each
  pair of a clause and a literal, in two directions.
- The rule of the search is "a clause with one literal that is not false makes this literal
  true". The model reads it from the synapses by attention. One direction gives each clause the
  number of its literals that are not false. The other direction gives each literal the clauses
  in which it is the last one.
- The search is made of the parts of `bdh_sudoku.backtracking.parts`, with no change to them:
  the stack of levels, the entries of a level, the detector of a rest and the stop.
- The function `sat.dpll` is the same search as a normal program. The model makes the same
  guesses in the same order on all 262,000 random formulas of the comparison. 81,078 of these
  formulas have no solution. The formulas have from 10 to 50 variables and up to 240 clauses,
  and the models have from 577 to 2,679 neurons.
- One model takes each formula up to its numbers of variables and clauses.
- The search is the simplest backtracking search, with a fixed order of the guesses. It is slow
  on hard formulas, and a search can be too long for a computer: with n variables it can need
  about 2^n guesses. The programs that run the model hold each number in 64 bits.
- As means of the runs, about 4% of the neurons have an output and from 12% to 18% have an
  input. The BDH paper measures about 5% on a language model. This number is a measurement, not
  a part of the definition of the family.

This command compares the model with the program on the 262,000 formulas. It uses only the CPU
and writes the counts to `results/sat/summary.json`:

```bash
make sat
```

This command runs the notebook. The notebook reads the counts. It also runs the model on some
formulas and compares the forms of the round:

```bash
make sat-notebook
```

## Model for three tasks

The [shared model notebook](notebooks/shared.ipynb) shows a fifth model. It is one model of the
BDH family that does the three tasks of the models above: it solves a Sudoku, it finds the way
out of a maze, and it solves a SAT problem. Nobody trained it: the module
`bdh_sudoku.backtracking.shared` writes each weight. The three models above get a problem as
tokens that are made for their task. This model answers two questions: can one graph do the
three tasks with one search, and can it read each problem as plain text?

- The input is a text in ASCII. A token is one character, and the model reads one character in
  each round. A character has no place. The three kinds of text, each one on one line:

  ```text
  5 3 . . 7 . . . . 6 . . 1 9 5 . . .      (and so on: 81 symbols, a dot for an empty cell)
  . # . . . . # . # . S . . # G . # . # .
  BEGIN not-x1 x2 CLOSE not-x1 x3 CLOSE not-x2 not-x3 x4 CLOSE END
  ```

- The model counts the cells of a grid by itself. It reads the words `CLOSE`, `END` and `not-`
  letter by letter, and the number of a variable digit by digit. Of the word `BEGIN` it reads
  only the letter `B`, which opens the reading of a formula. While the model reads, the Hebbian
  rule writes the problem to the synapses.
- The text does not say which task it is. The model finds the task after the end of the text:
  in the first round after it for a formula, and one round later for a grid. A text that ends
  with the word `END` is a formula. A grid with the letter `S` is a maze, and a grid with no
  `S` is a Sudoku.
- The three tasks use one search. The stack of levels, the detector of a rest, the pulses of a
  guess and of a step back and the two ends are the same neurons for each task. Each task has
  its own rule neurons. In a run of one task, the rule neurons of the two other tasks have no
  output.
- The run of a task is the run of the model for this task alone, some rounds later: the same
  answer, and the same guesses or moves in the same order. One thing is different for the maze:
  the search waits 5 rounds at each rest, and the model for the maze alone waits 3 rounds.
- The model of the comparison is for a Sudoku of 9 by 9, a maze of 16 by 16, and formulas with
  up to 50 variables and 240 clauses. It has 21,145 neurons. The three models for one task with
  these sizes have 21,278 neurons together: this model has the search one time, and the reading
  of a text is new.
- This model solves all 3,831,994 puzzles of `train.csv`. On each of them, the run has the
  answer and the numbers of guesses of the backtracking model, and 84 rounds more: 80 rounds
  for the spaces of the text, and 4 rounds for the start of the search. For the first 2,000
  puzzles, each guess is the guess of the normal program `search.search`.
- The model makes the moves of the normal program `maze.escape` in the same order on all 222,000
  random mazes of the comparison. 40,421 of them have no way out. The 2,000 mazes of 31 by 31
  are larger than the grid of the model. A second model with a larger grid for the maze runs
  them. It has 40,180 neurons.
- The model makes the guesses of the normal program `sat.dpll` in the same order on all 262,000
  random formulas of the comparison. 81,078 of them have no solution. The program gets the 50
  variables of the model for each formula. 260,000 of the formulas are from sets with fewer
  variables. A variable that is in no clause has no value: the model and this program guess a
  value for it when the search comes to it.
- The model does not check the text. A text that ends in a wrong place starts no task. Other
  errors have no defined result: some wrong texts start a task. The sizes are in the weights: a
  smaller maze gets walls around it, and the search of a formula can guess values for
  variables that the formula does not use.
- A run takes more time than a run of a model for one task. In one measurement, it takes about
  1.5 times as long for a Sudoku, 2 times for a formula with 50 variables and 5 times for a
  maze of 16 by 16.
- As means of the runs, from 0.1% to 1.7% of the neurons have an output and from 1.3% to 5.0%
  have an input. The BDH paper measures about 5% on a language model. This number is a
  measurement, not a part of the definition of the family.

This command compares the model with the three programs. It uses only the CPU, it reads
`train.csv` and writes the counts to `results/shared/summary.json`:

```bash
make shared
```

This command runs the notebook. The notebook reads the counts. It also runs a small model on
one example of each task and compares the forms of the round:

```bash
make shared-notebook
```

## Trained rules of the model for three tasks

The [trained rules notebook](notebooks/trained.ipynb) shows a second version of the model for
three tasks. In the first version, a program writes each weight. Here a training finds the
weights of the rules of the three tasks (`bdh_sudoku.backtracking.trained`). The reading of the
text and the search stay written by hand: these are the parts that the three tasks share.

- **What the training learns.** The input weights of the rule neurons of each task: the edges
  of the graph gx that come to these neurons. A rule neuron says what follows from a state, if
  a state has a conflict, or which guess is the next one. In the model of the comparison, 236,102
  of the 272,679 edges of gx are learned (87%). The hand-written code gets these weights from
  tables: which cells are in one unit, which cells are neighbors, and the order of the guesses.
  A neuron that learns gets no such table. It can read each neuron of its source groups, and
  each of its weights is 0 at the start.
- **What stays written by hand.** The reading of the text, the search, the gates (gy), the
  places of the synapses (gs), and the inputs that the neurons of the memory get from the
  search. The choice of the groups that a rule neuron can read is by hand too.
- **The teacher** is the normal program of each task. It gives the number that each rule neuron
  must have in a state of the search. An example is one state. The training does not start
  from problems and answers only: the model learns the connections of a rule, and not the idea
  of the rule.
- **The examples** are of three kinds: the states of the searches of made-up problems, random
  states, and practice examples for a part of the rule neurons. In a state, the search of a
  maze is in one cell, and a Sudoku has one cell for the next guess at most. Most practice
  examples have many such cells at a time, and the rule of the program gives the answer. The
  training makes up its own problems. 24 of its 2,000 formulas are also formulas of the
  comparison: short ones, mostly the empty formula. No maze and no puzzle of the training is
  in the comparison.
- **The training** is gradient descent from weights of 0. The model needs whole numbers. Thus a
  second part of the training rounds the weights in each step. It stops when the rounded weights
  give each training example exactly.
- **The result.** The rule neurons of the model of the comparison learn in 24 blocks. A block
  is a set of rule neurons that learn from the same source groups. Each block gives each
  training example and each test example exactly. 18 blocks learned the hand-written weights:
  each weight is the same. The other 6 learned other weights that give the same numbers in
  each example. For example, a neuron does not learn a weight from a neuron that is 0 in each
  state. An example is a state. In the rounds between two states, one learned neuron of the
  Sudoku has other outputs than the hand-written one, and the runs stay the same.
- **The comparison.** The trained model runs the problems of the comparison of the model above.
  It solves all 3,831,994 puzzles of `train.csv`. On each of them, the run has the answer, the
  numbers of guesses and the number of rounds of the model with the hand-written weights. For
  the first 2,000 puzzles, each guess is the guess of the normal program. The model makes the
  moves of the normal program in the same order on all 222,000 mazes, and the guesses of the
  normal program in the same order on all 262,000 formulas. The 2,000 mazes of 31 by 31 need a
  second model, and its maze neurons have their own training.
- **What each kind of example is for.** An experiment trains each block again with a part of
  the kinds. With the states of searches only, 15 of the 24 blocks are wrong in some states of
  other searches. With the random states too, one block is: the one that chooses the digit of
  a guess of a Sudoku, in 20% of these states. Its training did not end: its weights are wrong
  in 19% of its own examples too. With the practice examples too, its training finds exact
  weights, and each block is exact in each test. The experiment has one run. It does not show
  if more steps find exact weights for this block without the practice examples.
- **Limits.** The teacher names the role of each neuron. The random states and the practice
  examples were designed with knowledge of the rules. Exact on examples is no proof, and no
  example shows the rounds between two states. The weights are for one size: another grid of
  the maze needs a new training. A training on a graphics card does not give the same numbers
  in each run, and the weights file of the repository is the record of this run.

This command compares the trained model with the three programs. It uses the weights of
`results/trained/weights.npz` and only the CPU, and it writes the counts to
`results/trained/summary.json`:

```bash
make trained
```

This command trains the weights again, on a graphics card if there is one, and then does the
comparison. It also writes `results/trained/training.json`. The new weights replace the old
files when the comparison ends:

```bash
make trained-again
```

This command does the experiment with the kinds of examples and writes
`results/trained/kinds.json`:

```bash
make trained-kinds
```

This command runs the notebook. The notebook reads these files. It also trains a small model
on the CPU and compares it with the three programs:

```bash
make trained-notebook
```

## Inner neurons: rule neurons that learn with no target

The [inner neurons notebook](notebooks/inner.ipynb) shows the next step of the training of the
rules. In the section above, the teacher gives each rule neuron a target in each example: the
number that the neuron must have. Thus the teacher names the role of each neuron. Here a part
of the rule neurons gets no target (`bdh_sudoku.backtracking.inner`).

- **Inner neurons.** A rule neuron keeps its target if a hand-written part of the model reads
  it: the search, the memory or the answer. This part needs a fixed meaning. Each other rule
  neuron is an inner neuron: only learned neurons read it, and no example says what it must
  say. One block is an exception: the `force` neurons of SAT keep their target, because each
  of them has its own gate to the memory. A chain is a set of blocks that learn together: one
  or more blocks of inner neurons, and the blocks with a target that read them. The model has
  6 chains: 3 of Sudoku, 1 of the maze and 2 of SAT. In the model of the comparison, 5,335 of
  the 9,119 rule neurons are in inner blocks. The training gave weights to 3,287 of them (see
  below).
- **Three methods.** In the run of this section, each chain has one of three methods of
  training. A fourth method has a run of its own, with the option `--shared` (below). 3
  chains have gradient descent on the error of the targets at the ends of the chain. The
  error goes back to the
  inner neurons through the weights between them (backpropagation). The training starts with
  4 times as many inner neurons as the model has places for them, and with random weights. A
  cost of the size of each weight removes the neurons that the examples do not need. A last
  part makes each weight a whole number. The 2 chains for a conflict have the method `build`,
  which uses no gradient. It makes one inner neuron after the other. Each new neuron starts
  from one example that is still wrong, and it keeps only the input weights that the examples
  need. At the end, each neuron that the examples do not need leaves. The chain for the cell
  of a guess of Sudoku has the method `derive` (next point). With each method, a chain is
  solved if its inner neurons fit into the places of the model, and its whole numbers give
  each training example exactly.
- **The method `derive`.** The chain for the cell of a guess has four blocks of inner neurons
  in three layers, and gradient descent on the whole chain gives up its inner neurons. The
  method takes the chain apart. First it finds which neurons with a target can share an
  inner neuron: these are the cells of the Sudoku, which no example names. For this, it makes
  states itself and asks the teacher for their targets. The two blocks that count the
  candidates of a cell do not learn weight by weight: the method tries a short list of
  settings, the same for each cell. This is an assumption about the rule. The neurons that
  pick the first cell then learn with gradient descent, each neuron alone, from targets that
  the method adds up from the targets at the end of the chain.
- **A fourth method, in a model of its own.** The module also has the method `shared`:
  gradient descent on a whole chain, in which each cell has the same weights. It takes no
  chain apart and has no list of settings. It solves the chain of the maze with each of 3
  sets of examples, in the small model and at 16 by 16: the training has 3 by 4 cells, and
  its weights go to a grid of each size. It solves the chain for the cell of a guess with
  each of 3 sets of examples, in the small model and at the full size. A part of its
  trainings of this chain fails: 15 of 36 solve it in the small model, and 7 of 12 at the
  full size. In an earlier version, 3 of 24 and 2 of 34 did, and one set at the full size
  was not solved after 24 trainings. Since then, the training chooses which kind of neuron
  does which work, the spare neurons leave one after the other while the training is
  right, and the chain has a smaller cost of the size of a weight. This cost fits the full
  size: the small model does better with the larger one. Models with these weights ran
  against the programs: the same moves on each of 6,000 mazes, for each of the 3 sets of
  examples, and, for each of the 3 sets of Sudoku, each of 191,600 puzzles of `train.csv`
  solved, with the guesses of the program in each of the 2,000 that the comparison reads.
  The method also has the four other chains of the model. Three of them are the hidden
  singles of Sudoku and the two chains of SAT. For these chains, each digit, each variable
  or each clause has the same weights: the order of the neurons says which neuron is of
  which digit, variable or clause. It solves each of the three with each of 3 sets of
  examples, in the small model and at the full size. The chain for a conflict of SAT trains with 8
  clauses, and its weights go to 240 clauses. With the 240 clauses, 14 of 24 trainings
  solve this chain and the 10 others stop in the search: none of 6 tested changes of one
  setting let each training pass. Models with these weights ran against the
  programs, for each of the 3 sets: the answer and the guesses of the program in each of
  10,000 formulas, and each of 191,600 puzzles of `train.csv` solved. The fourth chain
  is the conflict of Sudoku. With a digit as the place that has the same weights, no
  training solved it at 81 cells, and 14 of 18 trainings solved it in the small model (1
  of 18 before two changes of the training). Its places are now the causes of a conflict:
  the candidates of a cell, and those of a digit in a row, a column or a box. A state has
  a conflict if each candidate of one cause is gone. The method is not told the causes.
  It finds them by asking the teacher, as it does for the cell of a guess: about 380,000
  states at 81 cells. With these places, 18 of 18 trainings solved the chain in the small
  model, and 12 of 12 at 81 cells. For each of 3 sets of examples, a model with these
  weights solved each of 191,600 puzzles of `train.csv`, with the guesses of the program
  in each of the 2,000 that the comparison reads. In this chain, the search gives a large
  part of the rule, which candidates belong together, and the training gives the values
  of 45 kinds of weights. With the option `--shared`, the script trains each of the six
  chains with this method and puts the weights of each solved chain into one model. In
  each of 3 runs, with 3 sets of examples, each chain was solved: 8,187 of the 9,119
  rule neurons of the model have the weights of the run, and the other 932 are in no
  chain. A chain needed 1 to 3 trainings. In 7 of the 19 tables of these weights, the
  method gave the table of the training of the section above, number for number. In
  each run, the model solved each of the 191,600 puzzles of the sample of `train.csv`,
  and each run of a puzzle ended as the run of the hand-written model for Sudoku alone.
  In the 2,000 puzzles whose guesses the comparison reads, each guess was the guess of
  the program. The model made the moves of the program on each of 11,000 mazes, and the
  guesses of the program on each of 13,100 formulas. The 100 mazes of 31 by 31 of the
  sample have a second model, for which the chain of the maze trains again: it made the
  moves of the program on each of them. The weights of the first run are in
  `results/inner/shared_weights.npz`. Without this option, and without the option
  `--answers` of a point below, the script, its saved results and the notebook do not use
  the method (`experiments/shared_weights/README.md`).
- **A try with no teacher for the rules of Sudoku.** The scripts of `experiments/answer_targets`
  train the two rule chains of Sudoku with no target of the teacher. They are tries, and the
  module has taken a part of them: see the next point. A search reads the answers of puzzles and
  returns the sets of candidates of which each answer has exactly one. In each run with 150 to
  2,000 answers of 81 cells (3 seeds for each number), these were the 324 causes of a conflict:
  the cells, and each digit in each row, column and box. The search is told this form of a
  cause. It is not told what a row or a box is. The causes are the places with the same weights
  of the conflict chain, and they give its targets. With no question to the teacher and with no
  state of a search, 18 of 18 trainings in the small model and 12 of 12 at 81 cells were right
  in each example of the teacher. With states of the searches of the normal program too, the
  counts are the same. A model with the tables of each of these 24 trainings at 81 cells ran
  1,000 puzzles of `train.csv`: each run ended with a correct grid, with the answer of the
  hand-written model and with its numbers of guesses, of guesses taken back and of rounds of the
  search. With targets that come straight from the answer of each puzzle, 18 of 18 trainings in
  the small model and 19 of 24 at 81 cells were right in each example of the teacher. These runs
  have the causes as the places with the same weights, states of searches, and one new hand-made
  number: a weight of 0.1 for the examples whose target a rule cannot always find. The chain of
  the hidden singles learns from the causes too, with a hand-written rule that makes its targets
  from them. For each of 3 seeds in the small model and 3 at 81 cells, the first training was
  right in each example of the teacher, and a model at 81 cells with both learned rule chains,
  each trained with no state of a search, ran the 1,000 puzzles with the answers and the counts
  of the hand-written model. The target of the chain for the cell of a guess is the way of the
  search, with no row, no column and no box in it, and no answer says which cell a guess is for.
  A measurement with a plain search and no neuron tried other rules for this guess. A rule that
  guesses the candidate that is most often the digit of the answer is right in 60% of its
  guesses where a digit can be right, and the rule of the teacher in 49%. On 6,000 puzzles, the
  searches of that rule still take back 46% more guesses than those of the teacher. A search can
  count the cost of a first guess itself. A rule from a table of these costs takes back 48%
  fewer guesses than the rule of the teacher, and 47% fewer if random guesses are in the place
  of the rule of the teacher in the count. No neuron learns such a rule here: the chain for the
  guess reads the candidates of one cell, and the rule reads more. With what the chain reads,
  the cost of a first guess says one thing: if a guess is first for a cell with 2 candidates, or
  for a cell with more. At 81 cells it says a cell with 2 candidates, which is the rule of the
  teacher, and the chain learns the guesses of this order with no target of the teacher (the
  next point has the run). For the conflict chain, the tries also take one hand-made choice of
  the layout away at a time, in the small model, with 18 trainings a run and the examples of the
  teacher. The chain of the module solved 18 of 18. With no shared weights of the causes, 2 of
  18 trainings solved the chain, and with no limit of the weights to `sound`, 10 of 18. With the
  four numbers of the method in the place of those of the chain (the rate, the cost, the steps,
  and no new weights for idle neurons), 18 of 18 did. Four of these runs have a copy at 81
  cells, with 12 trainings a run: the chain of the module solved 12 of 12 (these are the 12
  trainings at 81 cells of the bullet above again, and no second measurement), with no limit of
  the weights to `sound` 5 of 12 did, with no limit of the weights for the candidates 8 of 12,
  and with the four numbers of the method 12 of 12 (`experiments/answer_targets/README.md`).
- **Puzzles and answers as a source in the module.** The module has taken the search for the
  causes and the targets that the causes give from these tries
  (`bdh_sudoku.backtracking.answers`). A chain now says where its examples come from: the
  teacher, or puzzles and their answers. With the option `--answers`, the script trains each
  of the six chains with the method `shared`, and the three chains of Sudoku have the second
  source: the hidden singles, the conflict, and the cell of a guess. Their training reads
  2,000 puzzles of the first half of `train.csv` and their answers. It gets no state of a
  search, no target of the teacher, and no answer of the teacher to a question. The search
  finds the 324 causes in the answers. The causes give the targets of the two rule chains,
  and they are the places with the same weights of the conflict chain. The states are random
  states made from the puzzles and their answers, and random states with few candidates,
  which need no puzzle. A chain has no training if an answer of other puzzles does not fit a
  cause: the answers were then too few. A chain is solved if its whole numbers are right in
  each of its own examples and its inner neurons fit the places of the model. The examples
  of the conflict chain also have 3,240 states with one cause alone, whose targets the
  causes give too. The teacher is a check after the training, and it does not choose the
  result. In the saved run, the first training solved each of the two rule chains. Each was
  right in each of its 900,000 examples, and in each of the 180,000 examples of its test:
  60,000 states made from 400 other puzzles, of the second half of the file, and 120,000
  states with few candidates. Then each was right in each of the 965,874 examples of the
  teacher and in each of the 192,566 examples of its test. Not each state of these checks is
  new to a chain. 600,000 and 120,000 of the states of the teacher are the states with few
  candidates of the chain again, with targets that the teacher made. Of its other 365,874
  states, which come from its searches and its own random draws, 1,979 have the candidates
  of a state of the training, which is all that the conflict chain reads, and 40 have its
  clues and its guess too, which the chain for the hidden singles reads as well. So the
  teacher checks the conflict chain in about 364,000 states that its training did not have.
  In the test of a chain, 11 of the 60,000 states made from other puzzles have the
  candidates of a state of the training, and 14,283 of the 120,000 states with few
  candidates do: 5 and 10,128 have its clues and its guess too
  (`experiments/answer_targets/repeats.py`). With two other seeds, for these two chains
  alone, the first training solved each chain again, with no wrong example of the teacher.
  The chain for the cell of a guess gets its targets from a count. A plain search with the
  causes as its rules and with random guesses counts what a first guess costs in a cell with
  2 candidates, and in a cell with more. At 81 cells it costs less in a cell with 2
  candidates. The targets are then the guesses of the search program, and no part of the
  training reads the rule of that program. The lesson has the states of the two rule chains,
  an example of two states for each of them, and 263,898 states with one cell alone or with
  two cells alone. In the saved run the fifth training solved the chain: the 4 before it
  gave no whole numbers. The result was right in each of its examples. Then it was right in
  each of the 965,874 examples of the teacher, in the 192,566 of its test, and in its
  192,566 examples of two states. With two other seeds, for this chain alone, the ninth and
  the seventh training solved it, with no wrong example of the teacher. That is 3 of 21
  trainings, and with the teacher 7 of 12 trainings solved the chain. The cost chooses
  between two orders of two classes of cells, and the classes are chosen by hand. The rule
  is the rule of the search program again, so the search of the model does not get shorter.
  A rule that makes it shorter is in the hand-written model for Sudoku alone, and in no chain
  of this section: a score of a candidate that gradient descent learns from the cost of a
  search ("A learned score for the guess" above).
  In the small model the count gives the other order, for puzzles with few clues, and no
  training solved the chain with it (part 8 of `experiments/answer_targets/README.md`). The
  weights of the two rule chains are those that the teacher gives. The three tables of the
  conflict chain are the tables of the run with `--shared`, number for number. Each of the
  2,187 neurons for a hidden single has the weights of a neuron of that run: 45 are in the
  same place, and the others are in another place. The chain for the guess has three tables
  of that run, and other whole numbers in its two tables that pick the cell. The three other
  chains keep the teacher, with the seeds of that run: their trainings are the same
  trainings again, and they gave the same tables. So the model is not the model of the run
  with `--shared`: it has 270,129 weights between its neurons, and that model has 270,733.
  The model solved each of the 191,600 puzzles of the sample, and each run ended as the run
  of the hand-written model for Sudoku alone. In the 2,000 puzzles whose guesses the
  comparison reads, each guess was the guess of the program. The model made the moves of the
  program on each of 11,000 mazes and the guesses of the program on each of 13,100 formulas.
  The 100 mazes of 31 by 31 of the sample have a second model, for which the chain of the
  maze trains again, with the teacher: it made the moves of the program on each of them. 96
  of the 2,000 puzzles of the training are among the 191,600 of the sample. The answers do
  not give the rest. The chain of the maze and the two chains of SAT keep the teacher. The
  search is told the form of a cause, the sums that make the targets of the hidden singles
  from the causes are written by hand, the two classes of cells of a guess and the order of
  the cells in a class are chosen by hand, and the layout of each chain is as hand-made as
  before. The weights are in `results/inner/answers_weights.npz`. Without the option, the
  script, its saved results and the notebook do not use this source.
- **The guess with a measured cost.** The module has one more method, `cost`, for the chain of the
  guess of a model whose Sudoku has the net of `relayed.py` (`inner.COST_GUESS`,
  `inner.COST_CHAINS`). Its target is no output of a neuron. It comes from the cost of a first guess
  that plain searches measure: the logarithm of the cost, compared among the candidates of one
  state. Gradient descent comes near it and does not meet it. So `exact` says less for this chain:
  the training gave a rule, and in each state of two checks each neuron of the seven blocks of the
  net has, with its table, the output of this rule. How good the rule is, the guesses that a search
  takes back say. The script of this module does not train this chain. The part "The guess as a
  chain of the module of the inner neurons" above and `experiments/guess_inside/README.md` have its
  runs.
- **The block `naked` as a chain.** A chain can have no inner block: it is then one block with a
  target, and each of its neurons has a target in each example. `inner.ANSWER_NAKED` is the block
  `naked` of Sudoku as such a chain, with puzzles and their answers as its source and with no shared
  weight. `inner.COST_CHAINS` has it with the three other chains of a model with the net: each block
  of the Sudoku of such a model that learns is then in a chain with no state and no target of the
  teacher. The script of this module does not train this chain. The part "The block `naked` of
  Sudoku from puzzles and answers" above has its runs.
- **The formulas from formulas and answers.** A chain of SAT can have this source too
  (`inner.ANSWER_FORMULAS`, `sat_answers.py`). Its lesson has made-up formulas with an answer each.
  The search for the causes reads the answers and finds the two literals of each variable, and sums
  over these pairs give the targets of `values`, of `writes` and of `can_branch`. The chain
  `conflict` learns from what an answer is: a state with the answer of its formula inside is sound,
  and a state with a value for each variable is sound if the values are an answer. The blocks
  `writes` and `can_branch` of SAT are chains with no inner block there. `inner.COST_CHAINS` has the
  four chains: each block of the SAT of a model with the net that learns is then in a chain with no
  state and no target of the teacher. The script of this module does not train these chains. The
  part "The formulas from formulas and their answers" below has their runs.
- **The maze from mazes and their ways.** A chain of the maze can have this source too
  (`inner.ANSWER_MAZE`, `maze_answers.py`). Its lesson has made-up mazes with a way out each. The
  ways give the links: the pairs of two cells of which the second follows the first in a way. Sums
  over the links give the targets of `moves`, and the block `arrived` of the maze is a chain with no
  inner block there. A way gives no order of the neighbors of a cell, so the targets take the order
  of the cells: a model with these tables makes another search than the hand-written model.
  `inner.COST_CHAINS` has the two chains: each block of the maze of a model with the net that learns
  is then in a chain with no state and no target of the teacher. The script of this module does not
  train these chains. The part "The maze from mazes and their ways out" below has their runs.
- **A small model.** The script trains each chain of a model for a Sudoku of 4 by 4, a maze of
  3 by 4, and formulas with 5 variables, 3 times with different random numbers at the start.
  Each of the 6 chains is solved each time: the hidden singles, the conflict and the cell of a
  guess of Sudoku, the moves of the maze, and the two chains of SAT. The experiment also
  trains the three chains of the methods `build` and `derive` with gradient descent: this
  solves the conflict chain of SAT each time, and the two chains of Sudoku no time. Gradient
  descent gets the examples only, and not the answers of the teacher to the states that
  `derive` makes. With the 6 solved chains, the small model makes the guesses and the moves
  of the three programs on 300 made-up problems of each task.
- **What the inner neurons learn.** In the inner blocks that read the state, each learned
  neuron has the weights of one hand-written neuron: the hidden singles of Sudoku, the cells
  with no candidate and the units with no place for a digit of Sudoku, the variables with no
  value and the clauses with a conflict of SAT. A learned neuron is in another place than the
  hand-written one. No example names the roles of the neurons of Sudoku and of the clauses
  with a conflict: the training finds them from the targets at the ends of the chain. The
  variables with no value are a weak test: the target of a `force` neuron is the number of the
  hand-written neuron for its variable, so the targets name these roles. The chain for the
  cell of a guess finds the hand-written rule with small differences: the same counters, the
  same two kinds of cells (a cell with 2 candidates, an open cell), and the same neurons for
  the first cell with 2 candidates. Its neurons for the first open cell have fewer weights
  for the same rule. The maze learns another rule, with fewer neurons: one neuron for each
  cell that a move enters. With the first seed, 18 and 12 learned neurons do the work of 34
  and 34 hand-written neurons.
- **The model of the comparison.** The three methods solve 5 of the 6 chains at this size: the
  hidden singles of Sudoku with 2,187 inner neurons, the conflict of Sudoku with 324, the
  cell of a guess of Sudoku with 486, the variables with no value of SAT with 50, and the
  clauses with a conflict of SAT with 240. Each chain gives each of its more than 960,000
  training examples and each of its more than 190,000 test examples exactly. In the 4 chains
  other than the guess, each of the 2,801 learned inner neurons has the weights of a
  hand-written neuron. None of the 2,187 neurons for a hidden single is in the place of that
  neuron, and 1 of the 324 neurons for a conflict of Sudoku is. For the chain of the guess,
  the method `derive` finds the 81 cells, and it asks the teacher for the targets of 437,548
  states that it makes itself. On one graphics card, the training of the hidden singles
  needs 23 minutes, the one of the conflict of Sudoku needs 5 minutes, and the one of the
  guess needs 23 seconds. This run does not train the chain of the maze: its blocks keep
  the weights of the section above.
- **The comparison.** The model with these weights runs a random sample of the problems of the
  comparison of the model above: 5% of the puzzles of `train.csv`, and 5% of each set of mazes
  and of formulas. It solves all 191,600 puzzles of the sample. On each of them, the run has
  the answer, the numbers of guesses and of guesses taken back, and the number of rounds after
  the reading of the hand-written model for Sudoku alone. This does not compare each guess.
  For the first 2,000 puzzles of the sample, each guess is the guess of the normal program.
  The model makes the moves of the normal program in the same order on all 11,100 mazes of
  the sample, and the guesses of the normal program in the same order on all 13,100
  formulas. The sample says nothing of the other 95% of the problems. The mazes say nothing
  new about inner neurons: this model has no trained chain of the maze.
- **Limits.** The teacher still names the role of each rule neuron that a hand-written part
  reads. With the option `--answers`, puzzles and their answers give the targets of the
  three chains of Sudoku in its place: the model of this section and the notebook do not
  have this, and the three other chains have the teacher in each run of the script. The chains of
  SAT and of the maze have this source in the chains of a model with the net only, which the
  script does not train. With these three methods,
  the chain of the maze is solved in the small model only:
  the method `shared` solves it at the full size. The method `derive` uses
  more than the examples: it asks the teacher for the targets of states that it makes. Its
  324 neurons that count the candidates of a cell at the full size are not learned weight by
  weight: they come from a list of settings, under the assumption that each cell has the
  same counters. The methods `build` and `derive` are each for one form of rule, and a
  person chose them for their chains with knowledge of the rules. Which blocks are inner,
  the groups that a block can read and the number of places are chosen by hand too. The
  examples are designed with knowledge of the rules, and the settings come from tries. Exact
  on examples is no proof, and the comparison runs a sample of the problems. The model of
  the full size has one run, and the weights file of the repository is its record.

This command compares the model with the three programs on the random sample. It uses the
weights of `results/inner/weights.npz` and of `results/trained/weights.npz`, and only the CPU.
It writes the counts to `results/inner/summary.json`. The script has the option `--sample`
for another share of the problems: with `--sample 1` it runs each problem, which takes about
2.5 hours:

```bash
make inner
```

This command trains the five chains again, on a graphics card if there is one, and then does
the comparison. It also writes `results/inner/training.json`. The new weights replace the old
files when the comparison ends:

```bash
make inner-again
```

This command compares the model that has the method `shared` in each chain with the three
programs, on the same sample. It uses the weights of `results/inner/shared_weights.npz` and
of `results/trained/weights.npz`, and only the CPU. It writes the counts to
`results/inner/shared_summary.json`. If `shared_weights.npz` and
`shared_training.json` are not there, it trains each chain first, as the next command
does:

```bash
make inner-shared
```

This command trains the six chains with the method `shared` again, on a graphics card, and
then does this comparison. It also writes `results/inner/shared_training.json`:

```bash
make inner-shared-again
```

This command compares the model whose three chains of Sudoku learned from puzzles and
their answers with the three programs, on the same sample. It uses the weights of
`results/inner/answers_weights.npz` and of `results/trained/weights.npz`, and only the CPU.
It writes the counts to `results/inner/answers_summary.json`. If `answers_weights.npz` and
`answers_training.json` are not there, it trains each chain first, as the next command
does:

```bash
make inner-answers
```

This command trains the six chains again, on a graphics card, and then does this
comparison. The three chains of Sudoku learn from puzzles of `data/train.csv` and their
answers, so this file must be there. It also writes `results/inner/answers_training.json`:

```bash
make inner-answers-again
```

This command does the experiment with the small model. It writes `results/inner/small.json`
and the weights of the solved chains of the first seed to `results/inner/small.npz`:

```bash
make inner-small
```

This command runs the notebook. The notebook reads these files:

```bash
make inner-notebook
```

### The formulas from formulas and their answers

The SAT of the model for three tasks has 7 blocks that learn: a block is a set of neurons with the
neurons that they read. Each of their trainings had the teacher, the rule function of the normal
search program: the chains `values` and `conflict` above, and the blocks `writes` and `can_branch`,
which were in no chain (`trained.py`). The module now has four chains for them with formulas and
their answers as the source (`inner.ANSWER_FORMULAS`), and they are the chains of SAT of a model
with the net (`inner.COST_CHAINS`). A training reads made-up formulas with an answer each. The
answer is drawn first, and each clause is drawn again until the answer has a true literal in it, so
no program solves a formula. Two things come from the answers.

- **Which literals belong together.** The search that finds the causes in the answers of Sudoku
  reads these answers too. A cause is a set of literals of which each answer has exactly one true
  literal, and the search is not told what a variable is. It finds the two literals of each
  variable. The targets of `values`, of `writes` and of `can_branch` are sums over these pairs. A
  person wrote the sums: they are the rule of the teacher, with the causes in the place of the
  variables.
- **What an answer is.** The chain `conflict` has no such sum. Its lesson has states of two kinds
  with a mark. A state with the answer of its formula inside is sound. A state with a value for each
  variable is sound if these values are an answer, and only then. A state of a search can be of
  neither kind, and no such state has a mark in the lesson. No run counted how many are.

Each of the four chains is solved for each of 6 seeds at the small size, 5 variables and 8 clauses,
and at the full size, 50 variables and 240 clauses. It is also solved for each of 6 more seeds of
each size, which no trial ran: 96 of 96 chains, with 116 trainings. The first training solves each
chain but `values`: at the full size it solves `values` for 5 of the 12 seeds. The module trains a
chain again, with the same examples, up to 8 times, and one seed needed the 8. So the count is for
these seeds with these numbers, and no promise for another seed: in a check with the small numbers
of the tests, which has no log, `values` was solved for 15 of 16 seeds, and one seed failed each of
its 8 trainings. A count of 30 more seeds of `values` alone had no seed that failed, at each size,
with 5 trainings at most for a seed. 166 of the 168 learned tables are the hand-written ones, weight
for weight. The 2 others are the table of the block `sound` of one seed at each size: the same
lesson of the small sizes and the same seed, trained two times. In a replay of these trainings the
table has the weight -2 where the hand-written table has -1, and it gives the same output in each
state. The model with the tables of a seed makes the guesses of the normal program, in the same
order, on each of the 1,000 formulas of its comparison at the full size, for each of the 12 seeds.
The program gets the 50 variables of the model there, also for a formula with fewer. The teacher is
a check after a training: it makes states of its own, with the targets of its rule function. Most of
them are states that it draws at random, 1,080,000 for a seed, and the others are the states of its
searches, about 81,000 for a seed at the full size. At the full size, 0 of its 55,732,912 examples
are wrong, and 34,647,794 of them are new to their chain: no example of the training has the same
values of the neurons that the chain reads. At the small size 0 of 52,988,732 are wrong and
7,251,920 are new: a model with 5 variables has few states, and its checks say little that the
training did not see.

So no state and no target of a training of the Sudoku or of the SAT of a model with the net comes
from the teacher. The chain of the maze had it then: the next part is for it. Still by hand for the
formulas: the clauses
are not learned, a hand-written attention reads them from the synapses. For three of the four
chains, the answers give only which two literals are one variable, and the sums that make the
targets hold the rest of the rule. The blocks, what they read, the sites of the shared weights, the
two kinds of states and the settings of each chain are chosen by a person. The settings of `writes`
and `can_branch` as chains are new choices of this step, and no run compared them with others. And
the learned tables give the outputs of the hand-written ones, so the search is the same search: the
model guesses the first variable with no value. `experiments/formula_answers/README.md` has the
runs.

### The maze from mazes and their ways out

The maze of the model for three tasks has 5 blocks that learn. Each of their trainings had the
teacher, the rule function of the normal search program, which finds the cells next to a cell from
its row and its column: the chain `moves` above, and the block `arrived`, which was in no chain
(`trained.py`). The module now has two chains for them with mazes and their ways out as the source
(`inner.ANSWER_MAZE`), and they are the chains of the maze of a model with the net
(`inner.COST_CHAINS`). A training reads made-up mazes with a way each: the cells from the start to
the goal, in their order. The way is drawn first, and each other cell is then a wall or free at
random, so no program solves a maze. One thing comes from the ways.

- **Which cells are next to each other.** A link is a pair of two cells of which the second follows
  the first in a way. What reads the ways gets the numbers of the cells only, and no row and no
  column. With the 2,000 mazes of a lesson, the links are the 960 pairs of two neighbors of the grid
  of 16 by 16 cells, for each of 40 draws. The targets of the chain `moves` are sums over the links.
  A person wrote the sums: the search enters the first free cell that a link from its place enters.
  The target of `arrived` reads no link: it says that the search is in the goal, which is the last
  cell of the way in a state of a way.

A way gives no order of the neighbors of a cell: a search may try each free neighbor that it did not
enter, and a way does not say which one first. The targets take the order of the cells, which is the
order of the neurons, so the search tries up, left, right, down. The hand-written model tries up,
right, down, left. So the learned tables of the maze do not give the outputs of the hand-written
ones, which is new for the maze: each earlier training of it had the targets of the teacher. A model
with these tables makes another depth-first search, and the normal program that checks it has its
order (`maze.escape` with `maze.CELL_ORDER`).

Each of the two chains is solved for each of 6 seeds at the small size, a grid of 3 by 4 cells, and
at the full size, 16 by 16 cells. It is also solved for each of 6 more seeds of each size, which no
trial ran: 48 of 48 chains. The chain `moves` learns the weights of one cell with a small grid, at
both sizes: its trainings at the full size are those of the small size again, and the full size adds
the check of the weights at each cell of the larger grid. So the 12 seeds have 15 different
trainings of it, and each ran at both sizes. The first training solves it for 9 of the 12 seeds, and
no seed needed more than 2: a count of these seeds, and no promise for another one. The teacher is a
check after a training, with the order of the cells as its order: it makes states of its own, with
the targets of its rule function, and 0 of its 19,152,218 examples are wrong. At the full size,
5,084,087 of the 5,124,662 examples of the teacher of `moves` are new to the chain: no example of
the lesson of the same seed at this size has the same values of the neurons that the chain reads.
The fit of `moves` has examples of the small grid only, and the counts are for each seed. The model
with the tables of a seed makes the moves of the normal program with the order of the cells, in the
same order, on each of the 6,000 mazes of its comparison at the full size, for each of the 12 seeds.
The two orders find a way out of the same 5,178 of these mazes, and the same way, cell for cell, for
2,538 of them.

So no state and no target of a training of a model with the net comes from the teacher, in each of
the three tasks. Still by hand for the maze: the sums that make the targets from the links, which
say that the search goes to a free cell and to the first one; the order of the search; the states of
a lesson; and the layout. The sites of the shared weights of `moves` are the cells of the grid, and
their classes come from the rows and the columns: this part of the training still gets the grid.
What reads the ways and what makes the targets get no row and no column, but a program that knows
the grid makes the mazes of a lesson. And a lesson with too few mazes can miss a link and pass its
check: with 500 mazes at the full size, 4 of 40 lessons do. A fact of the lesson that compares the
links with the grid says so, and no step of the method reads it. `experiments/maze_ways/README.md`
has the runs.

### Fewer targets that a person wrote

A lesson with no teacher still has its targets from sums that a person wrote, with knowledge of the
rule. `experiments/fewer_targets` asks how a lesson can have fewer of them. It has two parts.

- **Longer chains do not get there, with the present training.** A group of neurons with a target
  can be a group of inner neurons of a longer chain only if each neuron that reads the group learns
  in the same chain. A count in the model with the net follows the edges. The chains teach 17 groups
  of neurons. An example gives a target to each neuron of 14 of them, from 11 roles of a lesson; the
  3 others are the groups of the guess of Sudoku, whose tables come from a fit of costs. A
  hand-written neuron reads 13 of the 14 groups, in the control of the search, in its memory or as a
  single neuron. The one other group, `force` of the formulas, would end the target of one group of
  14, and the rule of that target would stay in the lesson. The count is a first check for the
  present training, and no proof of more. No training ran for this way.
- **A count finds two conditions of a move of the maze in the ways.** The lesson of the maze took
  its targets from a sum: the search enters the first free cell that a link from its place enters.
  `maze_answers.moves` now counts, for each cell, which neurons were on in each step of a way into
  the cell, and which in none. It gets the state of a search as the model has it, which a person
  wrote down: the neuron `here` of the place, and the neuron `free` of each cell that is no wall and
  was not entered. It is not told which cells are neighbors, and not which neurons matter for a step
  into a cell. With the 2,000 mazes of a lesson, each of 40 draws at each size gives two things and
  nothing more: the search was in a neighbor of the cell, and the cell was free. So does the lesson
  of each training of the logs. The lesson takes its targets from them (`maze_answers.move_roles`),
  and with them a target is the number of the sum before in each state. The four logs of the
  trainings of `experiments/maze_ways` ran again, and each of the 76 lines is the line there but for
  its seconds.

Still written by a person for the targets of the maze: what the neurons `here` and `free` say, that
the search takes the first of the cells that it can enter, in the order of the cells, that it can
move if there is such a cell, and that it has arrived if it is in the goal. The grid still gives the
shared weights of the chain. The count finds conditions of one form only: a neuron that is on in
each step, or off in each step. Sudoku and the formulas are as they were. With too few mazes the
found rule is too narrow, and a check with the steps of other mazes stops most such lessons: up to 5
of 40 passed it, with 50 mazes at the small size, and none with the 2,000 mazes of a lesson. These
are the counts of these draws: the check is no proof, and mazes that are all alike pass it with a
wrong rule, however many they are. `experiments/fewer_targets/README.md` has the runs.

### The sites of a chain from the data

A chain with sites learns one set of weights, and each site uses it: a cell of the maze, or a
variable of a formula. A training must then know which neuron belongs to which site, and where each
site is. A person told it. `experiments/sites_from_data` takes two of these things from the answers
of the problems of a lesson.

- **The rows and the columns of the maze.** `maze_answers.grid_of` reads a row and a column for
  each cell from the links of the ways alone: from the numbers of the links between the cell and two
  corners. The chain `moves` has these positions for its sites (the sites "links"). The rows and
  the columns of the model give no position. Two checks of the sites read them, and a check can
  only refuse a lesson: the links are for as many cells as the model has, and their grid has as
  many rows and columns. Links that are no grid, or a grid of another form, give the chain no
  training, with a reason. A lesson of the maze also reads the sizes of the model in the program
  that makes up its mazes, as the number of the cells, and in two facts of the log that nothing
  reads.
- **The variables of a formula.** The chains `values` and `writes` took the two literals of a
  variable from the order of the neurons. They now take them from the causes that the search finds
  in the answers of the lesson (the sites "causes"). The step is narrow: a lesson writes an answer
  as literals, two for each variable with one of them true, so the pairs are there for the search
  to find.

The logs of the trainings came out the same. Four logs of `experiments/maze_ways` and of
`experiments/formula_answers` ran again, 6 seeds each at the small and at the full size: each of the
100 lines is the line there but for its seconds. A line has counts and no site: that the sites
are the same follows from the links and the causes of each lesson, which a line calls `known`, and
from tests. One thing is better. A lesson of the maze with too few mazes can miss a link and pass
its checks. In the count of `experiments/fewer_targets`, 15 lessons of 520 passed with a wrong
rule. With 11 of them the links are no grid, and the chain now has no training with such a
lesson. The other 4 pass with the grid of the model and with more in common than the rule: they
still pass. None of this happened with the 2,000 mazes of a lesson, in 40 draws at each size.

The first half of a lesson with no teacher is now one function for the three tasks
(`inner.found_of`): draw problems with their answers, find what the answers have in common, and
check it with other problems. A task gives it a record of 9 fields (`inner.Problems`), and
`inner.train` takes a table from a task to such a record (`problems`), so the lessons of a task can
have other problems than those of the module. The guess of Sudoku that learns from the cost of a
search is not part of this: it draws its puzzles itself. The second half, the states and their
targets, is still a function of its own for each task. Still from the order of the neurons: the
digits and the cells of Sudoku, and the clauses of a formula.
`experiments/sites_from_data/README.md` has the runs.

### A fourth task: a Sudoku with other regions

The lessons with no teacher were written for three tasks. `experiments/other_regions` measures how
far they are from a method for a task that nobody prepared the code for. It gives the training a
fourth task, and lists what a person had to add.

- **The task.** A Sudoku whose regions are not the boxes: an answer has each digit once in each row,
  each column and each region. No file of `src/` knows the regions. The model is the model of
  Sudoku, with the hand-written rules of the boxes: before a training it gives a right grid for 133
  of 24,000 puzzles of the task with one answer, at the full size.
- **The training.** `inner.train` gets a record of the task (`inner.Problems`) with puzzles of the
  task and their answers, and runs the steps of a lesson of Sudoku with no change. No teacher runs,
  also not as a check after a training: the teacher of the module knows the boxes only.
- **The result.** The three rule chains train for 12 seeds at each of two sizes: 72 of 72 chains are
  solved, with 75 trainings. Each learned rule is the rule of a hand-written model of the regions,
  which no training read. At the full size, the 12 learned models end 24,000 of 24,000 runs on other
  puzzles with one answer with the answer, and each run ends with the grid of the run of the
  hand-written model of the regions, after as many guesses and rounds. The small grid has 288
  answers, so its tests are a weak check: the full size is the measure.
- **What a person had to add.** A program that makes puzzles and answers of the task, with the
  settings of its puzzles; the record of the task, with 4 fields other than those of Sudoku; one
  switch of the module, which is not about this task; and the choice of the regions.
- **The limit that this found.** The model has as many places for the rule neurons of a conflict as
  Sudoku has rules: 324. The search finds each set of candidates of which each answer has exactly
  one, also a set that no rule names, and with more sets than places the chain `conflict` has no
  training. Of 1,050 random layouts of regions (7 steps of each of 150 random walks, with 120
  answers each), 2 other than Sudoku gave exactly the sets of their rules. So the regions of the
  task were chosen to fit the model. The text of a puzzle, the search, the blocks, the states, the
  sums that make a target, and the guess are those of Sudoku, written by hand: none was learned
  again.

`experiments/other_regions/README.md` has the runs.

## Tests

Most tests use made-up data. Some tests read real files. One test reads the real results in
`results/`. One test reads the saved outputs of the data notebook. Two tests read the trained
weights and the counts in `results/trained/`, and one test reads the saved outputs of the notebook
of the trained rules. Six tests read the files in `results/inner/`. One of them also reads
the files of two more runs in `experiments/shared_weights/logs/`, and one more test reads
the logs of the trainings of the conflict chain of SAT there. Six tests read the logs in
`experiments/answer_targets/logs/`, and two of these also read a file of `results/inner/`.
One test reads the logs in `experiments/guess_causes/logs/`, and one those in
`experiments/guess_turns/logs/`. One test reads the logs in
`experiments/guess_learned/logs/`. One test reads the logs in `experiments/guess_relayed/logs/`.
One test reads the logs in `experiments/guess_inside/logs/`, with two logs of
`experiments/guess_relayed/logs/` and a file of `results/inner/`.
One test reads the logs in `experiments/formula_answers/logs/`.
Two tests read the logs in `experiments/maze_ways/logs/` or the text of its folder.
Four tests read the logs in `experiments/other_regions/logs/` or the text of its folder.
A last test reads two
files of `results/inner/` with the saved outputs of the notebook of the inner neurons. This
command does the tests that use only the CPU:

```bash
make tests
```

This command does one test that uses the GPU. The first command does not start it:

```bash
make gpu-tests
```

For each pull request, GitHub starts the CPU tests. It runs them in 16 parts, side by side, and
each test is in exactly one part. The option `--part` of pytest runs one part: `--part=3/16` is
the third of 16 parts. The tests of a file stay in one part, and the parts take about the same
time: the split uses the seconds of the test files and of their long test functions in
`tests/part_times.json`. Only a file that takes longer than one part is cut. This command
measures the seconds again:

```bash
make part-times
```
