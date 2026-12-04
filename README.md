# BDH Sudoku

This project will train a Dragon Hatchling (BDH) model on the Sudoku Extreme dataset. It will have a
tested Python package and two notebooks. Scripts will do the training and the scores.

This repo has the software environment, the data exploration, the split of the data, the code of the
model, the trainer, the training script, the evaluation script and the startup tests. It also has
notebook 1 with the data and the split, the results command and notebook 2 with the results and the
error analysis. It has no trained model and no results yet. The outputs of notebook 2 in this repo
come from made-up results.

This is an independent project. It is not affiliated with Pathway.

## Quick start

The project needs Docker, the NVIDIA Container Toolkit and the `devcontainer` command. It also needs
an NVIDIA graphics processing unit (GPU) with 16 GB of memory and native bf16 (bfloat16). Use all
commands in a Git clone of the repo. The scripts record its commit.

These steps train and score the models of this project from the start. Steps 1 to 3 make the
environment, the data and the split. Step 4 also does the startup tests. The search (steps 4 to 6)
trains three models: one with 1 layer, one with 2 layers and one with 4 layers. Each search run has
62,500 updates. The search model that solves the most random selection puzzles is the winner. The
final run (step 7) trains the winner more, to update 125,000. Step 8 selects the official model.
Step 9 freezes it. Step 10 scores it. Step 11 makes the public results.

### 1. Make the dev container

This command makes the dev container and installs the packages:

```bash
devcontainer up --workspace-folder . --frozen-lockfile
```

### 2. Download the data

This command downloads `train.csv` (about 719 MB) into the folder `data/`:

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p data && cd data &&
  curl --fail --location --output train.csv.part \
    https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/train.csv &&
  echo "64b46674db0148e0d73a16346dadeb2b1c00824d3fca3f85b2ae7037f6b4b38e  train.csv.part" |
  sha256sum --check && mv train.csv.part train.csv'
```

### 3. Make the split

This command makes a training set and two validation sets (selection and confirmation) from
`train.csv`:

```bash
devcontainer exec --workspace-folder . python -m bdh_sudoku.split
```

### 4. Do the startup tests and train the search models

On a different GPU, make sure that the temperature limits of the scripts are correct. Do this before
the startup tests. The section [Training script](#training-script) tells how.

The startup tests come before the training. They measure the speed and the GPU memory. They start no
real run. The section [Startup tests](#startup-tests) tells what to do after a stop. This command
does them:

```bash
devcontainer exec --workspace-folder . python -m bdh_sudoku.startup_tests
```

The value `total_hours` in `startup_tests/summary.json` is the GPU time of the startup tests. The
option `--used-hours` adds this time to the total time of the training script.

The training script does the three search runs, one after another. After update 50,000 of a search
run, the learning rate decreases. Replace `HOURS` with the value of `total_hours`. This command
starts the script in the background for the first time:

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.run_training --used-hours HOURS \
    < /dev/null >> runs/monitor/output.log 2>&1'
```

The script saves the total time in `runs/total_hours.json`. If the script stops before
`All runs are complete.`, use this command. It has no `--used-hours`. The script continues each run
from its last checkpoint.

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.run_training < /dev/null >> runs/monitor/output.log 2>&1'
```

### 5. Monitor the jobs

The training script and the evaluation script write their state in `runs/monitor/status.json`. They
write each message in `runs/monitor/messages.log`. This command shows the two files again each 30
seconds:

```bash
devcontainer exec --workspace-folder . watch -n 30 \
  'python -m json.tool runs/monitor/status.json; tail -n 10 runs/monitor/messages.log'
```

Push Ctrl+C to stop the display. The job continues. Use this command for each job of the next steps.

- Each command with `setsid` starts a background job. Some seconds after it starts, read the status.
  Make sure that `state` is `running`, `run` is the new job and `time` is new.
- If the status is different, read `runs/monitor/output.log`.
- When the new job writes `All runs are complete.` or `All scores are complete.`, start the next
  command.
- A command without `setsid` runs in the foreground. When it ends with no error, start the next
  command.

The section [Training script](#training-script) tells what the state and the warnings mean.

### 6. Score the search models

Each time the model uses one layer, it does one layer pass. Each score uses 4,096 layer passes for
each puzzle. This command scores each search model on the selection set:

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate selection < /dev/null >> runs/monitor/output.log 2>&1'
```

When the selection score writes `All scores are complete.`, use this command. It shows the number
of solved random puzzles of each score:

```bash
devcontainer exec --workspace-folder . grep 'random puzzles' runs/monitor/messages.log
```

The lines with `selection_` give the selection scores. The model with the most solved
random puzzles is the winner. If two models are equal, the model with fewer layers wins. The
commands of steps 6 to 9 use the model with 2 layers as an example. For a different winner, use the
names of its runs. This command scores the winner on 5,000 training puzzles:

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate training search_2/named/update_00062500.pt \
    < /dev/null >> runs/monitor/output.log 2>&1'
```

### 7. Do the final run of the winner

The final run continues the winner from its checkpoint at update 50,000. This checkpoint comes
before the learning rate decreases. In the final run, the learning rate decreases after update
100,000. The run ends at update 125,000. For a different winner, use `final_1.json` or
`final_4.json`. This command starts the final run:

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.run_training configs/final_2.json \
    < /dev/null >> runs/monitor/output.log 2>&1'
```

### 8. Score the final model

This command scores the final model on the selection set:

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate selection final_2/named/update_00125000.pt \
    < /dev/null >> runs/monitor/output.log 2>&1'
```

The `grep` command of step 6 also shows this score. If the final model solves at least as many
random selection puzzles as the search model of the winner, it is the official model. If not, the
search model of the winner is the official model.

### 9. Freeze the official model

The commands of this step use the final model as an example. If the final model is the official
model, this command scores it on 5,000 training puzzles. Step 6 scored the search model on these
puzzles.

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate training final_2/named/update_00125000.pt \
    < /dev/null >> runs/monitor/output.log 2>&1'
```

After the training score of the official model is complete, these commands freeze the official model
and its error analysis on the selection set. The argument of `freeze` is the folder of its selection
score in `runs/scores/`. For the search model, use `selection_search_2_62500_run1`.

```bash
devcontainer exec --workspace-folder . \
  python -m bdh_sudoku.evaluate freeze selection_final_2_125000_run1
devcontainer exec --workspace-folder . python -m bdh_sudoku.results --freeze
```

### 10. Score the frozen model

The scores of this step use the frozen model. When a score is complete, start the next command. The
repeat test scores the first 10,000 puzzles of the frozen selection score again. It counts the
answers that changed. The confirmation score uses the confirmation set. These puzzles are new to the
model.

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate repeat < /dev/null >> runs/monitor/output.log 2>&1'
```

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate confirmation \
    < /dev/null >> runs/monitor/output.log 2>&1'
```

The two extra score runs use the random selection puzzles. The run `symmetry` gives each puzzle a
new random symmetry. The run `more_passes` uses the random selection puzzles with a wrong answer at
4,096 passes. It uses only the puzzles with different answers at 3,968 and 4,096 passes. It scores
these puzzles again from the first pass to 8,192 passes.

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate symmetry < /dev/null >> runs/monitor/output.log 2>&1'
```

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate more_passes \
    < /dev/null >> runs/monitor/output.log 2>&1'
```

The official test is the last score. The project owner must approve the test. Do the official test
only one time. After the owner approves the test, this command downloads `test.csv` into the folder
`data/`:

```bash
devcontainer exec --workspace-folder . bash -c 'cd data &&
  curl --fail --location --output test.csv.part \
    https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/test.csv &&
  mv test.csv.part test.csv'
```

The code has no fixed checksum of `test.csv`. The result of the test records the checksum of the
file. The option `--approved` records the approval. Replace `YYYY-MM-DD NAME` with the date and the
name of the person who approved the test. This command does the official test:

```bash
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate test --approved "YYYY-MM-DD NAME" \
    < /dev/null >> runs/monitor/output.log 2>&1'
```

### 11. Make the public results

The results commands of steps 9 and 11 read the decisions of the project owner in
`results/decisions.json`. If the owner made decisions, write them in this file before step 9. The
module `bdh_sudoku.results` describes its keys. This command makes the public results in `results/`:

```bash
devcontainer exec --workspace-folder . python -m bdh_sudoku.results
```

This command runs notebook 2 with these results:

```bash
devcontainer exec --workspace-folder . jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.record_timing=False notebooks/results.ipynb
```

The section [Results](#results) describes the results and notebook 2. The module
`bdh_sudoku.evaluate` describes each score.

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
devcontainer up --workspace-folder . --remove-existing-container --frozen-lockfile
```

After a change of `requirements.in`, this command makes `requirements.lock` again:

```bash
devcontainer exec --workspace-folder . bash .devcontainer/lock.sh
```

After a change of `requirements.lock` or of the container config, make a new container.

### Sources

The base image comes from Docker Hub. The dev container features come from the GitHub Container
Registry. They install Ubuntu packages and build Python from its source code. In the tested build,
the Python packages came from the Python Package Index (PyPI), PyTorch and NVIDIA.

The digests identify the base image and the features. The hashes in `requirements.lock` identify
the files of the Python packages. They do not show which host gave a file. The two package indexes
in this file do not limit the hosts, because their pages can link to other hosts. The digests and
hashes do not include the Ubuntu packages or the Python source code. The project does not promise
an identical environment.

## Data and split

The project uses the dataset
[sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme), revision
`58942f96baeb572ca3127e2a9e9c70f330783d6b`. The exploration and the split use only `train.csv`.
The [quick start](#quick-start) has the command that downloads this file. If its checksum (Secure
Hash Algorithm 256-bit, SHA-256) is not correct, the command does not make `train.csv`. Git ignores
the folder `data/`. The code also tests the checksum of `train.csv`, its number of puzzles and each
solution.

The split command in the [quick start](#quick-start) explores the data and makes the split. It uses
only the central processing unit (CPU). If the folder `data/split/` exists, the command stops,
because a saved split does not change. Before it saves the split, it does the data tests and the
leak tests. It also makes sure that all arrays agree with the draw. It saves the files in a
temporary folder, loads them and does these tests again. Only after that, it gives the folder its
final name. If the command stops early, it can leave a folder with a name that starts with `split-`.
Remove that folder. The command saves these files in `data/split/`:

- `training.npy`, `selection.npy` and `confirmation.npy` have the row numbers of each set. The first
  puzzle of `train.csv` has the row number 0. The selection set and the confirmation set have only
  puzzles with a score. The selection set has a fixed random order.
- `selection_random.npy` and `confirmation_random.npy` tell if each of these puzzles is a random
  puzzle.
- `grids.npy` has the number of the solution grid of each puzzle in `train.csv`.
- `settings.json` has the values of the rule, each option, the selected option and the result of
  the draw. It also has the audit table and the row count of each `.npy` file.
- `exploration.json` has the totals of the data exploration.
- `checksums.json` has the checksum of each other file. When the code loads the split, it tests all
  files and row counts.

The module `bdh_sudoku.split` describes the sets and has the rule and the draw.

Notebook 1 (`notebooks/data.ipynb`) shows the data exploration and the split. It reads `train.csv`
and the files in `data/split/`. It needs no GPU and no model file. It does the data tests and the
leak tests again. The outputs of notebook 1 in this repo come from the real `train.csv` and the
split of this project. This command runs the notebook from top to bottom in a new kernel and saves
its outputs:

```bash
devcontainer exec --workspace-folder . jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.record_timing=False notebooks/data.ipynb
```

## Model

The module `bdh_sudoku.model` has the model and describes its calculation. The model uses the layers
of BDH-GPU from [The Dragon Hatchling](https://arxiv.org/abs/2509.26507), a paper from Pathway. It
is not the exact BDH-GPU model of the paper. In the paper, a token reads only earlier tokens. The
paper's model keeps a state of a fixed size from token to token. In this model, each cell reads all
other cells. This model does not keep such a state. It keeps the current vector and the first vector
of each cell. Each layer uses the current vectors to calculate its read again. The model has 1, 2 or
4 layers in each step. All layers use the same weights. Thus the number of parameters is the same
with each layer count.

The model has 8,192 neurons. This gives it a number of parameters that is similar to
[TRM](https://arxiv.org/abs/2510.04871), the Tiny Recursive Model. The model has 6,317,056
parameters. That is 1.26 times TRM-MLP (5,028,866) and 0.93 times TRM-Att (6,828,034). To keep the
project short, this project did not test other sizes.

The file `tests/reference.npz` has the made-up puzzles and the reference logits of the regression
test. This test compares the outputs of the model (its logits) with these saved outputs. It finds
accidental changes to the calculation. The file does not have the random weights.
`tests/test_model.py` makes the weights from their seed, order and shapes.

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
devcontainer exec --workspace-folder . python -m bdh_sudoku.train configs/search_1.json
```

A run can stop early. If it has a checkpoint, use the same command with `--resume`. The run
continues from its last checkpoint. If it has no checkpoint, use the first command again, also if
its folder exists. The run saves its files in `runs/`. Git ignores this folder.

At the end of a run, the exit code is 0. If SIGTERM or SIGINT stops the training, the trainer saves
a checkpoint and the exit code is 3. Before the training starts, these signals end the process
immediately, because it has nothing new to save. In this case, a shell shows the exit code 143 for
SIGTERM and 130 for SIGINT.

### Training script

The module `bdh_sudoku.run_training` has the training script. It does the three search runs, one
after another, and it monitors the GPU. If a run has a checkpoint, the script uses `--resume`. It
skips a complete run. Only one copy of the script can run at a time. The module tells when the
script gives a warning and when it stops. It also describes the files and the exit codes.

Steps 4 and 5 of the [quick start](#quick-start) have the commands that start the script in the
background and show its status. Some seconds after each start, make sure that the state is `running`
and the time is new. If the state is different or the time is old, read `runs/monitor/output.log`.
This file has the error messages of the script and the output of the trainer. During a run and its
stop, the script replaces the status file about each 15 seconds. If its state is `running` and its
time is more than 2 minutes old, the script is not active. The status file has only the active
warnings. The file `runs/monitor/messages.log` has all warnings.

After a stop, use the start command again, with no `--used-hours`. For a final run, put its config
file after `bdh_sudoku.run_training`, for example `configs/final_2.json`.

This command stops the script and its run:

```bash
devcontainer exec --workspace-folder . pkill -f 'bdh_sudoku[.]run_training'
```

The script sends SIGTERM to the trainer and waits for its checkpoint. After that, the state is
`stopped`.

All jobs together can use 168 GPU hours. The script saves the total time in `runs/total_hours.json`,
and it stops a job before this limit. If other GPU jobs used time before the first run, use
`--used-hours` for the first start, for example `--used-hours 2`. After that, the file has this
time. Do not use the option again. If the script cannot read the file, it stops with an error. It
does not start again from 0. During a job, the total also has a reserve of 195 seconds. If the
script dies during a job, the total can be up to about 195 seconds too high. If the trainer also
does not stop in 180 seconds, the total can be too low.

The temperature limits of the script are for the GPU of this project. The limit of this GPU is
88 °C. Thus `WARM` is 10 °C below this limit, and `HOT` is 3 °C below it. Before the first start on
a different GPU, use this command:

```bash
devcontainer exec --workspace-folder . nvidia-smi \
  --query-gpu=temperature.gpu,temperature.gpu.tlimit --format=csv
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
devcontainer exec --workspace-folder . bash -c 'mkdir -p runs/monitor &&
  setsid --fork python -m bdh_sudoku.evaluate selection < /dev/null >> runs/monitor/output.log 2>&1'
```

The status and the messages are in the same files as for the training script. After a stop, use the
same command again. The results are in `runs/scores/`, and Git ignores this folder.

### Startup tests

The startup tests come before the real training and start no real run. They measure the speed and
the GPU memory, and they test a resume and a branch. On an NVIDIA GeForce RTX 5070 Ti, they took 34
minutes. They need the same data as a training run. This command does them:

```bash
devcontainer exec --workspace-folder . python -m bdh_sudoku.startup_tests
```

If they stop early, use the same command again. The results are in `startup_tests/`, and Git ignores
this folder. For the first start of the training script, include the value `total_hours` of
`summary.json` in its option `--used-hours`. The module `bdh_sudoku.startup_tests` describes the
parts, the exit code and the files, and it names the GPU monitor.

## Results

The module `bdh_sudoku.results` makes the public results from the files in `runs/`, `train.csv` and
the split. It uses only the CPU and starts no training and no score. The module describes the rules
of the choice, the decisions of the project owner and the freeze of the analysis code. This command
saves the results in `results/`:

```bash
devcontainer exec --workspace-folder . python -m bdh_sudoku.results
```

Notebook 2 (`notebooks/results.ipynb`) shows the results and the error analysis. It reads only the
files in `results/`. It needs no GPU, no dataset file and no model file. This command runs the
notebook from top to bottom in a new kernel and saves its outputs:

```bash
devcontainer exec --workspace-folder . jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.record_timing=False notebooks/results.ipynb
```

After the freeze of the official model, and before the repeat test and the confirmation score, use
`python -m bdh_sudoku.results --freeze`. It saves the checksums of the analysis code and the error
analysis of the official model on the selection set. The module describes the order of the commands.
The command writes in `results/`. A score job stops if its work tree changes. Thus do not use the
command in a work tree where the evaluation script is active.

The files in `results/` of this repo come from made-up results (`tests/made_up_results.py`).

This command makes the HTML copy of the notebook:

```bash
devcontainer exec --workspace-folder . jupyter nbconvert --to html notebooks/results.ipynb
```

[The calculation match](docs/calculation_match.md) gives the counted operations of the model and
of TRM-MLP.

## Tests

All tests use only made-up data. This command does the tests that use only the CPU:

```bash
devcontainer exec --workspace-folder . python -m pytest
```

This command does one test that uses the GPU. The first command does not start it:

```bash
devcontainer exec --workspace-folder . python -m pytest -m gpu
```

For each pull request, GitHub starts the CPU tests.
