#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The fit of a training is on the
# graphics card, and each search and each run of the model is on the processor. The three
# trainings of a loss ran at the same time: a result does not depend on the number of the
# processes.
# A run that fails ends the script: the runs after it read its log.
set -eu
cd "$(dirname "$0")"
# 16 cells: three trainings of the net that also hears, and the model with their scores.
./run.sh train_small train.py size=small seeds=0,1,2 workers=8 device=cuda
./run.sh model_small model.py log=train_small puzzles=2000 compare=2000 threads=8
# The first loss: six trainings of the net that reads only, six of the net that also hears,
# and six of the control, whose kinds of causes are chosen by hand.
./run.sh train_read train.py size=full seeds=0,1,2,3,4,5 sends=0 workers=20 device=cuda
./run.sh train_hear train.py size=full seeds=0,1,2,3,4,5 workers=20 device=cuda
./run.sh train_cell train.py size=full seeds=0,1,2,3,4,5 sends=0 kinds=cell workers=20 \
    device=cuda
# The second loss: the same trainings.
./run.sh group_hear train.py size=full seeds=0,1,2,3,4,5 loss=group workers=20 device=cuda
./run.sh group_read train.py size=full seeds=0,1,2,3,4,5 sends=0 loss=group workers=20 \
    device=cuda
./run.sh group_cell train.py size=full seeds=0,1,2,3,4,5 sends=0 kinds=cell loss=group \
    workers=20 device=cuda
./run.sh group_small train.py size=small seeds=0,1,2 loss=group workers=8 device=cuda
# Another draw of puzzles, less the two draws of the searches of
# `experiments/guess_learned` (`1000:20000` and `1001:20000`) and the checks of the six
# seeds: no choice of this experiment or of that one was made with these puzzles. The 200,000
# puzzles of the last model run of that experiment are not left out: 2,021 of them are
# puzzles of this draw. The scores of that experiment search the puzzles of this draw too.
./run.sh fresh searches.py \
    logs=group_hear,group_read,group_cell,train_hear,train_read,train_cell \
    learned=train_full,train_more seed=2 skip=1000:20000,1001:20000 workers=40
# The model with the scores of three trainings of the net that also hears, with the second
# loss, on the same puzzles: `skip` leaves out the checks of the other three seeds too.
./run.sh model_full model.py log=group_hear seeds=0,1,2 seed=2 \
    skip=3,4,5,1000:20000,1001:20000 puzzles=20000 compare=2000 threads=24
