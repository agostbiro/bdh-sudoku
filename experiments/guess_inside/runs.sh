#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The fit of a training is on the
# graphics card, and each search and each run of the model is on the processor. The three
# trainings of 81 cells ran at the same time, and so did the model runs of one kind: a
# result does not depend on the number of the processes.
# A run that fails ends the script: the runs after it read its log and its tables.
set -eu
cd "$(dirname "$0")"
# 16 cells: three trainings in the module, and the model with the tables of each.
./run.sh train_small train.py size=small seeds=0,1,2 workers=8 device=cuda save=weights/small
./run.sh model_small model.py log=train_small weights=weights/small compare=2000 before=0 \
    threads=8
# 81 cells: six trainings in the module, with the seeds, the numbers and the loss of the
# log `group_hear` of `experiments/guess_relayed`.
./run.sh train_a train.py size=full seeds=0,1 workers=14 device=cuda save=weights
./run.sh train_b train.py size=full seeds=2,3 workers=14 device=cuda save=weights
./run.sh train_c train.py size=full seeds=4,5 workers=14 device=cuda save=weights
# The model with the tables of each seed, on the puzzles of the check of the seed. Each
# other weight is hand-written. For the seed 0, also the model before its training.
./run.sh model_a model.py log=train_a compare=2000 before=0 mazes=1000 formulas=200 threads=16
./run.sh model_b model.py log=train_b compare=2000 mazes=1000 formulas=200 threads=16
./run.sh model_c model.py log=train_c compare=2000 mazes=1000 formulas=200 threads=16
# The same with the learned weights of each other chain, and of each block of no chain.
./run.sh answers_a model.py log=train_a chains=answers compare=2000 before=0 mazes=1000 \
    formulas=200 threads=16
./run.sh answers_b model.py log=train_b chains=answers compare=2000 mazes=1000 formulas=200 \
    threads=16
./run.sh answers_c model.py log=train_c chains=answers compare=2000 mazes=1000 formulas=200 \
    threads=16
# The block `naked` of Sudoku alone, from puzzles and their answers: six trainings of each
# size.
./run.sh naked_small naked.py size=small seeds=0,1,2,3,4,5 device=cuda
./run.sh naked_full naked.py size=full seeds=0,1,2,3,4,5 device=cuda
# A control at 81 cells: the module stops no training at a check.
./run.sh naked_patient naked.py size=full seeds=0,1,2,3,4,5 device=cuda give_up=0
# One run of the module for each chain of Sudoku of the model with the net: the guess, and
# the chains `writes`, `conflict` and `naked` from the same puzzles and their answers. Then
# the model with the tables of each of these chains. First 16 cells, three seeds.
./run.sh train_all_small train.py size=small seeds=0,1,2 chains=sudoku workers=8 device=cuda \
    save=weights/all_small
./run.sh model_all_small model.py log=train_all_small weights=weights/all_small \
    compare=2000 before=0 threads=8
# 81 cells, the seed 0. It ran alone on the graphics card.
./run.sh train_all train.py size=full seeds=0 chains=sudoku workers=14 device=cuda \
    save=weights/all
./run.sh model_all model.py log=train_all weights=weights/all compare=2000 mazes=1000 \
    formulas=200 threads=16
