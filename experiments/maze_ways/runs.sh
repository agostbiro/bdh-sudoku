#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The fit of a training is on the
# graphics card, and each search and each run of the model is on the processor.
# A run that fails ends the script.
set -eu
cd "$(dirname "$0")"
# How many mazes the links need: no training.
./run.sh links_small links.py size=small counts=5,10,20,50,100,300,2000 draws=40
./run.sh links_full links.py size=full counts=100,250,500,1000,2000,4000 draws=40
# Six trainings of the two chains of each size, and the model with the tables of each.
./run.sh train_small train.py size=small seeds=0,1,2,3,4,5 device=cuda compare=2000 threads=16
./run.sh train_full train.py size=full seeds=0,1,2,3,4,5 device=cuda compare=2000 threads=16
# Six other seeds of each size, which no trial ran. The logs have their first run, with
# the code as it was after the last choice of the lesson.
./run.sh fresh_small train.py size=small seeds=100,101,102,103,104,105 device=cuda \
    compare=2000 threads=16
./run.sh fresh_full train.py size=full seeds=100,101,102,103,104,105 device=cuda \
    compare=2000 threads=16
