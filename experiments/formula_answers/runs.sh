#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The fit of a training is on the
# graphics card, and each search and each run of the model is on the processor.
# A run that fails ends the script.
set -eu
cd "$(dirname "$0")"
# How many answers the search for the causes needs: no training.
./run.sh causes_small causes.py size=small counts=1,2,4,6,8,10,15,20 draws=40
./run.sh causes_full causes.py size=full counts=5,10,15,20,30,50 draws=40
# Six trainings of the four chains of each size, and the model with the tables of each.
./run.sh train_small train.py size=small seeds=0,1,2,3,4,5 device=cuda compare=200 threads=16
./run.sh train_full train.py size=full seeds=0,1,2,3,4,5 device=cuda compare=200 threads=16
# Six other seeds of each size, which no trial ran. The logs have their first run, with
# the code as it was after the last choice of the lesson.
./run.sh fresh_small train.py size=small seeds=100,101,102,103,104,105 device=cuda \
    compare=200 threads=16
./run.sh fresh_full train.py size=full seeds=100,101,102,103,104,105 device=cuda \
    compare=200 threads=16
# The table of the one seed whose learned table is not the hand-written one: the trainings
# of this seed again.
./run.sh tables_small tables.py size=small seeds=103 device=cuda
./run.sh tables_full tables.py size=full seeds=103 device=cuda
# Thirty more seeds for the chain `values` alone, which no run had before: how often a
# seed needs more than one training, and if a seed fails.
more=$(seq -s, 200 229)
./run.sh values_full train.py size=full seeds="$more" device=cuda chains=values
./run.sh values_small train.py size=small seeds="$more" device=cuda chains=values
