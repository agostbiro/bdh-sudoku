#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The first two need no graphics
# card. The last four are the trainings of `experiments/maze_ways` and of
# `experiments/formula_answers`, with the same arguments: about 70 minutes with one
# graphics card and 16 threads. A run that fails ends the script.
set -eu
cd "$(dirname "$0")"
./run.sh grids_small grids.py size=small counts=5,10,20,50,100,300,2000 draws=40
./run.sh grids_full grids.py size=full counts=100,250,500,1000,2000,4000 draws=40
./run.sh maze_small ../maze_ways/train.py size=small seeds=0,1,2,3,4,5 device=cuda \
    compare=2000 threads=16
./run.sh maze_full ../maze_ways/train.py size=full seeds=0,1,2,3,4,5 device=cuda \
    compare=2000 threads=16
./run.sh formulas_small ../formula_answers/train.py size=small seeds=0,1,2,3,4,5 \
    device=cuda compare=200 threads=16
./run.sh formulas_full ../formula_answers/train.py size=full seeds=0,1,2,3,4,5 \
    device=cuda compare=200 threads=16
