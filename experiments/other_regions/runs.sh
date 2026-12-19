#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. The first four need no graphics
# card. The trainings of the full size take about 30 minutes for a seed with one graphics
# card and 16 threads. A run that fails ends the script.
set -eu
cd "$(dirname "$0")"
seeds=0,1,2,3,4,5
fresh=100,101,102,103,104,105
./run.sh layouts_small layouts.py size=small
./run.sh layouts_full layouts.py size=full workers=16
./run.sh layouts_few layouts.py size=full seeds=10 answers=120 workers=16
./run.sh layouts_more layouts.py size=full seeds=10 answers=1000 workers=16
./run.sh train_small train.py size=small seeds=$seeds device=cuda compare=2000 \
    workers=16 threads=16
./run.sh boxes_small train.py size=small regions=boxes seeds=$seeds device=cuda \
    compare=2000 workers=16 threads=16
./run.sh train_full train.py size=full seeds=$seeds device=cuda compare=2000 \
    workers=16 threads=16
./run.sh fresh_small train.py size=small seeds=$fresh device=cuda compare=2000 \
    workers=16 threads=16
./run.sh fresh_full train.py size=full seeds=$fresh device=cuda compare=2000 \
    workers=16 threads=16
