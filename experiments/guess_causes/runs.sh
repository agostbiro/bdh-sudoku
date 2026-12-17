#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. Each one is on the processor.
set -u
cd "$(dirname "$0")"
./run.sh count_full count.py size=full seeds=0,1,2 workers=36
./run.sh count_small count.py size=small seeds=0,1,2 workers=36
./run.sh model_small model.py size=small puzzles=2000 orders=all compare=2000
./run.sh orders_full model.py size=full puzzles=2000 orders=all limit=1000000
./run.sh model_full model.py size=full puzzles=200000 compare=2000
./run.sh model_full_seed1 model.py size=full puzzles=20000 seed=1 compare=500
./run.sh model_full_seed2 model.py size=full puzzles=20000 seed=2 compare=500
./run.sh model_all model.py size=full puzzles=all
