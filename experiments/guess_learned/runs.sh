#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. Each one is on the processor.
# A run that fails ends the script: the runs after it read its log.
set -eu
cd "$(dirname "$0")"
./run.sh train_small train.py size=small seeds=0,1,2 workers=40
./run.sh train_full train.py size=full seeds=0,1,2 workers=40
./run.sh searches_full searches.py log=train_full puzzles=20000 workers=40
./run.sh train_more train.py size=full seeds=3,4,5 workers=24
./run.sh searches_more searches.py log=train_more puzzles=20000 turns=last skip=0,1,2 workers=24
./run.sh train_full_near train.py size=full seeds=0,1,2 near=50 workers=40
./run.sh searches_full_near searches.py log=train_full_near puzzles=20000 turns=last workers=40
# Another draw of puzzles, less the draw of the runs above (`1000:20000`) and the checks of
# the six seeds: no choice of the experiment was made with these puzzles.
./run.sh fresh_full searches.py log=train_full seed=1 turns=last skip=3,4,5,1000:20000 workers=40
./run.sh fresh_more searches.py log=train_more seed=1 turns=last skip=0,1,2,1000:20000 workers=40
./run.sh model_small model.py log=train_small puzzles=2000 compare=2000
./run.sh model_full model.py log=train_full puzzles=200000 compare=2000
