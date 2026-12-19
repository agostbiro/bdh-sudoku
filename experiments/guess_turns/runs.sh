#!/usr/bin/env bash
# The runs of the logs of this folder, in their order. Each one is on the processor.
# A run that fails ends the script: the runs after it read its log.
set -eu
cd "$(dirname "$0")"
./run.sh count_small count.py size=small seeds=0,1,2 workers=24
./run.sh count_full count.py size=full seeds=0,1,2 workers=24
./run.sh count_full_cap3 count.py size=full seeds=0,1,2 cap=3 workers=24
./run.sh count_full_cap6 count.py size=full seeds=0,1,2 cap=6 workers=24
./run.sh searches_full searches.py log=count_full puzzles=20000 workers=24
./run.sh searches_full_cap3 searches.py log=count_full_cap3 puzzles=20000 turns=last workers=24
./run.sh searches_full_cap6 searches.py log=count_full_cap6 puzzles=20000 turns=last workers=24
