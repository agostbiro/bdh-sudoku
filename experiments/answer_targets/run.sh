#!/usr/bin/env bash
# Run a script of this folder and write its output to a log whose first line is the command.
#     ./run.sh <name of the log> <arguments of rate.py>
#     CPU=1 ./run.sh <name of the log> <arguments>           # on the processor, 4 threads
#     SCRIPT=causes.py ./run.sh <name of the log> <arguments>   # another script than rate.py
set -u
cd "$(dirname "$0")"
name=$1
shift
script=${SCRIPT:-rate.py}
mkdir -p logs
before="PYTHONPATH=../../src"
if [ "${CPU:-0}" = 1 ]; then
    export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    before="CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $before"
fi
echo "\$ $before python $script $*" > "logs/$name.log"
PYTHONPATH=../../src python "$script" "$@" >> "logs/$name.log" 2>&1
