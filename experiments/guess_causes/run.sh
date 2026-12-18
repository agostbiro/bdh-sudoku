#!/usr/bin/env bash
# Run a script of this folder and write its output to a log whose first line is the command.
#     ./run.sh <name of the log> <script> <arguments>
set -u
cd "$(dirname "$0")"
name=$1
script=$2
shift 2
mkdir -p logs
export CUDA_VISIBLE_DEVICES=
echo "\$ CUDA_VISIBLE_DEVICES= PYTHONPATH=../../src python $script $*" > "logs/$name.log"
PYTHONPATH=../../src python "$script" "$@" >> "logs/$name.log" 2>&1
