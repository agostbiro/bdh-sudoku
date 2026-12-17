#!/usr/bin/env bash
# Run the trainings of the measurement of the layout at 81 cells: the chain `conflict` of
# Sudoku of the module with the examples of the teacher, and with one choice of the layout
# taken away in three more runs. `full_layout_plain` takes four numbers away at a time.
# Each run has 12 trainings (4 for each of 3 seeds), on the graphics card, two runs at a
# time. `layout.sh` has the runs of the small model.
#     ./layout_full.sh
# If a run fails, the script ends with an error and does not say that the runs are done.
# Do not change this file while a copy of it runs: bash reads it as it goes.
set -eu
cd "$(dirname "$0")"
all="size=full trainings=4 labels=teacher seeds=0,1,2"
jobs=""
# Start a run in the background, and keep its process id for `all_done`.
start() {
    "$@" &
    jobs="$jobs $!"
}
# Wait for each run in the background. If one of them failed, stop with an error.
all_done() {
    failed=0
    for job in $jobs; do
        wait "$job" || failed=1
    done
    jobs=""
    if [ "$failed" = 1 ]; then
        echo "A run of the layout failed: see its log." >&2
        exit 1
    fi
}
start ./run.sh full_layout_base $all
start ./run.sh full_layout_no_limit $all inhibit=False excite=False
all_done
start ./run.sh full_layout_no_below $all below=False
start ./run.sh full_layout_plain $all rate=0.01 chain.cost=0.001 chain.steps=10000 again=0
all_done
echo "the runs of the layout at 81 cells are done"
