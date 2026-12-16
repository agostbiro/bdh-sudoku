#!/usr/bin/env bash
# Run the trainings of the measurement of the layout: the chain `conflict` of Sudoku of the
# module in the small model, with the examples of the teacher, and with one choice of the
# layout taken away in each run. The run `layout_plain` takes four numbers away at a time.
# Each run has 18 trainings, on the processor. A run with another kind of sites names each
# other setting of the chain of the module: `rate.py` gives such a chain no setting.
# `layout_no_limit` has no limit of the weights to `sound`. `layout_no_inhibit` keeps these
# weights from 0 to 1 (`excite` alone): a check that no training can give the rule then.
# The row of the table with a digit of a cell as a site is the run `small_teacher` of
# `./runs.sh digits`. The last run, `layout_no_below_card`, has the seeds of the first 2
# trainings of each seed of `layout_no_below` on the graphics card. With no graphics card
# the script leaves it out: on the processor it would write the log of another run.
#     ./layout.sh
# If a run fails, the script ends with an error and does not say that the runs are done.
# Do not change this file while a copy of it runs: bash reads it as it goes.
set -eu
cd "$(dirname "$0")"
export CPU=1
jobs=""
# Start a run in the background, and keep its process id.
start() {
    "$@" &
    jobs="$jobs $!"
}
all="labels=teacher seeds=0,1,2"
own="chain.cost=1e-4 chain.steps=30000 rate=0.003 again=1000 inhibit=True below=True"
start ./run.sh layout_base $all
start ./run.sh layout_sites_answers $all sites_from=answers
start ./run.sh layout_no_sites $all chain.sites=one $own
start ./run.sh layout_no_below $all below=False
start ./run.sh layout_no_limit $all inhibit=False excite=False
start ./run.sh layout_no_inhibit $all inhibit=False
start ./run.sh layout_rate $all rate=0.01
start ./run.sh layout_cost $all chain.cost=0.001
start ./run.sh layout_steps $all chain.steps=10000
start ./run.sh layout_no_again $all again=0
start ./run.sh layout_plain $all rate=0.01 chain.cost=0.001 chain.steps=10000 again=0
start ./run.sh layout_no_few $all teacher_few=0
start ./run.sh layout_no_random $all teacher_random=0
start ./run.sh layout_no_searches $all teacher_searches=0
if python -c "import sys, torch; sys.exit(not torch.cuda.is_available())"; then
    start env CPU=0 ./run.sh layout_no_below_card $all below=False trainings=2
else
    echo "No graphics card: the run layout_no_below_card is left out." >&2
fi
failed=0
for job in $jobs; do
    wait "$job" || failed=1
done
if [ "$failed" = 1 ]; then
    echo "A run of the layout failed: see its log." >&2
    exit 1
fi
echo "the runs of the layout are done"
