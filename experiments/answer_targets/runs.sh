#!/usr/bin/env bash
# Run the trainings of the README, apart from the measurement of the layout (`layout.sh`).
# Each group writes the logs of one part of the README. The runs of a group of the small
# model go at the same time on the graphics card. A run of `writes` at 81 cells goes alone.
#     ./runs.sh digits    # part 1: a digit as a site
#     ./runs.sh causes    # part 2: the search for the causes, on the processor
#     ./runs.sh small     # part 3: the causes as the sites, 16 cells
#     ./runs.sh soft      # part 3: other weights of the soft examples, 16 cells
#     ./runs.sh full      # part 3: the causes as the sites, 81 cells, and runs of the model
#     ./runs.sh more      # part 3: more runs with the targets of the answer, 81 cells
#     ./runs.sh writes    # part 4: the chain `writes`, 16 cells, after the group `small`
#     ./runs.sh writes_full    # part 4: the chain `writes`, 81 cells, after the group `full`
#     ./runs.sh module    # part 6: the two chains with the source "answers" of the module
#     ./runs.sh repeats   # part 6: the states of a check that a training had, on the processor
#     ./runs.sh guess     # part 7: the rules of a guess in a plain search, on the processor
#     ./runs.sh classes   # part 8: the cost of a guess in two classes of cells, on the processor
#     ./runs.sh guess_chain    # part 8: the chain `guess` with the source "answers", 16 cells
#     ./runs.sh guess_chain_full    # part 8: the same at 81 cells, and runs of the model
#     ./runs.sh guess_control    # part 8: 81 cells with states for the choice of a guess
# A run that fails stops its group with an error: the last line says that a group is done
# only if each of its runs ended with no error.
# Do not change this file while a copy of it runs: bash reads it as it goes.
set -eu
cd "$(dirname "$0")"
seeds="seeds=0,1,2"
from="sites_from=answers"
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
        echo "A run of the group failed: see its log." >&2
        exit 1
    fi
}
case ${1:-} in
digits)
    bare="chain.sites=digits chain.plain=empty_cell chain.cost=1e-4 chain.steps=30000"
    bare="$bare rate=0.003 again=1000 inhibit=True per_weight=True $seeds"
    rm -rf tables/small_soft0.1
    start ./run.sh small_teacher labels=teacher $bare
    start ./run.sh small_soft0.1 soft=0.1 save=tables/small_soft0.1 $bare
    start ./run.sh small_soft1 soft=1 $bare
    start ./run.sh small_soft0 soft=0 $bare
    all_done
    SCRIPT=look.py ./run.sh look_small_soft0.1 tables/small_soft0.1
    ;;
causes)
    export CPU=1
    start env SCRIPT=causes.py ./run.sh causes_small size=small \
        counts=10,20,30,50,100,200,2000 $seeds roles=1
    start env SCRIPT=causes.py ./run.sh causes_full size=full \
        counts=50,100,150,200,500,2000 $seeds roles=1
    start env SCRIPT=other_rules.py ./run.sh other_rules
    all_done
    ;;
small)
    rm -rf tables/small_causes tables/small_answers_cause_sites
    start ./run.sh small_causes labels=causes $from $seeds save=tables/small_causes
    start ./run.sh small_causes_no_searches labels=causes $from searches=0 $seeds
    name=small_answers_cause_sites
    start ./run.sh $name labels=answers $from soft=0.1 $seeds save=tables/$name
    all_done
    for name in small_causes small_answers_cause_sites; do
        SCRIPT=look.py ./run.sh look_$name tables/$name
    done
    ;;
soft)
    for soft in 0 0.03 0.3 1; do
        start ./run.sh small_answers_cause_sites_soft$soft labels=answers $from soft=$soft \
            $seeds
    done
    all_done
    ;;
full)
    all="size=full trainings=4 $seeds"
    for name in full_causes_no_searches full_answers_cause_sites full_causes; do
        case $name in
        full_causes_no_searches) own="labels=causes searches=0" ;;
        full_answers_cause_sites) own="labels=answers soft=0.1" ;;
        full_causes) own="labels=causes" ;;
        esac
        rm -rf tables/$name
        ./run.sh $name $all $own $from save=tables/$name
        SCRIPT=model_run.py ./run.sh run_$name tables/$name size=full puzzles=1000
        SCRIPT=look.py ./run.sh look_$name tables/$name size=full
    done
    ;;
more)
    all="size=full trainings=4 labels=answers $from"
    ./run.sh full_answers_cause_sites_more $all seeds=3,4,5 soft=0.1
    for soft in 0.03 0.3; do
        start ./run.sh full_answers_cause_sites_soft$soft $all $seeds soft=$soft
    done
    all_done
    ;;
writes)
    rm -rf tables/small_rules
    SCRIPT=writes.py ./run.sh small_writes $seeds join=tables/small_causes save=tables/small_rules
    SCRIPT=model_run.py ./run.sh run_small_rules tables/small_rules puzzles=1000
    ;;
writes_full)
    rm -rf tables/full_rules
    SCRIPT=writes.py ./run.sh full_writes size=full $seeds join=tables/full_causes \
        save=tables/full_rules
    SCRIPT=model_run.py ./run.sh run_full_rules tables/full_rules size=full puzzles=1000
    # The same model with the tables of `conflict` of the run with no state of a search.
    SCRIPT=model_run.py ./run.sh run_full_rules_no_searches tables/full_rules size=full \
        puzzles=1000 join=tables/full_causes_no_searches
    ;;
module)
    # The seed 0 at 81 cells is the training of the run of the module with --answers.
    SCRIPT=module.py ./run.sh module_small seeds=0,1,2,3,4,5
    SCRIPT=module.py ./run.sh module_full size=full seeds=1,2
    ;;
repeats)
    # No training: the states of the trainings of the group `module`, made again.
    CPU=1 SCRIPT=repeats.py ./run.sh repeats_small seeds=0,1,2,3,4,5
    CPU=1 SCRIPT=repeats.py ./run.sh repeats_full size=full seeds=0,1,2
    ;;
guess)
    # No training and no model: a plain search with the causes of the answers.
    CPU=1 SCRIPT=guess.py ./run.sh guess_small seeds=0,1,2
    CPU=1 SCRIPT=guess.py ./run.sh guess_full size=full seeds=0,1,2
    ;;
classes)
    # No training and no model: the count of a lesson of the module, and a plain search.
    CPU=1 SCRIPT=classes.py ./run.sh classes_small seeds=0,1,2
    CPU=1 SCRIPT=classes.py ./run.sh classes_full size=full seeds=0,1,2
    ;;
guess_chain)
    # The order of the count, with 6 trainings for a seed, and the control with the other
    # order by hand (`order.py`), with up to 24 trainings as in the module.
    rm -rf tables/small_guess_pair
    start env SCRIPT=module.py ./run.sh module_guess_small chains=guess trainings=6 \
        seeds=0,1,2,3,4,5
    start env SCRIPT=order.py ./run.sh order_small_pair first=pair trainings=24 \
        seeds=0,1,2,3,4,5 save=tables/small_guess_pair
    all_done
    SCRIPT=model_run.py ./run.sh run_small_guess_pair tables/small_guess_pair
    ;;
guess_chain_full)
    # The seed 0 at 81 cells is the training of the run of the module with --answers.
    rm -rf tables/full_guess
    SCRIPT=module.py ./run.sh module_guess_full size=full chains=guess trainings=24 \
        seeds=1,2 save=tables/full_guess
    SCRIPT=model_run.py ./run.sh run_full_guess tables/full_guess size=full puzzles=1000
    ;;
guess_control)
    # The seeds of `guess_chain_full` again, with states for the choice of a guess in the
    # lesson of the chain: half as many as its random states, as the teacher has them. The
    # first weights of each training are those of that run.
    SCRIPT=module.py ./run.sh module_guess_full_choice size=full chains=guess \
        trainings=24 seeds=1,2 choice=0.5
    ;;
*)
    echo "A group is needed: digits, causes, small, soft, full, more, writes, writes_full," >&2
    echo "module, repeats, guess, classes, guess_chain, guess_chain_full or guess_control." >&2
    exit 2
    ;;
esac
echo "the runs of the group ${1:-} are done"
