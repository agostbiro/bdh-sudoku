"""Train the block `naked` of Sudoku from puzzles and their answers, as a chain of its own
(`inner.ANSWER_NAKED`, `inner.train`), for some seeds.

    python naked.py size=full seeds=0,1,2,3,4,5 device=cuda

The arguments are key=value: `size` (small or full: small), `seeds` (0), `lesson` (the
number of the puzzles of a seed: 2000), `random` and `few` (the numbers of the states:
300000 and 600000, those of the other chains with the method "shared" in `train.py`),
`device` (cpu, or cuda for the graphics card) and `give_up`. A seed, `random` and `few`
are 0 or more, and `lesson` is 1 or more.

`give_up` is a share from 0 to 1. The module stops a training at a check if more than this
share of the examples is a mistake there, and the next training follows. A mistake of a
check is an example with a sum that is farther than `inner.FAR` from its target, with the
weights of that step: these are no whole numbers yet. Without the argument, the chain has
the share of each chain with the method "shared" (`inner.SHARED`: a tenth), and this is
the chain of the module. With 0 no training is stopped: this is for a control, and no
model has the weights of such a run.

A neuron of `naked` says that a candidate is the only one of its cell. The answer neurons
read these neurons, and so do the neurons that remove candidates. The chain has no inner
neuron: the block reads the candidates, and each of its neurons has a target in each
state. The states are those of a lesson from answers (`inner.answer_states`): `random`
random states made from the puzzles and their answers, and `few` states with few
candidates, which are made with no puzzle. The target is the role `naked` that the causes
of the answers give (`answers.cause_roles`): the candidate is alive, and no other
candidate of the cause of its cell is. The numbers of the candidates say which cause is a
cell. No two weights are shared: a neuron can read each candidate of the grid. No training
reads the teacher, the rule function of the normal search program. It is a check after the
training. For 81 cells the puzzles are of the first half of `data/train.csv`, and those of
the test of a training of the second half. No run reads `data/test.csv`.

A line has the facts of the chain of one seed (`inner.train`):

- `causes`, `known`: the number of the causes that the answers give, and if they are those
  of the rules of Sudoku. No training reads `known`.
- `exact`: the chain is solved. The whole numbers of the training give each target of each
  example (`examples`, `wrong_examples`). `test_examples` and `test_wrong_examples` are
  for the states of the test, a fifth as many: random states made from a fifth as many
  other puzzles, and states with few candidates, with the targets of the same causes.
  Before a training, the lesson checks that each answer of the puzzles of the test has
  exactly one candidate of each cause: no training starts if one does not, and the line
  then has `failed`. After that the test changes no weight, and `exact` does not read it.
- `teacher_examples`, `teacher_wrong_examples`, and the same with `teacher_test_`: the
  states of the teacher and its targets, as a check after the training.
- `trainings`, `tried`: the number of the trainings of the chain, and one entry for each of
  them. Each training has the same examples and starts with weights of 0: only the random
  batches differ. `wrong` is the number of the examples that its whole numbers get wrong.
  `stopped` is for a training that the module stopped before its end, and says at which
  check: more than the share `give_up` of the examples were mistakes there. The next
  training follows a training that is stopped or has a wrong example.
- `weights`: the number of the weights of the table that are not 0.
- `hand`: the table is the hand-written one of the model: 1 for the candidate of the
  neuron, -1 for each other candidate of its cell, and no other weight. None for a chain
  that is not solved.
"""

import dataclasses
import json
import sys

import numpy as np

from bdh_sudoku.backtracking import inner, shared, trained

# The numbers of the states: those of the saved run of the module with answers.
STATES = {name: inner.TRAINING[name] for name in ("random", "few")}


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, device = int(options.pop("lesson", "2000")), options.pop("device", "cpu")
    states = {name: int(options.pop(name, count)) for name, count in STATES.items()}
    give_up = options.pop("give_up", None)
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in ({"seeds": min(seeds)} | states).items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    if lesson < 1:
        raise SystemExit("The argument `lesson` is 1 or more.")
    chain = inner.ANSWER_NAKED
    if give_up is not None:
        if not 0 <= float(give_up) <= 1:
            raise SystemExit("The argument `give_up` is from 0 to 1.")
        chain = dataclasses.replace(chain, options=(("give_up", float(give_up)),))
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    hand = trained.hand(model, "sudoku", trained.block_of("sudoku", "naked"))
    head = f"{size_name} size, {states}, device {device}, lesson {lesson}"
    print(head + ("" if give_up is None else f", give_up {float(give_up)}"), flush=True)
    for seed in seeds:
        learned, (fact,) = inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": (chain,)},
            searches=lesson,
            seed=seed,
            device=device,
            **states,
        )
        line = {"seed": seed, "chain": fact["chain"], "method": fact["method"]}
        line |= {"source": fact["source"]}
        if "answers" in fact:
            line |= {"causes": fact["answers"]["causes"], "known": fact["answers"]["known"]}
        line["exact"] = fact["exact"]
        names = ("examples", "wrong_examples", "test_examples", "test_wrong_examples")
        every = (*names, *(f"teacher_{name}" for name in names), "failed")
        line |= {name: fact[name] for name in every if name in fact}
        tried = fact.get("tried", ())
        line |= {"trainings": len(tried)}
        line["tried"] = [
            {name: one[name] for name in ("stopped", "wrong") if name in one} for one in tried
        ]
        table = learned.get(("sudoku", "naked"))
        line["weights"] = None if table is None else int(np.count_nonzero(table))
        line["hand"] = None if table is None else bool(np.array_equal(table, hand))
        print(json.dumps(line | {"seconds": fact["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
