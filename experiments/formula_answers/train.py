"""Train each learned block of the formulas (SAT) from formulas and their answers, with no
teacher (`inner.ANSWER_FORMULAS`, `inner.train`), for some seeds, and run the model with
the learned weights.

    python train.py size=full seeds=0,1,2,3,4,5 device=cuda compare=200 threads=16

The arguments are key=value: `size` (small or full: small), `seeds` (0), `lesson` (the
number of the formulas of a seed: 2000), `random` and `few` (the numbers of the states:
300000 and 600000, those of the script of the module), `device` (cpu, or cuda for the
graphics card), `compare` (the largest number of the formulas of each set of the
comparison: 0, no comparison), `threads` (those of the comparison: each processor) and
`chains` (the names of the chains that train, with commas: each of the four). A seed, `few`
and `compare` are 0 or more, and `lesson`, `random` and `threads` are 1 or more: the chain
`conflict` has the `random` states only, which are made from formulas. A run with fewer
than the four chains has no comparison: a model runs with the tables of each chain only.
Its first line has the names of its chains. An argument that is there twice is an error:
the script would read the last one only.

The teacher is the rule function of the normal search program (`trained.sat_roles`): it
says what each neuron must give in a state of a search. No training of this script reads
it. A formula of a training is made up with an answer (`sat_answers.planted`): the answer
is drawn first, and each clause is drawn again until the answer has a true literal in it.
No program solves a formula. The trainings read two things:

- **The causes.** The same search as for Sudoku (`answers.causes_of`) reads the answers
  and returns sets of literals of which each answer has exactly one true literal. For the
  formulas these are the two literals of each variable. The targets of the chains `values`,
  `writes` and `can_branch` are sums over these sets (`sat_answers.cause_roles`).
- **What an answer is.** The chain `conflict` learns when a state is sound from states of
  two kinds (`sat_answers.states`). In the first kind the answer of the formula is inside:
  each of its true literals is alive, so the state is sound. In the second kind each
  variable has a value, and the state is sound if these values are an answer of the
  formula, and only then.

The model is the one with the net of the module (`inner.NET_FORM`). The four chains have
each learned block of its SAT: `values` (the blocks `free`, `force`, `pick`), `conflict`
(`empty`, `sound`), `writes` and `can_branch`. The neurons of `free` and of `empty` are
inner neurons: no example has a target for them.

A line of a chain has the facts of its training for one seed (`inner.train`):

- `causes`, `known`: the number of the causes that the answers give, and if they are the
  two literals of each variable. No training reads `known`.
- `exact`: the chain is solved. The whole numbers of the training give each target of each
  example (`examples`, `wrong_examples`). `test_examples` and `test_wrong_examples` are
  for the states of the test, a fifth as many, made from a fifth as many other formulas
  with the targets of the same causes. Before a training, the lesson checks that each
  answer of the formulas of the test has exactly one true literal of each cause: no
  training starts if one does not, and the line then has `failed`. After that the test
  changes no weight, and `exact` does not read it.
- `small_examples`: for a chain that trains with the sizes of a smaller model
  (`Chain.small`), the number of its examples there. The examples above are then those of
  the model of the run: the weights of the smaller model are put at each site of this
  model, and each example is a check.
- `teacher_examples`, `teacher_wrong_examples`, and the same with `teacher_test_`: the
  states of the teacher and its targets, as a check after the training.
- `test_seen`, `teacher_seen`, `teacher_test_seen`: the number of the examples of the test,
  of the teacher and of the test of the teacher whose given values an example of the
  training has too. Such an example is no new state for the chain. A chain reads few
  neurons: `can_branch` reads the neurons of `pick`, of which one fires or none.
- `trainings`, `tried`: the number of the trainings of the chain, and one entry for each of
  them. Each training has the same examples. The random batches differ, and so do the
  first weights of a chain with inner neurons: the weights of a chain with no inner neuron
  start at 0. `wrong` is the number of the examples that its whole numbers get wrong.
  `fits` says if the training gave tables with the form of the model: its inner neurons
  that are in use fit the places of the model. `stopped` is for a training that the module
  stopped before its end, and says where. Such a training gave no tables: its `fits` is
  false, and nothing was checked for it. The next training follows a training that is
  stopped, has a wrong example or does not fit.
- `weights`: for each block of the chain, the number of the weights of its table that are
  not 0.
- `hand`: for each block of the chain, if its table is the hand-written one of the model.
  None for a chain that is not solved.

A line with `model` is a run of a model on formulas (with `compare`):

- `model` is "hand" for the hand-written model, once before the trainings, and "learned"
  for the model of a seed: the tables of the solved chains are in the place of the
  hand-written weights of their blocks (`inner.wire`). Each other weight is hand-written.
- `solved`, `blocks`: the number of the solved chains of the seed and of their blocks. A
  seed with a chain that is not solved has no run.
- `hand_edges`: each edge between two neurons of this model is an edge of the hand-written
  model with the same weight, and the other way round.
- `formulas`: for each set of formulas that fits the model (`sat.SETS`), the counts of the
  comparison with the normal program `sat.dpll` (`shared.compare_formulas`): the number of
  the formulas, of those for which the model stopped, of those with the same answer, and
  of those with the same guesses in the same order. A set has its first `compare`
  formulas, or each of its formulas if it has fewer: `formulas` is the number that ran. A
  run of the model has `shared.ROUNDS` rounds at most. `variables` is the number of the
  variables of a formula of the set. The program gets the number of the variables of the
  model: when a search comes to a variable that no clause has, the model guesses a value
  for it, and so does this program. No set of `sat.SETS` fits the small model: its set
  has mixed formulas with its 5 variables and up to 8 clauses.
"""

import json
import os
import sys
import time

import numpy as np

from bdh_sudoku.backtracking import inner, sat, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel

# The numbers of the states: those of the script of the module.
STATES = {name: inner.TRAINING[name] for name in ("random", "few")}


def sets_of(size):
    """Return the sets of formulas of the comparison for a model: those of `sat.SETS` that
    fit it, or one set of mixed formulas with its sizes if none does."""
    fitting = tuple(one for one in sat.SETS if one[1] <= size.variables and one[3] <= size.clauses)
    return fitting or (("mixed", size.variables, 0, size.clauses, sat.SETS[-1][-1]),)


def compare(model, count, threads):
    """Return the counts of the comparison of a model with the normal program for the first
    `count` formulas of each set, or for each formula of a set with fewer. A run of the
    model has `shared.ROUNDS` rounds at most: a model with learned tables that are wrong
    outside their lesson could search with no end, and such a run then counts as not
    stopped."""
    fast, lines = FastKernel(model), []
    for kind, variables, least, most, whole in sets_of(shared.sizes(model)):
        make = sat.mixed_formulas if kind == "mixed" else sat.random_formulas
        some = make(min(whole, count), variables, least, most, sat.SEED)
        counts = shared.compare_formulas(fast, some, shared.ROUNDS, threads)
        names = ("formulas", "stopped", "same_answer", "same_guesses")
        line = {"kind": kind, "variables": variables} | {name: counts[name] for name in names}
        lines.append(line | {"rounds_mean": round(counts["rounds_mean"], 1)})
    return lines


def same_edges(model, other):
    """Return if two models have the same edges of gx, with the same weights."""

    def ordered(one):
        order = np.lexsort((one.gx_weight, one.gx_source, one.gx_target))
        return [np.asarray(part)[order] for part in (one.gx_target, one.gx_source, one.gx_weight)]

    return all(np.array_equal(a, b) for a, b in zip(ordered(model), ordered(other), strict=True))


def line_of(seed, fact, learned, model):
    """Return the facts of the training of a chain as a line of the log."""
    line = {"seed": seed, "chain": fact["chain"], "method": fact["method"]}
    line |= {"source": fact["source"]}
    if "answers" in fact:
        line |= {"causes": fact["answers"]["causes"], "known": fact["answers"]["known"]}
    line["exact"] = fact["exact"]
    names = ("examples", "wrong_examples", "test_examples", "test_wrong_examples")
    every = (*names, "test_seen", "small_examples", *(f"teacher_{name}" for name in names))
    every += ("teacher_seen", "teacher_test_seen", "failed")
    line |= {name: fact[name] for name in every if name in fact}
    tried = fact.get("tried", ())
    line |= {"trainings": len(tried)}
    line["tried"] = [
        {name: one[name] for name in ("stopped", "fits", "wrong") if name in one} for one in tried
    ]
    line["weights"], line["hand"] = None, None
    blocks = (*fact.get("inner", ()), *fact.get("taught", ()))
    if all(("sat", name) in learned for name in blocks) and blocks:
        tables = {name: np.asarray(learned["sat", name]) for name in blocks}
        line["weights"] = {name: int(np.count_nonzero(table)) for name, table in tables.items()}
        line["hand"] = {
            name: bool(
                np.array_equal(table, trained.hand(model, "sat", trained.block_of("sat", name)))
            )
            for name, table in tables.items()
        }
    return line | {"seconds": fact["seconds"]}


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, device = int(options.pop("lesson", "2000")), options.pop("device", "cpu")
    states = {name: int(options.pop(name, count)) for name, count in STATES.items()}
    count = int(options.pop("compare", "0"))
    threads = int(options.pop("threads", os.cpu_count()))
    known = [chain.name for chain in inner.ANSWER_FORMULAS]
    names = options.pop("chains", ",".join(known)).split(",")
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in {"seeds": min(seeds), "few": states["few"], "compare": count}.items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    # The chain `conflict` has the states that are made from formulas only: `random`.
    for name, number in {"lesson": lesson, "random": states["random"], "threads": threads}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    if not set(names) <= set(known) or len(set(names)) != len(names):
        raise SystemExit(f"The argument `chains` has names of {', '.join(known)}, each one time.")
    if count and len(names) != len(known):
        raise SystemExit("The comparison (`compare`) needs each chain: a run with some has none.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    head = f"{size_name} size, {states}, device {device}, lesson {lesson}, compare {count}"
    # The chains train in the order of the module, also if the argument has another one.
    mine = tuple(chain for chain in inner.ANSWER_FORMULAS if chain.name in names)
    if len(mine) != len(known):
        head += f", chains {','.join(chain.name for chain in mine)}"
    print(head, flush=True)
    if count:
        start = time.perf_counter()
        line = {"model": "hand", "formulas": compare(model, count, threads)}
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
    chains = {"sat": mine}
    for seed in seeds:
        learned, facts = inner.train(
            size, model, ("sat",), chains, searches=lesson, seed=seed, device=device, **states
        )
        for fact in facts:
            print(json.dumps(line_of(seed, fact, learned, model)), flush=True)
        if not count:
            continue
        start = time.perf_counter()
        line = {"seed": seed, "model": "learned"}
        line |= {"solved": sum(fact["exact"] for fact in facts), "blocks": len(learned)}
        if all(fact["exact"] for fact in facts):
            wired = inner.wire(model, learned, size)
            line["hand_edges"] = same_edges(wired, model)
            line["formulas"] = compare(wired, count, threads)
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
