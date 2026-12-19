"""Train chains of Sudoku with the source "answers" of the module, one seed after the other,
and count the seeds with a solved chain: with one training for a seed, as the script does it
with no key, the seeds whose first training solves the chain. With no key the chains are the
two rule chains, and `chains=guess` is the chain for the guess.

    python module.py seeds=0,1,2,3,4,5
    python module.py size=full seeds=0,1,2
    python module.py chains=guess trainings=24 seeds=0,1,2,3,4,5

`rate.py` and `writes.py` put their examples in the place of those of the module while a
training runs, and `rate.py` its sites too. This script puts nothing in the place of a
function:
`inner.train` does the whole work, with chains of `inner.ANSWER_CHAINS`. The examples of
`writes` and `conflict` and the sites of `conflict` come from puzzles and their answers
(`inner.answer_states`). The targets of `guess` come from the cost of a first guess in a
plain search of the puzzles (`answers.guess_costs`), and its sites are the cells. The teacher
checks each result.

A seed has its own puzzles, its own states and its own first weights. A chain has one
training for a seed (`trainings=1`): the script of the module does up to 8, until one solves
the chain. With the seed 0 and the numbers of the module, a training of the size `full`
on the graphics card is the training of the run of the module with `--answers`, with the
same examples and the same first weights: it is no second measurement.

The arguments are key=value: `size` (small or full), `seeds`, `chains` (the names, with a
comma: `writes,conflict`), `trainings` (the largest number of trainings of a chain for a
seed: 1; the module gives the chain `guess` up to 24), and `searches`, `random`, `few` and
`spare` (the numbers of the module for the size: `inner.SMALL_TRAINING` or
`inner.TRAINING`). `save` is a folder for the tables of a seed whose chains are all solved:
the file `seed<seed>.npz`, which `model_run.py` puts into the model. The script stops if
the folder has such a file of a seed of the run already. `choice` is for a
control of the chain `guess`: random states for the choice of the cell of a guess in its
lesson (`answers.choice_states`), as a share of the number of its random states. The
module has 0, so a lesson has none (`inner.GUESS_CHOICE`). With `choice=0.5` the lesson has
them as the random states of the teacher have them. The second line of the output then
says the share. The key is for a run with the chain `guess`: the lesson of the two rule
chains has no such states.

A line has the result of one chain for one seed:

- `solved`: `exact` of `inner.train`. The whole numbers are right in each example of the
  training, which the answers gave, and they fit the places of the model. No example of the
  teacher is read for this.
- `tried`: the result of each training.
- `examples`, `wrong_examples`, `test_examples`, `test_wrong_examples`: the examples of the
  training and those of its test. The test has states made from other puzzles, and random
  states with few candidates, which need no puzzle. With the key `choice`, random states
  for the choice of the cell of a guess are among both: `choice_states` of the count
  below has their number. The chain `guess` also trains with states of one cell alone and
  of two cells alone, which these fields do not count.
- `two_states`, `test_two_states`, `test_two_states_wrong`, for the chain `guess`: its
  examples of two states, those of its test, and how many of these the result gets wrong.
- `teacher`: the check with the teacher: the number of its examples and of those of its
  test, and how many of each the result gets wrong. For the chain `guess`, also the
  number of its examples of two states, and how many of them the result gets wrong.
  `same` says that each of these counts is 0.
  The states with few candidates of the teacher are those of the training again: only
  their targets are made in another way.
- `answers`: the facts of the search for the causes (`known` says that they are those of
  the rules of Sudoku), and under `check` the number of answers of the puzzles of the test
  and how many pairs of such an answer and a cause do not fit (`misfits`). With a misfit,
  or with too few answers for the search, a chain has no training: its line has `failed`,
  and `answers` is null. For the chain `guess`, `guess` of `answers` has the count of the
  cost of a first guess: `first` is the class of cells in which a guess costs less
  ("pair": a cell with 2 candidates, "more": a cell with more), `gap` and `error` are the
  difference of the two classes and its error, and `check` has the same count for the
  puzzles of the test (`answers.guess_costs` has each fact).

A chain whose trainings gave no tables has no checks: a training that stopped in its search
for whole numbers, or too few answers. The last line counts, for each chain, the seeds with
a solved chain, and those of them with `same`. With `trainings=1`, a solved chain is one
that its first training solved. With a larger number, a later training can solve it:
`tried` of its line says which one did.
"""

import json
import pathlib
import sys

import numpy as np

from bdh_sudoku.backtracking import inner, shared


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    names = options.pop("chains", "writes,conflict").split(",")
    count, save = int(options.pop("trainings", "1")), options.pop("save", None)
    choice = options.pop("choice", None)
    try:
        fine = choice is None or 0 <= float(choice) <= 1
    except ValueError:
        fine = False
    if not fine:
        raise SystemExit("The key `choice` is a share from 0 to 1.")
    if choice is not None and "guess" not in names:
        raise SystemExit("The key `choice` is for the chain `guess`.")
    old = [seed for seed in seeds if save and (pathlib.Path(save) / f"seed{seed}.npz").exists()]
    if old:
        # A seed with a chain that is not solved writes no file: the file of an earlier run
        # would then stay, and `model_run.py` would run the tables of that other run.
        text = f"The folder `{save}` has the tables of the seed {old[0]} of an earlier run"
        raise SystemExit(f"{text}: give a folder with no file of a seed of this run.")
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    numbers = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    numbers.pop("seed", None)
    numbers = {name: int(options.pop(name, value)) for name, value in numbers.items()}
    if options:
        raise SystemExit(f"There is no key `{sorted(options)[0]}`.")
    if len(set(seeds)) < len(seeds) or len(set(names)) < len(names):
        # The last line counts seeds: the same training twice would count as two.
        raise SystemExit("A seed or a chain is there twice.")
    known = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
    if set(names) - set(known):
        raise SystemExit(f"There is no chain `{sorted(set(names) - set(known))[0]}`.")
    chains = tuple(known[name] for name in names)
    if any(chain.source != "answers" for chain in chains):
        raise SystemExit("The script is for the chains with the source `answers`.")
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    print(f"{'full' if full else 'small'} size, {numbers}, trainings={count}, {chains}", flush=True)
    if choice is not None:
        text = "of the number of the random states of a lesson are its states for the"
        print(f"choice={float(choice)}: this share {text} choice of a guess", flush=True)
    totals = {name: {"seeds": 0, "solved": 0, "same": 0} for name in names}
    kept = inner.GUESS_CHOICE
    inner.GUESS_CHOICE = kept if choice is None else float(choice)
    try:
        for seed in seeds:
            learned, facts = inner.train(
                size, model, ("sudoku",), {"sudoku": chains}, seed=seed, tries=count, **numbers
            )
            if save and all(fact["exact"] for fact in facts):
                folder = pathlib.Path(save)
                folder.mkdir(parents=True, exist_ok=True)
                tables = {name: table for (_, name), table in learned.items()}
                np.savez(folder / f"seed{seed}.npz", **tables)
            for fact in facts:
                line = {"seed": seed, "chain": fact["chain"], "solved": bool(fact["exact"])}
                fields = ("tried", "failed", "in_use", "examples", "wrong_examples")
                fields += ("test_examples", "test_wrong_examples")
                line |= {name: fact[name] for name in fields if name in fact}
                fields = ("two_states", "test_two_states", "test_two_states_wrong")
                line |= {name: fact[name] for name in fields if name in fact}
                same = False
                if "teacher_examples" in fact:
                    wrong = (fact["teacher_wrong_examples"], fact["teacher_test_wrong_examples"])
                    # A chain with examples of two states: those of the teacher count too.
                    two = {
                        name: fact[f"teacher_{name}"]
                        for name in ("two_states", "two_states_wrong")
                        if f"teacher_{name}" in fact
                    }
                    same = wrong == (0, 0) and not two.get("two_states_wrong")
                    line["teacher"] = {
                        "examples": fact["teacher_examples"],
                        "wrong_examples": wrong[0],
                        "test_examples": fact["teacher_test_examples"],
                        "test_wrong_examples": wrong[1],
                        **two,
                        "same": same,
                    }
                line |= {"answers": fact.get("answers"), "seconds": fact["seconds"]}
                total = totals[fact["chain"]]
                total["seeds"] += 1
                total["solved"] += line["solved"]
                total["same"] += line["solved"] and same
                print(json.dumps(line), flush=True)
    finally:
        inner.GUESS_CHOICE = kept
    print(f"totals {json.dumps(totals)}", flush=True)


if __name__ == "__main__":
    main()
