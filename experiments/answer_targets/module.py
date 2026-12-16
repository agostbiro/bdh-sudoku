"""Train the two rule chains of Sudoku with the source "answers" of the module, one seed after
the other, and count the seeds with a solved chain: with one training for a seed, as the
script does it with no key, the seeds whose first training solves the chain.

    python module.py seeds=0,1,2,3,4,5
    python module.py size=full seeds=0,1,2

`rate.py` and `writes.py` put their examples in the place of those of the module while a
training runs, and `rate.py` its sites too. This script puts nothing in the place of a
function:
`inner.train` does the whole work, with the chains `writes` and `conflict` of
`inner.ANSWER_CHAINS`. Their examples and the sites of `conflict` come from puzzles and their
answers (`inner.answer_states`), and the teacher checks each result.

A seed has its own puzzles, its own states and its own first weights. A chain has one
training for a seed (`trainings=1`): the script of the module does up to 8, until one solves
the chain. With the seed 0 and the numbers of the module, a training of the size `full`
on the graphics card is the training of the run of the module with `--answers`, with the
same examples and the same first weights: it is no second measurement.

The arguments are key=value: `size` (small or full), `seeds`, `chains` (the names, with a
comma: `writes,conflict`), `trainings` (the largest number of trainings of a chain for a
seed: 1), and `searches`, `random`, `few` and `spare` (the numbers of the module for the
size: `inner.SMALL_TRAINING` or `inner.TRAINING`).

A line has the result of one chain for one seed:

- `solved`: `exact` of `inner.train`. The whole numbers are right in each example of the
  training, which the answers gave, and they fit the places of the model. No example of the
  teacher is read for this.
- `tried`: the result of each training.
- `examples`, `wrong_examples`, `test_examples`, `test_wrong_examples`: the examples of the
  training and those of its test. The test has states made from other puzzles, and random
  states with few candidates, which need no puzzle.
- `teacher`: the check with the teacher: the number of its examples and of those of its
  test, and how many of each the result gets wrong. `same` says that both counts are 0.
  The states with few candidates of the teacher are those of the training again: only
  their targets are made in another way.
- `answers`: the facts of the search for the causes (`known` says that they are those of
  the rules of Sudoku), and under `check` the number of answers of the puzzles of the test
  and how many pairs of such an answer and a cause do not fit (`misfits`). With a misfit,
  or with too few answers for the search, a chain has no training: its line has `failed`,
  and `answers` is null.

A chain whose trainings gave no tables has no checks: a training that stopped in its search
for whole numbers, or too few answers. The last line counts, for each chain, the seeds with
a solved chain, and those of them with `same`. With `trainings=1`, a solved chain is one
that its first training solved. With a larger number, a later training can solve it:
`tried` of its line says which one did.
"""

import json
import sys

from bdh_sudoku.backtracking import inner, shared


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    names = options.pop("chains", "writes,conflict").split(",")
    count = int(options.pop("trainings", "1"))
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
    chains = tuple(known[name] for name in names)
    if any(chain.source != "answers" for chain in chains):
        raise SystemExit("The script is for the chains with the source `answers`.")
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    print(f"{'full' if full else 'small'} size, {numbers}, trainings={count}, {chains}", flush=True)
    totals = {name: {"seeds": 0, "solved": 0, "same": 0} for name in names}
    for seed in seeds:
        _, facts = inner.train(
            size, model, ("sudoku",), {"sudoku": chains}, seed=seed, tries=count, **numbers
        )
        for fact in facts:
            line = {"seed": seed, "chain": fact["chain"], "solved": bool(fact["exact"])}
            fields = ("tried", "failed", "in_use", "examples", "wrong_examples")
            fields += ("test_examples", "test_wrong_examples")
            line |= {name: fact[name] for name in fields if name in fact}
            same = False
            if "teacher_examples" in fact:
                wrong = (fact["teacher_wrong_examples"], fact["teacher_test_wrong_examples"])
                same = wrong == (0, 0)
                line["teacher"] = {
                    "examples": fact["teacher_examples"],
                    "wrong_examples": wrong[0],
                    "test_examples": fact["teacher_test_examples"],
                    "test_wrong_examples": wrong[1],
                    "same": same,
                }
            line |= {"answers": fact.get("answers"), "seconds": fact["seconds"]}
            total = totals[fact["chain"]]
            total["seeds"] += 1
            total["solved"] += line["solved"]
            total["same"] += line["solved"] and same
            print(json.dumps(line), flush=True)
    print(f"totals {json.dumps(totals)}", flush=True)


if __name__ == "__main__":
    main()
