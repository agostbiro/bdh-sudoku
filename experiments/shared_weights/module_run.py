"""Train a chain with the method `shared` of the module: `inner.train` with a chain of
`inner.SHARED_CHAINS`. Print the result of the chain and of each of its trainings.

    python module_run.py sudoku
    python module_run.py maze size=full seeds=0,1 tries=4

The first argument is the task: sudoku (the chain `guess`) or maze (the chain `moves`). Then
key=value: `size` (small or full), `seeds`, `spare`, `tight` (names of blocks with a plus
between them, or none), and each option of `inner.learn` and of `inner.SHARED`, as `tries`.
"""

import dataclasses
import sys

from bdh_sudoku.backtracking import inner, shared


def number(text):
    return float(text) if "." in text or "e" in text else int(text)


def main():
    task = sys.argv[1]
    options = dict(item.split("=") for item in sys.argv[2:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    training.pop("seed", None)
    training["spare"] = int(options.pop("spare", training["spare"]))
    (chain,) = inner.SHARED_CHAINS[task]
    if "tight" in options:
        names = options.pop("tight")
        tight = () if names == "none" else tuple(names.split("+"))
        chain = dataclasses.replace(chain, tight=tight)
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    more = {name: number(value) for name, value in options.items()}
    print(f"{task}, {'full' if full else 'small'} size, {chain}, {training}, {more}", flush=True)
    for seed in seeds:
        _, (fact,) = inner.train(
            size, model, (task,), {task: (chain,)}, seed=seed, **training, **more
        )
        print(f"seed {seed}: {inner._line(fact)}", flush=True)
        for one in fact.get("tried", ()):
            print(f"    {one}", flush=True)


if __name__ == "__main__":
    main()
