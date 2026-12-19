"""Show each learned table of the formulas (SAT) that is not the hand-written one.

    python tables.py size=small seeds=103 device=cuda

The arguments are key=value: `size` (small or full: small), `seeds` (0), `lesson` (2000),
`random` and `few` (300000 and 600000) and `device` (cpu). They are those of `train.py`,
with the same meaning and the same limits. The script trains the four chains of a seed
with the same call as `train.py` (`inner.train` with `inner.ANSWER_FORMULAS`), so a seed
on the same kind of device gives the trainings of `train.py` again. It runs no model.

`train.py` says for each block if its learned table is the hand-written one of the model
(`hand`). This script shows the weights of a table that is not. A table has a weight for
each pair of a neuron of the block and a neuron that the block reads. A line of such a
block has:

- `seed`, `chain`, `block`.
- `places`: the weights that are not 0 are at the same places in both tables.
- `weights`: for each group of neurons that the block reads, and for `on`, the neuron that
  is always on, if the block reads it: the weights from this group that are not 0, as the
  number of the weights with each value, in the learned table (`learned`) and in the
  hand-written one (`hand`).

The last line of a seed has `solved` (the number of the solved chains), `blocks` (the
number of their blocks) and `other` (the blocks with a line above). A chain that is not
solved has no tables.
"""

import json
import sys

import numpy as np

from bdh_sudoku.backtracking import graph, inner, shared, trained

# The numbers of the states: those of the script of the module, as in `train.py`.
STATES = {name: inner.TRAINING[name] for name in ("random", "few")}


def dense(table):
    """Return a table of weights as an array (neurons, sources)."""
    return table.dense() if isinstance(table, graph.Sparse) else np.asarray(table)


def counts_of(weights):
    """Return the number of the weights of each value that is not 0."""
    values, counts = np.unique(weights[weights != 0], return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts, strict=True)}


def line_of(model, block, table):
    """Return the weights of a learned table and of the hand-written one of its block, by
    the groups that the block reads, or None if the two tables are the same."""
    hand, table = trained.hand(model, "sat", block), dense(table)
    if np.array_equal(table, hand):
        return None
    line = {"block": block.name, "places": bool(np.array_equal(table != 0, hand != 0))}
    names = [*block.sources, *(("on",) if block.bias else ())]
    weights, start = {}, 0
    for name in names:
        end = start + model.groups[f"sat.{name}"].size
        mine = {"learned": counts_of(table[:, start:end]), "hand": counts_of(hand[:, start:end])}
        weights[name], start = mine, end
    return line | {"weights": weights}


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, device = int(options.pop("lesson", "2000")), options.pop("device", "cpu")
    states = {name: int(options.pop(name, count)) for name, count in STATES.items()}
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in {"seeds": min(seeds), "few": states["few"]}.items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    for name, number in {"lesson": lesson, "random": states["random"]}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    print(f"{size_name} size, {states}, device {device}, lesson {lesson}", flush=True)
    chains = {"sat": inner.ANSWER_FORMULAS}
    for seed in seeds:
        learned, facts = inner.train(
            size, model, ("sat",), chains, searches=lesson, seed=seed, device=device, **states
        )
        other = []
        for chain in inner.ANSWER_FORMULAS:
            for name in (*chain.inner, *chain.taught):
                if ("sat", name) not in learned:
                    continue
                line = line_of(model, trained.block_of("sat", name), learned[("sat", name)])
                if line is not None:
                    other.append(name)
                    print(json.dumps({"seed": seed, "chain": chain.name} | line), flush=True)
        line = {"seed": seed, "solved": sum(fact["exact"] for fact in facts)}
        print(json.dumps(line | {"blocks": len(learned), "other": other}), flush=True)


if __name__ == "__main__":
    main()
