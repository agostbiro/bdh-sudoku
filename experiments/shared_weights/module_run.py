"""Train a chain with the method `shared` of the module: `inner.train` with a chain of
`inner.SHARED_CHAINS`. Print the result of the chain and of each of its trainings.

    python module_run.py sudoku
    python module_run.py maze size=full seeds=0,1 tries=4
    python module_run.py sat chain=conflict

The first argument is the task: sudoku, maze or sat. Then key=value: `chain` (the name of a
chain of the task in `inner.SHARED_CHAINS`: with none, the first one, which is `guess` for
sudoku, `moves` for maze and `values` for sat), `size` (small or full), `seeds`, `spare`,
`tight` and `plain` (names of blocks with a plus between them; `tight=none` is no block),
`sites` (a name of `inner.Chain.sites`, as `one` for a training with no shared weights:
the chain `guess` has no such training), `small` (True: the training has the sizes of the
small model, `inner.Chain.small`), and the options of `inner.SHARED` and of `inner.learn`
that `train` does not set itself, as `tries`, `give_up`, `steps` or `device`. A value is a
number, True, False, or a text (`device=cpu`).

A chain of the task that is not in `inner.SHARED_CHAINS` runs as a try: the blocks of the
chain of `inner.CHAINS` with this name, the method "shared", and no numbers of its own. It
needs `sites`. With `bare=1`, a chain of `inner.SHARED_CHAINS` runs as a try too: `conflict`
of Sudoku was no chain of the method in the first runs of it.

    python module_run.py sudoku chain=conflict bare=1 sites=one excite=False cost=1e-4

For a solved chain with one inner block in its training, a line says if its tables are the
hand-written ones with the inner neurons in other places (`same_as_hand`). `conflict` of
Sudoku is such a chain: its two inner blocks learn as one block.
"""

import dataclasses
import sys

import numpy as np

from bdh_sudoku.backtracking import inner, shared, trained


def value_of(text):
    """Return the value of an option: True, False, a whole number, a number, or the text."""
    if text in ("True", "False"):
        return text == "True"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def same_as_hand(model, task, chain, learned):
    """Return if the tables of a solved chain are the hand-written ones, with the inner
    neurons of each pool in another order: None if the training of the chain has more than
    one inner block. An inner neuron is its line of weights and its column in each table
    that reads it. The other weights of a table must be the same."""
    layout = inner.Layout(task, chain, inner.sizes_of(model, task))
    if len(layout.inner) != 1:
        return None
    (inside,) = [block for block in layout.blocks if block.name in layout.inner]
    parts = [part for block in layout.blocks for part in layout.parts.get(block.name, [block])]
    hand = {part.name: trained.hand(model, task, part) for part in parts}
    mine = {part.name: learned[task, part.name] for part in parts}
    forms = []
    for tables in (mine, hand):
        tables = {name: np.asarray(table) for name, table in layout.join(tables).items()}
        form = []
        for pool in layout.pools[inside.name]:
            neurons = [tables[inside.name][layout.lines_of(inside, pool)]]
            for reader in layout.blocks:
                columns = layout.columns_of(reader, pool)
                if columns is not None:
                    neurons.append(tables[reader.name][:, columns].T)
                    tables[reader.name] = np.delete(tables[reader.name], columns, axis=1)
            neurons = np.concatenate(neurons, axis=1)
            form.append(neurons[np.lexsort(neurons.T[::-1])])
        form += [tables[block.name] for block in layout.blocks if block is not inside]
        forms.append(form)
    return all(np.array_equal(one, other) for one, other in zip(*forms, strict=True))


def main():
    task = sys.argv[1]
    options = dict(item.split("=") for item in sys.argv[2:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    training.pop("seed", None)
    training["spare"] = int(options.pop("spare", training["spare"]))
    chains = {chain.name: chain for chain in inner.SHARED_CHAINS[task]}
    name, bare = options.pop("chain", next(iter(chains))), options.pop("bare", "0") == "1"
    if name in chains and not bare:
        chain = chains[name]
    else:
        # A try: a chain of the task with no settings for the method.
        base = next(one for one in inner.CHAINS[task] if one.name == name)
        chain = inner.Chain(base.name, base.inner, base.taught, method="shared")
    if "sites" in options:
        chain = dataclasses.replace(chain, sites=options.pop("sites"))
    if "small" in options:
        # The training has the sizes of the small model, for a model of each size.
        small = inner.SMALL_SIZES if value_of(options.pop("small")) else None
        chain = dataclasses.replace(chain, small=small)
    if "plain" in options:
        chain = dataclasses.replace(chain, plain=tuple(options.pop("plain").split("+")))
    if "tight" in options:
        names = options.pop("tight")
        tight = () if names == "none" else tuple(names.split("+"))
        chain = dataclasses.replace(chain, tight=tight)
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    more = {name: value_of(value) for name, value in options.items()}
    print(f"{task}, {'full' if full else 'small'} size, {chain}, {training}, {more}", flush=True)
    for seed in seeds:
        learned, (fact,) = inner.train(
            size, model, (task,), {task: (chain,)}, seed=seed, **training, **more
        )
        print(f"seed {seed}: {inner._line(fact)}", flush=True)
        for one in fact.get("tried", ()):
            print(f"    {one}", flush=True)
        same = same_as_hand(model, task, chain, learned) if fact["exact"] else None
        if same is not None:
            text = "the tables are the hand-written ones, with the inner neurons in other"
            print(f"    {text} places: {same}", flush=True)


if __name__ == "__main__":
    main()
