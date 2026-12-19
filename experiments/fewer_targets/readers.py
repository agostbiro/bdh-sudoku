"""List the neurons that read each group of neurons that a chain teaches, in the model
with the net, and count the groups that no hand-written neuron reads.

    python readers.py size=small

The argument is key=value: `size` (small or full: small). An argument that is there twice
is an error.

A chain is a set of blocks that one training solves together (`inner.Chain`). Its inner
neurons have no target: the training finds what they say from the targets at the end of
the chain, and two of them can swap what they say. So with the present method, a group
with a target can be a group of inner neurons of a longer chain only if each neuron that
reads it learns in that chain too (`inner.obstacles`). A hand-written neuron that reads
the group needs what the group says today.

This count is a first check of that, for the present method, and no proof of more:

- A group that a hand-written neuron reads needs something that keeps what it says. A
  target for each example does that. Another method could do it in another way.
- A group that no hand-written neuron reads can still fail another condition of an inner
  neuron (`inner.obstacles`): a neuron of `force` of SAT has a gate that the count of the
  attention opens.

The groups are those of the blocks that a chain of `inner.COST_CHAINS` teaches
(`Chain.taught`). They are of two kinds (`method`):

- A chain with the method "shared": an example gives each neuron of the group a target.
  The targets of a group come from one role of the lesson (`role`): the role with the
  name of the group, or the role of its block (`Block.value`), which two groups of a
  block share.
- The chain of the guess, with the method "cost": no example gives a neuron a target.
  The tables of its blocks come from a fit of the costs of first guesses, which plain
  searches measure. Its `role` is null.

A neuron reads a group in one of three ways (`graph.Model`):

- `input`: it has an input weight from a neuron of the group (gx).
- `gate`: the attention value of a neuron of the group opens or closes its gate (gy).
- `memory`: a neuron of the group is the key or the value of a synapse that the Hebbian
  rule writes (gs). The hand-written attention reads this memory.

A reader is **learned** if the weight is a weight of a table of a chain: an input weight
of a block of a chain of `inner.COST_CHAINS`, from a group that the block reads. Each
other reader is hand-written: a gate and a synapse always are.

A line has one group: `task`, `chain`, `method`, `block`, `group`, `role`, its number
of `neurons`, the groups of its hand-written readers (`hand`, with the way of each) and
of its learned readers (`learned`), and `inner`: no hand-written neuron reads the group.

The last line has the counts: `groups` (the lines), `cost` (the groups of the chain with
the method "cost"), `targets` (the groups with a target for each example), `roles` (the
different roles of these groups), `hand` (those of them that a hand-written neuron
reads), and `inner` with `names` (those that no hand-written neuron reads).
"""

import json
import sys

import numpy as np

from bdh_sudoku.backtracking import inner, shared, trained


def owners(model):
    """Return the name of the group of each neuron: the first group of the model that has
    it, or None."""
    owner = np.full(model.count, None, dtype=object)
    for name, numbers in model.groups.items():
        numbers = np.asarray(numbers).ravel()
        fresh = numbers[[owner[number] is None for number in numbers]]
        owner[fresh] = name
    return owner


def learned_edges(model):
    """Return which edges of gx are weights of a table of a chain of `inner.COST_CHAINS`."""
    learned = np.zeros(len(model.gx_target), dtype=bool)
    for task, chains in inner.COST_CHAINS.items():
        for chain in chains:
            for name in (*chain.inner, *chain.taught):
                targets, sources = trained.neurons(model, task, trained.block_of(task, name))
                is_target = np.zeros(model.count, dtype=bool)
                is_target[targets] = True
                is_source = np.zeros(model.count, dtype=bool)
                is_source[sources] = True
                learned |= is_target[model.gx_target] & is_source[model.gx_source]
    return learned


def readers(model):
    """Return the lines of the groups that the chains of `inner.COST_CHAINS` teach."""
    owner, learned = owners(model), learned_edges(model)
    lines = []
    for task, chains in inner.COST_CHAINS.items():
        for chain in chains:
            for name in chain.taught:
                block = trained.block_of(task, name)
                # The role that gives the targets of a group. The chain with the method
                # "cost" has none: no example gives a neuron of it a target.
                told = chain.method != "cost"
                for target in block.targets:
                    group = np.asarray(model.groups[f"{task}.{target}"]).ravel()
                    inside = np.zeros(model.count, dtype=bool)
                    inside[group] = True
                    by_hand, by_table = set(), set()
                    from_group = inside[model.gx_source]
                    for edge in np.flatnonzero(from_group):
                        reader = owner[model.gx_target[edge]]
                        (by_table if learned[edge] else by_hand).add(("input", reader))
                    for edge in np.flatnonzero(inside[model.gy_value]):
                        by_hand.add(("gate", owner[model.gy_target[edge]]))
                    if inside[model.gs_key].any() or inside[model.gs_value].any():
                        by_hand.add(("memory", "synapses"))
                    lines.append(
                        {
                            "task": task,
                            "chain": chain.name,
                            "method": chain.method,
                            "block": name,
                            "group": target,
                            "role": (block.value or target) if told else None,
                            "neurons": len(group),
                            "hand": sorted(map(list, by_hand)),
                            "learned": sorted(map(list, by_table)),
                            "inner": not by_hand,
                        }
                    )
    return lines


def counts_of(lines):
    """Return the counts of the lines of `readers`, as the last line of the script."""
    told = [line for line in lines if line["role"] is not None]
    free = [f"{line['task']}.{line['group']}" for line in told if line["inner"]]
    return {
        "groups": len(lines),
        "cost": len(lines) - len(told),
        "targets": len(told),
        "roles": len({(line["task"], line["role"]) for line in told}),
        "hand": len(told) - len(free),
        "inner": len(free),
        "names": free,
    }


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    print(f"{size_name} size, {model.count} neurons", flush=True)
    lines = readers(model)
    for line in lines:
        print(json.dumps(line), flush=True)
    print(json.dumps(counts_of(lines)), flush=True)


if __name__ == "__main__":
    main()
