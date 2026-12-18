"""Count the states of the checks of a chain that are states of its training too.

    python repeats.py seeds=0,1,2,3,4,5
    python repeats.py size=full seeds=0,1,2

The module trains the chains `writes` and `conflict` of Sudoku from puzzles and their
answers (`inner.train` with the chains of `inner.ANSWER_CHAINS`). It checks each result in
two ways: with the test of the chain, whose states are drawn again with other seeds, and with
the examples of the teacher. A state of a check that the training had is no new test of the
chain. This script counts them. It trains nothing, and it runs on the processor.

A state counts in two ways, for the two chains:

- `candidates`: it has the candidates of a state of the training of `conflict`. This chain
  reads the candidates only. Its training has the states of `inner.answer_states` and the
  states of one cause alone (`answers.alone_states`).
- `whole`: it has the candidates, the clues and the guess of a state of the training of
  `writes`, which reads the three.

A line has the counts of one seed, with the numbers of the module for the size. The
states are those that `inner.train` makes for the two chains (`inner._answer_lesson`). A
seed whose chains have no training has no counts: its line has `failed`, the reason. That
is so if the answers are too few for the search for the causes, if an answer of the puzzles
of the test does not fit a cause, and if the causes are not those of the rules of Sudoku
(`known` of the facts of the search): the chain `conflict` can then have no sites. Each
training of the logs of `module.py` had the causes of the rules.

- `training`: the number of the states of `inner.answer_states`, how many differ in their
  candidates (`candidates`) and in the three (`whole`), how many have each candidate
  alive (`alive`), and the number of the states of one cause alone (`alone`).
- `test`: the states of the test of a chain. `random` has those made from other puzzles,
  and `few` those with few candidates: the number of `states`, and how many of them the
  training had (`candidates`, `whole`).
- `teacher` and `teacher_test`: the states of the teacher and those of its test
  (`inner.states_of`). `few` is the number of its states with few candidates. `few_same`
  says that these are the states with few candidates of the chain again, state for state:
  those of its training for `teacher`, and those of its test for `teacher_test`. `other`
  counts its other states, which come from its searches and from its own random draws:
  `states`, `candidates`, `whole`, and how many have each candidate alive (`alive`).

The arguments are key=value: `size` (small or full), `seeds`, and `searches`, `random` and
`few` (the numbers of the module for the size: `inner.SMALL_TRAINING` or `inner.TRAINING`).
`random` and `few` are 5 or more: the test of a chain then has a fifth of each.
"""

import json
import sys

import numpy as np

from bdh_sudoku.backtracking import answers, inner, shared

# What a chain reads of a state: `conflict` the candidates, `writes` these three roles.
READ = {"candidates": ("cand",), "whole": ("cand", "recall", "decide")}


def keys(roles, names, begin=0, end=None):
    """Return a key for each state from `begin` to `end`: its bits in the roles `names`.
    Two states have one key exactly if they are the same in these roles."""
    end = len(roles["cand"]) if end is None else end
    parts = [np.asarray(roles[name][begin:end]).reshape(end - begin, -1) > 0 for name in names]
    return [row.tobytes() for row in np.packbits(np.concatenate(parts, axis=1), axis=1)]


def count(roles, begin, end, seen):
    """Return the number of the states from `begin` to `end`, and how many of them are in
    `seen`: a dictionary from a name of `READ` to the keys of the states of a training."""
    line = {"states": end - begin}
    for label, names in READ.items():
        line[label] = sum(key in seen[label] for key in keys(roles, names, begin, end))
    return line


def alive(roles, begin, end):
    """Return how many of the states from `begin` to `end` have each candidate alive."""
    cand = np.asarray(roles["cand"][begin:end]).reshape(end - begin, -1)
    return int((cand > 0).all(axis=1).sum())


def repeats(size, searches, random, few, seed):
    """Return the counts of one seed: see the text of the script. The states are those of
    `inner.train` for these numbers and this seed. If the chains have no training, the
    result has the seed and `failed` only."""
    if random < 5 or few < 5:
        raise SystemExit("`random` and `few` are 5 or more.")
    mine = inner._answer_lesson(size, searches, random, few, seed)
    if "failed" in mine:
        return {"seed": seed, "failed": mine["failed"]}
    if not mine["facts"]["known"]:
        text = "The causes are not those of the rules of Sudoku: the search needs more"
        return {"seed": seed, "failed": f"{text} answers."}
    roles, fresh, causes = mine["roles"], mine["fresh"], mine["causes"]
    less = (max(1, searches // 5), random // 5, few // 5)
    seen = {label: set(keys(roles, names)) for label, names in READ.items()}
    line = {"seed": seed, "misfits": mine["facts"]["check"]["misfits"]}
    line["training"] = {"states": len(roles["cand"])}
    line["training"] |= {label: len(found) for label, found in seen.items()}
    line["training"]["alive"] = alive(roles, 0, len(roles["cand"]))
    # The chain `conflict` trains with the states of one cause alone too.
    alone, _ = answers.alone_states(causes, size.order**6)
    seen["candidates"] |= set(keys({"cand": alone}, ("cand",)))
    line["training"]["alone"] = len(alone)
    line["test"] = {
        "random": count(fresh, 0, less[1], seen),
        "few": count(fresh, less[1], less[1] + less[2], seen),
    }
    checks = (
        ("teacher", roles, (searches, random, few, seed)),
        ("teacher_test", fresh, (*less, seed + 5)),
    )
    for label, own, numbers in checks:
        theirs = inner.states_of("sudoku", size, *numbers)
        last = numbers[2]
        other, begin = len(theirs["cand"]) - last, len(own["cand"]) - last
        same = all(
            np.array_equal(np.asarray(theirs[name][other:]), np.asarray(own[name][begin:]))
            for name in READ["whole"]
        )
        part = count(theirs, 0, other, seen) | {"alive": alive(theirs, 0, other)}
        line[label] = {"few": last, "few_same": bool(same), "other": part}
    return line


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    numbers = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    names = ("searches", "random", "few")
    numbers = {name: int(options.pop(name, numbers[name])) for name in names}
    if options:
        raise SystemExit(f"There is no key `{sorted(options)[0]}`.")
    if len(set(seeds)) < len(seeds):
        raise SystemExit("A seed is there twice.")
    print(f"{'full' if full else 'small'} size, {numbers}", flush=True)
    for seed in seeds:
        print(json.dumps(repeats(size, seed=seed, **numbers)), flush=True)


if __name__ == "__main__":
    main()
