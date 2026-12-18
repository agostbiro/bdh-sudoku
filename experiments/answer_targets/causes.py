"""Find the causes of a conflict of Sudoku from answers alone, and check them.

    python causes.py size=small counts=20,50,100,200,2000 seeds=0,1,2
    python causes.py size=full counts=100,200,500,2000 seeds=0,1,2 roles=1

A cause is a set of candidates of which each answer has exactly one (`answers.causes`). The
script runs the search with each number of answers of `counts`, for each seed, and prints a
line with the facts of the search and with its checks:

- `known`: the causes are those that the rules of Sudoku give (`answers.known_causes`).
- `fresh_misfits`: the pairs of a cause and one of `fresh` (400) answers of other puzzles in
  which the answer does not have exactly one candidate of the cause.
- `fresh_same`: how many of these `fresh` answers are among the answers of the search. The
  puzzles are others, and two puzzles can have the same answer.
- `failed`: the search gave no causes, and why.

With `roles=1`, the script also compares the roles that the causes give
(`answers.cause_roles`) with the roles of the teacher (`trained.sudoku_roles`), for the causes
of the largest number of answers of each seed. The states are those of a training of the
module (`inner.states_of`, with the numbers of `states`: searches, random states and states
with few causes). The line `roles` has the number of states, and for each role the number of
states in which the two differ.

The answers of 16 cells are those of made-up puzzles. Those of 81 cells are from
`data/train.csv`. No function reads `data/test.csv`.
"""

import json
import sys
import time

import numpy as np

import answers
from bdh_sudoku.backtracking import inner, shared


def compare(found, size, counts, seed):
    """Return the number of states of `inner.states_of`, and for each role of
    `answers.cause_roles` the number of states in which it is not the role of the
    teacher."""
    roles = inner.states_of("sudoku", size, *counts, seed=seed)
    mine = answers.cause_roles(roles["cand"], roles["recall"], roles["decide"], found, size.order)
    theirs = {name: roles[name].astype(np.int64) for name in ("sound", "naked", "causes")}
    theirs["hidden"] = sum(
        roles[name].astype(np.int64) for name in ("hidden_row", "hidden_column", "hidden_box")
    )
    differ = {name: int((mine[name] != theirs[name]).any(axis=1).sum()) for name in mine}
    return {"states": len(roles["cand"]), "differ": differ}


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    counts = [int(count) for count in options.pop("counts", "2000").split(",")]
    fresh, roles = int(options.pop("fresh", "400")), options.pop("roles", "0") == "1"
    states = [int(count) for count in options.pop("states", "200,20000,5000").split(",")]
    if options:
        raise SystemExit(f"Unknown keys: {sorted(options)}")
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    order = size.order
    known = answers.known_causes(order)
    print(f"{'full' if full else 'small'} size, counts={counts}, fresh={fresh}", flush=True)
    for seed in seeds:
        _, other = answers.puzzles_of(order, fresh, 100 * seed + 7, True)
        for count in sorted(counts):
            start = time.monotonic()
            _, grids = answers.puzzles_of(order, count, 100 * seed + 7)
            line = {"seed": seed, "answers": count}
            got = {np.asarray(grid, dtype=np.int64).tobytes() for grid in grids}
            same = sum(np.asarray(grid, dtype=np.int64).tobytes() in got for grid in other)
            line["fresh_same"] = same
            try:
                found, facts = answers.causes(grids, order)
            except ValueError as error:
                found, facts = None, {"failed": str(error)}
            line |= facts
            if found is not None:
                line |= {"known": found == known}
                line |= {"fresh_misfits": answers.misfits(other, found, order)}
            line["seconds"] = round(time.monotonic() - start, 1)
            print(json.dumps(line), flush=True)
        if roles and found is not None:
            start = time.monotonic()
            line = {"seed": seed, "answers": max(counts)} | compare(found, size, states, seed)
            line["seconds"] = round(time.monotonic() - start, 1)
            print(f"roles {json.dumps(line)}", flush=True)


if __name__ == "__main__":
    main()
