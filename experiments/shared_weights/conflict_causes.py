"""Find the causes of a conflict of a Sudoku with the teacher, as the chain `conflict` of the
method "shared" does (`inner._cause_sites`), and compare them with the cells and the units.

    python conflict_causes.py
    python conflict_causes.py size=full seeds=0,1,2
    python conflict_causes.py size=full examples=calm

A **cause** of a conflict is a set of candidates: the state has a conflict if each of them is
0. The search of the module does not know the rows, the columns and the boxes. It reads the
examples of a training, and it asks the teacher for the target of states that it makes: the
teacher is the rule of the normal program.

The arguments are key=value: `size` (small or full), `seeds`, `device`, and `examples`.
With `examples=calm`, the search gets the examples with no conflict only: the random states
that it makes itself must then give each cause.

A line has the result of one seed: the number of examples, the causes that the search found,
the states that the teacher got (`asked`), the states that join the examples (`made`), and
the time of the search. The script knows the rows, the columns and the boxes for one thing
only: the last number of a line says if the causes are the candidates of each cell, and
those of each digit in each row, each column and each box.
"""

import sys
import time

import numpy as np

from bdh_sudoku.backtracking import inner, shared, trained
from conflict_look import units_of


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    calm, device = options.pop("examples", "all") == "calm", options.pop("device", None)
    if options:
        raise SystemExit(f"There is no argument {', '.join(options)}.")
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    task, side = "sudoku", size.order**2
    number = trained.TASKS.index(task)
    chain = next(one for one in inner.SHARED_CHAINS[task] if one.name == "conflict")
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    layout = inner.Layout(task, chain, inner.sizes_of(model, task), training["spare"])
    # The causes of the rule of Sudoku, each as the list of its candidates.
    known = [[cell * side + digit for digit in range(side)] for cell in range(side * side)]
    for unit in units_of(size.order):
        known += [sorted(cell * side + digit for cell in unit) for digit in range(side)]
    print(f"{'full' if full else 'small'} size, sites `{chain.sites}`, {training}", flush=True)
    for seed in seeds:
        roles = inner.states_of(
            task, size, training["searches"], training["random"], training["few"],
            seed + 10 * number,
        )
        given, targets = inner.examples(layout, roles)
        if calm:
            keep = np.asarray(targets["sound"]).ravel() == 1
            given = {name: value[keep] for name, value in given.items()}
            targets = {name: value[keep] for name, value in targets.items()}
        start = time.monotonic()
        sites, _, _, facts = inner.sites_of(task, size, layout, given, targets, seed, device)
        seconds = time.monotonic() - start
        line = f"seed {seed}: {len(given['cand'])} examples, {facts}, {seconds:.1f} s"
        if sites is not None:
            table = np.asarray(sites.site["cand"])
            found = [
                np.flatnonzero((table == site).any(axis=1)).tolist()
                for site in range(len(sites.spots))
            ]
            same = sorted(found) == sorted(known)
            line += f", the causes are the {side * side} cells and the {len(known) - side * side}"
            line += f" units with a digit: {same}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
