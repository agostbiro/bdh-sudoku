"""Train the chain `writes` of Sudoku with targets from the causes of the answers.

    python writes.py seeds=0,1,2 save=tables/small_writes
    python writes.py size=full seeds=0 join=tables/full_causes save=tables/full_rules

The chain `writes` removes candidates. Its inner neurons are the hidden singles: a
candidate that is the last place of its digit in a row, a column or a box. Its neurons with
a target count the causes that remove a candidate (the role `causes` of
`trained.sudoku_roles`). In the module, the teacher gives the states, these targets, and the
outputs of the given neurons `naked`.

Here the teacher gives nothing to a training:

- The causes come from the answers of the puzzles of a seed (`answers.causes`).
- The states are random (`answers.write_states`): states made from the puzzles and their
  answers, and states with few candidates. No state comes from a search.
- The targets and the outputs of `naked` come from the causes (`answers.cause_roles`). The
  rule that makes them from the causes is written by hand: it is the rule of the teacher,
  with the causes of the answers in the place of the rows, the columns and the boxes.

The chain is the one of the module (`inner.SHARED_CHAINS`), with its sites: a digit of a
cell. `inner.train` runs the trainings: up to `trainings` of them, until one is right in each
example of its own. Then `inner.train` checks the result with the examples of the teacher,
which it makes for the chain: states of searches, random states of the module and states
with few candidates, with the targets of the teacher.

The arguments are key=value: `size` (small or full), `seeds`, `trainings` (4), `puzzles`
(2000), `random` and `few` (the numbers of the two kinds of states: those of the module),
`show` (1 prints the steps of a training), `save` (a folder for the tables of a seed that is
solved: `seed<seed>.npz`), `join` (a folder with tables of `rate.py` for the chain
`conflict`: the file of the seed with the first name goes into the saved file too, so
`model_run.py` runs a model with both chains, and the line names the file as `joined`. A
seed with no file there stops the script before its training), and the options of
`inner.learn`.

A line has the result of a seed: the facts of the search for the causes, the number of
examples of the training (`own_examples`), the trainings (`tried`: `wrong` counts the
examples of the training that the whole numbers get wrong), and the checks with the teacher:
`wrong_examples` of `examples`, and `test_wrong_examples` of `test_examples` (other states).
`solved` says that a training was right in each example of its own and fits the places of
the model (`exact` of `inner.train`), and that both counts are 0.

The teacher gives nothing to a training, and it still chooses what is kept: `inner.train`
returns the tables of a training only if they are right in each example of the teacher, and
the script saves a file only if `solved` is true.
"""

import json
import pathlib
import sys

import numpy as np

import answers
from bdh_sudoku.backtracking import inner, shared
from rate import value_of


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    count, show = int(options.pop("trainings", "4")), options.pop("show", "0") == "1"
    save, join = options.pop("save", None), options.pop("join", None)
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    training.pop("seed", None)
    numbers = {"puzzles": int(options.pop("puzzles", "2000"))}
    numbers |= {name: int(options.pop(name, training[name])) for name in ("random", "few")}
    more = {key: value_of(value) for key, value in options.items()}
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    chain = next(one for one in inner.SHARED_CHAINS["sudoku"] if one.name == "writes")
    learn = inner.learn
    state = {"mine": None}

    def own(layout, given, targets, **named):
        """Run a training with the examples of the causes, in the place of the examples of
        the teacher that `inner.train` hands over."""
        return learn(layout, *state["mine"], **named)

    def progress(fact):
        if show:
            print(f"      {fact}", flush=True)

    inner.learn = own
    print(f"{'full' if full else 'small'} size, {numbers}, {chain}, {training}, {more}", flush=True)
    for seed in seeds:
        order = size.order
        quiz, grids = answers.puzzles_of(order, numbers["puzzles"], 100 * seed + 7)
        found, told = answers.causes(grids, order)
        told |= {"known": found == answers.known_causes(order)}
        files = sorted(pathlib.Path(join).glob(f"seed{seed}_*.npz")) if join else []
        if join and not files:
            raise SystemExit(f"The folder of `join` has no file of the seed {seed}.")
        states = answers.write_states(
            quiz, grids, order, numbers["random"], numbers["few"], 100 * seed + 11
        )
        if not len(states["alive"]):
            raise SystemExit("A seed has no state: `random` or `few` must be above 0.")
        roles = answers.write_roles(states, found, order)
        del states
        sizes = inner.sizes_of(model, "sudoku")
        layout = inner.Layout("sudoku", chain, sizes, training["spare"])
        state["mine"] = inner.examples(layout, roles)
        learned, (fact,) = inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": (chain,)},
            seed=seed,
            tries=count,
            progress=progress,
            **training,
            **more,
        )
        line = {"seed": seed, "causes": told, "own_examples": len(roles["cand"])}
        names = ("tried", "in_use", "examples", "wrong_examples", "test_examples")
        line |= {name: fact.get(name) for name in (*names, "test_wrong_examples", "failed")}
        line["solved"] = bool(fact["exact"]) and fact.get("test_wrong_examples") == 0
        line["seconds"] = fact["seconds"]
        if save and line["solved"]:
            tables = {name: np.asarray(table) for (_, name), table in learned.items()}
            line["joined"] = files[0].name if files else None
            if files:
                with np.load(files[0]) as store:
                    tables |= {name: store[name] for name in store.files}
            folder = pathlib.Path(save)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(folder / f"seed{seed}.npz", **tables)
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
