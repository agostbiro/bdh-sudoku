"""Train the chain `guess` of Sudoku in the module of the inner neurons (`inner.train` with
the method "cost"), for a model for three tasks that has the neurons of the net of
`relayed.py` before the training.

    python train.py size=full seeds=0,1,2 workers=20 device=cuda save=weights

The arguments are key=value: `size` (small or full), `seeds` (0), `lesson` (the number of
the puzzles of a seed: 2000), `workers` (the number of the processes of the searches: 1),
`device` (that of the fit: cpu, or cuda for the graphics card), `loss` (state or group:
group), `form` (the numbers of the neurons of the net of the model, as sends,marks,levels:
16,48,15), `save` (a folder for the tables of each seed: none), `chains` (guess or sudoku:
guess), `random` and `few` (the numbers of the states of the two other chains: 300000 and
600000) and these numbers of `costed.NUMBERS`: `turns`, `steps`, `batch`, `scale`, `top`,
`fine`, `bins`, `puzzles`, `states`, `tried`, `limit` and `least`. A seed, `random` and
`few` are 0 or more, and each other number is 1 or more.

For each seed the script builds the model with the form (`shared.build`): its net has the
weights of the rule with no weight. It then trains the chain (`inner.COST_GUESS` with the
loss and the numbers), and puts the tables of the chain into the model (`inner.wire`). The
puzzles of a seed are those of `experiments/guess_relayed/train.py` with the same seed:
for 81 cells, puzzles of the first half of `data/train.csv`. No run reads `data/test.csv`.
No training reads the teacher: the rule function of the normal search program.

With `chains=sudoku`, the same run of the module trains each chain of Sudoku of
`inner.COST_CHAINS`: after `guess`, the chains `writes`, `conflict` and `naked` with the
method "shared", from the same puzzles and their answers. `random` and `few` are the
numbers of their states, as in the saved run of the module with answers. After such a
training, the module compares the chain with examples of the teacher. No training reads
this check, and `exact` does not read it. Each block of the Sudoku of the model is in one
of these four chains: with each of them solved, no weight of this Sudoku comes from a
training with the teacher. Its other weights are hand-written.

The lines of a seed:

- `rule` "turn": a turn of the training, with the fields of a line of a turn of
  `experiments/guess_relayed/train.py`, less its searches of the puzzles of a check. With
  the same seed, the same numbers and the same device, the training is the same one: each
  field but `seconds` is then the same number.
- `rule` "chain", with no `chain`: the facts of the chain `guess`. `exact` says that the
  chain is solved: the training gave a rule, each of the two checks has a state, and in
  each state of `examples` and of `test_examples` each neuron of the seven blocks of the
  net has, with its table, the output of the rule as a normal program (`wrong_examples`,
  `test_wrong_examples`). The checks do not run the other neurons of the net, which have
  hand-written weights. `tables` has the number of the weights of each table that
  `relayed.tables` made of the rule. `neurons` is the number of the neurons of the model,
  and `edges_before` and `edges` are the edges of its graph gx before the training and
  after it. Only a solved chain gives the model its tables: for another chain, `edges` is
  `edges_before`. `failed` is the reason of a chain with no rule, or says that a check
  has no state.
- `rule` "chain", with a `chain` (`chains=sudoku`): the facts of a chain with the method
  "shared" (`inner.train`): `exact`, the examples of its own source and those that it has
  wrong, the examples of the teacher and those that it has wrong (`teacher_...`), the
  number of its trainings (`trainings`), and `failed` for a chain with no training. A
  solved chain with no inner block (`naked`) has `hand` too: its table is the
  hand-written one of the model. The neurons of another chain can have other places than
  in the hand-written model, so its tables have no such comparison.
- `rule` "model" (`chains=sudoku`): `solved` has the solved chains of the seed, and `edges`
  the edges of the model with the tables of each of them.

With `save`, the file `seed<seed>.npz` of the folder has the tables of the solved chains
of the seed (`trained.save`), if `guess` is one of them.
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from bdh_sudoku.backtracking import costed, inner, relayed, shared, trained

HERE = Path(__file__).parent
WHOLE = inner.COST_NUMBERS
# The numbers of the states of the chains with the method "shared": those of the saved run
# of the module with answers (`inner.TRAINING`, `results/inner/answers_training.json`).
STATES = {name: inner.TRAINING[name] for name in ("random", "few")}


def sizes_of(order):
    """Return the sizes of the model for three tasks with a Sudoku of this order."""
    return inner.SMALL_SIZES if order == 2 else shared.Sizes(3, **shared.BASE)


def model_of(size, form):
    """Return the model for three tasks with these sizes whose Sudoku has the net."""
    return shared.build(size.rows, size.columns, size.variables, size.clauses, size.order, form)


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    order = 3 if size_name == "full" else 2
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, workers = int(options.pop("lesson", "2000")), int(options.pop("workers", "1"))
    device, loss = options.pop("device", "cpu"), options.pop("loss", "group")
    form = relayed.Form(*map(int, options.pop("form", "16,48,15").split(",")))
    save, which = options.pop("save", None), options.pop("chains", "guess")
    if which != "sudoku" and set(STATES) & set(options):
        raise SystemExit("The arguments `random` and `few` are for `chains=sudoku`.")
    states = {name: int(options.pop(name, count)) for name, count in STATES.items()}
    numbers = {name: int(options.pop(name)) for name in WHOLE if name in options}
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    least = {"seeds": min(seeds), "random": states["random"], "few": states["few"]}
    for name, number in least.items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    for name, number in ({"lesson": lesson, "workers": workers} | numbers).items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    if loss not in costed.LOSSES:
        raise SystemExit("The argument `loss` is state or group.")
    if which not in ("guess", "sudoku"):
        raise SystemExit("The argument `chains` is guess or sudoku.")
    size = sizes_of(order)
    chain = dataclasses.replace(inner.COST_GUESS, options=(("loss", loss), *numbers.items()))
    chains = (chain,)
    if which == "sudoku":
        others = [one for one in inner.COST_CHAINS["sudoku"] if one.name != "guess"]
        chains, numbers = (chain, *others), numbers | states
    name = "full" if order == 3 else "small"
    used = costed.NUMBERS | numbers | dataclasses.asdict(form) | {"classes": form.levels + 1}
    print(f"{name} size, {used}, device {device}, lesson {lesson}, loss {loss}", flush=True)
    more = states if which == "sudoku" else {}
    for seed in seeds:
        model = model_of(size, form)
        learned, facts = inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": chains},
            searches=lesson,
            seed=seed,
            workers=workers,
            device=device,
            **more,
        )
        fact = facts[0]
        line = {"seed": seed}
        if "answers" in fact:
            line |= {"causes": fact["answers"]["causes"], "known": fact["answers"]["known"]}
        for turn in fact.get("turns", ()):
            mine = line | {"rule": "turn", "few_clues": fact["few_clues"]}
            mine |= {} if loss == "state" else {"loss_form": loss}
            mine |= {"kinds": fact["kinds"]} | turn
            print(json.dumps(mine | {"seconds": fact["seconds"]}), flush=True)
        net = {key: table for key, table in learned.items() if key[1] in relayed.BLOCKS}
        wired = inner.wire(model, net, size)
        line |= {"rule": "chain", "form": fact["form"], "exact": fact["exact"]}
        names = ("examples", "wrong_examples", "test_examples", "test_wrong_examples", "failed")
        line |= {name: fact[name] for name in names if name in fact}
        line |= {"tables": fact.get("weights"), "neurons": int(wired.count)}
        line |= {"edges_before": len(model.gx_weight), "edges": len(wired.gx_weight)}
        print(json.dumps(line | {"seconds": fact["seconds"]}), flush=True)
        for other in facts[1:]:
            line = {"seed": seed, "rule": "chain", "chain": other["chain"]}
            line |= {"method": other["method"], "source": other["source"]}
            line |= {"exact": other["exact"]}
            every = (*names[:4], *(f"teacher_{name}" for name in names[:4]), "failed")
            line |= {name: other[name] for name in every if name in other}
            line |= {"trainings": len(other.get("tried", ()))}
            if other["exact"] and not other["inner"]:
                # No neuron of the chain is inner: each has its place in the model.
                line["hand"] = all(
                    np.array_equal(
                        learned["sudoku", block],
                        trained.hand(model, "sudoku", trained.block_of("sudoku", block)),
                    )
                    for block in other["taught"]
                )
            print(json.dumps(line | {"seconds": other["seconds"]}), flush=True)
        if which == "sudoku":
            line = {"seed": seed, "rule": "model"}
            line |= {"solved": [one["chain"] for one in facts if one["exact"]]}
            line |= {"edges": len(inner.wire(model, learned, size).gx_weight)}
            print(json.dumps(line), flush=True)
        if save is not None and fact["exact"]:
            tables = {block: table for (_, block), table in learned.items()}
            trained.save(HERE / save / f"seed{seed}.npz", {trained.key("sudoku", size): tables})


if __name__ == "__main__":
    main()
