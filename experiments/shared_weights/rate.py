"""Count the trainings of a chain of Sudoku with the method `shared` that solve it.

    python rate.py
    python rate.py size=full seeds=0,1,2 trainings=2
    python rate.py chain=conflict size=full
    python rate.py chain=conflict bare=1 chain.sites=digits chain.plain=empty_cell \
        chain.cost=1e-4 chain.steps=30000 rate=0.003 again=1000 inhibit=True per_weight=True

`inner.train` ends the trainings of a seed with the first one that solves the chain. Here each
training of a seed runs to its end, so the counts say how often a training solves the chain.
A training is one call of `inner.learn`: the script puts a function in its place that runs
it, prints its result, and returns no tables. `train` then goes on with the next training.

The arguments are key=value: `chain` (the name of a chain of Sudoku: `guess` with none),
`size` (small or full), `seeds`, `trainings` (the number of trainings of a seed: 6), `first`
(the number of the first training of a seed: 0), and `show` (1 prints the state of each
training from time to time). A key with `chain.` changes a number of the chain:
`chain.cost=1e-3`, or `chain.loose=none` for no blocks. Each other key is an option of
`inner.learn`, and it comes after those of the chain. A value is a number, True, False,
None, or a text. `narrow` is no option here: without it, `learn` does not check that the
neurons in use fit the places of the model.

A chain that is not in `inner.SHARED_CHAINS` runs as a try, as in `module_run.py`: the
blocks of the chain of `inner.CHAINS` with this name, the method "shared", and no numbers
of its own. The keys with `chain.` give them: the try needs `chain.sites`. With `bare=1`, a
chain of `inner.SHARED_CHAINS` runs as a try too. The logs of the tries of `conflict` are
from before this chain was in `inner.SHARED_CHAINS`: their commands have no `bare=1`, and
they need it now.

A line has the result of one training. `solved` says that the whole numbers are right in
each example of the training (`wrong` is 0) and that they fit the places of the model
(`fits`). `train` does not see the tables here: no line has a count of the test examples.
`stopped` says where a training stopped (`inner.learn`), and `left` how the spare neurons
left.

The last line of a seed has the number of trainings that ran. If the search for the sites
of the chain fails, no training runs, and the line says why: `chain=conflict spare=2` is
such a run.
"""

import dataclasses
import json
import sys
import time

from bdh_sudoku.backtracking import inner, shared

# The numbers of a chain that are names of blocks, with a plus between them.
BLOCKS = ("loose", "tight", "wide", "alike", "late", "plain")


def value_of(text):
    """Return the value of an option: True, False, None, a whole number, a number, or the
    text."""
    if text in ("True", "False", "None"):
        return {"True": True, "False": False, "None": None}[text]
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    count, first = int(options.pop("trainings", "6")), int(options.pop("first", "0"))
    show = options.pop("show", "0") == "1"
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    training.pop("seed", None)
    training["spare"] = int(options.pop("spare", training["spare"]))
    name, bare = options.pop("chain", "guess"), options.pop("bare", "0") == "1"
    chains = {chain.name: chain for chain in inner.SHARED_CHAINS["sudoku"]}
    if name in chains and not bare:
        chain = chains[name]
    else:
        # A try: a chain of the task with no settings for the method.
        base = next(one for one in inner.CHAINS["sudoku"] if one.name == name)
        chain = inner.Chain(base.name, base.inner, base.taught, method="shared")
    changes = {
        name[len("chain.") :]: value_of(value)
        for name, value in options.items()
        if name.startswith("chain.")
    }
    for name in BLOCKS:
        if name in changes:
            changes[name] = () if changes[name] == "none" else tuple(changes[name].split("+"))
    chain = dataclasses.replace(chain, **changes)
    more = {
        name: value_of(value) for name, value in options.items() if not name.startswith("chain.")
    }
    if "narrow" in more:
        # `fits` is the check of `learn` that the neurons in use fit the places of the model.
        raise SystemExit("`narrow` is no option here: `solved` needs the check of the places.")
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    learn, state = inner.learn, {"seed": 0, "solved": 0, "ran": 0}

    def progress(fact):
        if show:
            print(f"      {fact}", flush=True)

    def one(*given, seed, **named):
        """Run one training, print its result, and return no tables."""
        number = (seed - state["seed"]) // 1000
        if number < first:
            return None, {"rounds": [], "in_use": {}, "stopped": "not run"}
        start = time.monotonic()
        tables, facts = learn(*given, seed=seed, **(named | more))
        wrong = (facts.get("rounds") or [None])[-1]
        solved = tables is not None and wrong == 0
        state["solved"] += solved
        state["ran"] += 1
        line = {"seed": state["seed"], "training": number, "solved": solved}
        line |= {"fits": tables is not None, "wrong": wrong, "stopped": facts.get("stopped")}
        line |= {"mistakes": facts.get("mistakes"), "in_use": facts.get("in_use")}
        line |= {"left": facts.get("left"), "seconds": round(time.monotonic() - start, 1)}
        print(json.dumps(line), flush=True)
        return None, facts

    inner.learn = one
    print(f"{'full' if full else 'small'} size, {chain}, {training}, {more}", flush=True)
    for seed in seeds:
        state.update(seed=seed, solved=0, ran=0)
        _, (fact,) = inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": (chain,)},
            seed=seed,
            tries=first + count,
            progress=progress,
            **training,
        )
        if state["ran"]:
            text = f"{state['solved']} of {state['ran']} trainings solved the chain"
        else:
            # The trainings start after the search for the sites of the chain.
            text = f"no training ran: {fact.get('failed')}"
        print(f"seed {seed}: {text}", flush=True)


if __name__ == "__main__":
    main()
