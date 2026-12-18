"""Look into trainings of the chain `conflict` of SAT with the method `shared`, with the
clauses of the model as the sites: how many examples are wrong from step to step, and what
each shared weight is.

    python sat_conflict_look.py
    python sat_conflict_look.py size=small seeds=0,1,2 trainings=8 quiet=1
    python sat_conflict_look.py seeds=0 trainings=8 give_up=0 short=1 quiet=1
    python sat_conflict_look.py clauses=60 seeds=0,1,2 trainings=8 quiet=1 short=1

The chain of `inner.SHARED_CHAINS` trains with the 8 clauses of the small model, and its
whole numbers go to the 240 clauses of the model of the comparison (`Chain.small`). Here the
training has the clauses of its model (`small` is None): 240 with `size=full`, which is the
size with none, and 8 with `size=small`. Each training of a seed runs, as in `rate.py`: a
training is one call of `inner.learn`, and the script returns no tables, so `inner.train`
goes on with the next one.

The arguments are key=value: `size`, `seeds`, `trainings` (the number of trainings of a
seed: 8), `first` (the number of the first training of a seed that runs), `clauses` and
`variables` (other numbers than those of the size: the examples are then those of a model
with these numbers), `spare`, `searches`, `random` and `few` (the numbers of
`inner.TRAINING`: the last three are the numbers of the made-up formulas, of the random
states and of the states with few causes), `every` (a line each `every` steps: 250),
`points` (more steps with a line, with a comma between them), `quiet` (1: only the last
line of each training), `short` (1: `calm=0` and `harden=1`, so a training ends after its
search: the stages of the whole numbers then have one step each, `solved` says nothing,
and the line of the last step has the weights after each neuron got its unit), and
options of `inner.learn`. Three options of `inner.learn` are not options here: `narrow`
(`solved` needs the check of the places), `sites` (the script reads one neuron of each
kind, so the weights must be shared), and its own `quiet`, which has its default here
(the key `quiet` is the one of the script).

The chain has one inner block, `empty`, and one neuron with a target, `sound`. An `empty`
neuron of a clause reads one given neuron, `tight` of its clause: 0 for a clause with two
or more literals that are not false or for a place with no clause, 1 for a clause with one
such literal, and 2 for a clause in which each literal is false. Such a clause is a
conflict. With `spare` 4, a clause has 4 `empty` neurons, and the neurons with the same
number in each clause are a **kind**: they share their weights. So a kind has 3 numbers: its
weight for `tight` (w), its threshold weight (a), and its weight in `sound` (v). `sound` has
a threshold weight of its own (b). A training with 4 kinds has 13 numbers, for each number
of clauses. The hand-written rule is one kind with w = 1, a = -1 and v = -1, and b = 1.

The script says that a neuron **fires** at a value of `tight` if its input there is above
0.001. The neuron of `inner` has a relu, which gives an output for each input above 0: a
kind that fires nowhere by this limit (`-`) can have outputs of up to 0.001 for a clause,
and the error of the examples can reach its weights a little.

A line of a step has:

- the wrong examples (`sound` more than 0.3 from its target): those with no conflict (the
  target is 1), and those with a conflict (the target is 0);
- the sum of `sound`, before its relu: its mean and, after `~`, its standard deviation in
  the examples with no conflict, and the same in those with a conflict;
- for each kind: the values of `tight` at which it fires (`012`: at each value, `2`: for a
  conflict only, `-`: never), w, a and v, and after `*` the outputs of its neurons, added
  up in an example: the mean of the examples. The sum of `sound` changes by this number
  times the change of v;
- b.

The first line of a seed has its examples: how many clauses of an example have `tight` 1,
and how many have `tight` 2, as means of the examples with no conflict and of those with
one.

The last line of a training has its result (`solved`, `stopped`, `wrong` as in `rate.py`),
and what the lines of the steps say: where each kind fires at the first step (`start`), the
wrong examples at the step of the check of the search (`at_check`: with no `fade`, the
step at which the cost of the size of a weight has its whole size; `inner.learn` stops
there with more than the share `give_up` of the examples wrong, which is 10% in the
chain, and the count is then the one of the training; this step has a line with each
`every`; None if the training has no such step: with no `late`, or with a step that is
not before the last one), the first step of a line from which each line has fewer than
10% of the examples wrong (`right_from`: None if the last line has more, or if the
training stopped at the check; the 10% are fixed here, whatever `give_up` is, and the
lines between two printed steps are not read), and the step and the kind of the first
line with a kind that fires for a conflict only and takes more than 0.5 from the sum of
`sound` for each clause with a conflict (`detector`: its output there, 2 w + a, times v
is below -0.5). A training that stops before its first line has None in these fields but
`at_check`. A mean of a group with no example is None in the line of the examples.

A line is read before the step of the optimizer with its number. The line of the last
step is read after the search, at the first step of the whole numbers: the neurons have
their units then. With `fade`, a line has the weights and not the faded ones of the step,
so its count can be another than that of the check.

The script puts functions of its own in the places of `inner._sums`, of `inner._batch` and
of `torch.optim.Adam` to see the weights and the examples: it changes no number of the
training.
"""

import dataclasses
import json
import sys
import time

import torch

from bdh_sudoku.backtracking import inner, shared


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


def fires(w, a):
    """Return the values of `tight` (0, 1, 2) at which a neuron with these weights fires:
    its input there is above 0.001 (the limit of the script, not of the relu)."""
    return "".join(str(t) for t in (0, 1, 2) if w * t + a > 1e-3) or "-"


def check_step(late, ramp, fade, steps):
    """Return the step at which `inner.learn` checks the search (`give_up`), or None if
    the search has no such step: the same numbers as in `run` of `inner.learn`."""
    if not late:
        return None
    first = int(min(1.0, late + (late if ramp is None else ramp)) * steps)
    seek = (first + int(fade * steps)) // 2 if fade else first
    return seek if seek < steps else None


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "full") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    count, first = int(options.pop("trainings", "8")), int(options.pop("first", "0"))
    every = int(options.pop("every", "250"))
    points = {int(step) for step in options.pop("points", "").split(",") if step}
    quiet, short = options.pop("quiet", "0") == "1", options.pop("short", "0") == "1"
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    for name in ("clauses", "variables"):
        if name in options:
            size = dataclasses.replace(size, **{name: int(options.pop(name))})
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    training.pop("seed", None)
    for name in ("spare", "searches", "random", "few"):
        training[name] = int(options.pop(name, training[name]))
    chain = next(one for one in inner.SHARED_CHAINS["sat"] if one.name == "conflict")
    chain = dataclasses.replace(chain, small=None)
    more = {name: value_of(value) for name, value in options.items()}
    more |= {"calm": 0, "harden": 1} if short else {}
    if "narrow" in more:
        raise SystemExit("`narrow` is no option here: `solved` needs the check of the places.")
    if "sites" in more:
        raise SystemExit("`sites` is no option here: the script reads one neuron of a kind.")
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    learn, sums, batch = inner.learn, inner._sums, inner._batch
    clauses = size.clauses
    state = {"seed": 0, "step": 0, "tables": None, "lines": [], "told": False, "check": None}

    def seen_sums(layout, tables, *rest):
        state["layout"], state["tables"] = layout, tables
        return sums(layout, tables, *rest)

    def seen_batch(given, targets, index, kind):
        state["given"], state["targets"] = given, targets
        if not state["told"]:
            state["told"] = True
            goal, tight = targets["sound"][:, 0] > 0, given["tight"]
            facts = {"examples": len(goal), "with a conflict": int((~goal).sum())}
            for name, some in (("no conflict", goal), ("a conflict", ~goal)):
                for value in (1, 2):
                    count = (tight[some] == value).sum(dim=1).to(torch.float32).mean()
                    # A group with no example has no mean.
                    count = round(float(count), 2) if bool(some.any()) else None
                    facts[f"clauses with tight {value}, {name}"] = count
            print(facts, flush=True)
        return batch(given, targets, index, kind)

    def kinds():
        """Return w, a and v of each kind of `empty` neuron, and b."""
        tables = {name: table.detach().cpu().numpy() for name, table in state["tables"].items()}
        result = []
        for kind in range(tables["empty"].shape[0] // clauses):
            line = kind * clauses
            weights = (tables["empty"][line, 0], tables["empty"][line, clauses])
            result.append((*map(float, weights), float(tables["sound"][0, line])))
        return result, float(tables["sound"][0, -1])

    def look():
        """Run each example: count the wrong ones, and read the sum of `sound` and the
        outputs of each kind. With the weights, this is a line of a step."""
        layout, tables = state["layout"], state["tables"]
        given, targets = state["given"], state["targets"]
        block = next(one for one in layout.blocks if one.name == "empty")
        names = sorted(layout.rows(block).items(), key=lambda item: item[1])
        goal = targets["sound"][:, 0] > 0
        far, totals, outputs = [], [], []
        with torch.no_grad():
            used = {name: table.to(torch.float32) for name, table in tables.items()}
            for begin in range(0, len(goal), inner._part(tables)):
                piece = slice(begin, begin + inner._part(tables))
                values, goals, ones = batch(given, targets, piece, torch.float32)
                values, sums = inner._forward(layout, used, values, ones)
                errors = inner._errors(layout, sums, goals)
                far.append(~(errors.abs() <= inner.FAR).all(dim=1))
                totals.append(sums["sound"][:, 0])
                output = torch.cat([values[name] for name, _ in names], dim=1)
                outputs.append(output.view(len(output), -1, clauses).sum(dim=2))
            far, totals, outputs = torch.cat(far), torch.cat(totals), torch.cat(outputs)
            wrong = (int((far & goal).sum()), int((far & ~goal).sum()))
            # A group with no example has no mean, and one example has no spread.
            level = [
                (float(totals[some].mean()), float(totals[some].std()) if some.sum() > 1 else 0.0)
                if bool(some.any())
                else None
                for some in (goal, ~goal)
            ]
            size = [float(one) for one in outputs.mean(dim=0)]
        weights, bias = kinds()
        state["lines"].append((state["step"], sum(wrong), len(far), weights))
        if not quiet:
            text = " ".join(
                f"[{fires(w, a):>3} {w:+.2f} {a:+.2f} | {v:+.3f} * {many:.1f}]"
                for (w, a, v), many in zip(weights, size)
            )
            sums = ("none" if one is None else f"{one[0]:+.2f}~{one[1]:.2f}" for one in level)
            sums = " ".join(sums)
            line = f"wrong {wrong[0]:>6} + {wrong[1]:>6}  sum {sums}  {text}  b={bias:+.3f}"
            print(f"      step {state['step']:>6}: {line}", flush=True)

    class Adam(torch.optim.Adam):
        """The optimizer of `inner.learn`, with a look before a step of the search."""

        def step(self, *given, **named):
            ready = state["tables"] is not None and state["step"] <= state["steps"]
            now = state["step"]
            if ready and (now in points or now == state["check"] or now % every == 0):
                look()
            state["step"] += 1
            return super().step(*given, **named)

    def progress(fact):
        if fact.get("part") == "round" and not quiet:
            print(f"      {fact}", flush=True)

    def one(*given, seed, **named):
        """Run one training, print its result, and return no tables."""
        number = (seed - state["seed"]) // 1000
        if number < first:
            return None, {"rounds": [], "in_use": {}, "stopped": "not run"}
        start = time.monotonic()
        named = named | more
        # With no `late`, the cost has its whole size from the first step: no check.
        check = check_step(
            named.get("late", 0.0), named.get("ramp"), named.get("fade") or 0.0, named["steps"]
        )
        state.update(step=0, tables=None, lines=[], steps=named["steps"], check=check)
        tables, facts = learn(*given, seed=seed, **named)
        wrong = (facts.get("rounds") or [None])[-1]
        result = {"seed": state["seed"], "training": number}
        result |= {"solved": tables is not None and wrong == 0, "wrong": wrong}
        result |= {"stopped": facts.get("stopped"), "in_use": facts.get("in_use")}
        lines = state["lines"]
        # A training that stops at the check has no line of this step: its facts have the
        # count.
        stop = facts.get("mistakes") if facts.get("stopped") == "the search" else None
        result |= {"start": None, "at_check": stop, "right_from": None, "detector": None}
        result["last_step"] = None
        if lines:
            result["start"] = [fires(w, a) for w, a, _ in lines[0][3]]
            result["at_check"] = next((bad for step, bad, _, _ in lines if step == check), stop)
            good = [bad < 0.1 * total for _, bad, total, _ in lines]
            last = max((place for place, fine in enumerate(good) if not fine), default=-1)
            right = stop is None and last + 1 < len(lines)
            result["right_from"] = lines[last + 1][0] if right else None
            result["detector"] = next(
                (
                    (step, kind)
                    for step, _, _, values in lines
                    for kind, (w, a, v) in enumerate(values)
                    if fires(w, a) == "2" and (2 * w + a) * v < -0.5
                ),
                None,
            )
            result["last_step"] = lines[-1][0]
        result["seconds"] = round(time.monotonic() - start, 1)
        print(json.dumps(result), flush=True)
        return None, facts

    inner.learn, inner._sums, inner._batch = one, seen_sums, seen_batch
    torch.optim.Adam = Adam
    print(f"{dataclasses.asdict(size)}, {chain}, {training}, {more}", flush=True)
    for seed in seeds:
        state["seed"], state["told"] = seed, False
        inner.train(
            size,
            model,
            ("sat",),
            {"sat": (chain,)},
            seed=seed,
            tries=first + count,
            progress=progress,
            **training,
        )


if __name__ == "__main__":
    main()
