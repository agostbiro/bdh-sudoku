"""Look into one training of the chain `conflict` of Sudoku with the method `shared`: which
conflicts it misses, which neurons find them, and what the last stage of the whole numbers
gets.

    python conflict_look.py seed=1
    python conflict_look.py seed=1 inhibit=True per_weight=True
    python conflict_look.py size=full steps=120000 late=0.5 ramp=0.2 inhibit=True

The arguments are key=value: `size` (small or full), `seed`, `training` (the number of the
training of the seed: its random weights are those of `inner.train`), `spare`, `every` (a
line each `every` steps, 5000), `most` (only the examples with this number of causes or
fewer), and options of `inner.learn` (not `narrow`). The chain is the try of
`module_run.py`: digits as the sites, `empty_cell` as a block with no sites, a cost of
0.0001, 30,000 steps, a rate of 0.003 and `again` 1000. With no `inhibit`, it has
`excite=False` and `fold=True`. `give_up` is 0: the training runs to its end.

A **cause** of a conflict is a cell with no candidate, or a unit (a row, a column or a box)
with no place for a digit. The script has the causes of each example from the states of the
training: the model does not get them. A line of the search says how many examples are
wrong: with no conflict, with a conflict, and with one cause. A cause is "not found" if more
than a half of the examples with this cause alone are wrong. A **detector** is an inner
neuron that reads the candidates of one cell alone, or of one digit in one unit alone, with
weights below -0.2, a threshold weight above 0.2 and an output weight below -0.3: the line
has the number of cells and of units with a detector. The count reads the weights only. It
does not say that the neuron fires for this cause alone, or that its output is enough to
turn `sound` off.

The script prints the inner neurons with an output weight at some points: their threshold
weights, their output weights, and the sum of their input weights above 0 (of each such
weight, and not only of the candidates of a state). The points:

- "before the whole numbers" and "the inner neurons then": at the first count of the part
  "calm". With the steps of the try, this is the end of the search, before the first step
  of "calm": the stages come 2,000 steps later.
- "before the stage of sound": the weights at the start of the pull of a stage of `sound`.
  The stage then pulls its weights to whole numbers for 5,000 steps and rounds them. The
  script does not print the weights right before the rounding.

A line "the stage of ..." has the examples that are wrong after the rounding of the stage.
Until the last stage, a part of the weights are fractions, and an example is wrong if
`sound` is more than 0.3 away from its target. The last line, "the whole numbers", counts
the examples in which `sound` is not equal to its target.

The script puts functions of its own in the place of `inner._mistakes` and of
`torch.optim.Adam` to see the weights: it changes no number of the training.
"""

import collections
import sys
import time

import numpy as np
import torch

from bdh_sudoku.backtracking import inner, shared, trained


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


def units_of(order):
    """Return the cells of each unit of a Sudoku: the rows, the columns and the boxes."""
    side = order**2
    units = [[row * side + column for column in range(side)] for row in range(side)]
    units += [[row * side + column for row in range(side)] for column in range(side)]
    for box in range(side):
        top, left = order * (box // order), order * (box % order)
        units.append([(top + i) * side + left + j for i in range(order) for j in range(order)])
    return units


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    seed, attempt = int(options.pop("seed", 0)), int(options.pop("training", 0))
    full = options.pop("size", "small") == "full"
    every = int(options.pop("every", 5000))
    most = options.pop("most", None)
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    spare = int(options.pop("spare", training["spare"]))
    task, order = "sudoku", size.order
    side, cells = order**2, order**4
    units = units_of(order)
    number = trained.TASKS.index(task)
    base = next(one for one in inner.CHAINS[task] if one.name == "conflict")
    chain = inner.Chain(
        base.name, base.inner, base.taught, method="shared", sites="digits", plain=("empty_cell",)
    )
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    roles = inner.states_of(
        task, size, training["searches"], training["random"], training["few"], seed + 10 * number
    )
    layout = inner.Layout(task, chain, inner.sizes_of(model, task), spare)
    given, targets = inner.examples(layout, roles)
    sites, given, targets, _ = inner.sites_of(task, size, layout, given, targets, seed, None)
    own = {name: value_of(value) for name, value in options.items()}
    if "narrow" in own:
        # The last count is for the tables in the form of the model.
        raise SystemExit("`narrow` is no option of this script.")
    if not own.get("inhibit"):
        own = {"excite": False, "fold": True} | own
    own = {"cost": 1e-4, "steps": 30_000, "rate": 0.003, "again": 1000, "give_up": 0.0} | own
    own = {name: value for name, value in inner.SHARED.items() if name != "tries"} | own
    count = len(next(iter(given.values())))
    causes = np.concatenate(
        [roles["empty_cell"].reshape(count, -1), roles["no_place"].reshape(count, -1)], axis=1
    ).astype(bool)
    sound = np.asarray(targets["sound"]).reshape(count).astype(bool)
    if most is not None:
        few = causes.sum(axis=1) <= int(most)
        given = {name: np.asarray(value)[few] for name, value in given.items()}
        targets = {name: np.asarray(value)[few] for name, value in targets.items()}
        causes, sound, count = causes[few], sound[few], int(few.sum())
    single = causes.sum(axis=1) == 1
    print(f"sudoku conflict, {'full' if full else 'small'} size, seed {seed}, training"
          f" {attempt}, spare {spare}, {own}", flush=True)
    print(f"examples {count}: with a conflict {int((~sound).sum())}, with one cause"
          f" {int(single.sum())}; causes: {cells} cells, {len(units)} units with {side} digits"
          f" each", flush=True)

    def kinds(missed):
        """The wrong examples by kind, and the causes that are not found."""
        missed = missed.cpu().numpy()
        misses = missed & ~sound
        lost = collections.Counter()
        for cause in range(causes.shape[1]):
            alone = single & causes[:, cause]
            if alone.sum() and (misses & alone).sum() > 0.5 * alone.sum():
                lost["cells" if cause < cells else "units with a digit"] += 1
        return (f"wrong {int(missed.sum())} (no conflict {int((missed & sound).sum())}, a"
                f" conflict {int(misses.sum())}, one cause {int((misses & single).sum())});"
                f" causes not found: {dict(lost) or 'none'}")

    def parts(tables):
        """The output weights, and the tables of the two inner blocks with their names."""
        out = tables["sound"][0].detach()
        width = len(tables["empty_cell"])
        return out, (("empty_cell", tables["empty_cell"].detach(), out[:width]),
                     ("no_place", tables["no_place"].detach(), out[width:-1]))

    def detectors(tables):
        """The number of cells and of units with a detector."""
        found = {}
        for name, table, weights in parts(tables)[1]:
            used = (weights < -0.3) & (table[:, -1] > 0.2)
            reads = (table[used][:, :-1] < -0.2).reshape(-1, cells, side)
            if name == "empty_cell":
                one = reads.all(dim=2) & (reads.sum(dim=(1, 2)) == side)[:, None]
                found["cells"] = int(one.any(dim=0).sum())
            else:
                # A neuron of one digit: the cells that it reads are those of a unit.
                alone = (reads.any(dim=1).sum(dim=1) == 1) & (reads.sum(dim=(1, 2)) == side)
                where = {tuple(np.flatnonzero(line)) for line in reads[alone].any(dim=2).cpu()}
                found["units"] = sum(tuple(unit) in where for unit in map(sorted, units))
        return (f"detectors: {found['cells']} of {cells} cells, {found['units']} of"
                f" {len(units)} units")

    def neurons(tables, text):
        """The inner neurons with an output weight: by their threshold weight."""
        out, blocks = parts(tables)
        above = out[:-1][out[:-1] > 0.03]
        print(f"  {text}: the threshold weight of sound is {float(out[-1]):.2f}, and"
              f" {len(above)} output weights are above 0.03 (their sum: {float(above.sum()):.2f})",
              flush=True)
        for name, table, weights in blocks:
            lines = collections.defaultdict(list)
            for line in torch.nonzero(weights < -0.03).ravel().tolist():
                row = table[line, :-1]
                key = round(float(table[line, -1]) * 2) / 2
                lines[key].append((float(weights[line]), float(row[row > 0].sum())))
            for key in sorted(lines):
                mine = np.array(lines[key])
                print(f"    {name}: {len(mine)} neurons with a threshold weight near {key}:"
                      f" output weights {mine[:, 0].min():.2f} to {mine[:, 0].max():.2f}, sums"
                      f" of the input weights above 0: {mine[:, 1].min():.2f} to"
                      f" {mine[:, 1].max():.2f}", flush=True)

    seen = {"runs": []}
    real_mistakes, adam = inner._mistakes, torch.optim.Adam

    def mistakes(layout_, tables, given_, targets_, limit, *more):
        far = real_mistakes(layout_, tables, given_, targets_, limit, *more)
        if limit == inner.FAR and len(far) == count:
            # The tables are one dictionary in the whole training.
            seen["far"], seen["tables"] = far, tables
        return far

    def optimizer(weights, **named):
        # A part of the training starts: the pull of a stage is such a part.
        if "tables" in seen:
            seen["runs"].append({n: t.detach().clone() for n, t in seen["tables"].items()})
            seen["runs"] = seen["runs"][-2:]
        return adam(weights, **named)

    inner._mistakes, torch.optim.Adam = mistakes, optimizer
    start = time.monotonic()

    def show(fact):
        if fact["part"] == "grow" and fact["step"] % every == 0:
            print(f"  step {fact['step']}: {kinds(seen['far'])}; {detectors(seen['tables'])}",
                  flush=True)
        if fact["part"] == "calm" and "calm" not in seen:
            seen["calm"] = True
            print(f"  before the whole numbers: {kinds(seen['far'])};"
                  f" {detectors(seen['tables'])}", flush=True)
            neurons(seen["tables"], "the inner neurons then")
        if fact["part"] == "round":
            if fact["weights"] == ["sound"] and seen["runs"]:
                # The weights at the start of the pull of this stage, or of its more steps.
                neurons(seen["runs"][-1], "before the stage of sound")
            print(f"  the stage of {'+'.join(fact['weights'])}: {fact['mistakes']} examples"
                  f" wrong after the rounding", flush=True)

    tables, facts = inner.learn(
        layout, given, targets, seed=seed + 1000 * attempt, report=show, sites=sites, **own
    )
    keep = ("rounds", "joined", "folded", "in_use", "stopped")
    print(f"result: {({name: facts[name] for name in keep if name in facts})},"
          f" {time.monotonic() - start:.0f} s", flush=True)
    if tables is not None:
        device = seen["far"].device
        narrow = layout.narrow()
        used = {name: torch.as_tensor(table, device=device) for name, table in tables.items()}
        values = {name: torch.as_tensor(value, device=device) for name, value in given.items()}
        goals = {name: torch.as_tensor(value, device=device) for name, value in targets.items()}
        far = real_mistakes(
            narrow, used, values, goals, 0.5, torch.float64, inner._part(tables) // 2
        )
        print(f"the whole numbers: {kinds(far)}", flush=True)


if __name__ == "__main__":
    main()
