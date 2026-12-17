"""A grid of settings on the small model: the examples of the seed 0, and some seeds for the
first weights. Arguments: the seeds, then settings as key=value,key=value (one per run)."""
import sys

import torch

import tied_lib
from bdh_sudoku.backtracking import inner, shared

device = "cuda" if torch.cuda.is_available() else "cpu"
# The first argument: the seeds of the first weights. With `full:` before them, the model has
# the full size. With `data=N:` before them, the examples have the seed N.
words = sys.argv[1].split(":")
seeds = [int(n) for n in words[-1].split(",")]
of_data = next((int(word[5:]) for word in words if word.startswith("data=")), 0)
if "full" in words:
    data = tied_lib.prepare(shared.Sizes(3, **shared.BASE), of_data, inner.TRAINING, device)
else:
    data = tied_lib.prepare(inner.SMALL_SIZES, of_data, inner.SMALL_TRAINING, device)
print(f"{len(data['groups'])} groups, {data['examples']} examples, {data['made']} made states,",
      f"{data['asked']} states asked", flush=True)


def _old(data, model, seed, options, lines):
    return tied_lib.train2(
            data, model, seed, steps=int(options["steps"]), cost=float(options["cost"]),
        limit=float(options["limit"]),
        low=float(options["low"]) if options["low"] else None,
        order="top_first", soft_only=options["soft"] == "1", again=int(options["again"]),
            weigh=options["weigh"] == "1", ramp=float(options["ramp"]),
            harden=int(options["harden"]), show=lines.append,
        )


def _show(options, lines, best, model):
    if options["show"] == "1":
        for line in lines[1:]:
            print("    " + line)
        for name, value in best.items():
            if value.dim() < 3:
                print("    ", name, value.long().tolist())
        if model.offset:
            for name in ("pick_pair", "pick_open"):
                table = best[name][0].long()
                print("    ", name, "by offset, for each kind:", table.T.tolist())


for setting in sys.argv[2:]:
    options = {"sizes": "8-4-4-1", "steps": "40000", "cost": "1e-3", "again": "0",
               "weigh": "0", "ramp": "0", "soft": "0", "harden": "4000", "low": "0",
               "limit": "1", "offset": "0", "show": "0", "train": "2"}
    options |= dict(item.split("=") for item in setting.split(","))
    sizes = tuple(int(n) for n in options["sizes"].split("-"))
    for seed in seeds:
        model = tied_lib.Tied(data, *sizes, seed=seed, device=device,
                              offset=options["offset"] == "1")
        lines = []
        if options["train"] == "4":
            best, least = tied_lib.train4(
                data, model, seed, steps=int(options["steps"]), cost=float(options["cost"]),
                ramp=float(options["ramp"]), harden=int(options["harden"]), show=lines.append,
                soft_only=options["soft"] == "1",
                watch=(lambda text: print("      " + text, flush=True))
                if options["show"] == "2" else None,
            )
        else:
            best, least = _old(data, model, seed, options, lines)
        print(f"{setting} | seed {seed}: {lines[0]} | end: {least} wrong", flush=True)
        _show(options, lines, best, model)
