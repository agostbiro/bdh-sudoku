"""Try 4: the full training with shared weights, and the neurons in use at the end."""
import sys

import torch

import tied_lib
from bdh_sudoku.backtracking import inner, shared

options = {"sizes": "8,4,4,1", "seed": "0", "steps": "40000", "harden": "4000", "cost": "1e-3",
           "rate": "0.01", "show": "0", "again": "1000", "size": "small"}
options |= dict(item.split("=") for item in sys.argv[1:])
device = "cuda" if torch.cuda.is_available() else "cpu"
sizes = tuple(int(n) for n in options["sizes"].split(","))
seed = int(options["seed"])
if options["size"] == "small":
    data = tied_lib.prepare(inner.SMALL_SIZES, seed, inner.SMALL_TRAINING, device)
else:
    data = tied_lib.prepare(shared.Sizes(3, **shared.BASE), seed, inner.TRAINING, device)
model = tied_lib.Tied(data, *sizes, seed=seed, device=device)
lines = []
best, least = tied_lib.train2(
    data, model, seed, steps=int(options["steps"]), harden=int(options["harden"]),
    cost=float(options["cost"]), rate=float(options["rate"]), limit=1.0, low=0.0,
    order="top_first", show=lines.append, again=int(options["again"]),
)
# The neurons in use: a kind of neuron that fires in an example and has an output weight.
with torch.no_grad():
    rows = torch.arange(0, len(data["inputs"]), 7, device=device)
    x, _ = model.batch(data, rows)
    c = torch.relu(x @ best["count_in"].T + best["count_bias"])
    pair, opened = torch.relu(c @ best["pair"].T), torch.relu(c @ best["open"].T)
    pairs = best["pair"].shape[0]
    live_pair = (pair.amax(dim=(0, 1)) > 0) & (
        (best["pick_pair"].abs().sum(dim=(0, 1, 2)) > 0)
        | (best["pick_open"][..., -pairs:].abs().sum(dim=(0, 1, 2)) > 0)
    )
    live_open = (opened.amax(dim=(0, 1)) > 0) & (
        best["pick_open"][..., :-pairs].abs().sum(dim=(0, 1, 2)) > 0
    )
    out = best["pair"][live_pair].abs().sum(dim=0) + best["open"][live_open].abs().sum(dim=0)
    live_count = (c.amax(dim=(0, 1)) > 0) & (out > 0)
use = (int(live_count.sum()), int(live_pair.sum()), int(live_open.sum()))
print(f"sizes {options['sizes']} seed {seed}: {lines[0]} | whole numbers: {least} wrong | "
      f"in use: counters {use[0]}, pair kinds {use[1]}, open kinds {use[2]}", flush=True)
if options["show"] == "1":
    for name in ("count_in", "count_bias", "pair", "open", "top_in", "top_pair", "top_open",
                 "top_bias"):
        print("  ", name, best[name].long().tolist())
