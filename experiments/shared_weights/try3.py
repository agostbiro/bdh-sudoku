"""Try 3: shared weights with hardening of one layer after the other. Arguments: key=value."""
import sys

import torch

import tied_lib
from bdh_sudoku.backtracking import inner

options = {"sizes": "8,4,4,2", "seed": "0", "steps": "30000", "harden": "4000", "cost": "1e-3",
           "rate": "0.01", "made": "0", "cross": "0", "limit": "0", "order": "layers",
           "size": "small", "low": "", "soft": "0"}
options |= dict(item.split("=") for item in sys.argv[1:])
device = "cuda" if torch.cuda.is_available() else "cpu"
sizes = tuple(int(n) for n in options["sizes"].split(","))
seed = int(options["seed"])
data = tied_lib.prepare(inner.SMALL_SIZES, seed, inner.SMALL_TRAINING, device)
model = tied_lib.Tied(data, *sizes, seed=seed, device=device, cross=options["cross"] == "1")
print(options, flush=True)
best, least = tied_lib.train2(
    data, model, seed, steps=int(options["steps"]), harden=int(options["harden"]),
    cost=float(options["cost"]), rate=float(options["rate"]), made=float(options["made"]),
    limit=float(options["limit"]), order=options["order"],
    low=float(options["low"]) if options["low"] else None, soft_only=options["soft"] == "1",
    show=lambda text: print("  " + text, flush=True),
)
print(f"  whole numbers: {least} wrong of {len(data['inputs'])}")
for name in ("count_in", "count_bias", "pair", "open", "top_in", "top_pair", "top_open",
             "top_bias"):
    print("  ", name, best[name].long().tolist())
picks = best["pick_pair"], best["pick_open"]
print("   pick weights:", [int(p.abs().max()) for p in picks],
      "nonzero", [int((p != 0).sum()) for p in picks])
