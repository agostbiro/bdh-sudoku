"""Try 2: variants of the training with shared weights on the small model. Arguments:
key=value. Prints where the errors are after each run."""
import sys

import torch

import tied_lib
from bdh_sudoku.backtracking import inner

options = {"sizes": "4,2,2,1", "seed": "0", "steps": "6000", "hard": "6000", "cost": "1e-4",
           "rate": "0.01", "made": "0", "cross": "0", "pull": "1.0", "mend": "0"}
options |= dict(item.split("=") for item in sys.argv[1:])
device = "cuda" if torch.cuda.is_available() else "cpu"
sizes = tuple(int(n) for n in options["sizes"].split(","))
seed = int(options["seed"])
data = tied_lib.prepare(inner.SMALL_SIZES, seed, inner.SMALL_TRAINING, device)
model = tied_lib.Tied(data, *sizes, seed=seed, device=device, cross=options["cross"] == "1")
lines = []
best, least = tied_lib.train(
    data, model, seed, steps=int(options["steps"]), hard=int(options["hard"]),
    cost=float(options["cost"]), rate=float(options["rate"]), made=float(options["made"]),
    pull=float(options["pull"]), mend=int(options["mend"]),
    show=lines.append,
)
soft = [line for line in lines if line.startswith("soft")]
print(options)
print("  ", " / ".join(line for line in lines if not line.startswith("soft"))[:600])
print("  last soft:", soft[-1] if soft else "-", "| best whole:", least, "of", len(data["inputs"]))
bad = model.mistakes(data, best, 0.0)
first = data["examples"]
# The states of step 3: one group alone first (2 for each number of inputs), then two alone.
alone = len(data["groups"]) * model.side * 2
print("  wrong: examples", int(bad[:first].sum()), "of", first, "| one alone",
      int(bad[first : first + alone].sum()), "of", alone, "| two alone",
      int(bad[first + alone :].sum()), "of", data["made"] - alone)
if options.get("print") == "1" or least == 0:
    for name in ("count_in", "count_bias", "pair", "open", "top_in", "top_pair", "top_open",
                 "top_bias"):
        print("  ", name, best[name].long().tolist())
