"""Where is a stuck run wrong? Runs the soft part only and counts the wrong examples by the
kind of state: a cell with 2 candidates exists, or only cells with 3 and more, or no guess."""
import sys

import torch

import tied_lib
from bdh_sudoku.backtracking import inner

options = {"sizes": "8,4,4,1", "seed": "0", "steps": "40000", "cost": "1e-3", "again": "0"}
options |= dict(item.split("=") for item in sys.argv[1:])
device = "cuda" if torch.cuda.is_available() else "cpu"
sizes = tuple(int(n) for n in options["sizes"].split(","))
seed = int(options["seed"])
data = tied_lib.prepare(inner.SMALL_SIZES, seed, inner.SMALL_TRAINING, device)
model = tied_lib.Tied(data, *sizes, seed=seed, device=device)
best, wrong = tied_lib.train2(
    data, model, seed, steps=int(options["steps"]), cost=float(options["cost"]), limit=1.0,
    low=0.0, order="top_first", soft_only=True, again=int(options["again"]), show=print,
)
w = {name: value.detach() for name, value in model.weights.items()}
bad = model.mistakes(data, w, 0.3)
rows = torch.arange(len(data["inputs"]), device=device)
x, aim = model.batch(data, rows)
number = x.sum(dim=2)  # The candidates of each cell.
has_pair, has_open = (number == 2).any(dim=1), (number > 2).any(dim=1)
for name, kind in (("a pair", has_pair), ("no pair, an open cell", ~has_pair & has_open),
                   ("no guess", ~has_pair & ~has_open)):
    print(f"{name}: {int((bad & kind).sum())} wrong of {int(kind.sum())}")
with torch.no_grad():
    y = model.sums(x, w)
    error = torch.where(aim > 0, (y - aim).abs(), torch.relu(y)) > 0.3
    miss, extra = error & (aim > 0), error & (aim == 0)
print("a neuron that must fire is too low:", int(miss.flatten(1).any(dim=1).sum()),
      "| a neuron that must be silent fires:", int(extra.flatten(1).any(dim=1).sum()))
torch.set_printoptions(precision=2, sci_mode=False, linewidth=150)
for name in ("count_in", "count_bias", "pair", "open", "top_in", "top_pair", "top_open",
             "top_bias"):
    print(name, w[name].cpu())
print("pick_pair of group 5:", w["pick_pair"][5, 0].cpu())
print("pick_open of group 5:", w["pick_open"][5, 0].cpu())
