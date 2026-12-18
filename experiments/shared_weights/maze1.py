"""Try: the chain `moves` of the maze with shared weights. Arguments: key=value."""
import sys

import torch

import maze_lib
from bdh_sudoku.backtracking import inner, shared

options = {"size": "small", "kinds": "8,8", "seed": "0", "steps": "20000", "harden": "4000",
           "cost": "1e-3", "ramp": "0.3", "own": "0", "show": "0"}
options |= dict(item.split("=") for item in sys.argv[1:])
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = int(options["seed"])
size = inner.SMALL_SIZES if options["size"] == "small" else shared.Sizes(3, **shared.BASE)
numbers = inner.SMALL_TRAINING if options["size"] == "small" else inner.TRAINING
data = maze_lib.prepare(size, seed, numbers, device)
test = maze_lib.prepare(size, seed + 100, numbers | {"searches": 400, "random": 40_000},
                        device)
kinds = tuple(int(n) for n in options["kinds"].split(","))
model = maze_lib.Grid(size.rows, size.columns, *kinds, seed=seed, device=device,
                      own=options["own"] == "1")
print(options, f"| {size.rows} by {size.columns}, {len(data['inputs'])} examples,",
      f"{len(test['inputs'])} test examples", flush=True)
best, least = maze_lib.train(
    data, model, seed, steps=int(options["steps"]), harden=int(options["harden"]),
    cost=float(options["cost"]), ramp=float(options["ramp"]),
    show=lambda text: print("  " + text, flush=True),
)
other = int(model.mistakes(test, best, 0.0).sum())
with torch.no_grad():
    x, _ = model.batch(data, torch.arange(0, len(data["inputs"]), 5, device=device))
    conv = torch.nn.functional.conv2d
    x = x.view(len(x), 2, size.rows, size.columns)
    option = torch.relu(conv(x, best["option"], best["option_bias"], padding=model.reach))
    move = torch.relu(conv(option, best["move"], padding=model.near))
    out = best["can_move"].abs() + best["enters"].abs().sum(dim=(0, 2, 3))
    live_move = (move.amax(dim=(0, 2, 3)) > 0) & (out > 0)
    out = best["move"][live_move].abs().sum(dim=(0, 2, 3))
    live_option = (option.amax(dim=(0, 2, 3)) > 0) & (out > 0)
print(f"  whole numbers: {least} wrong of {len(data['inputs'])}, {other} wrong of",
      f"{len(test['inputs'])} test examples | kinds in use: option {int(live_option.sum())},",
      f"move {int(live_move.sum())}", flush=True)
if options["show"] == "1":
    torch.set_printoptions(linewidth=150)
    for kind in torch.nonzero(live_option).ravel().tolist():
        print("  option", kind, "here", best["option"][kind, 0].long().tolist(), "free",
              best["option"][kind, 1].long().tolist(), "bias", int(best["option_bias"][kind]))
    for kind in torch.nonzero(live_move).ravel().tolist():
        table = best["move"][kind][live_option]
        print("  move", kind, "from the options in use", table.long().tolist(), "can_move",
              int(best["can_move"][kind]), "enters", best["enters"][0, kind].long().tolist())
