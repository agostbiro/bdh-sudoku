"""Try 1: the chain `guess` of the small model with shared weights, for some seeds."""
import sys

import torch

import tied_lib
from bdh_sudoku.backtracking import inner

device = "cuda" if torch.cuda.is_available() else "cpu"
sizes = tuple(int(n) for n in sys.argv[1].split(","))  # counters, pairs, opens, picks
seeds = [int(n) for n in sys.argv[2].split(",")]
cross = len(sys.argv) > 3 and sys.argv[3] == "cross"
for seed in seeds:
    data = tied_lib.prepare(inner.SMALL_SIZES, seed, inner.SMALL_TRAINING, device)
    print(f"seed {seed}: {len(data['groups'])} groups, {data['examples']} examples, "
          f"{data['made']} made, {data['asked']} asked", flush=True)
    model = tied_lib.Tied(data, *sizes, seed=seed, device=device, cross=cross)
    best, least = tied_lib.train(data, model, seed, show=lambda t: print("  " + t, flush=True))
    print(f"seed {seed}: {least} wrong of {len(data['inputs'])}", flush=True)
    if least == 0:
        for name in ("count_in", "count_bias", "pair", "open", "top_in", "top_pair",
                     "top_open", "top_bias"):
            print("  ", name, best[name].long().tolist())
