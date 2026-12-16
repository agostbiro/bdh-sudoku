"""A try: the chain `moves` of the maze with shared weights. A group is a cell of the grid. A
weight depends on the kind of the two neurons and on the offset between their cells (rows,
columns): a convolution. The grid is given here: it does not come from the examples."""
import time

import numpy as np
import torch

import tied_lib
from bdh_sudoku.backtracking import inner


def prepare(size, seed, numbers, device):
    """Return the examples of the chain `moves`: the inputs `here` and `free` side by side,
    and the targets `can_move` and `enters` side by side."""
    roles = inner.states_of("maze", size, numbers["searches"], numbers["random"], 0, seed)
    here, free = np.asarray(roles["here"]), np.asarray(roles["free"])
    inputs = np.concatenate([here, free], axis=1).astype(np.int8)
    goal = np.concatenate([roles["can_move"], roles["enters"]], axis=1).astype(np.int8)
    assert set(np.unique(inputs)) <= {0, 1} and set(np.unique(goal)) <= {0, 1}
    return {
        "inputs": torch.as_tensor(inputs, device=device),
        "goal": torch.as_tensor(goal, device=device),
        "examples": len(inputs), "made": 0,
    }


class Grid:
    """The shared weights of the chain `moves`: `options` kinds of option neurons and `moves`
    kinds of move neurons in each cell. `reach` is the largest offset of a weight."""

    clamped = ("can_move", "enters")

    def __init__(self, rows, columns, options, moves, seed, device, reach=1, own=False):
        self.rows, self.columns, self.device, self.reach = rows, columns, device, reach
        self.count = rows * columns
        generator = torch.Generator(device=device).manual_seed(seed)
        side = 2 * reach + 1
        # With `own`, a move neuron reads the option neurons of its own cell only.
        self.near = 0 if own else reach
        near = 2 * self.near + 1

        def make(*shape, scale=0.3):
            value = scale * torch.randn(shape, device=device, generator=generator)
            return value.requires_grad_()

        self.weights = {
            "option": make(options, 2, side, side), "option_bias": make(options),
            "move": make(moves, options, near, near),
            "can_move": make(moves), "enters": make(1, moves, side, side),
        }
        with torch.no_grad():
            for name in self.clamped:
                self.weights[name].abs_()

    def sums(self, x, weights):
        w, conv = weights, torch.nn.functional.conv2d
        x = x.view(len(x), 2, self.rows, self.columns)
        option = torch.relu(conv(x, w["option"], w["option_bias"], padding=self.reach))
        move = torch.relu(conv(option, w["move"], padding=self.near))
        can = torch.einsum("bmrc,m->b", move, w["can_move"])
        enters = conv(move, w["enters"], padding=self.reach)
        return torch.cat([can[:, None], enters.flatten(1)], dim=1)

    def batch(self, data, rows):
        return data["inputs"][rows].float(), data["goal"][rows].float()

    def mistakes(self, data, weights, slack, part=32_768):
        lines = []
        with torch.no_grad():
            for begin in range(0, len(data["inputs"]), part):
                rows = torch.arange(begin, min(begin + part, len(data["inputs"])),
                                    device=self.device)
                x, aim = self.batch(data, rows)
                y = self.sums(x, weights)
                error = torch.where(aim > 0, (y - aim).abs(), torch.relu(y))
                lines.append((error > slack).any(dim=1))
        return torch.cat(lines)

    def whole(self):
        return {name: value.detach().round() for name, value in self.weights.items()}


STAGES = (("option", "option_bias"), ("can_move", "enters"), ("move",))


def unit(data, model, sample=60_000):
    """Give each kind of option neuron its unit: its smallest clear output in the examples
    becomes 1 (see `tied_lib._step_of`)."""
    w, conv = model.weights, torch.nn.functional.conv2d
    with torch.no_grad():
        jump = max(1, len(data["inputs"]) // sample)
        x, _ = model.batch(data, torch.arange(0, len(data["inputs"]), jump,
                                              device=model.device))
        x = x.view(len(x), 2, model.rows, model.columns)
        option = torch.relu(conv(x, w["option"], w["option_bias"], padding=model.reach))
        scale = tied_lib._step_of(option.permute(0, 2, 3, 1))
        w["option"] /= scale[:, None, None, None]
        w["option_bias"] /= scale
        w["move"] *= scale[None, :, None, None]


def train(data, model, seed, steps=20000, harden=4000, cost=1e-3, rate=0.01, ramp=0.3,
          show=print):
    """Train with fractions. Then make whole numbers of one part after the other. Return the
    whole numbers and the number of examples that they get wrong."""
    generator = torch.Generator(device=model.device).manual_seed(seed + 1)
    start = time.monotonic()
    wrong = tied_lib.fit(data, model, generator, steps, rate, cost, limit=1.0, low=0.0,
                         ramp=ramp)
    show(f"soft: {wrong} wrong, {time.monotonic() - start:.0f} s")
    frozen = []
    for stage, names in enumerate(STAGES):
        if stage == 0:
            unit(data, model)
        wrong = tied_lib.fit(data, model, generator, harden, rate / 3, 0.0, frozen,
                             pulled=names, limit=1.0, low=0.0)
        with torch.no_grad():
            for name in names:
                model.weights[name].round_()
        frozen += names
        after = int(model.mistakes(data, model.weights, 0.3).sum())
        show(f"stage {stage}: {wrong} wrong before the rounding, {after} after, "
             f"{time.monotonic() - start:.0f} s")
        if after and stage < len(STAGES) - 1:
            wrong = tied_lib.fit(data, model, generator, harden, rate / 3, 0.0, frozen,
                                 limit=1.0, low=0.0)
            show(f"stage {stage}: {wrong} wrong after more steps")
    best = model.whole()
    return best, int(model.mistakes(data, best, 0.0).sum())
