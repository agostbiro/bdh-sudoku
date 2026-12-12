"""A try: the chain `guess` with shared weights. The groups come from the examples (the steps
1 to 3 of `inner.derive`). Then each group has the same weights for its counters, its kinds
and its `branch` neurons, and gradient descent trains the whole chain on the targets of
`branch`. There is no list of settings."""
import math
import time

import numpy as np
import torch

from bdh_sudoku.backtracking import inner, shared, trained


def prepare(size, seed, numbers, device):
    """Return the examples of the chain `guess`, with the states of step 3, and the groups."""
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    chain = next(c for c in inner.CHAINS["sudoku"] if c.name == "guess")
    layout = inner.Layout("sudoku", chain, inner.sizes_of(model, "sudoku")).narrow()
    roles = inner.states_of("sudoku", size, numbers["searches"], numbers["random"],
                            numbers["few"], seed)
    given, targets = inner.examples(layout, roles)
    ask = inner.teacher("sudoku", size, layout)
    top = inner._derive_form(layout)[0]
    generator = torch.Generator(device=device).manual_seed(seed)
    rng, source = np.random.default_rng(seed), layout.given[0]
    inputs = torch.as_tensor(np.asarray(given[source]).astype(np.int8), device=device)
    goal = torch.as_tensor(np.asarray(targets[top.name]).astype(np.int8), device=device)
    asked = [0]

    def answer(states):
        states = states.cpu().numpy() if torch.is_tensor(states) else states
        asked[0] += len(states)
        result = np.asarray(ask({source: states})[top.name]).astype(np.int8)
        return torch.as_tensor(result, device=device)

    ones, zeros, live = inner._conditions(inputs, goal, answer, generator, 2)
    groups = inner._groups(ones, zeros, live)
    either = (ones | zeros).cpu().numpy()
    group_inputs = [np.flatnonzero(either[group].any(axis=0)) for group in groups]
    states = torch.as_tensor(inner._alone(group_inputs, inputs.shape[1], rng), device=device)
    first = len(inputs)
    inputs, goal = torch.cat([inputs, states]), torch.cat([goal, answer(states)])
    hits, times = inner._always(states, goal[first:])
    ones, zeros = ones & (hits == times[:, None]), zeros & (hits == 0)
    assert inner._groups(ones, zeros, live) == groups
    either = (ones | zeros).cpu().numpy()
    group_inputs = [np.flatnonzero(either[group].any(axis=0)) for group in groups]
    return {
        "inputs": inputs, "goal": goal, "groups": groups, "group_inputs": group_inputs,
        "examples": first, "made": len(states), "asked": asked[0], "layout": layout,
    }


class Tied:
    """The weights that the groups share, and the weights of the pick neurons."""

    def __init__(self, data, counters, pairs, opens, picks, seed, device, cross=False,
                 offset=False):
        groups, group_inputs = data["groups"], data["group_inputs"]
        self.count, self.side = len(groups), len(group_inputs[0])
        self.rank = len(groups[0])
        assert all(len(mine) == self.side for mine in group_inputs)
        assert all(len(group) == self.rank for group in groups)
        self.device, self.cross, self.offset = device, cross, offset
        self.take = torch.as_tensor(np.array(group_inputs), device=device)
        self.neurons = torch.as_tensor(np.array(groups), device=device)
        generator = torch.Generator(device=device).manual_seed(seed)

        def make(*shape, scale=0.3):
            value = scale * torch.randn(shape, device=device, generator=generator)
            return value.requires_grad_()

        count, side, rank = self.count, self.side, self.rank
        self.sizes = (counters, pairs, opens, picks)
        self.weights = {
            "count_in": make(counters, side), "count_bias": make(counters),
            "pair": make(pairs, counters), "open": make(opens, counters),
            "pick_pair": make(count, picks, count, pairs, scale=0.1),
            "pick_open": make(count, picks, count, opens + pairs, scale=0.1),
            "top_in": make(rank, side), "top_pair": make(rank, picks),
            "top_open": make(rank, picks), "top_bias": make(rank),
        }
        if offset:
            # A weight of a pick neuron depends on the offset between the two groups in the
            # order of the groups, and not on the groups themselves.
            index = torch.arange(count, device=device)
            self.off = index[None, :] - index[:, None] + count - 1
            scale = 1 / math.sqrt((2 * count - 1) * pairs)
            self.weights["pick_pair"] = make(picks, 2 * count - 1, pairs, scale=scale)
            scale = 1 / math.sqrt((2 * count - 1) * (opens + pairs))
            self.weights["pick_open"] = make(picks, 2 * count - 1, opens + pairs, scale=scale)
        if cross:
            # The weights from the inputs and the pick neurons of each other group.
            self.weights |= {
                "count_out": make(counters, side, scale=0.05),
                "top_out": make(rank, side, scale=0.05),
            }

    def sums(self, x, weights):
        """Return the sums of the `branch` neurons (examples, groups, rank)."""
        w = weights
        c = x @ w["count_in"].T + w["count_bias"]
        if self.cross:
            c = c + (x.sum(dim=1, keepdim=True) - x) @ w["count_out"].T
        c = torch.relu(c)
        pair, opened = torch.relu(c @ w["pair"].T), torch.relu(c @ w["open"].T)
        first, second = self.picks(pair, opened, w)
        y = x @ w["top_in"].T + first @ w["top_pair"].T + second @ w["top_open"].T
        y = y + w["top_bias"]
        if self.cross:
            y = y + (x.sum(dim=1, keepdim=True) - x) @ w["top_out"].T
        return y

    def picks(self, pair, opened, weights):
        """Return the outputs of the pick neurons (examples, groups, kinds of pick neuron)."""
        w, both = weights, torch.cat([opened, pair], dim=2)
        if self.offset:
            first = torch.einsum("bhm,sghm->bgs", pair, w["pick_pair"][:, self.off])
            second = torch.einsum("bhm,sghm->bgs", both, w["pick_open"][:, self.off])
        else:
            first = torch.einsum("bhm,gshm->bgs", pair, w["pick_pair"])
            second = torch.einsum("bhm,gshm->bgs", both, w["pick_open"])
        return torch.relu(first), torch.relu(second)

    def batch(self, data, rows):
        x = data["inputs"][rows][:, self.take].float()
        aim = data["goal"][rows][:, self.neurons].float()
        return x, aim

    def mistakes(self, data, weights, slack, part=65_536):
        """Return which examples have a neuron with an error above `slack`."""
        lines = []
        with torch.no_grad():
            for begin in range(0, len(data["inputs"]), part):
                rows = torch.arange(begin, min(begin + part, len(data["inputs"])),
                                    device=self.device)
                x, aim = self.batch(data, rows)
                y = self.sums(x, weights)
                error = torch.where(aim > 0, (y - aim).abs(), torch.relu(y))
                lines.append((error > slack).flatten(1).any(dim=1))
        return torch.cat(lines)

    def whole(self):
        return {name: value.detach().round() for name, value in self.weights.items()}


def unit(model):
    """Give each inner neuron a unit: its input weights are divided by a positive number and
    its output weights are multiplied by it, so that its largest input weight is 1, 2, 3 or
    4: the smallest of them with which each input weight is near a whole number."""
    w = model.weights
    with torch.no_grad():
        def scale_of(rows):
            most = rows.abs().amax(dim=1)
            best = torch.ones_like(most)
            found = torch.zeros_like(most, dtype=torch.bool)
            spread = torch.full_like(most, math.inf)
            for size in (1, 2, 3, 4):
                scaled = rows * (size / most.clamp_min(1e-9))[:, None]
                far = (scaled - scaled.round()).abs().amax(dim=1)
                better = ~found & (far < spread)
                best[better], spread[better] = size, far[better]
                found |= far < 0.2
            return torch.where(most > 1e-3, most / best, torch.ones_like(most))

        rows = torch.cat([w["count_in"], w["count_bias"][:, None]], dim=1)
        if model.cross:
            rows = torch.cat([rows, w["count_out"]], dim=1)
        scale = scale_of(rows)
        w["count_in"] /= scale[:, None]
        w["count_bias"] /= scale
        if model.cross:
            w["count_out"] /= scale[:, None]
        w["pair"] *= scale[None, :]
        w["open"] *= scale[None, :]
        pairs = w["pair"].shape[0]
        scale = scale_of(w["pair"])
        w["pair"] /= scale[:, None]
        w["pick_pair"] *= scale
        w["pick_open"][..., -pairs:] *= scale
        scale = scale_of(w["open"])
        w["open"] /= scale[:, None]
        w["pick_open"][..., :-pairs] *= scale
        for name, top in (("pick_pair", "top_pair"), ("pick_open", "top_open")):
            table = w[name]
            scale = scale_of(table.flatten(2).flatten(0, 1)).reshape(table.shape[:2])
            table /= scale[:, :, None, None]
            # A pick neuron of each group has the same output weights: the mean unit.
            w[top] *= scale.mean(dim=0)[None, :]
            table *= (scale / scale.mean(dim=0)[None, :])[:, :, None, None]


def train(data, model, seed, steps=6000, hard=6000, cost=1e-4, rate=0.01, show=None,
          made=0.0, pull=1.0, mend=0):
    """Train with fractions and a cost of the size of a weight. Then give units, and train
    with a pull of each weight to the nearest whole number, as `inner.learn`: the pull grows
    from a ten-thousandth of `pull` to `pull`. Then round. With `mend`, some steps with the
    rounded weights in the sums follow. Return the best whole numbers and the number of
    examples that they get wrong."""
    device, size = model.device, len(data["inputs"])
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    values = list(model.weights.values())
    best, least, start = None, size + 1, time.monotonic()
    for phase, count in (("soft", steps), ("pull", hard), ("mend", mend)):
        if not count:
            continue
        if phase == "pull":
            unit(model)
        first = rate if phase == "soft" else rate / 3
        optimizer = torch.optim.Adam(values, lr=first)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, count)
        wrong = torch.zeros(0, dtype=torch.int64, device=device)
        for step in range(count):
            if step % 500 == 0:
                used = model.weights if phase == "soft" else model.whole()
                bad = model.mistakes(data, used, 0.3 if phase == "soft" else 0.0)
                wrong = torch.nonzero(bad).ravel()
                if phase != "soft" and len(wrong) < least:
                    best, least = model.whole(), len(wrong)
                if show:
                    show(f"{phase} {step}: {len(wrong)} wrong, "
                         f"{time.monotonic() - start:.0f} s")
                if phase != "soft" and least == 0:
                    return best, least
                if phase == "pull":
                    # The examples that the fractions get wrong, for the batches.
                    wrong = torch.nonzero(model.mistakes(data, model.weights, 0.3)).ravel()
            rows = torch.randint(size, (4096,), device=device, generator=generator)
            if len(wrong):
                pick = torch.randint(len(wrong), (2048,), device=device, generator=generator)
                rows[:2048] = wrong[pick]
            if made:
                some = int(made * len(rows))
                pick = torch.randint(data["made"], (some,), device=device, generator=generator)
                rows[-some:] = data["examples"] + pick
            used = model.weights
            if phase == "mend":
                used = {n: v + (v.round() - v).detach() for n, v in used.items()}
            x, aim = model.batch(data, rows)
            y = model.sums(x, used)
            error = torch.where(aim > 0, y - aim, torch.relu(y))
            loss = (error**2).sum() / len(rows)
            if phase == "soft":
                loss = loss + cost * sum(value.abs().sum() for value in values)
            if phase == "pull":
                strength = pull * 1e-4 ** (1 - step / count)
                far = sum(((v - v.round().detach()) ** 2).sum() for v in values)
                loss = loss + strength * far
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        bad = model.mistakes(data, model.whole(), 0.0)
        if phase != "soft" and int(bad.sum()) < least:
            best, least = model.whole(), int(bad.sum())
        if show and phase != "soft":
            show(f"{phase} end: {int(bad.sum())} wrong")
    return best, least


# ---- Hardening one layer after the other -------------------------------------------------------

LAYERS = (
    ("count_in", "count_bias", "count_out"),
    ("pair", "open"),
    ("pick_pair", "pick_open"),
    ("top_in", "top_pair", "top_open", "top_bias", "top_out"),
)


def _scale_of(rows, share=1.0):
    """Return the number by which to divide each row (a neuron), so that its largest weight
    is 1, 2, 3 or 4: the smallest of them with which each weight is near a whole number."""
    most = rows.abs().amax(dim=1)
    best = torch.ones_like(most)
    found = torch.zeros_like(most, dtype=torch.bool)
    spread = torch.full_like(most, math.inf)
    for size in (1, 2, 3, 4):
        scaled = rows * (size / most.clamp_min(1e-9))[:, None]
        far = (scaled - scaled.round()).abs().amax(dim=1)
        better = ~found & (far < spread)
        best[better], spread[better] = size, far[better]
        found |= far < 0.2
    return torch.where(most > 1e-3, most / best, torch.ones_like(most))


def unit_of(model, layer):
    """Give the neurons of one layer their units (see `unit`)."""
    w = model.weights
    with torch.no_grad():
        if layer == 0:
            rows = torch.cat([w["count_in"], w["count_bias"][:, None]], dim=1)
            if model.cross:
                rows = torch.cat([rows, w["count_out"]], dim=1)
            scale = _scale_of(rows)
            w["count_in"] /= scale[:, None]
            w["count_bias"] /= scale
            if model.cross:
                w["count_out"] /= scale[:, None]
            w["pair"] *= scale[None, :]
            w["open"] *= scale[None, :]
        if layer == 1:
            pairs = w["pair"].shape[0]
            scale = _scale_of(w["pair"])
            w["pair"] /= scale[:, None]
            w["pick_pair"] *= scale
            w["pick_open"][..., -pairs:] *= scale
            scale = _scale_of(w["open"])
            w["open"] /= scale[:, None]
            w["pick_open"][..., :-pairs] *= scale
        if layer == 2:
            # The pick neurons of a kind have the same output weights in each group: they
            # get one unit together. The largest weight of the middle neuron becomes 1, 2,
            # 3 or 4: the number with which the most weights are near a whole number.
            for name, top in (("pick_pair", "top_pair"), ("pick_open", "top_open")):
                table = w[name]
                for kind in range(table.shape[1]):
                    rows = table[:, kind].flatten(1)
                    most = rows.abs().amax(dim=1)
                    most = most[most > 1e-3]
                    if not len(most):
                        continue
                    base, best, least = float(most.median()), 1.0, math.inf
                    for size in (1, 2, 3, 4):
                        scaled = rows * (size / base)
                        far = float(((scaled - scaled.round()).abs() > 0.2).float().mean())
                        if far < least - 1e-6:
                            best, least = size, far
                    table[:, kind] *= best / base
                    w[top][:, kind] /= best / base


ORDERS = {
    # The order in which the weights become whole numbers.
    "layers": LAYERS,
    # The weights from the pick neurons to the top come before the pick neurons.
    "top_first": (
        LAYERS[0],
        LAYERS[1],
        ("top_pair", "top_open"),
        LAYERS[2],
        ("top_in", "top_bias", "top_out"),
    ),
}


SMALL = 0.05


def revive(model, generator):
    """Give new random weights to each kind of inner neuron with no output weight. Return
    how many kinds got them: pick neurons, kinds, counters."""
    w, device = model.weights, model.device
    pairs = w["pair"].shape[0]

    def noise(shape, scale):
        return scale * torch.randn(tuple(shape), device=device, generator=generator)

    def renew(table, idle, scale, axis):
        # New random numbers for the places `idle` of the axis `axis` of a table.
        index = [slice(None)] * table.dim()
        index[axis] = idle
        table[tuple(index)] = noise(table[tuple(index)].shape, scale)

    counts = []
    with torch.no_grad():
        total = 0
        for name, top in (("pick_pair", "top_pair"), ("pick_open", "top_open")):
            idle = w[top].abs().amax(dim=0) < SMALL
            idle |= w[name].abs().amax(dim=(0, 2, 3)) < SMALL
            total += int(idle.sum())
            if idle.any():
                renew(w[name], idle, 0.1, 1)
                w[top][:, idle] = 0.5
        counts.append(total)
        use = torch.maximum(
            w["pick_pair"].abs().amax(dim=(0, 1, 2)),
            w["pick_open"][..., -pairs:].abs().amax(dim=(0, 1, 2)),
        )
        idle, total = use < SMALL, int((use < SMALL).sum())
        if idle.any():
            renew(w["pair"], idle, 0.3, 0)
            renew(w["pick_pair"], idle, 0.01, 3)
            renew(w["pick_open"][..., -pairs:], idle, 0.01, 3)
        idle = w["pick_open"][..., :-pairs].abs().amax(dim=(0, 1, 2)) < SMALL
        total += int(idle.sum())
        if idle.any():
            renew(w["open"], idle, 0.3, 0)
            renew(w["pick_open"][..., :-pairs], idle, 0.01, 3)
        counts.append(total)
        use = torch.maximum(w["pair"].abs().amax(dim=0), w["open"].abs().amax(dim=0))
        idle = use < SMALL
        if idle.any():
            renew(w["count_in"], idle, 0.3, 0)
            renew(w["count_bias"], idle, 0.3, 0)
            renew(w["pair"], idle, 0.01, 1)
            renew(w["open"], idle, 0.01, 1)
        counts.append(int(idle.sum()))
    return counts


def fit(data, model, generator, steps, rate, cost, frozen=(), pulled=(), pull=1.0, made=0.0,
        limit=0.0, low=None, again=0, weigh=False, ramp=0.0, show=None, every=4000):
    """Do steps of gradient descent on the weights that are not frozen. The weights of
    `pulled` get a pull to the nearest whole number that grows, as in `inner.learn`. Return
    the number of examples that the weights get wrong, with a slack of 0.3."""
    device, size = model.device, len(data["inputs"])
    names = [name for name in model.weights if name not in frozen]
    values = [model.weights[name] for name in names]
    optimizer = torch.optim.Adam(values, lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps, 1))
    wrong = torch.zeros(0, dtype=torch.int64, device=device)
    for step in range(steps):
        if again and step and step % again == 0 and step <= 0.7 * steps:
            revive(model, generator)
        if step % 500 == 0:
            wrong = torch.nonzero(model.mistakes(data, model.weights, 0.3)).ravel()
            if show and step % every == 0:
                first = int((wrong < data["examples"]).sum())
                show(f"step {step}: {len(wrong)} wrong, {first} of them examples")
        rows = torch.randint(size, (4096,), device=device, generator=generator)
        if len(wrong):
            pick = torch.randint(len(wrong), (2048,), device=device, generator=generator)
            rows[:2048] = wrong[pick]
        if made:
            some = int(made * len(rows))
            pick = torch.randint(data["made"], (some,), device=device, generator=generator)
            rows[-some:] = data["examples"] + pick
        x, aim = model.batch(data, rows)
        y = model.sums(x, model.weights)
        error = torch.where(aim > 0, y - aim, torch.relu(y))
        loss = (error**2).sum() / len(rows)
        if pulled:
            strength = pull * 1e-4 ** (1 - step / steps)
            far = sum(
                ((model.weights[n] - model.weights[n].round().detach()) ** 2).sum()
                for n in pulled
                if n in model.weights
            )
            loss = loss + strength * far
        # With `weigh`, the cost is the one of the weights of the model: a shared weight is
        # in each group. With `ramp`, there is no cost in this first share of the steps, and
        # it grows to the whole cost in the same number of steps after it.
        now = cost
        if ramp:
            now = cost * min(1.0, max(0.0, step / (ramp * steps) - 1.0))
        if now:
            sizes = (
                (model.count if weigh and not name.startswith("pick") else 1)
                * value.abs().sum()
                for name, value in zip(names, values, strict=True)
            )
            loss = loss + now * sum(sizes)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if limit:
            # The weight from a pick neuron to the top has a limit: the size of the output
            # of a pick neuron then is in its own weights, which differ from group to group.
            with torch.no_grad():
                for name in getattr(model, "clamped", ("top_pair", "top_open")):
                    if name not in frozen:
                        model.weights[name].clamp_(-limit if low is None else low, limit)
    return int(model.mistakes(data, model.weights, 0.3).sum())


def train2(data, model, seed, steps=30000, harden=4000, cost=1e-3, rate=0.01, show=print,
           made=0.0, limit=0.0, order="layers", low=None, soft_only=False, again=0,
           weigh=False, ramp=0.0):
    """Train with fractions. Then make whole numbers of one layer after the other, from the
    counters to the top: give units, pull to whole numbers, round, and freeze. The layers
    after it go on with the training. Return the whole numbers and the number of examples
    that they get wrong."""
    generator = torch.Generator(device=model.device).manual_seed(seed + 1)
    start = time.monotonic()
    if low is not None:
        with torch.no_grad():
            for name in ("top_pair", "top_open"):
                model.weights[name].abs_()
    wrong = fit(data, model, generator, steps, rate, cost, made=made, limit=limit, low=low,
                again=again, weigh=weigh, ramp=ramp)
    show(f"soft: {wrong} wrong, {time.monotonic() - start:.0f} s")
    if soft_only:
        return model.whole(), wrong
    frozen = []
    for layer, names in enumerate(ORDERS[order]):
        if layer < 2:
            unit_of(model, layer)
        elif not limit and names == LAYERS[2]:
            unit_of(model, 2)
        wrong = fit(data, model, generator, harden, rate / 3, 0.0, frozen, pulled=names,
                    made=made, limit=limit, low=low)
        with torch.no_grad():
            for name in names:
                if name in model.weights:
                    model.weights[name].round_()
        frozen += names
        after = int(model.mistakes(data, model.weights, 0.3).sum())
        show(f"layer {layer}: {wrong} wrong before the rounding, {after} after, "
             f"{time.monotonic() - start:.0f} s")
        if after and layer < len(ORDERS[order]) - 1:
            # The layers that are still fractions learn to live with the whole numbers.
            wrong = fit(data, model, generator, harden, rate / 3, 0.0, frozen, made=made,
                        limit=limit, low=low)
            show(f"layer {layer}: {wrong} wrong after more steps")
    best = model.whole()
    return best, int(model.mistakes(data, best, 0.0).sum())


# ---- The unit of a neuron from its outputs -----------------------------------------------------


def _step_of(values, floor=0.15):
    """Return the unit of each kind of neuron from its outputs (..., kinds): the smallest
    output that is above the share `floor` of the largest one. A kind that never fires has
    the unit 1."""
    flat = values.flatten(0, -2)
    top = flat.amax(dim=0)
    big = torch.where(flat > floor * top, flat, torch.full_like(flat, math.inf))
    return torch.where(top > 1e-3, big.amin(dim=0), torch.ones_like(top))


def unit_out(data, model, layer, sample=60_000):
    """Give each kind of neuron of a layer its unit: its smallest clear output in the
    examples becomes 1. Its input weights are divided by the unit, and its output weights
    are multiplied by it."""
    w = model.weights
    with torch.no_grad():
        jump = max(1, len(data["inputs"]) // sample)
        rows = torch.arange(0, len(data["inputs"]), jump, device=model.device)
        x, _ = model.batch(data, rows)
        if layer == 0:
            c = torch.relu(x @ w["count_in"].T + w["count_bias"])
            scale = _step_of(c)
            w["count_in"] /= scale[:, None]
            w["count_bias"] /= scale
            w["pair"] *= scale[None, :]
            w["open"] *= scale[None, :]
        c = torch.relu(x @ w["count_in"].T + w["count_bias"])
        pairs = w["pair"].shape[0]
        if layer == 1:
            scale = _step_of(torch.relu(c @ w["pair"].T))
            w["pair"] /= scale[:, None]
            w["pick_pair"] *= scale
            w["pick_open"][..., -pairs:] *= scale
            scale = _step_of(torch.relu(c @ w["open"].T))
            w["open"] /= scale[:, None]
            w["pick_open"][..., :-pairs] *= scale
        if layer == 2:
            pair, opened = torch.relu(c @ w["pair"].T), torch.relu(c @ w["open"].T)
            first, second = model.picks(pair, opened, w)
            for name, top, values in (("pick_pair", "top_pair", first),
                                      ("pick_open", "top_open", second)):
                scale = _step_of(values)
                if model.offset:
                    w[name] /= scale[:, None, None]
                else:
                    w[name] /= scale[None, :, None, None]
                w[top] *= scale[None, :]


def train4(data, model, seed, steps=40000, harden=4000, cost=1e-3, rate=0.01, ramp=0.3,
           show=print, more=True, soft_only=False, watch=None):
    """Train with fractions: no cost of the size of a weight in the first part. Then make
    whole numbers of one layer after the other, from the counters to the top: give each
    neuron the unit of its outputs, pull its weights to whole numbers, round, and freeze.
    Return the whole numbers and the number of examples that they get wrong."""
    generator = torch.Generator(device=model.device).manual_seed(seed + 1)
    start = time.monotonic()
    with torch.no_grad():
        for name in ("top_pair", "top_open"):
            model.weights[name].abs_()
    limits = {"limit": 1.0, "low": 0.0}
    wrong = fit(data, model, generator, steps, rate, cost, ramp=ramp, show=watch, **limits)
    show(f"soft: {wrong} wrong, {time.monotonic() - start:.0f} s")
    if soft_only:
        return model.whole(), wrong
    frozen = []
    # The weights from the pick neurons to the top come before the pick neurons: their limit
    # of 1 gives the pick neurons their unit, so the pick neurons get no unit from outputs.
    stages = ORDERS["top_first"]
    for layer, names in enumerate(stages):
        if layer < 2:
            unit_out(data, model, layer)
        wrong = fit(data, model, generator, harden, rate / 3, 0.0, frozen, pulled=names,
                    **limits)
        with torch.no_grad():
            for name in names:
                if name in model.weights:
                    model.weights[name].round_()
        frozen += names
        after = int(model.mistakes(data, model.weights, 0.3).sum())
        show(f"layer {layer}: {wrong} wrong before the rounding, {after} after, "
             f"{time.monotonic() - start:.0f} s")
        if more and after and layer < len(stages) - 1:
            wrong = fit(data, model, generator, harden, rate / 3, 0.0, frozen, **limits)
            show(f"layer {layer}: {wrong} wrong after more steps")
    best = model.whole()
    return best, int(model.mistakes(data, best, 0.0).sum())
