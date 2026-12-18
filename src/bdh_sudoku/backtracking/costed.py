"""A score that reads the graph of the causes, learned from the costs of single guesses.

`relayed.py` has the rule of a guess with a net whose layout comes from the graph of the
causes: a candidate reads the counters of its causes, and it hears what the other candidates
of its causes send. This module makes the weights. It reads puzzles and their answers, and no
teacher: the rule function of the normal search program.

`learned.py` gives each pattern of a candidate one value, and fits a net to these values.
With a net that hears, two candidates with the same pattern can have different costs: there
is no table to fit. So here gradient descent fits the net to the cost of each tried candidate
itself.

The **cost** of a first guess in a state is the number of the guesses of a search that
starts at the state with this guess, and ends with an answer or with no guess left to take
back. `learned_rule` runs **turns**. In the first turn, each later guess of such a search is
random. In each later turn, the later guesses are those of the rule of the turn before, and
the states are those of searches with this rule. A turn:

1. A search runs for each puzzle, and each state in which it makes a guess is kept.
2. In some of these states, candidates are the first guess of a search. The open candidates
   of a state are in **groups**: two candidates are in one group if they read the same. Some
   candidates of each group are tried, so a rare kind of candidate is tried too.
3. Gradient descent fits the net (`fit`). Each tried candidate has a **target**, the
   logarithm of the cost of its search, and a **share** in the loss of its state. The
   **loss** of a state is the sum, over its tried candidates, of the share times the square
   of: the cost that the net gives the candidate, less the target. This difference first
   loses its mean in the state: a state has a number of its own, which says how hard it is,
   and only the differences of the candidates of one state count. The loss has two forms
   (`targets_of`): each state counts the same, or each group of each state counts the same
   and has the logarithm of the mean of its costs.
4. The weights become whole numbers (`whole`), each layer with a scale of its own.
5. The levels cut the cost into classes (`levels_of`).

What is given by hand: the form of a cause, the rule that finds the kinds of the causes, the
form of the net (counters, numbers to send, marks, a sum), the plain search, the order of the
candidates in a class, the form of the loss and of the levels, and the numbers of `NUMBERS`.
The measurements are in `experiments/guess_relayed`.

`inner.train` runs `learned_rule` for a chain with the method "cost": the rule then becomes
the tables of the blocks of the net in a model that has its neurons before the training
(`relayed.tables`). `experiments/guess_inside` has these runs.
"""

import multiprocessing

import numpy as np

from bdh_sudoku.backtracking import answers, learned, relayed

# The numbers of `learned_rule`: those of `answers.CHOICE`, and
# - `turns`: the number of the turns,
# - `sends`: the number of the numbers that a candidate sends (0: a net that reads only),
# - `marks`: the number of the marks of the net before the fit,
# - `steps`: the number of the steps of the gradient descent of a turn,
# - `batch`: the number of the states of a step,
# - `scale`: the largest weight of a sent number as a whole number,
# - `top`: the largest weight of a mark as a whole number,
# - `fine`: the largest whole number that stands for a cost of 1,
# - `classes`: the most classes of the rule,
# - `bins`: the number of the costs that `levels_of` tells apart, about.
NUMBERS = answers.CHOICE | {"turns": 3, "sends": 16, "marks": 48, "steps": 12000, "batch": 1024}
NUMBERS |= {"scale": 2**10, "top": 2**22, "fine": 2**36, "classes": 16, "bins": 512}

# The rate of the gradient descent at its first step. It falls to 0 with a cosine.
RATE = 3e-3

# The forms of the loss of a fit (`targets_of`).
LOSSES = ("state", "group")


# ---- The searches ------------------------------------------------------------------------------


def rule_search(state, tables, side, rule, limit, first=None, seen=None, events=None):
    """Run a plain search with a rule of `relayed.py` from a state. Return the number of its
    guesses, the number of the guesses that it took back, and if it ended with one candidate
    in each cell.

    The search is that of `patterns.rule_search`, but for its guess: that of
    `relayed.Rule.choose`. With `first`, the first guess is this candidate. `seen` is a list
    that gets a copy of each state in which the search makes a guess. `events` is a list
    that gets each guess and each guess taken back, in their order, as ("guess" or "back",
    cell, digit). The search ends after `limit` guesses too.
    """
    flat = np.array(state, dtype=bool)
    stack, guesses, backs = [], 0, 0
    fine = answers.settle(flat, tables)
    while True:
        if not fine:
            if not stack:
                return guesses, backs, False
            flat, guess = stack.pop()
            flat[guess] = False
            backs += 1
            if events is not None:
                events.append(("back", *divmod(guess, side)))
        else:
            full = int(flat.sum()) == side * side
            if full or guesses >= limit:
                return guesses, backs, full
            if seen is not None:
                seen.append(flat.copy())
            guess = first
            if guesses or first is None:
                guess = rule.choose(flat)
            guesses += 1
            if events is not None:
                events.append(("guess", *divmod(guess, side)))
            stack.append((flat.copy(), guess))
            cell = guess // side
            flat[cell * side : (cell + 1) * side] = False
            flat[guess] = True
        fine = answers.settle(flat, tables)


def groups_of(graph, flat):
    """Return the open candidates of one state, and the number of the group of each: two
    candidates are in one group if they read the same (`relayed.Graph.reads`). The groups
    are in the order of their first candidates."""
    counts = graph.counts(flat)
    can = np.flatnonzero(graph.open(flat, counts))
    code = graph.reads(counts)[can].astype(np.int32)
    names = {}
    group = [names.setdefault(row.tobytes(), len(names)) for row in code]
    return can, np.array(group, dtype=np.int64)


_RUN = {}


def _begin(found, order, limit, lists, kind=None):
    """Give a process the tables of its searches, and the rule if it has one."""
    side = order * order
    graph = relayed.Graph(found, side**3, kind)
    rule = None
    if lists is not None:
        rule = relayed.Rule(graph, relayed.Score.of(graph.kinds, graph.steps, lists))
    tables = answers.search_tables(found, order)
    _RUN.update(tables=tables, graph=graph, side=side, limit=limit, rule=rule)


def _searched(state, rng, first=None, seen=None):
    """Run a search from a state: with the rule of the process, or with random guesses if
    it has none. Return the number of its guesses and of those taken back, and if it ended
    with a full grid."""
    tables, side, limit, rule = (_RUN[name] for name in ("tables", "side", "limit", "rule"))
    if rule is None:
        guesses = answers.random_search(state, tables, side, rng, limit, first=first, seen=seen)
        return guesses, None, None
    return rule_search(state, tables, side, rule, limit, first=first, seen=seen)


def _states(job):
    """Run a search for a puzzle. Return the number of its guesses, and each state in which
    it makes a guess."""
    clues, seeds = job
    seen = []
    state = answers.clue_state(clues, _RUN["side"])
    guesses = _searched(state, np.random.default_rng(seeds), seen=seen)[0]
    return guesses, seen


def _costs(job):
    """Return the costs of first guesses in a state: the tried candidates, `tried` of each
    group at most and chosen at random, and the cost of each."""
    state, tried, seeds = job
    rng = np.random.default_rng(seeds)
    can, group = groups_of(_RUN["graph"], state)
    chosen = []
    for one in range(int(group.max()) + 1 if len(group) else 0):
        chosen += rng.permutation(can[group == one])[:tried].tolist()
    costs = [_searched(state, rng, first=one)[0] for one in chosen]
    return np.array(chosen, dtype=np.int64), np.array(costs, dtype=np.int64)


def _search(clues):
    """Run a search with the rule of the process for a puzzle (`rule_search`)."""
    return _searched(answers.clue_state(clues, _RUN["side"]), None)


def _mapped(function, jobs, start, workers):
    """Return the results of a function for each job, in the order of the jobs. With more
    than one worker, processes run the jobs: the results are the same. This process begins
    too: a rule that is no rule is an error here, and not in each process of a pool."""
    _begin(*start)
    if workers <= 1:
        return [function(job) for job in jobs]
    context = multiprocessing.get_context("forkserver")
    with context.Pool(workers, _begin, start) as pool:
        return pool.map(function, jobs, chunksize=4)


def searches(puzzles, found, order, score, limit=answers.CHOICE["limit"], workers=1, kind=None):
    """Run a plain search with a score of `relayed.py` for each puzzle, and return facts:
    the number of the `puzzles`, of the `guesses`, of the guesses taken back (`backs`), of
    the searches that ended with one candidate in each cell (`solved`), and of those that
    ended at the limit of the guesses (`capped`). `kind` gives the kinds of the causes of a
    score with kinds that are chosen by hand (`relayed.Graph`)."""
    start = (found, order, limit, score.lists(), kind)
    results = _mapped(_search, list(np.asarray(puzzles)), start, workers)
    facts = {"puzzles": len(results), "guesses": sum(one[0] for one in results)}
    facts |= {"backs": sum(one[1] for one in results)}
    facts |= {"solved": sum(bool(one[2]) for one in results)}
    return facts | {"capped": sum(one[0] >= limit for one in results)}


def states_of(puzzles, start, seeds, workers=1):
    """Run a search for each puzzle, and return facts and each state in which a search makes
    a guess.

    `start` has the causes, the side of a box, the limit of the guesses of a search, and the
    lists of the score of the rule of the guesses (`relayed.Score.lists`), or None for random
    guesses: a puzzle then has the random numbers of `seeds` and of its place. A fifth part
    can give the kinds of the causes by hand (`relayed.Graph`). The facts: the
    `puzzles`, the `guesses` of their searches, and the searches that ended at the limit
    (`capped_puzzles`)."""
    jobs = [(clues, [*seeds, place]) for place, clues in enumerate(np.asarray(puzzles))]
    results = _mapped(_states, jobs, start, workers)
    fact = {"puzzles": len(jobs), "guesses": sum(guesses for guesses, _ in results)}
    fact |= {"capped_puzzles": sum(guesses >= start[2] for guesses, _ in results)}
    return fact, [state for _, states in results for state in states]


def costs_of(kept, start, seeds, numbers, workers=1):
    """Return `states` of the kept states at most, chosen at random with `seeds`, and the
    costs of first guesses in them: for each state the tried candidates and the cost of
    each (`tried` candidates of a group at most, chosen at random). The later guesses of a
    search are those of the rule of `start` (`states_of`), or random ones."""
    drawn = np.random.default_rng([*seeds, 0]).permutation(len(kept))[: numbers["states"]]
    states = [kept[number] for number in drawn.tolist()]
    jobs = [(state, numbers["tried"], [*seeds, 1, place]) for place, state in enumerate(states)]
    return np.array(states, dtype=bool), _mapped(_costs, jobs, start, workers)


# ---- The fit -----------------------------------------------------------------------------------


def tables_of(costs):
    """Return the costs of `costs_of` as two tables (states, most tried): the tried
    candidates, with -1 where a state has fewer, and their costs."""
    most = max((len(tried) for tried, _ in costs), default=0)
    cand = np.full((len(costs), most), -1, dtype=np.int64)
    cost = np.ones((len(costs), most), dtype=np.int64)
    for row, (tried, mine) in enumerate(costs):
        cand[row, : len(tried)] = tried
        cost[row, : len(tried)] = mine
    return cand, cost


def targets_of(graph, states, cand, cost, loss):
    """Return the target of each tried candidate and its share in the loss of its state
    (`loss_of`), as two tables (states, most tried), for a form of the loss. `cand` and
    `cost` are the tables of `tables_of`. A cost below 1 counts as 1.

    - "state": the target is the logarithm of the cost, and the share is 1 by the number of
      the tried candidates of the state. Each state counts the same, and each tried
      candidate of a state. The table of the shares is then None: `loss_of` and `fit` have
      these shares without a table.
    - "group": the tried candidates of a state are in their groups (`groups_of`). The share
      is 1 by the number of the tried candidates of the group: each group counts the same,
      and a state counts by the number of its groups. The target is the logarithm of the
      cost plus a number of the group, with which the mean of the targets of the group is
      the logarithm of the mean of its costs. A net that reads only gives each candidate
      of a group the same cost. Its loss is then that of the targets of
      `learned.targets_of` with the groups in the place of the patterns, plus a number
      that does not depend on the net: the spread of the targets inside each group. Inside
      a group, the differences of the targets are those of the logarithms of the costs: a
      net that hears can fit them.

    The cost of a single search has a long tail, and the mean of the logarithms of some
    costs is below the logarithm of their mean by more if they spread more. A search pays
    the mean. The form "state" also counts a state with many groups as one with few.
    """
    if loss not in LOSSES:
        raise ValueError("The loss of a fit is `state` or `group`.")
    there = cand >= 0
    target = np.where(there, np.log(np.maximum(cost, 1)), 0.0)
    if loss == "state":
        return target, None
    share = np.zeros(cand.shape)
    for row, flat in enumerate(states):
        tried = cand[row][there[row]]
        can, group = groups_of(graph, flat)
        number = np.zeros(graph.size, dtype=np.int64)
        number[can] = group
        mine = number[tried]
        costs = np.maximum(cost[row][there[row]], 1).astype(np.float64)
        sizes = np.bincount(mine)
        mean = np.bincount(mine, weights=costs)[mine] / sizes[mine]
        logs = np.bincount(mine, weights=np.log(costs))[mine] / sizes[mine]
        target[row, there[row]] = np.log(costs) + np.log(mean) - logs
        share[row, there[row]] = 1 / sizes[mine]
    return target, share


def loss_of(scores, cand, target, share):
    """Return the loss of the scores of the tried candidates (states, most tried), as the
    mean over the states that have a tried candidate. The loss of a state is the sum, over
    its tried candidates, of the share times the square of score less target, after this
    difference has lost its mean in the state: the mean with the shares. `target` and
    `share` are the tables of `targets_of`. With no table of the shares, each tried
    candidate of a state has the same share, 1 by their number."""
    there = cand >= 0
    if share is None:
        share = there / np.maximum(there.sum(axis=1, keepdims=True), 1)
    share = np.where(there, share, 0.0)
    total = np.where(there.any(axis=1), share.sum(axis=1), 1.0)[:, None]
    gap = np.where(there, scores - target, 0.0)
    gap = np.where(there, gap - (share * gap).sum(axis=1, keepdims=True) / total, 0.0)
    rows = there.any(axis=1)
    return float((share * gap**2).sum(axis=1)[rows].mean()) if rows.any() else 0.0


def _net(graph, sends, marks, seed, device):
    """Return the net of a fit as a module of torch: the rule of `relayed.py` with floats.
    It reads the graph as tables of numbers: the candidates of each cause, and the causes of
    each kind of each candidate. A place with nothing has the number of a line of zeros.
    The net gives a number for each candidate. Only that of an open candidate is a cost of
    the rule: a fit reads the costs of tried candidates, and each of them is open."""
    import torch
    from torch import nn

    def padded(table):
        """Return a table (states, n, ...) with one more line n of zeros."""
        return torch.cat([table, torch.zeros_like(table[:, :1])], dim=1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("members", torch.from_numpy(graph._causes))
            for kind, table in enumerate(graph._mine):
                self.register_buffer(f"mine{kind}", torch.from_numpy(table))
            self.register_buffer("least", torch.arange(1, graph.most, dtype=torch.float32))
            reads = graph.kinds * graph.steps
            self.send = nn.Linear(reads, sends) if sends else None
            self.mark = nn.Linear(reads + graph.kinds * sends, marks)
            self.out = nn.Linear(marks, 1, bias=False)

        def by_kind(self, table):
            """Sum a table of the causes (states, causes, n) over the causes of each kind
            of each candidate: (states, candidates, kinds * n)."""
            table = padded(table)
            mine = [getattr(self, f"mine{kind}") for kind in range(graph.kinds)]
            return torch.cat([table[:, one].sum(dim=2) for one in mine], dim=-1)

        def forward(self, alive):
            """Return the cost of each candidate of states (states, candidates). What a
            candidate hears is divided by the number of the candidates of the largest
            cause: the numbers of the fit are then of one size."""
            counts = padded(alive)[:, self.members].sum(dim=2)
            code = self.by_kind(torch.relu(counts[..., None] - self.least))
            if self.send is not None:
                # A candidate is open if it is alive and none of its causes has fewer than
                # 2 candidates.
                few = self.by_kind((counts < 2).float()[..., None]).sum(dim=-1)
                can = (alive > 0) & (few == 0)
                sent = padded(torch.relu(self.send(code)) * can[..., None])
                relay = sent[:, self.members].sum(dim=2) / graph.most
                code = torch.cat([code, self.by_kind(relay)], dim=-1)
            return self.out(torch.relu(self.mark(code))).squeeze(-1)

    torch.manual_seed(int(np.random.default_rng(seed).integers(2**31)))
    return Net().to(device)


def fit(graph, states, cand, target, share, numbers, seed, device=None):
    """Fit a net to the costs of first guesses with gradient descent, and return its weights
    as tables of floats: `send` (sends, reads), `send_bias`, `marks` (marks, reads + kinds *
    sends), `bias` and `out`.

    `states` (states, candidates) has the states, `cand` the tried candidates (`tables_of`),
    and `target` and `share` the tables of `targets_of`. The weights start as random numbers
    of `seed`. Each step draws `batch` states at random and moves each weight against the
    slope of their loss (the loss of `loss_of`), with the rule of Adam. The rate falls from
    `RATE` to 0 with a cosine. A weight of what a candidate hears is for the sum of what its
    causes relay, as in `relayed.py`. With no table of the shares, the loss of a state is
    the mean of the squares, as a sum that is divided by the number of the tried candidates:
    the same loss as with the shares as a table, and other rounding.

    The fit runs on the processor, or on `device`: "cuda" is the graphics card. Two fits
    with the same seed on two machines do not give the same numbers exactly.
    """
    import torch

    device = "cpu" if device is None else device
    sends, marks = numbers["sends"], numbers["marks"]
    model = _net(graph, sends, marks, seed, device)
    rows = np.flatnonzero((cand >= 0).any(axis=1))
    alive = torch.from_numpy(np.asarray(states)[rows]).to(device)
    tried = torch.from_numpy(cand[rows]).to(device)
    logs = torch.from_numpy(target[rows].astype(np.float32)).to(device)
    part = None
    if share is not None:
        part = torch.from_numpy(share[rows].astype(np.float32)).to(device)
    there = tried >= 0
    count = there.sum(1, keepdim=True)
    steps = numbers["steps"]
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    rng = np.random.default_rng(seed)
    for _ in range(steps if len(rows) else 0):
        drawn = torch.from_numpy(rng.integers(len(rows), size=numbers["batch"])).to(device)
        scores = model(alive[drawn].float()).gather(1, tried[drawn].clamp(min=0))
        mine = there[drawn]
        gap = (scores - logs[drawn]) * mine
        if part is None:
            gap = (gap - gap.sum(1, keepdim=True) / count[drawn]) * mine
            loss = ((gap**2).sum(1) / count[drawn].squeeze(1)).mean()
        else:
            mass = part[drawn]
            mean = (mass * gap).sum(1, keepdim=True) / mass.sum(1, keepdim=True)
            loss = (mass * ((gap - mean) * mine) ** 2).sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        plan.step()
    return _tables_of(graph, model)


def _tables_of(graph, model):
    """Return the weights of a net of `_net` as the tables of `fit`. The net divides what a
    candidate hears by the number of the candidates of the largest cause: the tables have
    this in their weights."""
    weights = {
        name: one.detach().cpu().numpy().astype(np.float64)
        for name, one in model.state_dict().items()
    }
    reads = graph.kinds * graph.steps
    result = {"send": np.zeros((0, reads)), "send_bias": np.zeros(0)}
    if "send.weight" in weights:
        result = {"send": weights["send.weight"], "send_bias": weights["send.bias"]}
    marks = weights["mark.weight"].copy()
    marks[:, reads:] /= graph.most
    return result | {"marks": marks, "bias": weights["mark.bias"], "out": weights["out.weight"][0]}


def float_costs(graph, weights, flat):
    """Return the cost that the net of a fit gives each candidate of one state, as floats,
    and which candidates are open. `weights` has the tables of `fit`."""
    flat = np.asarray(flat, dtype=bool)
    counts = graph.counts(flat)
    can = graph.open(flat, counts)
    code = graph.reads(counts)
    if len(weights["send_bias"]):
        sent = np.maximum(code @ weights["send"].T + weights["send_bias"], 0) * can[:, None]
        code = np.concatenate([code, graph.by_kind(graph.relays(sent))], axis=1)
    marks = np.maximum(code @ weights["marks"].T + weights["bias"], 0)
    return np.where(can, marks @ weights["out"], 0.0), can


# ---- The whole numbers and the levels ----------------------------------------------------------


def _rounded(numbers):
    """Return numbers rounded to 64-bit whole numbers. A number that is no number, or that
    a score cannot have, is an error."""
    numbers = np.rint(np.asarray(numbers, dtype=float))
    if not np.isfinite(numbers).all() or (np.abs(numbers) > relayed.LARGEST).any():
        raise ValueError("A weight of the net is too large for a whole number of a score.")
    return numbers.astype(np.int64)


def whole(graph, weights, scale, top, fine):
    """Return the weights of a net as a score with whole numbers and no level, and the whole
    number that stands for a cost of 1.

    Each sent number is multiplied by a number of its own, so that its largest weight is
    `scale`, and its weights and its bias are rounded. A mark then gets the weights of what
    it hears divided by this number. Each mark is multiplied by a number of its own, so
    that its largest weight is `top`, and rounded. A mark needs a gate that is above each of
    its sums, and a weight of an edge has 32 bits: a mark with a gate that is too large is
    multiplied by a smaller number. The weights of the cost are multiplied by the largest
    power of 2 that is not above `fine` and that keeps each sum of the rule below 2**52
    (`relayed.Rule`), and rounded. The sums are those of a rule with a level as large as a
    cost can be: each level that `levels_of` gives then fits too.

    A mark whose weights are all 0 is left out: it is the same for each open candidate. So
    is a mark whose weight in the cost is rounded to 0. A sent number whose weights are all
    0 is its bias for each open candidate. With a bias above 0 it stays, and the bias
    becomes `scale`: what a cause relays of it is the number of its open candidates. With
    another bias it is 0 and is left out.

    A cost of the score is about the returned number times a cost of the net, and not
    exactly: the weights are rounded. A weight that is no number is a `ValueError`.
    """
    for name in ("send", "send_bias", "marks", "bias", "out"):
        if not np.isfinite(np.asarray(weights[name], dtype=float)).all():
            raise ValueError("A weight of the net is no number.")
    if fine < 1:
        raise ValueError("The largest whole number for a cost of 1 is 1 or more.")
    reads = graph.kinds * graph.steps
    slots, most = [int(one) for one in graph.slots], graph.most
    sizes = np.abs(weights["send"]).max(axis=1) if len(weights["send_bias"]) else np.zeros(0)
    same = (sizes <= 1e-12) & (np.asarray(weights["send_bias"]) > 1e-12)
    keep = (sizes > 1e-12) | same
    first = scale / np.where(same, weights["send_bias"], sizes)[keep]
    send = _rounded(weights["send"][keep] * first[:, None])
    send_bias = _rounded(weights["send_bias"][keep] * first)
    table = weights["marks"][:, :reads]
    heard = weights["marks"][:, reads:].reshape(len(table), graph.kinds, -1)[:, :, keep] / first
    table = np.concatenate([table, heard.reshape(len(table), -1)], axis=1)
    alive = np.abs(table).max(axis=1) > 1e-300
    table, bias, out = table[alive], weights["bias"][alive], weights["out"][alive]
    # A mark is multiplied by the largest number that keeps its weights at `top` at most,
    # and its gate with its largest weight in the 32 bits of an edge (`relayed.Rule`).
    pairs = zip(send.tolist(), send_bias.tolist(), strict=True)
    sent_high = [relayed._most(row, slots, most)[0] + max(one, 0) for row, one in pairs]
    heard = relayed.heard_high(sent_high, slots, most)
    marks = np.zeros(table.shape, dtype=np.int64)
    second = top / np.abs(table).max(axis=1)
    for number, row in enumerate(table):
        while True:
            mine = _rounded(row * second[number])
            one = int(_rounded(bias[number] * second[number]))
            high = relayed.mark_most(mine.tolist(), one, reads, slots, most, heard)[0]
            if high + 1 + int(np.abs(mine).max()) <= relayed.EDGE:
                break
            second[number] *= 0.9
        marks[number] = mine
    bias = _rounded(bias * second)
    none = np.zeros(0, dtype=np.int64)
    unit = 1 << (int(fine).bit_length() - 1)
    while True:
        try:
            cost = _rounded(out / second * unit)
            used = cost != 0
            tables = (send, send_bias, marks[used], bias[used], cost[used], none)
            score = relayed.Score(graph.kinds, graph.steps, *tables)
            # A level is a cost of a candidate: none is above the last bound in size.
            most_cost = int(relayed.Rule(graph, score).bounds[-1])
            relayed.Rule(graph, _with_levels(score, [most_cost]))
        except ValueError:
            if unit <= 1:
                raise
            unit //= 2
            continue
        return score, unit


def levels_of(costs, classes, bins):
    """Return the levels of the rule with `classes` classes at most that loses least against
    a rule with many classes, and what it loses for a state.

    `costs` has for each state the costs of its open candidates, as whole numbers. The costs
    of all states are put into about `bins` bins with as many costs each, and half of the
    bins are for the smallest cost of each state: the best candidates need the finest cut.
    A bin counts as its largest cost. `learned.levels_of` then gives the levels for these
    bins, with the states as its states and the bins as its patterns: what a rule loses in a
    state is the mean of the costs of the bins of the state in the class of its cheapest
    one, less this cheapest cost. A level is the largest cost of its class.
    """
    costs = [np.asarray(one, dtype=np.int64) for one in costs if len(one)]
    if not costs:
        return np.zeros(0, dtype=np.int64), 0.0
    every = np.sort(np.concatenate(costs))
    best = np.sort(np.array([one.min() for one in costs]))
    half = max(bins // 2, 1)
    edges = [every[-1:]]
    for table in (every, best):
        edges.append(table[np.linspace(0, len(table) - 1, half).astype(np.int64)])
    edges = np.unique(np.concatenate(edges))
    targets = np.full((len(costs), len(edges)), np.nan)
    for row, one in enumerate(costs):
        targets[row, np.unique(np.searchsorted(edges, one, side="left"))] = 0.0
    return learned.levels_of(targets, edges, classes)


# ---- The turns ---------------------------------------------------------------------------------

WHOLE = ("turns", "marks", "steps", "batch", "scale", "top", "fine", "classes", "bins")
WHOLE += ("states", "tried", "puzzles", "limit", "least")


def learned_rule(
    quiz, grids, found, order, seed, workers=1, device=None, kind=None, loss="state", **numbers
):
    """Learn a score that reads the graph of the causes, in turns, and return the rule of
    the last turn (`relayed.Rule`) and facts. Return None for the rule if a turn says
    nothing.

    A turn (`turns` of them):

    1. A search runs for each of `puzzles` puzzles of `quiz` at most, chosen at random: the
       same puzzles in each turn. In the first turn its guesses are random. In a later turn
       they are those of the rule of the turn before (`rule_search`). Each state in which a
       search makes a guess is kept.
    2. If the first turn keeps fewer than `least` states, the puzzles need too few guesses.
       The turns then run for puzzles with few clues, made from the answers `grids`
       (`answers.few_clues`).
    3. For each of `states` kept states at most, chosen at random, `tried` candidates of
       each group at most are the first guess of a search, chosen at random (`groups_of`).
       The later guesses of the search are as in step 1.
    4. Gradient descent fits a net with `sends` numbers to send and `marks` marks to the
       costs (`fit`, with `steps` and `batch`), with the form `loss` of the loss
       (`targets_of`). The weights become whole numbers (`whole`, with `scale`, `top` and
       `fine`), and the levels cut the cost into `classes` classes at most (`levels_of`,
       with `bins`).

    A turn says nothing with fewer than `least` kept states. The training reads the puzzles
    and the causes `found`: the causes are the rules of its searches, and their graph is the
    layout of the net. In step 2 it reads the answers in the place of the puzzles. Its
    searches are plain searches that are written by hand. It reads no teacher. `numbers`
    replaces numbers of `NUMBERS`. Each puzzle and each state has random numbers of its
    own: the searches do not depend on `workers`, the number of the processes. The puzzles
    of a seed, and the searches of these puzzles in its first turn, are those of
    `learned.learned_score` with the same seed. The fit runs on `device` (`fit`). With
    `kind`, the kinds of the causes are these numbers, chosen by hand, and not those that
    the graph gives (`relayed.Graph`): a control.

    The facts: `few_clues`, `kinds` (the number of the causes of each kind), and `turns`,
    which has for each turn `puzzles`, `guesses` and `capped_puzzles` (the searches of step
    1, their guesses, and those that ended at the limit), `kept` and `states`,
    `first_guesses` and `capped` (the searches of step 3, and those that ended at the
    limit), `loss` (of a net that gives each candidate the same cost, of the fit, and of
    the whole numbers), `unit` (the whole number that stands for a cost of 1), `sends` and
    `marks` (those of the score), `classes` (the number of the classes that a candidate of
    the states has), `lost` (what the classes lose for a state, as a logarithm of a cost:
    the number of `levels_of`, for the bins of the costs and not for each cost)
    and `score` (the lists of `relayed.Score.lists`). With puzzles of few clues, the first
    turn also has `guesses_before` and `capped_before`: the guesses of the searches of the
    puzzles themselves, and those of them that ended at the limit.
    """
    unknown = set(numbers) - set(NUMBERS)
    if unknown:
        raise ValueError(f"The training of a rule has no number `{sorted(unknown)[0]}`.")
    numbers = NUMBERS | numbers
    for name in WHOLE:
        if numbers[name] != int(numbers[name]) or numbers[name] < 1:
            raise ValueError(f"The number `{name}` of a training is a whole number above 0.")
    if numbers["sends"] != int(numbers["sends"]) or numbers["sends"] < 0:
        raise ValueError("The number `sends` of a training is a whole number, 0 or more.")
    if loss not in LOSSES:
        raise ValueError("The loss of a training is `state` or `group`.")
    side = order * order
    graph = relayed.Graph(found, side**3, kind)
    limit = numbers["limit"]
    rng = np.random.default_rng([seed, 41])
    chosen = rng.permutation(len(quiz))[: numbers["puzzles"]]
    puzzles = np.asarray(quiz)[chosen]
    facts = {"few_clues": False, "kinds": np.bincount(graph.kind).tolist(), "turns": []}
    rule = None
    for turn in range(numbers["turns"]):
        start = (found, order, limit, None if rule is None else rule.score.lists(), kind)
        fact, kept = states_of(puzzles, start, [seed, 41, turn, 1], workers)
        if turn == 0 and len(kept) < numbers["least"]:
            before = {"guesses_before": fact["guesses"]}
            before |= {"capped_before": fact["capped_puzzles"]}
            puzzles = answers.few_clues(np.asarray(grids)[chosen], rng, *numbers["clues"])
            facts["few_clues"] = True
            fact, kept = states_of(puzzles, start, [seed, 41, turn, 2], workers)
            fact |= before
        fact = {"turn": turn} | fact | {"kept": len(kept)}
        if len(kept) < numbers["least"]:
            facts["turns"].append(fact | {"score": None})
            return None, facts
        states, costs = costs_of(kept, start, [seed, 41, turn, 3], numbers, workers)
        cand, cost = tables_of(costs)
        fact |= {"states": len(states), "first_guesses": int((cand >= 0).sum())}
        fact |= {"capped": int(((cost >= limit) & (cand >= 0)).sum())}
        target, share = targets_of(graph, states, cand, cost, loss)
        seeds = [seed, 41, turn, 4]
        weights = fit(graph, states, cand, target, share, numbers, seeds, device)
        score, unit = whole(graph, weights, numbers["scale"], numbers["top"], numbers["fine"])
        plain = relayed.Rule(graph, score)
        rows = np.arange(len(states))[:, None]
        tried = np.maximum(cand, 0)
        fitted = np.stack([float_costs(graph, weights, state)[0] for state in states])
        mine = [plain.costs(state) for state in states]
        ours = np.stack([one for one, _ in mine])
        open_costs = [one[can] for one, can in mine]
        levels, lost = levels_of(open_costs, numbers["classes"], numbers["bins"])
        score = _with_levels(score, levels)
        rule = relayed.Rule(graph, score)
        losses = {"none": loss_of(np.zeros(cand.shape), cand, target, share)}
        losses |= {"fit": loss_of(fitted[rows, tried], cand, target, share)}
        losses |= {"whole": loss_of(ours[rows, tried] / unit, cand, target, share)}
        fact |= {"loss": {name: round(loss, 5) for name, loss in losses.items()}}
        fact |= {"unit": unit, "sends": len(score.send_bias), "marks": len(score.bias)}
        classes = [np.searchsorted(levels, one, side="left") for one in open_costs]
        fact["classes"] = len(set(np.concatenate(classes).tolist())) if classes else 0
        fact["lost"] = round(lost / unit, 5)
        facts["turns"].append(fact | {"score": score.lists()})
    return rule, facts


def _with_levels(score, levels):
    """Return a score with these levels."""
    lists = score.lists() | {"levels": np.asarray(levels, dtype=np.int64).tolist()}
    return relayed.Score.of(score.kinds, score.steps, lists)
