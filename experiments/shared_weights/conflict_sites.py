"""A try of the chain `conflict` of Sudoku in which a site is a cause of a conflict. Count the
trainings that solve the chain, as `rate.py` does.

    python conflict_sites.py
    python conflict_sites.py size=full seeds=0,1,2 trainings=2
    python conflict_sites.py size=full below=False

A **cause** of a conflict is a cell with no candidate, or a unit (a row, a column or a box)
with no place for a digit. Here each cause is a site, and each site has the same weights:

- A cell is a site of `empty_cell`. A neuron of the cell reads the candidates of the cell
  only. Its weight for a digit is the same in each cell.
- A unit with a digit is a site of `no_place`. A neuron of it reads the candidates of this
  digit in the cells of the unit only. Its weight for the first cell of the unit is the same
  in each unit and for each digit, and so on for the other cells. The cells of a unit are in
  the order of their numbers.
- The weight of `sound` for an inner neuron is the same in each site.

When this try ran, the module had no such sites: a candidate is in 4 sites here (its cell,
and its row, its column and its box with its digit), and a neuron of `inner.Sites` was in
one. So the script puts a function of its own in the place of `inner._ties`, which makes the
classes of the weights. The sites do not come from the examples: the script knows the rows,
the columns and the boxes. The module has the chain now, with sites that it finds itself
(`inner._cause_sites`, `rate.py chain=conflict`): this script is the try before it, and it
runs the chain with no settings of the method (`bare=1` of `rate.py`).

With `below` (True if not given), a weight of an inner neuron for a candidate stays at 0 or
below: a candidate can only turn the neuron off. The script sets this limit after each step
of the optimizer. New random weights can be above 0 until the next step: those of the start,
and those of `again`, which a count of the wrong examples can see before that step.
`causes=False` keeps the sites of the try of the module (the digits, and `empty_cell` with
no sites): a run with `below` alone.

The other arguments are those of `rate.py`, which runs the trainings. The script sets the
chain and the options of the try before them: `chain=conflict`, a cost of 0.0001, 30,000
steps, a rate of 0.003, `again` 1000 and `inhibit`. The cost counts a class one time: with
`per_weight=True`, a weight that 243 sites share costs 243 times as much.
"""

import sys

import numpy as np
import torch

import rate
from bdh_sudoku.backtracking import inner
from conflict_look import units_of

# The arguments of `rate.py` for the try. An argument of the command comes after them.
TRY = (
    "chain=conflict",
    "bare=1",
    "chain.sites=digits",
    "chain.plain=empty_cell",
    "chain.cost=1e-4",
    "chain.steps=30000",
    "rate=0.003",
    "again=1000",
    "inhibit=True",
)


def cause_ties(order, real):
    """Return a function for the place of `inner._ties` (`real`): the classes of the weights
    of the chain `conflict` of a Sudoku of this order, with a cause as a site.

    The lines of the tables are those of the layout of the try. The line `i` of `empty_cell`
    is a neuron of the cell `i % cells`, and its kind is `i // cells`. The line `i` of
    `no_place` is a neuron of the digit `i % side`, of the unit `(i // side) % units`, and
    its kind is `i // side // units`. The candidate of the digit `d` of the cell `c` is the
    column `c * side + d`, and the last column is the threshold."""
    side, cells = order**2, order**4
    units = units_of(order)

    def ties_of(layout, sites, device):
        shapes = {name: tie.shape for name, tie in real(layout, sites, device)[0].items()}
        ties, apart, same = {}, {}, {}
        # A cell: a class for each kind and digit, and one for the threshold of each kind.
        shape = shapes["empty_cell"]
        line = np.arange(shape[0])
        cell, kind = line % cells, line // cells
        kinds = shape[0] // cells
        ids = np.full(shape, -1, dtype=np.int64)
        for digit in range(side):
            ids[line, cell * side + digit] = kind * side + digit
        ids[line, -1] = kinds * side + kind
        ties["empty_cell"] = inner._Tie(ids, kinds * (side + 1), device)
        apart["empty_cell"] = torch.as_tensor(cell, dtype=torch.float32, device=device)
        same["empty_cell"] = torch.as_tensor(kind, device=device)
        first = kinds
        # A unit with a digit: a class for each kind and each place of a cell in the unit.
        shape = shapes["no_place"]
        line = np.arange(shape[0])
        digit, unit, kind = line % side, (line // side) % len(units), line // side // len(units)
        kinds = shape[0] // side // len(units)
        ids = np.full(shape, -1, dtype=np.int64)
        members = np.array(units)[unit]
        for place in range(side):
            ids[line, members[:, place] * side + digit] = kind * side + place
        ids[line, -1] = kinds * side + kind
        ties["no_place"] = inner._Tie(ids, kinds * (side + 1), device)
        site = unit * side + digit
        apart["no_place"] = torch.as_tensor(site, dtype=torch.float32, device=device)
        same["no_place"] = torch.as_tensor(kind, device=device)
        # `sound`: a class for each kind of inner neuron, and one for its threshold.
        ids = np.concatenate([same["empty_cell"].cpu().numpy(), first + kind, [first + kinds]])
        if shapes["sound"] != (1, len(ids)):
            raise ValueError("The table of `sound` has another form than this script knows.")
        ties["sound"] = inner._Tie(ids[None, :], first + kinds + 1, device)
        print(f"classes of weights: { {name: tie.classes for name, tie in ties.items()} }")
        return ties, apart, same

    return ties_of


def main():
    own = dict(item.split("=") for item in sys.argv[1:])
    causes = own.get("causes", "True") == "True"
    below = own.get("below", "True") == "True"
    order = 3 if own.get("size", "small") == "full" else inner.SMALL_SIZES.order
    given = [item for item in sys.argv[1:] if item.split("=")[0] not in ("causes", "below")]
    sys.argv[1:] = [*TRY, *given]
    if causes:
        inner._ties = cause_ties(order, inner._ties)
    if below:
        adam = torch.optim.Adam

        class Below(adam):
            """The optimizer of the training, with a limit after each step. A table with more
            than one line is the table of an inner block in this chain."""

            def step(self, *given, **named):
                result = super().step(*given, **named)
                with torch.no_grad():
                    for group in self.param_groups:
                        for table in group["params"]:
                            if table.shape[0] > 1:
                                table[:, :-1].clamp_(max=0.0)
                return result

        torch.optim.Adam = Below
    print(f"a cause as a site: {causes}, weights for the candidates of 0 or below: {below}")
    rate.main()


if __name__ == "__main__":
    main()
