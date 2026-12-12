# Tries: gradient descent with shared weights

These scripts are the first tries of one idea. They are not part of the package, and no test
runs them. `src/bdh_sudoku/backtracking/inner.py` has the methods that the model uses. The
idea is now one of them: the method "shared" (see
[The method in the module](#the-method-in-the-module)).

## The idea

A chain is a set of blocks of rule neurons that learn together: only its last block has
targets (see `inner.py`). Plain gradient descent does not solve the chain `guess` of Sudoku,
and it does not solve the chain `moves` of the maze at 16 by 16.

Here the weights are shared. A group is a set of neurons that does the same work at another
place: a cell of the Sudoku, or a cell of the maze. Each group has the same weights. Then
gradient descent has few numbers to learn, and each number gets a signal from each group.

- `guess`: the groups come from the examples (the steps 1 to 3 of `inner.derive`). A weight
  between two groups depends on the offset of the two groups in the order of the groups.
- `moves`: the grid is given by hand. A weight depends on the offset of the two cells: a
  convolution.

## Results

"Search" is the training with fractions: an example is wrong if a neuron is more than 0.3
away from its target. "Whole numbers" is the result after the rounding: an example is wrong if
a neuron is not equal to its target. Each line has 4 seeds, the small maze has 3.

| Chain | Size | Search | Whole numbers |
|---|---|---|---|
| `guess` | 16 cells | 4 seeds with at most 437 of 317,531 wrong | 2 seeds exact |
| `guess` | 81 cells | 2 seeds with 782 and 4,724 of 1,229,772 wrong | 1 seed exact |
| `moves` | 3 by 4 | 3 seeds with 0 wrong | 1 seed exact |
| `moves` | 16 by 16 | 4 seeds with 0 wrong | 2 seeds exact |

The lines come from `logs/run_grid9.log`, `logs/run_full3.log` and `logs/run_maze_full2.log`.
The runs of the small maze printed to the screen: they have no log. The other logs are older
tries. No result is in the model: the weights are not in the form of `trained.py`.

The runs of `guess` with 16 cells had first weights of the size 0.1 for the pick neurons. The
code now takes this size from the number of inputs of the neuron: 0.09 for 16 cells. So a new
run gives other numbers.

## The method in the module

`inner.py` has the idea as a method of a chain: "shared" (`inner.SHARED_CHAINS`, and
`inner.train`). `module_run.py` runs it. It differs from the tries above:

- The result must fit the model: the inner neurons in use must not be more than the places of
  the model. The tries above did not check this.
- The pick blocks of `guess` have no spare neurons.
- The unit of a neuron is its smallest clear output, divided by a whole number if its input
  weights then are whole numbers.
- A training with more than 10% wrong examples stops, and the next one starts with other
  random weights and the same examples: up to 8 trainings for a chain.
- Two runs with one seed give the same weights.

A seed here is a set of examples. A chain is solved if one of the trainings of the seed gives
whole numbers that are right in each example and that fit the places of the model. "Search"
is a training that stopped with fractions, and "stage" is one that stopped after the rounding
of a block. "No fit" is a training with whole numbers that are right in each example, and
with more inner neurons in use than the model has places. The weights with a limit are those
from the move neurons to the neurons with a target: they stay from 0 to 1.

| Chain | Size | Seed | Result | The trainings |
|---|---|---|---|---|
| `guess` | 16 cells | 0 | solved: 0 of 315,483 examples wrong | 1: right, and it fits |
| `guess` | 16 cells | 1 | not solved | 8: search 7, stage of the kinds 1 |
| `guess` | 16 cells | 2 | not solved | 8: search 2, stage of the kinds 6 |
| `guess` | 81 cells | 0 | not solved | 8: search 6, stage of the counters 1, no fit 1 |
| `moves` | 3 by 4 | 0 | not solved | 8: stage of `move` 6, `option` 1, weights with a limit 1 |

The solved chain also gives each of its 63,059 test examples. Its inner neurons in use are
as many as the places of the model: 32 counters, 16 and 16 kinds, 16 and 16 pick neurons.
The lines come from `logs/module_guess_small.log`, `logs/module_guess_full.log` and
`logs/module_maze_small.log`.

What the runs show:

- The method can solve `guess` of the small model, with weights in the form of the model.
- It is not reliable: 1 of 3 seeds. A training of `guess` stops in the search, or after the
  rounding of the kinds: the fractions of the kinds are then not near whole numbers that
  work.
- At 81 cells, the one seed is not solved. One of its 8 trainings gives whole numbers that
  are right in each example, and they do not fit the places of the model.
- Each of the 8 trainings of `moves` passes the search, and then a rounding gives wrong
  examples: for 6 of them, the rounding of the move neurons. Gradient descent with no shared
  weights solves this chain of the small model (the method "descent" of the module).

What is not known:

- No run has more than 8 trainings for a seed. `guess` at 81 cells and `moves` have one
  seed each.
- `moves` at 16 by 16 has no run to its end with the method of the module: one run was
  stopped after an hour.
- No weight of this method is in a model, and no comparison ran with one.

## Files

- `tied_lib.py`: the examples and the groups of `guess`, the shared weights, the training.
  `train4` is the last version. The older functions are the tries before it.
- `grid5.py`: runs `guess` for some seeds and settings.
- `maze_lib.py`, `maze1.py`: the same for `moves`.
- `try1.py` to `try4.py`, `diag1.py`: older tries.
- `module_run.py`: runs the method "shared" of the module.

## Run

In the dev container, from this folder, with `src` on the path:

```bash
PYTHONPATH=../../src python grid5.py 0,1,2,3 cost=1e-3,ramp=0.3,offset=1,show=1,train=4
```

```bash
PYTHONPATH=../../src python grid5.py full:0,1,2,3 cost=1e-3,ramp=0.3,offset=1,show=1,train=4
```

```bash
PYTHONPATH=../../src python maze1.py size=full seed=1 own=1 steps=30000
```

The method of the module, for the small model and for the model of the comparison:

```bash
PYTHONPATH=../../src python module_run.py sudoku seeds=0,1,2
```

```bash
PYTHONPATH=../../src python module_run.py sudoku size=full seeds=0
```
