"""Train each learned block of the maze from mazes and their ways out, with no teacher
(`inner.ANSWER_MAZE`, `inner.train`), for some seeds, and run the model with the learned
weights.

    python train.py size=full seeds=0,1,2,3,4,5 device=cuda compare=200 threads=16

The arguments are key=value: `size` (small or full: small), `seeds` (0), `lesson` (the
number of the mazes of a seed: 2000), `random` (the number of the random states: 300000,
that of the script of the module), `device` (cpu, or cuda for the graphics card),
`compare` (the largest number of the mazes of each set of the comparison: 0, no
comparison) and `threads` (those of the comparison: each processor). A seed, `random` and
`compare` are 0 or more, and `lesson` and `threads` are 1 or more. `device` is cpu or
cuda, and no argument can be there twice.

The teacher is the rule function of the normal search program (`trained.maze_roles`): it
says what each neuron must give in a state of a search, and it finds the neighbors of a
cell from its row and its column. No training of this script reads it. A maze of a
training is made up with a way out (`maze_answers.planted`): the way is drawn first, and
then each other cell is a wall or free at random. No program solves a maze. The trainings
read one thing of the ways:

- **What the steps into a cell have in common.** A step of a way enters a cell. A count
  over the steps into a cell finds the neurons of the state that were on in each of them,
  and those that were on in none (`maze_answers.moves`). With ways enough it finds two
  things. The search was in one of some cells: these pairs of two cells are the **links**,
  and they are the pairs of two neighbors of the grid. And the cell was free. The targets
  come from this (`maze_answers.move_roles`): the search enters the first cell that a
  step can enter.

A way gives no order of the neighbors of a cell: a search may try each free neighbor that
it did not enter, and a way does not say which one first. The targets take the order of
the cells: the search tries up, left, right, down. The hand-written model tries up, right, down,
left. So a model of this script makes another search than the hand-written model.

The model is the one with the net of the module (`inner.NET_FORM`). The two chains have
each learned block of its maze: `moves` (the blocks `option`, `move`, `can_move` and
`enters`) and `arrived`. The neurons of `option` and of `move` are inner neurons: no
example has a target for them.

A line of a chain has the facts of its training for one seed (`inner.train`):

- `links`, `known`: the number of the links that the ways give, and if they are the pairs
  of two neighbors of the grid. No training reads `known`. The two are facts of the
  lesson of the model of the run. A chain with `small_examples` fits with the lesson of a
  smaller grid, and these two facts do not describe that lesson. A run with `size=small`
  and the same seed, `lesson` and `random` makes that same lesson for its own training:
  the line of the chain there has its `links` and its `known`. `known` is about the links
  only: a line does not have the fact `rule` of the lesson, which says if the steps of the
  ways have the rule of the grid in common and nothing more (`inner.maze_moves`).
  `experiments/fewer_targets/steps.py` prints it for the lesson of a seed, at each size. A
  rule that is too narrow shows below as wrong examples of the teacher, if a state of the
  teacher has the difference.
- `exact`: the chain is solved. The whole numbers of the training give each target of each
  example (`examples`, `wrong_examples`). `test_examples` and `test_wrong_examples` are
  for the states of the test: those of the ways of a fifth as many other mazes, and a
  fifth as many random states, with the targets of the same links. Before a training, the
  lesson checks that each step of a way of the mazes of the test is a link: no training
  starts if one is not, and the line then has `failed`. After that the test changes no
  weight, and `exact` does not read it.
- `small_examples`: for a chain that trains with the sizes of a smaller model
  (`Chain.small`), the number of its examples there. The examples above are then those of
  the model of the run: the weights of the smaller model are put at each site of this
  model, and each example is a check.
- `teacher_examples`, `teacher_wrong_examples`, and the same with `teacher_test_`: the
  states of the teacher and its targets, as a check after the training. The teacher of
  this check has the order of the cells for its four directions.
- `test_seen`, `teacher_seen`, `teacher_test_seen`: the number of the examples of the test,
  of the teacher and of the test of the teacher whose given values an example of the
  lesson of the model of the run has too (`examples`). Such an example is no new state
  for the chain. For a chain with `small_examples`, this lesson is the check of the
  weights at the size of the model, and the fit has the examples of the smaller grid: no
  count compares with those. A count is for one seed. The same state can be in the
  checks of two seeds: the random states of the teacher of the seed 2 are those of the
  lesson of the seed 0, as the two seeds are 2 apart (`inner._maze_roles`).
- `trainings`, `tried`: the number of the trainings of the chain, and one entry for each of
  them. Each training has the same examples. `wrong` is the number of the examples that
  its whole numbers get wrong. `fits` says if the training gave tables with the form of
  the model. `stopped` is for a training that the module stopped before its end, and says
  where: such a training gave no tables. The next training follows a training that is
  stopped, has a wrong example or does not fit.
- `weights`: for each block of the chain, the number of the weights of its table that are
  not 0.
- `hand`: for each block of the chain, if its table is the hand-written one of the model.
  None for a chain that is not solved.

A line with `model` is a run of a model on mazes (with `compare`):

- `model` is "hand" for the hand-written model, once before the trainings, and "learned"
  for the model of a seed: the tables of the solved chains are in the place of the
  hand-written weights of their blocks (`inner.wire`). Each other weight is hand-written.
- `solved`, `blocks`: the number of the solved chains of the seed and of their blocks. A
  seed with a chain that is not solved has no run.
- `hand_edges`: each edge between two neurons of this model is an edge of the hand-written
  model with the same weight, and the other way round.
- `mazes`: for each set of mazes that fits the model (`maze.SETS`), the counts of the
  comparison with the normal program `maze.escape` (`shared.compare_mazes`): the number of
  the mazes, of those with a way out, of those for which the model stopped, of those with
  the same answer (`same_answer`: the same cells of the way, or no way for both; the
  order of the cells is no part of it), and of those with the same moves in the same
  order (`same_moves`). The program has the order of the directions of the model: that of the
  hand-written model for "hand", and the order of the cells for "learned". `other_answer`
  and `other_moves` are the same two counts with the program of the other order. A set
  has its first `compare` mazes, or each of its mazes if it has fewer. A run of the model
  has `shared.ROUNDS` rounds at most. No set of `maze.SETS` fits the small model: its set
  has mazes with random walls in its grid.
"""

import json
import os
import sys
import time

import numpy as np

from bdh_sudoku.backtracking import inner, maze, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel

# The number of the random states: that of the script of the module.
RANDOM = inner.TRAINING["random"]
# The order of the directions of each kind of model, and of the other kind.
ORDERS = {"hand": (maze.DIRECTIONS, maze.CELL_ORDER), "learned": (maze.CELL_ORDER, maze.DIRECTIONS)}


def sets_of(size):
    """Return the sets of mazes of the comparison for a model: those of `maze.SETS` that
    fit it, or one set of mazes with random walls in its grid if none does."""
    fitting = tuple(one for one in maze.SETS if one[1] <= size.rows and one[2] <= size.columns)
    return fitting or (("random walls", size.rows, size.columns, maze.SETS[0][-1]),)


def compare(model, count, threads, kind):
    """Return the counts of the comparison of a model with the normal program for the first
    `count` mazes of each set, or for each maze of a set with fewer. `kind` is "hand" or
    "learned": the program has the order of the directions of this kind of model, and then
    the other order. A run of the model has `shared.ROUNDS` rounds at most: a model with
    learned tables that are wrong outside their lesson could search with no end, and such
    a run then counts as not stopped."""
    fast, lines, size = FastKernel(model), [], shared.sizes(model)
    own, other = ORDERS[kind]
    for name, rows, columns, whole in sets_of(size):
        make = maze.corridor_mazes if name == "corridors" else maze.random_mazes
        grids = make(min(whole, count), rows, columns, maze.SEED)
        grids = np.stack([maze.fit(grid, size.rows, size.columns) for grid in grids])
        counts = shared.compare_mazes(fast, grids, shared.ROUNDS, threads, own)
        others = shared.compare_mazes(fast, grids, shared.ROUNDS, threads, other)
        names = ("mazes", "way_out", "stopped", "same_answer", "same_moves")
        line = {"kind": name, "rows": rows, "columns": columns}
        line |= {key: counts[key] for key in names}
        line |= {"other_answer": others["same_answer"], "other_moves": others["same_moves"]}
        lines.append(line | {"rounds_mean": round(counts["rounds_mean"], 1)})
    return lines


def same_edges(model, other):
    """Return if two models have the same edges of gx, with the same weights."""

    def ordered(one):
        order = np.lexsort((one.gx_weight, one.gx_source, one.gx_target))
        return [np.asarray(part)[order] for part in (one.gx_target, one.gx_source, one.gx_weight)]

    return all(np.array_equal(a, b) for a, b in zip(ordered(model), ordered(other), strict=True))


def line_of(seed, fact, learned, model):
    """Return the facts of the training of a chain as a line of the log."""
    line = {"seed": seed, "chain": fact["chain"], "method": fact["method"]}
    line |= {"source": fact["source"]}
    if "answers" in fact:
        line |= {"links": fact["answers"]["links"], "known": fact["answers"]["known"]}
    line["exact"] = fact["exact"]
    names = ("examples", "wrong_examples", "test_examples", "test_wrong_examples")
    every = (*names, "test_seen", "small_examples", *(f"teacher_{name}" for name in names))
    every += ("teacher_seen", "teacher_test_seen", "failed")
    line |= {name: fact[name] for name in every if name in fact}
    tried = fact.get("tried", ())
    line |= {"trainings": len(tried)}
    line["tried"] = [
        {name: one[name] for name in ("stopped", "fits", "wrong") if name in one} for one in tried
    ]
    line["weights"], line["hand"] = None, None
    blocks = (*fact.get("inner", ()), *fact.get("taught", ()))
    if all(("maze", name) in learned for name in blocks) and blocks:
        tables = {name: np.asarray(learned["maze", name]) for name in blocks}
        line["weights"] = {name: int(np.count_nonzero(table)) for name, table in tables.items()}
        line["hand"] = {
            name: bool(
                np.array_equal(table, trained.hand(model, "maze", trained.block_of("maze", name)))
            )
            for name, table in tables.items()
        }
    return line | {"seconds": fact["seconds"]}


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        # A dictionary would keep the last one only, with no check of the first.
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, device = int(options.pop("lesson", "2000")), options.pop("device", "cpu")
    if device not in ("cpu", "cuda"):
        # An empty name would let the module choose the device.
        raise SystemExit("The argument `device` is cpu or cuda.")
    random, count = int(options.pop("random", RANDOM)), int(options.pop("compare", "0"))
    threads = int(options.pop("threads", os.cpu_count()))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in {"seeds": min(seeds), "random": random, "compare": count}.items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    for name, number in {"lesson": lesson, "threads": threads}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    head = f"{size_name} size, random {random}, device {device}, lesson {lesson}"
    print(f"{head}, compare {count}", flush=True)
    if count:
        start = time.perf_counter()
        line = {"model": "hand", "mazes": compare(model, count, threads, "hand")}
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
    chains = {"maze": inner.ANSWER_MAZE}
    for seed in seeds:
        learned, facts = inner.train(
            size, model, ("maze",), chains, searches=lesson, random=random, few=0, seed=seed,
            device=device,
        )
        for fact in facts:
            print(json.dumps(line_of(seed, fact, learned, model)), flush=True)
        if not count:
            continue
        start = time.perf_counter()
        line = {"seed": seed, "model": "learned"}
        line |= {"solved": sum(fact["exact"] for fact in facts), "blocks": len(learned)}
        if all(fact["exact"] for fact in facts):
            wired = inner.wire(model, learned, size)
            line["hand_edges"] = same_edges(wired, model)
            line["mazes"] = compare(wired, count, threads, "learned")
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
