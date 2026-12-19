"""Train the rule chains of the Sudoku of the model for a Sudoku with other regions than the
boxes, from puzzles and their answers, and run the model with the learned tables on other
puzzles.

    python train.py seeds=0,1,2,3,4,5 compare=2000
    python train.py size=full seeds=0,1,2 device=cuda compare=2000

**The task.** A grid has rows, columns and regions of the same size: an answer has each
digit once in each of them. The regions are not the boxes of Sudoku (`regions.SMALL` for 16
cells, `regions.FULL` for 81 cells). `regions.py` makes the puzzles and their answers. It
is the data of the task: nothing of it is a neuron, a state of a search or a target.

**What the training gets.** The module of the inner neurons trains chains of Sudoku from
puzzles and their answers with no teacher (`inner.train`, the source "answers"). Here it
gets the puzzles of this task in the place of those of Sudoku: the argument `problems`,
with the record of Sudoku (`inner.PROBLEMS`) and four other fields (`problems_of`): the
puzzles of a training, the puzzles of its test, a check of the causes for the log
(`known`), and the switch `teacher`. The steps are those of Sudoku, with no change: the
search for the sets of candidates of which each answer has exactly one (the causes), the
states, the targets as sums over the causes, the chains, their settings. No file of `src/`
knows the regions. `known` reads the sets of the rules of the regions (`regions.rules`):
the module calls it once after the search, and its answer is a fact of the log only. No
state, no target and no training depends on it.

A lesson has two kinds of states (`inner.answer_states`). The random states are made from
the puzzles and their answers. The states with few candidates are random candidates: they
need no puzzle, and they do not depend on the regions. The chain `conflict` also gets the
states with one cause alone, which its sites add: 5 or 10 for each cause.

The chains are `writes` (it removes candidates), `conflict` (it says if a state has a
conflict) and `naked` (a candidate is the only one of its cell). They have 6 blocks. Three
of them are the blocks of the model in which a weight depends on the rows, the columns or
the boxes: `hidden`, `writes` and `no_place`. The model is `shared.build` with no net for
the guess. Its other weights are the same for any regions: they stay written by hand, the
guess too.

**The checks.** The teacher of the module is the rule function of a normal Sudoku program,
with the boxes. It does not know this task, so no chain has a check with it
(`Problems.teacher`). These are the checks here:

- The test of a lesson: a fifth as many states of each kind, with other random numbers.
  Its random states are made from other puzzles of the task. Its states with few
  candidates are drawn again: they are those of the lesson of the seed that is 5 more.
- The hand-written model of these regions (`reference`): the model of `shared.build`
  while `circuit.units` returns the rows, the columns and the regions. No training reads
  it. Each learned table is compared with its table, and the rule of each chain with its
  rule.
- Runs on other puzzles (`compare` of each of two sets): the model with the learned
  tables, the hand-written model of the regions, and the hand-written model of Sudoku
  with its boxes, which is the model before the training. The set `one answer` has
  puzzles with one answer of which each clue is needed: without it, the puzzle has more
  answers. The set `few clues` has the digits of 25% to 45% of the cells of an answer, at
  random: such a puzzle can have more answers, and no search counts them.

The arguments are key=value: `size` (small or full: small), `seeds` (0, each under 1000:
the second set of the comparison of a seed has the random numbers of the seed + 1000),
`lesson` (the number of the puzzles of a seed: 2000), `random` and `few` (the numbers of
the states of a lesson: those of the module for the size), `device` (cpu, or cuda for the
graphics card), `compare` (the number of puzzles of the runs: 0, no run), `chains` (the
names with a comma: writes,conflict,naked), `regions` (other, or boxes for a control: the
puzzles of this generator with the boxes of Sudoku as the regions), `workers` (the
processes that make puzzles: the number of the processors) and `threads` (those of a run
of a model).

A line of a chain has the facts of its training for one seed (`inner.train`):

- `causes`, `known`: the number of the causes that the answers give, and if they are the
  sets of the rules of the task (`regions.rules`). No training reads `known`.
- `exact`: the chain is solved. The whole numbers of the training give each target of each
  example (`examples`, `wrong_examples`). `test_examples` and `test_wrong_examples` are
  for the states of the test. `test_seen` is the number of the examples of the test that
  are no new state for the chain: an example of the lesson has the same values of the
  neurons that the chain reads. The examples and this count are those of the lesson: the
  states that the sites of `conflict` add are not among them.
- `trainings`, `tried`: the number of the trainings of the chain, and the result of each.
- `weights`: for each block, the number of its weights that are not 0.
- `reference`: for each block, if its table is the table of the hand-written model of the
  regions. `boxes`: if it is the table of the hand-written model of Sudoku. An inner neuron
  can learn in another place than the one of the hand-written model: the tables then
  differ, and the rule can be the same.
- `reference_rule`, `boxes_rule`, for a seed with each chain solved: the blocks of the
  chain have the rule of that model, whatever the places of its inner neurons (`rule_of`).

A line with `lesson` and `quiz` has the counts of the puzzles of a seed that are there more
than once (`repeats`): how many puzzles and answers of the lesson are different, how many
of its test are new, and how many puzzles of each set of the comparison are different and
are no puzzle of the lesson. A small grid has few answers, so its puzzles repeat.

A line of a model has the runs of each set of puzzles of the comparison (`runs`, under
`sets`): `stopped` (the runs that stopped by themselves), `right` (those that ended with a
grid that has the clues and each digit once in each row, each column and each region: for
a puzzle with one answer, this answer), `with_guess` (the runs with a guess or more), and
the means of the rounds, the guesses and the guesses taken back, each with two decimals. A
run that the limit ended counts with the rounds of the limit. For the model with learned
tables also `solved` (its solved chains), and for each set `same_run`: the runs that stop
with the last grid and the numbers of guesses, of guesses taken back and of rounds of the
run of the hand-written model of the regions. It compares these numbers, and not which
cells the guesses had. A seed with a chain that is not solved has no such model.
"""

import contextlib
import dataclasses
import json
import os
import sys
import time

import numpy as np

import regions
from bdh_sudoku.backtracking import circuit, inner, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel

# The chains: the two rule chains of Sudoku with the source "answers", and `naked`.
CHAINS = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
CHAINS = {name: CHAINS[name] for name in ("writes", "conflict")} | {"naked": inner.ANSWER_NAKED}


def layout_of(size_name, kind="other"):
    """Return the regions of a size: those of the task, or the boxes of Sudoku."""
    side = 4 if size_name == "small" else 9
    if kind == "boxes":
        return regions.boxes(side)
    return regions.SMALL if size_name == "small" else regions.FULL


def problems_of(layout, workers=1, drawn=None):
    """Return what the task gives a lesson (`inner.Problems`): the record of Sudoku with
    the puzzles of these regions for the training and for the test, with the sets of their
    rules as the known causes, which no training reads, and with no teacher. The search
    for the causes and the count of the misfits are those of Sudoku.

    With a list `drawn`, each call for puzzles adds what it returns to the list: the kind
    of the puzzles, their seed, the puzzles and their answers."""

    def puzzles_of(kind):
        def draw(count, size, seed):
            found = regions.puzzles(layout, count, seed, kind, workers=workers)
            if drawn is not None:
                drawn.append((kind, seed, *found))
            return found

        return draw

    return dataclasses.replace(
        inner.PROBLEMS["sudoku"],
        draw=puzzles_of("training"),
        fresh=puzzles_of("test"),
        known=lambda found, size: sorted(sorted(c) for c in found) == regions.rules(layout),
        teacher=False,
    )


def rows_of(tables):
    """Return the different lines of some tables, as a set."""
    return {line.tobytes() for table in tables for line in np.ascontiguousarray(table)}


def repeats(drawn, quiz):
    """Return the counts of the puzzles of a seed that are there more than once, as a line
    of the log. `drawn` has the puzzles of the lesson (`problems_of`), and `quiz` those of
    the comparison (`sets_of`).

    - `lesson`: `seeds` (the seeds of the calls for puzzles), `puzzles` and `answers` (the
      different puzzles of the training, and their different answers), `test` and
      `test_answers` (the same for the test of the lesson), `test_new` and
      `test_answers_new` (those of them that are no puzzle or no answer of the training).
    - `quiz`, for each set of the comparison: `puzzles`, `different` (its different
      puzzles), and `new` (its puzzles that are no puzzle of the lesson: not of the
      training and not of the test).
    """
    kinds = {}
    for kind in ("training", "test"):
        mine = [one for one in drawn if one[0] == kind]
        kinds[kind] = (rows_of(one[2] for one in mine), rows_of(one[3] for one in mine))
    (puzzles, answers), (test, test_answers) = kinds["training"], kinds["test"]
    lesson = {"seeds": sorted({int(one[1]) for one in drawn})}
    lesson |= {"puzzles": len(puzzles), "answers": len(answers)}
    lesson |= {"test": len(test), "test_answers": len(test_answers)}
    lesson |= {"test_new": len(test - puzzles), "test_answers_new": len(test_answers - answers)}
    both = puzzles | test
    sets = [
        {
            "kind": kind,
            "puzzles": len(clues),
            "different": len(rows_of([clues])),
            "new": sum(line.tobytes() not in both for line in np.ascontiguousarray(clues)),
        }
        for kind, clues in quiz.items()
    ]
    return {"lesson": lesson, "quiz": sets}


@contextlib.contextmanager
def units_of(layout):
    """Give the hand-written rules of Sudoku the rows, the columns and these regions as
    their units, while the block runs. This is for the model of a check (`reference`): no
    training reads it."""
    side = len(layout)
    cells = np.arange(side * side).reshape(side, side)
    mine = np.concatenate([cells, cells.T, np.array([sorted(region) for region in layout])])
    kept = circuit.units
    circuit.units = lambda order: mine
    try:
        yield
    finally:
        circuit.units = kept


def reference(size, layout):
    """Return the hand-written model of the regions: `shared.build` with these units."""
    with units_of(layout):
        return shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)


# The sets of puzzles of the comparison: the arguments of `regions.puzzles` for each.
SETS = {
    "one answer": {"least": 0.0, "most": 0.0},
    "few clues": {"least": 0.25, "most": 0.45, "one": False},
}


def sets_of(layout, count, seed, workers=1):
    """Return the puzzles of the comparison of a seed, by the name of their set: `count`
    puzzles of each set, with other random numbers for each set."""
    return {
        name: regions.puzzles(
            layout, count, seed + 1000 * number, "comparison", workers=workers, **options
        )[0]
        for number, (name, options) in enumerate(SETS.items())
    }


def rule_of(model, chain):
    """Return the weights of the blocks of a chain in a model, in a form that does not
    depend on the places of its inner neurons: for each neuron with a target, its weights
    from the neurons that are not inner, and its weights from the inner neurons with the
    weights that each of them reads. Two models with the same result have the same rule in
    the blocks of the chain, and an inner neuron can be in another place.

    This is for a chain whose inner neurons read no inner neuron, as the three chains of
    this script. For another chain it is a `ValueError`: the weights of an inner neuron
    would have the places of the inner neurons that it reads."""
    rows, inner_ones = {}, set()
    for name in (*chain.inner, *chain.taught):
        block = trained.block_of("sudoku", name)
        targets, sources = trained.neurons(model, "sudoku", block)
        table = trained.hand(model, "sudoku", block)
        for target, line in zip(targets, table, strict=True):
            (used,) = np.nonzero(line)
            rows[int(target)] = {int(sources[place]): int(line[place]) for place in used}
        if name in chain.inner:
            inner_ones |= {int(target) for target in targets}
    if any(source in inner_ones for neuron in inner_ones for source in rows[neuron]):
        text = f"An inner neuron of the chain {chain.name} reads an inner neuron"
        raise ValueError(f"{text}: its rule has no form without the places.")
    sign = {neuron: tuple(sorted(rows[neuron].items())) for neuron in inner_ones}
    rule = {}
    for name in chain.taught:
        targets, _ = trained.neurons(model, "sudoku", trained.block_of("sudoku", name))
        for target in map(int, targets):
            plain = sorted(item for item in rows[target].items() if item[0] not in inner_ones)
            through = sorted(
                (sign[source], weight)
                for source, weight in rows[target].items()
                if source in inner_ones
            )
            rule[target] = (tuple(plain), tuple(through))
    return rule


def runs(model, clues, layout, threads, other=None):
    """Return the counts of the runs of a model on puzzles of a layout, and the runs. With
    `other`, the runs of another model, also the number of runs that stop with its last
    grid and its numbers of guesses, of guesses taken back and of rounds. A run has
    `shared.ROUNDS` rounds at most: a run with more counts as not stopped, and with this
    number of rounds in the mean."""
    result = shared.solve(FastKernel(model), clues, shared.ROUNDS, threads)
    stopped = result.rounds > 0
    right = stopped & result.done & ~result.failed & regions.fits(result.digits, layout, clues)
    line = {"puzzles": len(clues), "stopped": int(stopped.sum()), "right": int(right.sum())}
    if other is not None:
        same = stopped & (result.digits == other.digits).all(axis=1)
        same &= (result.done == other.done) & (result.failed == other.failed)
        same &= (result.pushes == other.pushes) & (result.pops == other.pops)
        line["same_run"] = int((same & (result.rounds == other.rounds)).sum())
    rounds = np.where(stopped, result.rounds, shared.ROUNDS)
    for name, values in (("rounds", rounds), ("guesses", result.pushes)):
        line[name] = round(float(np.mean(values)), 2)
    line["backs"] = round(float(np.mean(result.pops)), 2)
    line["with_guess"] = int((result.pushes > 0).sum())
    return line, result


def line_of(seed, fact, learned, models, wired=None):
    """Return the facts of the training of a chain as a line of the log. `models` has the
    hand-written models of the regions and of Sudoku, and `wired` is the model with the
    learned tables, if each chain is solved."""
    line = {"seed": seed, "chain": fact["chain"], "method": fact["method"]}
    line |= {"source": fact["source"]}
    if fact.get("answers"):
        line |= {"causes": fact["answers"]["causes"], "known": fact["answers"]["known"]}
        line |= {"check": fact["answers"]["check"]}
    line["exact"] = fact["exact"]
    names = ("examples", "wrong_examples", "test_examples", "test_wrong_examples")
    every = (*names, "test_seen", *(f"teacher_{name}" for name in names), "failed")
    line |= {name: fact[name] for name in every if name in fact}
    tried = fact.get("tried", ())
    line |= {"trainings": len(tried)}
    line["tried"] = [
        {name: one[name] for name in ("stopped", "fits", "wrong") if name in one} for one in tried
    ]
    blocks = [name for task, name in learned if name in (*fact["inner"], *fact["taught"])]
    line["weights"] = {
        name: int(np.count_nonzero(np.asarray(learned["sudoku", name]))) for name in blocks
    }
    for kind, model in models.items():
        line[kind] = {
            name: bool(
                np.array_equal(
                    np.asarray(learned["sudoku", name]),
                    trained.hand(model, "sudoku", trained.block_of("sudoku", name)),
                )
            )
            for name in blocks
        }
        if wired is not None:
            chain = CHAINS[fact["chain"]]
            line[f"{kind}_rule"] = rule_of(wired, chain) == rule_of(model, chain)
    return line | {"seconds": fact["seconds"]}


def options_of(arguments):
    """Return the arguments key=value of a script as a dictionary. An argument that is
    there twice is an error: the first one would have no effect."""
    keys = [item.split("=")[0] for item in arguments]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    return dict(item.split("=", 1) for item in arguments)


def main():
    options = options_of(sys.argv[1:])
    size_name, kind = options.pop("size", "small"), options.pop("regions", "other")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    if kind not in ("other", "boxes"):
        raise SystemExit("The argument `regions` is other or boxes.")
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, device = int(options.pop("lesson", "2000")), options.pop("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise SystemExit("The argument `device` is cpu or cuda.")
    numbers = inner.SMALL_TRAINING if size_name == "small" else inner.TRAINING
    states = {name: int(options.pop(name, numbers[name])) for name in ("random", "few")}
    count = int(options.pop("compare", "0"))
    names = options.pop("chains", ",".join(CHAINS)).split(",")
    workers = int(options.pop("workers", os.cpu_count()))
    threads = int(options.pop("threads", os.cpu_count()))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in ({"seeds": min(seeds), "compare": count} | states).items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    if max(seeds) >= 1000:
        # The sets of the comparison of a seed have the seeds `seed` and `seed + 1000`.
        raise SystemExit("The argument `seeds` has numbers under 1000.")
    for name, number in {"lesson": lesson, "workers": workers, "threads": threads}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    if len(set(seeds)) < len(seeds) or len(set(names)) < len(names):
        raise SystemExit("A seed or a chain is there twice.")
    if set(names) - set(CHAINS):
        raise SystemExit(f"There is no chain `{sorted(set(names) - set(CHAINS))[0]}`.")
    chains = tuple(CHAINS[name] for name in names)
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    layout = layout_of(size_name, kind)
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    models = {"reference": reference(size, layout), "boxes": model}
    head = f"{size_name} size, regions {kind}, {states}, device {device}, lesson {lesson}"
    print(f"{head}, compare {count}, chains {','.join(names)}", flush=True)
    print(json.dumps({"regions": [list(region) for region in layout]}), flush=True)
    for seed in seeds:
        drawn = []
        learned, facts = inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": chains},
            searches=lesson,
            seed=seed,
            device=device,
            problems={"sudoku": problems_of(layout, workers, drawn)},
            **states,
        )
        solved = all(fact["exact"] for fact in facts)
        wired = inner.wire(model, learned, size) if solved else None
        for fact in facts:
            print(json.dumps(line_of(seed, fact, learned, models, wired)), flush=True)
        if not count:
            continue
        quiz = sets_of(layout, count, seed, workers)
        print(json.dumps({"seed": seed} | repeats(drawn, quiz)), flush=True)
        results = {}
        for name, one in models.items():
            start = time.perf_counter()
            found = {kind: runs(one, clues, layout, threads) for kind, clues in quiz.items()}
            results[name] = {kind: result for kind, (_, result) in found.items()}
            line = {"seed": seed, "model": name}
            line["sets"] = [{"kind": kind} | counts for kind, (counts, _) in found.items()]
            print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)
        start = time.perf_counter()
        line = {"seed": seed, "model": "learned"}
        line |= {"solved": sum(fact["exact"] for fact in facts), "blocks": len(learned)}
        if solved:
            line["sets"] = [
                {"kind": kind}
                | runs(wired, clues, layout, threads, results["reference"][kind])[0]
                for kind, clues in quiz.items()
            ]
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
