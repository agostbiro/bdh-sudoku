"""Run the model for three tasks whose guess of Sudoku was trained in the module
(`train.py`), and compare it with a plain search and, for mazes and formulas, with the
normal programs.

    python model.py log=train_full weights=weights check=2000 compare=2000 threads=24

The arguments are key=value: `log` (the name of a log of `train.py`: train_small),
`weights` (the folder of the tables of that run: the argument `save` of the run of the
log), `seeds` (the seeds of the log whose model runs, or `all`: all), `check` (the number
of the puzzles of a seed, 1 or more: 2000), `compare` (the number of the puzzles whose
guesses the script compares with a plain search: 0), `before` (the seeds for which two
more models run, the present model and the model before its training: none), `mazes` and
`formulas` (the numbers of the mazes and of the formulas of each set: 0), `chains` (hand or
answers: hand), `limit` (the most rounds of a run of a puzzle: 4,000,000) and `threads`
(those of the runs: each processor).

The model of a seed is the model of `shared.build` with the form of the log, with the
tables of the file of the seed in the place of the weights of their blocks (`inner.wire`):
the blocks of the net, and with them those of each other chain that the run of the seed
solved (`train.py` with `chains=sudoku`). `blocks` of a line has their number. The file
must have the tables of the blocks of these chains and no other table: a file of another
run of the same seed is an error. The log has the score of the chain `guess`, and the
script compares the tables of the net with it (`tables_of_rule`). The log has no number of
a table of another chain: for these the script checks only that the file has them. The
chain `naked` is different: its line of the log says if its table is the hand-written one
(`hand`), and a file whose table says something else is an error.
With `chains=hand`, each other weight of the model is hand-written: with the tables of
each of the four chains of Sudoku (`blocks` is then 13), no weight of the Sudoku of the
model comes from a training with the teacher. With `chains=answers`, each other chain has
the weights of the saved run of the module with answers (`inner.ANSWERS_WEIGHTS_FILE`,
less its chain `guess`, which such a model does not have), and each block that this
leaves has those of `trained.py` (`inner.inner_model`). The chains `writes` and
`conflict` of Sudoku were learned from puzzles and their answers there. The chains of the
two other tasks were learned with the teacher, and so was the block `naked`, if the file
of the seed has no table of it. That run is for 81 cells. The puzzles of a seed are the
puzzles of its check in `experiments/guess_relayed/train.py`: for 81 cells, puzzles of
the second half of `data/train.csv`. No fit reads this half. The second check of the tables in
`train.py` reads states of searches of a smaller draw of this half, after the fit. It
changes no weight. It decides if the chain counts as solved, and so if the seed has a
model here: a seed with a wrong state has none. No run reads `data/test.csv`.

A line has the counts of one model:

- `rule` "present": the model with no net, on the same puzzles. Its guess is that of the
  hand-written rule, the first cell with 2 candidates, and with `chains=answers` that of
  the chain `guess` of the saved run, which learned this rule. `rule` "before": the model
  with the net before the training. Its net has the weights of the rule with no weight: the
  guess is the first candidate that is open. `rule` "trained": the model with the tables of
  the seed. `chains` is the argument.
- `sends`, `marks`, `levels`: the numbers of what a candidate sends, of the marks and of the
  levels that the score of the seed uses. The model has the neurons of the form for each.
- `tables_of_rule`: the tables of the file are those that `relayed.tables` makes of the
  score of the last turn of the seed in the log.
- `neurons`, `weights`: the neurons of the model, and the edges of its graph gx.
- `stopped`: the runs that stopped by themselves before the limit. `right`: the runs that
  ended with a grid that is a correct Sudoku and has the clues.
- `guesses`, `backs`, `rounds`: the guesses, the guesses taken back and the rounds of all
  runs. A run that the limit ended counts up to the limit.
- `x_active`, `y_active`: the share of the neurons with an input x above 0, and with an
  output y above 0, in a round: the mean of the runs.
- `compared`, `same_guesses`: the number of the first puzzles of the run that stopped by
  themselves, up to `compare`, and how many of them have, guess by guess, the guesses and
  the guesses taken back of the plain search with the rule (`costed.rule_search`). The
  rules of this search are the causes that the answers of the puzzles of the seed give.
  The present model has no such comparison.
- `mazes`, `formulas`: for each set of `maze.SETS` and of `sat.SETS` that fits the model,
  the counts of `shared.compare_mazes` and of `shared.compare_formulas` for the first mazes
  and formulas of the set: the runs that stopped, those with the answer of the normal
  program, those with each of its moves or guesses, and the mean of the rounds of a run.
"""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from bdh_sudoku.backtracking import answers, costed, inner, maze, relayed, sat, shared, trained
from bdh_sudoku.backtracking.fast import FastKernel
from bdh_sudoku.paths import REPO_DIR

HERE = Path(__file__).parent
LOGS = HERE / "logs"
# The weights of `trained.py`, and those of the run of the module with answers.
BASE_FILE = REPO_DIR / trained.WEIGHTS_FILE
ANSWERS_FILE = REPO_DIR / inner.ANSWERS_WEIGHTS_FILE
# The number of the puzzles of one call of the kernel.
PART = 20_000


def sibling(folder, name):
    """Return a script of an experiment as a module."""
    path = HERE.parent / folder / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{folder}_{name}_for_guess_inside", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# `check_puzzles` is that of the learned score, and `correct` that of the model of the four
# classes: the same puzzles and the same check of a grid. `sizes_of` and `model_of` are
# those of the training.
LEARNED = sibling("guess_learned", "train")
CAUSES = sibling("guess_causes", "model")
TRAIN = sibling("guess_inside", "train")


def log_of(name):
    """Return what a log of `train.py` says: the order of its Sudoku (2 or 3), the number
    of the puzzles of a seed, the form of the net, for each seed with a solved chain
    `guess` the lists of the score of its last turn, for each such seed the names of the
    blocks of its solved chains, the argument `save` of the run (None: it saved no
    table), and for each such seed the solved chains whose line says if their tables are
    the hand-written ones (`hand`), with what it says."""
    command, head, *lines = (LOGS / f"{name}.log").read_text().splitlines()
    saved = [word[len("save=") :] for word in command.split() if word.startswith("save=")]
    order = 3 if head.startswith("full size") else 2
    lesson = int(head.split(", lesson ")[1].split(",")[0])
    facts = [json.loads(line) for line in lines if line.startswith("{")]
    # The line of the chain `guess` of a seed: a line of a chain with no name.
    guess = [fact for fact in facts if fact["rule"] == "chain" and "chain" not in fact]
    solved = {fact["seed"]: fact["form"] for fact in guess}
    exact = {fact["seed"] for fact in guess if fact["exact"]}
    scores = {}
    for fact in sorted(facts, key=lambda fact: fact.get("turn", 0)):
        if fact["rule"] == "turn" and fact["score"] is not None and fact["seed"] in exact:
            scores[fact["seed"]] = fact["score"]
    forms = {tuple(solved[seed].values()) for seed in scores}
    if len(forms) != 1:
        raise SystemExit(f"The log `{name}` has no solved chain, or more forms than one.")
    # The blocks of the solved chains of a seed: those of the net, and those of each other
    # chain of Sudoku that a line of the seed says is solved.
    known = {chain.name: (*chain.inner, *chain.taught) for chain in inner.COST_CHAINS["sudoku"]}
    blocks = {seed: set(relayed.BLOCKS) for seed in scores}
    hands = {seed: {} for seed in scores}
    for fact in facts:
        if fact["rule"] == "chain" and fact.get("chain") and fact["exact"]:
            if fact["seed"] in blocks:
                blocks[fact["seed"]] |= set(known[fact["chain"]])
                if "hand" in fact:
                    hands[fact["seed"]][known[fact["chain"]]] = fact["hand"]
    scores = dict(sorted(scores.items()))
    form, saved = relayed.Form(*forms.pop()), (saved or [None])[-1]
    return order, lesson, form, scores, blocks, saved, hands


def model_of(tables, size, form, chains):
    """Return the model with the net and the tables of its blocks (none: the model before
    a training), or with `form` None the model with no net. The text of the module says
    what `chains` gives each other weight."""
    sizes = (size.rows, size.columns, size.variables, size.clauses, size.order)
    if chains == "hand":
        learned = {("sudoku", block): table for block, table in (tables or {}).items()}
        return inner.wire(shared.build(*sizes, form), learned, size)
    store, key = trained.load(ANSWERS_FILE), trained.key("sudoku", size)
    if key not in store:
        raise SystemExit("The saved run of the module with answers has no model of this size.")
    if form is not None:
        # The blocks of the chain `guess` of that run are those of the other rule of a guess.
        kept = {name: one for name, one in store[key].items() if name not in trained.NO_NET}
        store |= {key: kept | (tables or {})}
    return inner.inner_model(store, trained.load(BASE_FILE), *sizes, form)


def hand_tables(names, size, form):
    """Return the hand-written table of each of these blocks of the Sudoku of a model with
    the net."""
    sizes = (size.rows, size.columns, size.variables, size.clauses, size.order)
    written = shared.build(*sizes, form)
    return {
        name: trained.hand(written, "sudoku", trained.block_of("sudoku", name)) for name in names
    }


def solve(fast, clues, limit, threads):
    """Run the model on each puzzle, `PART` puzzles at a time, and return the result of
    each as arrays."""
    names = ("digits", "rounds", "done", "failed", "pushes", "pops", "x_active", "y_active")
    parts = [
        shared.solve(fast, clues[begin : begin + PART], limit, threads)
        for begin in range(0, len(clues), PART)
    ]
    return {name: np.concatenate([getattr(part, name) for part in parts]) for name in names}


def other_tasks(fast, mazes, formulas, threads):
    """Return the counts of the comparison of the model with the normal programs for the
    first `mazes` mazes and the first `formulas` formulas of each set that fits the model."""
    size = shared.sizes(fast.model)
    result = {}
    if mazes:
        result["mazes"] = []
        for kind, rows, columns, count in maze.SETS:
            if rows > size.rows or columns > size.columns:
                continue
            make = maze.corridor_mazes if kind == "corridors" else maze.random_mazes
            grids = make(min(count, mazes), rows, columns, maze.SEED)
            grids = np.stack([maze.fit(grid, size.rows, size.columns) for grid in grids])
            counts = shared.compare_mazes(fast, grids, None, threads)
            names = ("mazes", "stopped", "same_answer", "same_moves")
            line = {"kind": kind, "rows": rows, "columns": columns}
            line |= {name: counts[name] for name in names}
            result["mazes"].append(line | {"rounds_mean": round(counts["rounds_mean"], 1)})
    if formulas:
        result["formulas"] = []
        for kind, variables, least, most, count in sat.SETS:
            if variables > size.variables or most > size.clauses:
                continue
            make = sat.mixed_formulas if kind == "mixed" else sat.random_formulas
            some = make(min(count, formulas), variables, least, most, sat.SEED)
            counts = shared.compare_formulas(fast, some, None, threads)
            names = ("formulas", "stopped", "same_answer", "same_guesses")
            line = {"kind": kind, "variables": variables}
            line |= {name: counts[name] for name in names}
            result["formulas"].append(line | {"rounds_mean": round(counts["rounds_mean"], 1)})
    return result


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    log, folder = options.pop("log", "train_small"), options.pop("weights", None)
    wanted, before = options.pop("seeds", "all"), options.pop("before", "")
    check, compare = int(options.pop("check", "2000")), int(options.pop("compare", "0"))
    mazes, formulas = int(options.pop("mazes", "0")), int(options.pop("formulas", "0"))
    limit, chains = int(options.pop("limit", shared.ROUNDS)), options.pop("chains", "hand")
    threads = int(options.pop("threads", os.cpu_count()))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    if chains not in ("hand", "answers"):
        raise SystemExit("The argument `chains` is hand or answers.")
    for name, number in {"compare": compare, "mazes": mazes, "formulas": formulas}.items():
        if number < 0:
            raise SystemExit(f"The argument `{name}` is 0 or more.")
    for name, number in {"check": check, "limit": limit, "threads": threads}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    order, lesson, form, scores, blocks, saved, hands = log_of(log)
    folder = saved if folder is None else folder
    if folder is None:
        raise SystemExit(f"The run of the log `{log}` saved no table: give `weights`.")
    if wanted != "all":
        wanted = [int(one) for one in wanted.split(",")]
        if not set(wanted) <= set(scores):
            raise SystemExit(f"The log `{log}` has no solved chain for a seed of `seeds`.")
        scores = {seed: scores[seed] for seed in wanted}
    before = {int(one) for one in before.split(",") if one}
    if not before <= set(scores):
        raise SystemExit("A seed of `before` is not a seed of the run.")
    side, size = order * order, TRAIN.sizes_of(order)
    name = "full" if order == 3 else "small"
    print(f"log {log}, {name} size, check {check}, limit {limit}, chains {chains}", flush=True)
    for seed, lists in scores.items():
        found, _ = answers.causes(answers.puzzles_of(order, lesson, seed)[1], order)
        graph = relayed.Graph(found, side**3)
        rule = relayed.Rule(graph, relayed.Score.of(graph.kinds, graph.steps, lists))
        store = trained.load(HERE / folder / f"seed{seed}.npz")
        tables = store.get(trained.key("sudoku", size), {})
        if set(tables) != blocks[seed]:
            text = f"The file of the seed {seed} in `{folder}` has not the tables of the"
            raise SystemExit(f"{text} solved chains of this seed in the log `{log}`.")
        same = all(
            np.array_equal(getattr(tables[block], part), getattr(table, part))
            for block, table in relayed.tables(rule, form).items()
            for part in ("rows", "columns", "values")
        )
        # A chain whose line of the log says if its tables are the hand-written ones.
        for names, said in hands[seed].items():
            written = hand_tables(names, size, form)
            by_hand = all(np.array_equal(tables[block], written[block]) for block in names)
            if by_hand != said:
                text = f"The file of the seed {seed} in `{folder}` has other tables of"
                text = f"{text} {' and '.join(names)} than the log `{log}` says"
                raise SystemExit(f"{text}: `hand` is {said} there.")
        clues = LEARNED.check_puzzles(order, check, seed)
        runs = [("trained", model_of(tables, size, form, chains), rule)]
        if seed in before:
            others = {name: one for name, one in tables.items() if name not in relayed.BLOCKS}
            runs.insert(0, ("before", model_of(others, size, form, chains), relayed.flat(graph)))
            runs.insert(0, ("present", model_of(None, size, None, chains), None))
        for label, model, which in runs:
            begun = time.monotonic()
            fast = FastKernel(model)
            result = solve(fast, clues, limit, threads)
            stopped = result["rounds"] > 0
            right = stopped & result["done"] & ~result["failed"]
            right &= CAUSES.correct(result["digits"], clues, order)
            line = {"rule": label, "seed": seed, "chains": chains}
            if label == "trained":
                score = rule.score
                line |= {"sends": len(score.send_bias), "marks": len(score.bias)}
                line |= {"levels": len(score.levels), "tables_of_rule": bool(same)}
                line |= {"blocks": len(tables)}
            line |= {"neurons": int(model.count), "weights": len(model.gx_weight)}
            line |= {"puzzles": len(clues), "stopped": int(stopped.sum())}
            line |= {"right": int(right.sum()), "guesses": int(result["pushes"].sum())}
            line |= {"backs": int(result["pops"].sum())}
            line |= {"rounds": int(np.where(stopped, result["rounds"], limit).sum())}
            line |= {"x_active": round(float(result["x_active"].mean()), 4)}
            line |= {"y_active": round(float(result["y_active"].mean()), 4)}
            if compare and which is not None:
                plain = answers.search_tables(found, order)
                equal, chosen = 0, np.flatnonzero(stopped)[:compare].tolist()
                for number in chosen:
                    events = []
                    state = answers.clue_state(clues[number], side)
                    costed.rule_search(state, plain, side, which, 10**9, events=events)
                    rounds = int(result["rounds"][number])
                    equal += shared.sudoku_events(fast, clues[number], rounds) == events
                line |= {"compared": len(chosen), "same_guesses": equal}
            line |= other_tasks(fast, mazes, formulas, threads)
            print(json.dumps(line | {"seconds": round(time.monotonic() - begun, 1)}), flush=True)


if __name__ == "__main__":
    main()
