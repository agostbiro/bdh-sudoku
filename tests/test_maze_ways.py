"""Tests of the experiment `experiments/maze_ways`: the scripts, and the texts against the
logs of the runs."""

import dataclasses
import importlib.util
import inspect
import json

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import inner, maze, maze_answers, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "maze_ways"
SIZE = inner.SMALL_SIZES
FULL = shared.Sizes(3, **shared.BASE)
BLOCKS = {"moves": ("option", "move", "can_move", "enters"), "arrived": ("arrived",)}


@pytest.fixture(scope="module")
def scripts():
    """The scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("train", "links"):
        path = FOLDER / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"maze_ways_{name}", path)
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


@pytest.fixture(scope="module")
def model():
    """The small model with the net of the module, with the hand-written weights."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, inner.NET_FORM)


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def test_the_sets_of_the_comparison(scripts):
    train = scripts["train"]
    assert len(maze.SETS) == 4 and maze.SETS[3][1:3] == (31, 31)
    # The full model has the sets with 16 rows and columns at most.
    assert train.sets_of(FULL) == maze.SETS[:3]
    assert [one[:3] for one in maze.SETS[:3]] == [
        ("random walls", 8, 8),
        ("random walls", 16, 16),
        ("corridors", 15, 15),
    ]
    assert train.sets_of(shared.Sizes(3, 15, 16, 50, 240)) == (maze.SETS[0], maze.SETS[2])
    assert train.sets_of(shared.Sizes(3, 16, 9, 50, 240)) == (maze.SETS[0],)
    assert train.sets_of(shared.Sizes(3, 31, 31, 50, 240)) == maze.SETS
    # No set fits the small model: mazes with random walls in its grid.
    assert train.sets_of(SIZE) == (("random walls", 3, 4, 100_000),)
    assert train.RANDOM == 300_000


def test_the_comparison_of_a_model_with_the_program_of_each_order(scripts, model, monkeypatch):
    """`compare`: the program has the order of the directions of the kind of the model, and
    then the other order. The hand-written model makes the moves of the program with its
    own order, and not always those of the program with the order of the cells."""
    train = scripts["train"]
    assert train.ORDERS == {
        "hand": (maze.DIRECTIONS, maze.CELL_ORDER),
        "learned": (maze.CELL_ORDER, maze.DIRECTIONS),
    }
    real, calls = shared.compare_mazes, []

    def spied(fast, mazes, max_rounds=None, threads=None, directions=maze.DIRECTIONS):
        calls.append((np.array(mazes), max_rounds, threads, directions))
        return real(fast, mazes, max_rounds, threads, directions)

    monkeypatch.setattr(shared, "compare_mazes", spied)
    (hand,) = train.compare(model, 60, 2, "hand")
    assert list(hand) == [
        *("kind", "rows", "columns", "mazes", "way_out", "stopped", "same_answer"),
        *("same_moves", "other_answer", "other_moves", "rounds_mean"),
    ]
    assert (hand["kind"], hand["rows"], hand["columns"]) == ("random walls", 3, 4)
    assert hand["mazes"] == hand["stopped"] == hand["same_answer"] == hand["same_moves"] == 60
    assert 40 < hand["way_out"] < 60 and hand["rounds_mean"] > 20
    # The program with the order of the cells makes other moves in some mazes, and finds
    # another way in fewer of them.
    assert 20 < hand["other_moves"] < 60 and hand["other_moves"] <= hand["other_answer"] < 60
    # The mazes are the first ones of the set, and a run has the limit of the module.
    some = maze.random_mazes(60, 3, 4, maze.SEED)
    assert [(call[1], call[2]) for call in calls] == [(shared.ROUNDS, 2)] * 2
    assert all((call[0] == some).all() for call in calls)
    assert [call[3] for call in calls] == [maze.DIRECTIONS, maze.CELL_ORDER]
    whole = real(train.FastKernel(model), some, None, 2)
    assert whole["same_moves"] == 60 and round(whole["rounds_mean"], 1) == hand["rounds_mean"]
    # The other kind of model: the same runs, with the two programs the other way round.
    calls.clear()
    (learned,) = train.compare(model, 60, 3, "learned")
    assert [call[3] for call in calls] == [maze.CELL_ORDER, maze.DIRECTIONS]
    assert [call[2] for call in calls] == [3, 3]
    assert (learned["same_moves"], learned["other_moves"]) == (hand["other_moves"], 60)
    assert (learned["same_answer"], learned["other_answer"]) == (hand["other_answer"], 60)
    # With a limit below the rounds of a search, the run counts as not stopped.
    monkeypatch.setattr(shared, "ROUNDS", 3)
    (short,) = train.compare(model, 7, 2, "hand")
    assert calls[-1][1] == 3 and short["mazes"] == 7 and short["stopped"] < 7
    monkeypatch.undo()
    # `compare` is the largest number of the mazes of a set: a set with fewer mazes has
    # each of them. A smaller maze is in the corner of the grid of the model.
    monkeypatch.setattr(train, "sets_of", lambda size: (("random walls", 2, 3, 12),))
    (capped,) = train.compare(model, 40, 2, "hand")
    assert capped["mazes"] == capped["same_moves"] == 12 and capped["rows"] == 2
    (fewer,) = train.compare(model, 5, 2, "hand")
    assert fewer["mazes"] == 5
    monkeypatch.setattr(train, "sets_of", lambda size: (("corridors", 3, 5, 9),))
    with pytest.raises(ValueError, match="not larger than the rows and columns"):
        train.compare(model, 5, 2, "hand")


def test_the_lines_of_the_script_of_the_training(scripts, model, monkeypatch, capsys):
    """Trainings that are made up: a table that is not the hand-written one, a chain that
    is not solved, a chain of the sizes of a smaller model, and the arguments."""
    train = scripts["train"]
    hands = {
        ("maze", name): trained.hand(model, "maze", trained.block_of("maze", name))
        for names in BLOCKS.values()
        for name in names
    }
    calls, compared = [], []

    def facts_of(solved):
        facts = []
        for chain in inner.ANSWER_MAZE:
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5}
            fact |= {"exact": chain.name in solved}
            if chain.name in solved:
                tried = [{"seed": 0, "fits": False, "stopped": "the stage of move"}]
                tried += [{"seed": 1000, "fits": False, "wrong": 0}]
                tried += [{"seed": 2000, "fits": True, "wrong": 3}]
                fact |= {"tried": tried + [{"seed": 3000, "fits": True, "wrong": 0}]}
                fact |= {"answers": {"links": 34, "known": False}, "examples": 7}
                fact |= {"small_examples": 9, "small": {"rows": 3}}
                fact |= {"teacher_examples": 11, "teacher_seen": 4, "teacher_test_seen": 0}
                fact |= {"test_examples": 3, "test_seen": 2}
            else:
                fact |= {"failed": "made up"}
            facts.append(fact)
        return facts

    def made_up(size, model, tasks, chains, **options):
        calls.append((size, tasks, chains, options))
        solved = list(BLOCKS) if options["seed"] == 0 else ["arrived"]
        learned = {("maze", name): hands["maze", name] for one in solved for name in BLOCKS[one]}
        if options["seed"] == 0:
            table = np.array(learned["maze", "enters"])
            row, column = np.argwhere(table != 0)[0]
            table[row, column] += 1
            learned["maze", "enters"] = table
        return learned, facts_of(solved)

    def stub(model, count, threads, kind):
        compared.append((model, count, threads, kind))
        return [{"kind": "made up"}]

    monkeypatch.setattr(inner, "train", made_up)
    monkeypatch.setattr(train, "compare", stub)
    arguments = ("seeds=0,3", "lesson=30", "random=7", "device=cuda")
    head, *lines = run(train, monkeypatch, capsys, *arguments, "compare=5", "threads=3")
    assert head == "small size, random 7, device cuda, lesson 30, compare 5"
    # The two chains of the maze, with no state with few causes.
    for (size, tasks, chains, options), seed in zip(calls, (0, 3), strict=True):
        assert size == SIZE and tasks == ("maze",) and chains == {"maze": inner.ANSWER_MAZE}
        assert options == {"searches": 30, "random": 7, "few": 0, "seed": seed, "device": "cuda"}
    lines = [json.loads(line) for line in lines]
    assert len(lines) == 1 + 2 * 3
    assert lines[0] == {"model": "hand", "mazes": [{"kind": "made up"}]} | {
        "seconds": lines[0]["seconds"]
    }
    # The seed 0: each chain is solved, and the table of `enters` is not the hand-written one.
    moves, arrived, run_of = lines[1:4]
    assert moves == {"seed": 0, "chain": "moves", "method": "shared", "source": "answers"} | {
        "links": 34,
        "known": False,
        "exact": True,
        "examples": 7,
        "test_examples": 3,
        "test_seen": 2,
        "small_examples": 9,
        "teacher_examples": 11,
        "teacher_seen": 4,
        "teacher_test_seen": 0,
        "trainings": 4,
        "tried": [
            {"stopped": "the stage of move", "fits": False},
            {"fits": False, "wrong": 0},
            {"fits": True, "wrong": 3},
            {"fits": True, "wrong": 0},
        ],
        "weights": {
            name: int(np.count_nonzero(hands["maze", name])) for name in BLOCKS["moves"]
        },
        "hand": {"option": True, "move": True, "can_move": True, "enters": False},
        "seconds": 1.5,
    }
    assert arrived["hand"] == {"arrived": True} and arrived["weights"] == {"arrived": 12}
    assert run_of == {"seed": 0, "model": "learned", "solved": 2, "blocks": 5} | {
        "hand_edges": False,
        "mazes": [{"kind": "made up"}],
        "seconds": run_of["seconds"],
    }
    # The model of the run of the seed has the table of the training, and that of the
    # first run is the hand-written model. Each has the program of its kind.
    assert [one[1:] for one in compared] == [(5, 3, "hand"), (5, 3, "learned")]
    block = trained.block_of("maze", "enters")
    assert (trained.hand(compared[0][0], "maze", block) == hands["maze", "enters"]).all()
    changed = trained.hand(compared[1][0], "maze", block) - hands["maze", "enters"]
    assert changed.sum() == 1 and np.count_nonzero(changed) == 1
    assert train.same_edges(compared[0][0], model) and not train.same_edges(compared[1][0], model)
    # The seed 3: a chain is not solved. It has no table, and the seed has no run.
    moves, arrived, run_of = lines[4:]
    assert arrived["exact"] and arrived["hand"] == {"arrived": True}
    assert moves == {"seed": 3, "chain": "moves", "method": "shared", "source": "answers"} | {
        "exact": False,
        "failed": "made up",
        "trainings": 0,
        "tried": [],
        "weights": None,
        "hand": None,
        "seconds": 1.5,
    }
    assert run_of == {"seed": 3, "model": "learned", "solved": 1, "blocks": 1} | {
        "seconds": run_of["seconds"]
    }
    # With no comparison, no model runs.
    head, *lines = run(train, monkeypatch, capsys, "seeds=3")
    assert head == "small size, random 300000, device cpu, lesson 2000, compare 0"
    assert len(lines) == 2 and len(compared) == 2 and calls[-1][3]["searches"] == 2000
    assert all("chain" in json.loads(line) for line in lines)
    # No random state: the states of the ways are the lesson.
    run(train, monkeypatch, capsys, "random=0")
    assert calls[-1][3]["random"] == 0
    # The full size.
    built = []
    monkeypatch.setattr(shared, "build", lambda *sizes: built.append(sizes) or model)
    head, *lines = run(train, monkeypatch, capsys, "size=full")
    assert head.startswith("full size, ") and built == [(16, 16, 50, 240, 3, inner.NET_FORM)]
    assert calls[-1][0] == FULL
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(train, monkeypatch, capsys, "size=Full")
    for name in ("few", "chains", "rounds"):
        with pytest.raises(SystemExit, match=f"The script has no argument `{name}`"):
            run(train, monkeypatch, capsys, f"{name}=3")
    count = len(calls)
    compared.clear()
    for name in ("lesson", "threads"):
        for number in (0, -1):
            with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
                run(train, monkeypatch, capsys, f"{name}={number}", "compare=5")
    for name in ("seeds", "random", "compare"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 0 or more"):
            run(train, monkeypatch, capsys, f"{name}=-1")
    # An argument that is there twice: the script would read the last one only, with no
    # check of the first. The second pair has a first number that the script refuses.
    pairs = (("seeds=0", "seeds=100"), ("lesson=0", "lesson=2000"), ("device=cpu", "device=cpu"))
    for first, second in pairs:
        name = first.split("=")[0]
        with pytest.raises(SystemExit, match=f"The argument `{name}` is there twice"):
            run(train, monkeypatch, capsys, first, "compare=5", second)
    with pytest.raises(SystemExit, match="The argument `compare` is there twice"):
        run(train, monkeypatch, capsys, "seeds=1", "seeds=2", "compare=5", "compare=5")
    # The device is one of two names. An empty name would let the module choose one.
    made = len(built)
    for name in ("", "gpu", "cuda:0", "CPU"):
        with pytest.raises(SystemExit, match="The argument `device` is cpu or cuda"):
            run(train, monkeypatch, capsys, f"device={name}", "compare=5")
    assert len(calls) == count and not compared and len(built) == made
    for name in ("cpu", "cuda"):
        head, *lines = run(train, monkeypatch, capsys, f"device={name}")
        assert f", device {name}, " in head and calls[-1][3]["device"] == name


def test_the_script_of_the_links(scripts, monkeypatch, capsys):
    """`links.py`: how often the ways of some mazes give each link of the grid. No training
    runs, and no teacher."""
    links = scripts["links"]
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(trained, "maze_steps", no_teacher)
    monkeypatch.setattr(maze, "escape", no_teacher)
    monkeypatch.setattr(inner, "train", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    drawn, real = [], inner.maze_links

    def spied(size, mazes, seed):
        drawn.append((size, mazes, seed))
        return real(size, mazes, seed)

    monkeypatch.setattr(inner, "maze_links", spied)
    head, *lines = run(links, monkeypatch, capsys, "counts=2,10,300", "draws=30")
    assert head == "small size, 3 rows, 4 columns, draws 30"
    assert drawn == [(SIZE, count, seed) for count in (2, 10, 300) for seed in range(30)]
    lines = [json.loads(line) for line in lines]
    names = ["mazes", "draws", "known", "misfits", "other", "links_least", "links_grid", "seconds"]
    assert all(list(line) == names for line in lines)
    assert [line["mazes"] for line in lines] == [2, 10, 300]
    for line in lines:
        assert line["draws"] == 30 == line["known"] + line["misfits"] + line["other"]
        assert line["links_grid"] == 34 and 0 < line["links_least"] <= 34
    # With 2 mazes the ways are too few, and with 300 they give each link in each draw.
    assert lines[0]["known"] == 0 and lines[0]["links_least"] < 10
    assert lines[2] == lines[2] | {"known": 30, "misfits": 0, "other": 0, "links_least": 34}
    assert lines[0]["links_least"] < lines[1]["links_least"] <= 34
    # Each count is the count of the lessons of its kind.
    for line in lines:
        found = [real(SIZE, line["mazes"], seed) for seed in range(30)]
        assert line["misfits"] == sum("failed" in one for one in found)
        assert line["known"] == sum("failed" not in one and one["facts"]["known"] for one in found)
        least = []
        for seed in range(30):
            ways = maze_answers.planted(line["mazes"], SIZE, seed)[1]
            least.append(int(maze_answers.links(ways, 12).sum()))
        assert line["links_least"] == min(least)
    # The defaults, and the full size.
    monkeypatch.setattr(inner, "maze_links", lambda size, mazes, seed: real(SIZE, 300, seed))
    drawn.clear()
    head, *lines = run(links, monkeypatch, capsys, "draws=1")
    assert [json.loads(line)["mazes"] for line in lines] == [250, 500, 1000, 2000]
    head, *lines = run(links, monkeypatch, capsys, "size=full", "counts=3", "draws=2")
    assert head == "full size, 16 rows, 16 columns, draws 2"
    assert json.loads(lines[0])["links_grid"] == 960 == 2 * 2 * 16 * 15
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(links, monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="The script has no argument `seeds`"):
        run(links, monkeypatch, capsys, "seeds=3")
    for name in ("counts", "draws"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
            run(links, monkeypatch, capsys, f"{name}=0")
    # An argument that is there twice: the script would read the last one only, with no
    # check of the first. No lesson is made.
    drawn.clear()
    monkeypatch.setattr(inner, "maze_links", spied)
    for first, second in (("counts=5", "counts=10"), ("draws=0", "draws=3"), ("size=full",) * 2):
        name = first.split("=")[0]
        with pytest.raises(SystemExit, match=f"The argument `{name}` is there twice"):
            run(links, monkeypatch, capsys, first, second)
    assert not drawn
    head, *lines = run(links, monkeypatch, capsys, "counts=5", "draws=3")
    assert drawn == [(SIZE, 5, seed) for seed in range(3)]


# ---- The texts and the logs ----------------------------------------------------------------

CHAINS = tuple(BLOCKS)
TRAININGS = ("train_small", "train_full", "fresh_small", "fresh_full")
LOGS = ("links_small", "links_full", *TRAININGS)
SEEDS = {"train": [0, 1, 2, 3, 4, 5], "fresh": [100, 101, 102, 103, 104, 105]}
GRIDS = {"small": (3, 4), "full": (16, 16)}
# The example of the text: a maze of 3 by 4 cells, and the way of each order.
EXAMPLE = """```text
the maze          up, right, down, left      up, left, right, down
                  (hand-written model)       (order of the cells)

G # . #           G # . #                    G # . #
. . S .           4 1 S .                    2 1 S .
. . # .           3 2 # .                    . . # .
```"""


def read(name):
    """Return the command, the first line and the other lines of a log, as dictionaries."""
    command, head, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    return command, head, [json.loads(line) for line in lines]


def chains_of(name):
    """Return the lines of the chains of a log of the trainings by chain, the lines of the
    models with learned tables, and the line of the hand-written model. Each chain is
    solved, with no wrong example in a check."""
    kind, size = name.split("_")
    command, head, lines = read(name)
    seeds = ",".join(map(str, SEEDS[kind]))
    assert command == (
        f"$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python train.py size={size} seeds={seeds} "
        "device=cuda compare=2000 threads=16"
    )
    assert head == f"{size} size, random 300000, device cuda, lesson 2000, compare 2000"
    hand, *others = lines
    assert hand["model"] == "hand" and len(others) == 18
    by_chain = {chain: [one for one in others if one.get("chain") == chain] for chain in CHAINS}
    runs = [one for one in others if "model" in one]
    assert [one["seed"] for one in runs] == SEEDS[kind]
    rows, columns = GRIDS[size]
    grid = int(maze_answers.known_links(rows, columns).sum())
    for chain, some in by_chain.items():
        assert [one["seed"] for one in some] == SEEDS[kind]
        for one in some:
            assert one["exact"] and one["known"] and one["links"] == grid
            assert (one["source"], one["method"]) == ("answers", "shared")
            assert set(one["hand"]) == set(one["weights"]) == set(BLOCKS[chain])
            assert one["trainings"] == len(one["tried"]) <= inner.SHARED["tries"]
            assert one["tried"][-1] == {"fits": True, "wrong": 0}
            names = ("wrong_examples", "test_wrong_examples")
            assert all(one[key] == one[f"teacher_{key}"] == 0 for key in names)
            assert ("small_examples" in one) == (size == "full" and chain == "moves")
            assert one["test_seen"] <= one["test_examples"]
            assert one["teacher_seen"] <= one["teacher_examples"]
    return by_chain, runs, hand


def new_of(lines, kind):
    """Return the number of the examples of a check of some lines, and of those of them
    that the training does not have."""
    names = {"test": ("test",), "teacher": ("teacher", "teacher_test")}[kind]
    whole = sum(line[f"{name}_examples"] for line in lines for name in names)
    seen = sum(line[f"{name}_seen"] for line in lines for name in names)
    return whole, whole - seen


def failed_of(some, size):
    """Return the sentence of the text for the trainings of `moves` of a log that did not
    solve the chain."""
    counts, where = {"stopped": 0, "no fit": 0, "wrong": 0}, {}
    for one in some:
        for tried in one["tried"][:-1]:
            if "stopped" in tried:
                counts["stopped"] += 1
                where[tried["stopped"]] = where.get(tried["stopped"], 0) + 1
            elif tried.get("wrong"):
                counts["wrong"] += 1
            else:
                assert tried["fits"] is False
                counts["no fit"] += 1
    trainings = sum(one["trainings"] for one in some)
    first = sum(one["trainings"] == 1 for one in some)
    most = max(one["trainings"] for one in some)
    if not sum(counts.values()):
        text = f"At the {size} size the first training solves `moves` for each of the 6 seeds:"
        return f"{text} {trainings} trainings."
    kinds = []
    if counts["stopped"]:
        places = ", ".join(f"{number} at {name}" for name, number in sorted(where.items()))
        kinds.append(
            f"the module stopped {counts['stopped']} at a check, with more than a tenth of the "
            f"examples far from their targets ({places})"
        )
    if counts["no fit"]:
        kinds.append(
            f"{counts['no fit']} gave right whole numbers whose inner neurons did not fit the "
            "places of the model"
        )
    if counts["wrong"]:
        kinds.append(f"{counts['wrong']} gave whole numbers with a wrong example")
    return (
        f"At the {size} size the {trainings} trainings of `moves` of the six seeds have "
        f"{sum(counts.values())} that did not solve the chain: {', and '.join(kinds)}. The next "
        f"training of the seed followed each of them, with the same examples. The first "
        f"training solves `moves` for {first} of the 6 seeds, and no seed needed more than "
        f"{most} trainings. The module trains a chain up to 8 times."
    )


def head_of(*names):
    """Return the first row of a table of the text with these names of its columns."""
    return "| " + " | ".join(names) + " |"


# The first row of each kind of table of the text.
HEADS = {
    "links": head_of(
        "Mazes",
        "Each link of the grid",
        "A step of the test is no link: no training",
        "A link is missing and the lesson passes: a training would start",
        "Fewest links of a lesson",
    ),
    "trainings": head_of(
        "Chain", "Solved", "Trainings of each seed", "Examples of a seed", "Wrong, of all"
    ),
    "checks": head_of(
        *("Chain", "Test examples", "Wrong", "New to the chain"),
        *("Examples of the teacher", "Wrong", "New to the chain"),
    ),
    "mazes": head_of(
        *("Set", "Mazes", "With a way out", "The model stopped"),
        *("Same answer as the program", "Same moves, in order"),
        *("Same answer as the other order", "Same moves as the other order"),
    ),
    "rounds": head_of("Set", "Hand-written model", "Each of the 12 models with learned tables"),
}


def part_of(rows, title):
    """Return the lines of the part of a text with this title, up to the next part."""
    (start,) = [number for number, row in enumerate(rows) if row == title]
    more = [number for number, row in enumerate(rows) if row.startswith("## ") and number > start]
    return rows[start + 1 : more[0] if more else len(rows)]


def tables_under(rows, lead):
    """Return the tables that follow the line `lead` of a part, up to the next line that
    names a size: each table as its first row and its other rows, with no row of dashes."""
    (start,) = [number for number, row in enumerate(rows) if row == lead]
    tables, inside = [], False
    for row in rows[start + 1 :]:
        if row.startswith(("The small size", "The full size")):
            break
        if row.startswith("|"):
            if not inside:
                tables.append([])
            tables[-1].append(row)
        inside = row.startswith("|")
    assert all(set(table[1]) <= set("|-") for table in tables)
    return [(table[0], table[2:]) for table in tables]


def orders_of(grids):
    """Return counts of some mazes for the normal program with each of the two orders: the
    mazes with no way out, those with the same way, cell for cell, those with the same
    cells of the way in another order, and those with the same moves in the same order."""
    counts = {"none": 0, "way": 0, "cells": 0, "moves": 0}
    for grid in grids:
        events, others = [], []
        one, two = maze.escape(grid, events), maze.escape(grid, others, maze.CELL_ORDER)
        # The two orders agree on the mazes with a way out.
        assert (one is None) == (two is None)
        if one is None:
            counts["none"] += 1
        elif one == two:
            counts["way"] += 1
        elif sorted(one) == sorted(two):
            counts["cells"] += 1
        counts["moves"] += events == others
    return counts


def lesson_mazes(size, seed, wide=None):
    """Return the mazes of the lesson of a seed and of its test, as a set of their bytes.
    With `wide`, each maze is in the corner of a grid with the rows and columns of `wide`."""
    first = seed + 10 * trained.TASKS.index("maze")
    found = set()
    for count, start in ((2000, first), (400, first + 5)):
        for grid in maze_answers.planted(count, size, start)[0]:
            if wide is not None:
                grid = maze.fit(grid, wide.rows, wide.columns)
            found.add(grid.tobytes())
    return found


def test_the_example_of_the_text():
    """The maze of the example of the text, and the way that the program finds with each
    order of the four directions."""
    text = (FOLDER / "README.md").read_text()
    assert EXAMPLE in text
    marks = {"G": maze.GOAL, "#": maze.WALL, ".": maze.FREE, "S": maze.START}
    drawn = [line.split() for line in EXAMPLE.splitlines()[4:7]]
    grid = np.array([[marks[mark] for mark in line[:4]] for line in drawn], dtype=np.uint8)
    for place, order in ((1, maze.DIRECTIONS), (2, maze.CELL_ORDER)):
        way = maze.escape(grid, None, order)
        shown = [line[4 * place : 4 * place + 4] for line in drawn]
        cells = {int(mark): 4 * row + column for row, line in enumerate(shown)
                 for column, mark in enumerate(line) if mark.isdigit()}
        start = int(np.flatnonzero(grid.ravel() == maze.START)[0])
        goal = int(np.flatnonzero(grid.ravel() == maze.GOAL)[0])
        assert list(way) == [start, *(cells[step] for step in sorted(cells)), goal]
        # Each mark that is no step of the way is the mark of the maze.
        for row, line in enumerate(shown):
            for column, mark in enumerate(line):
                assert mark.isdigit() or marks[mark] == grid[row, column]
    assert maze.DIRECTIONS == ((-1, 0), (0, 1), (1, 0), (0, -1))
    assert maze.CELL_ORDER == ((-1, 0), (0, -1), (0, 1), (1, 0))
    assert len(maze.escape(grid)) == 6 and len(maze.escape(grid, None, maze.CELL_ORDER)) == 4


def test_the_texts_of_the_experiment_and_the_logs(scripts):
    """The numbers of `README.md` of the experiment, and of the part of the main README, are
    those of the logs."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    rows = text.splitlines()
    # Each log is a run of `runs.sh`, with its command.
    runs_text = " ".join((FOLDER / "runs.sh").read_text().replace("\\\n", " ").split())
    for name in LOGS:
        command, _, _ = read(name)
        start = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python "
        assert command.startswith(start)
        assert f"./run.sh {name} {command[len(start):]}" in runs_text
        assert f"`logs/{name}.log`" in flat
    assert runs_text.count("./run.sh ") == len(LOGS)
    logs = {name: chains_of(name) for name in TRAININGS}

    def lines_of(*names, chain=None):
        chains = CHAINS if chain is None else (chain,)
        return [line for name in names for one in chains for line in logs[name][0][one]]

    every = lines_of(*TRAININGS)
    assert len(every) == 48
    # The short result.
    trainings = sum(line["trainings"] for line in every)
    own = sum(line["examples"] for line in every)
    test = sum(line["test_examples"] for line in every)
    assert "no trial ran: 48 of 48 chains. The larger chain learns the weights of one" in flat
    # The trainings of `moves` at the full size are those of the small size again: the
    # same lesson of the small grid, and the same trainings that did not solve the chain.
    for kind in ("train", "fresh"):
        pairs = zip(
            logs[f"{kind}_small"][0]["moves"], logs[f"{kind}_full"][0]["moves"], strict=True
        )
        for one, other in pairs:
            assert one["seed"] == other["seed"] and one["examples"] == other["small_examples"]
            assert one["tried"] == other["tried"]
    moves_trainings = sum(
        line["trainings"] for line in lines_of("train_small", "fresh_small", chain="moves")
    )
    assert trainings == 2 * moves_trainings + 24
    text_of = f"the 12 seeds have {moves_trainings} different trainings of it, each run at both"
    assert f"{text_of} sizes, and the full size adds the check" in flat
    assert "**The trainings of `moves` at the full size are those of the small size.**" in flat
    assert "So the two tables above have 6 seeds of this chain, and not 12." in flat
    # Each training ran at both sizes: the lines of `moves` list each of them two times.
    listed = sum(len(line["tried"]) for line in lines_of(*TRAININGS, chain="moves"))
    assert listed == 2 * moves_trainings
    text_of = f"so each of the {moves_trainings} trainings of `moves` of the 12 seeds ran two"
    assert f"{text_of} times: the lines of the two sizes list {listed} (`tried`)." in flat
    text_of = f"So the 12 seeds have {moves_trainings} different trainings of it, and each ran"
    assert f"{text_of} at both sizes. The first training" in main
    # The links of a line of `moves` at the full size are those of the lesson of the full
    # grid. The line of the same seed at the small size has those of the lesson of the fit.
    for kind in ("train", "fresh"):
        for one in logs[f"{kind}_full"][0]["moves"]:
            assert (one["links"], one["known"]) == (960, True)
        for one in logs[f"{kind}_small"][0]["moves"]:
            assert (one["links"], one["known"]) == (34, True)
    text_of = "`links` and `known` of a line of `moves` at the full size are facts of the lesson"
    assert f"{text_of} of the larger grid, and not of the lesson that the fit has" in flat
    assert "the line of the same seed in the log of the small size has those" in flat
    assert f"0 of {own:,} wrong, and in each example of its test, 0 of {test:,} (sections" in flat
    teacher = new_of(every, "teacher")[0]
    assert f"with the targets of its rule function: 0 of {teacher:,} examples are wrong." in flat
    big = lines_of("train_full", "fresh_full", chain="moves")
    little = lines_of("train_small", "fresh_small", chain="moves")
    assert len(big) == len(little) == 12
    big_whole, big_new = new_of(big, "teacher")
    text_of = f"a grid of 16 by 16 cells, {big_new:,} of the {big_whole:,} examples of the teacher"
    text_of += " of the larger chain are new: no example of the lesson of the same seed at this"
    assert f"{text_of} size has the same values of the neurons that the chain reads." in flat
    assert "The counts are for each seed, and a state can be in the checks of two seeds" in flat
    # A count of new examples is for one seed: the random states of the teacher of the seed
    # 2 are the random states of the lesson of the seed 0, and so for their tests.
    first = 10 * trained.TASKS.index("maze")
    lesson = inner._maze_lesson(SIZE, 300, 50, 0, first + 0)
    told = inner.states_of("maze", SIZE, 30, 50, 0, first + 2, maze.CELL_ORDER)
    fresh = inner.states_of("maze", SIZE, 6, 10, 0, first + 2 + 5, maze.CELL_ORDER)
    for mine, theirs, count in ((lesson["roles"], told, 50), (lesson["fresh"], fresh, 10)):
        for name in ("here", "free", "arrive"):
            assert np.array_equal(mine[name][-count:], theirs[name][-count:])
            assert mine[name][-count:].shape == (count, 12)
    # The teacher of the same seed has other random states.
    other = inner.states_of("maze", SIZE, 30, 50, 0, first + 0, maze.CELL_ORDER)
    assert not np.array_equal(lesson["roles"]["free"][-50:], other["free"][-50:])
    text_of = "the random states of the teacher of a seed are the random states of the lesson of"
    assert f"{text_of} the seed 2 below it" in flat
    small_whole, small_new = new_of(little, "teacher")
    assert f"At the small size, 3 by 4 cells, {small_new:,} of {small_whole:,} are:" in flat
    # The chain `arrived` has the same states as `moves`, and none of them is new to it.
    for name in TRAININGS:
        pairs = zip(logs[name][0]["moves"], logs[name][0]["arrived"], strict=True)
        for one, other in pairs:
            names = ("examples", "test_examples", "teacher_examples", "teacher_test_examples")
            assert all(one[key] == other[key] for key in names)
            assert new_of([other], "teacher")[1] == new_of([other], "test")[1] == 0
            assert other["trainings"] == 1 and other["hand"] == {"arrived": True}
            assert not any(one["hand"].values())
    assert "so no example of a check is new to it" in flat
    assert "The table of `arrived` is the hand-written one for each seed, weight for" in flat
    # The model with the learned tables of each seed: the moves of the program with the
    # order of the cells, on each maze.
    compared, ways, same_way, same_moves = {}, {}, {}, {}
    maze_rows, orders, shared_with, distinct = {}, {}, {}, {}
    every_seed = SEEDS["train"] + SEEDS["fresh"]
    for size in ("small", "full"):
        _, runs, hand = logs[f"train_{size}"]
        assert logs[f"fresh_{size}"][2]["mazes"] == hand["mazes"]
        for one in (*runs, *logs[f"fresh_{size}"][1]):
            assert (one["model"], one["solved"], one["blocks"]) == ("learned", 2, 5)
            assert one["hand_edges"] is False and len(one["mazes"]) == len(hand["mazes"])
            for mine, base in zip(one["mazes"], hand["mazes"], strict=True):
                names = ("kind", "rows", "columns", "mazes", "way_out")
                assert all(mine[key] == base[key] for key in names)
                assert mine["mazes"] == mine["stopped"] == mine["same_answer"]
                assert mine["mazes"] == mine["same_moves"]
                # The program of the other order: the counts of the hand-written model.
                names = ("other_answer", "other_moves")
                assert all(mine[key] == base[key] for key in names)
        maze_rows[size] = []
        for base in hand["mazes"]:
            assert base["mazes"] == base["stopped"] == base["same_answer"] == base["same_moves"]
            name = f"{base['kind']}, {base['rows']} by {base['columns']}"
            row = f"| {name} | {base['mazes']:,} | {base['way_out']:,} | {base['stopped']:,} | "
            row += f"{base['same_answer']:,} | {base['same_moves']:,} | "
            maze_rows[size].append(f"{row}{base['other_answer']:,} | {base['other_moves']:,} |")
        # The mazes of the comparison, made again as the script makes them, and the normal
        # program with each order on them. The log counts the same answers: the mazes with
        # no way out, and those with the same cells of the way, in any order.
        model_size = {"small": SIZE, "full": FULL}[size]
        sets = scripts["train"].sets_of(model_size)
        assert [(one[0], one[1], one[2]) for one in sets] == [
            (base["kind"], base["rows"], base["columns"]) for base in hand["mazes"]
        ]
        orders[size], keys = dict.fromkeys(("none", "way", "cells", "moves"), 0), []
        for (kind, rows_of, columns, whole), base in zip(sets, hand["mazes"], strict=True):
            make = maze.corridor_mazes if kind == "corridors" else maze.random_mazes
            grids = make(min(whole, 2000), rows_of, columns, maze.SEED)
            grids = [maze.fit(grid, model_size.rows, model_size.columns) for grid in grids]
            counts = orders_of(grids)
            assert len(grids) == base["mazes"] == base["way_out"] + counts["none"]
            assert base["other_answer"] == counts["none"] + counts["way"] + counts["cells"]
            assert base["other_moves"] == counts["moves"] <= counts["way"] + counts["none"]
            for key, count in counts.items():
                orders[size][key] += count
            keys += [grid.tobytes() for grid in grids]
        # The mazes of the comparison that are a maze of the lesson of a seed, or of its
        # test: for each of the 12 seeds.
        distinct[size] = len(set(keys))
        shared_with[size] = []
        for seed in every_seed:
            mine = lesson_mazes(model_size, seed)
            shared_with[size].append(sum(key in mine for key in keys))
            if size == "full":
                # Nor is one a maze of the lesson of the small grid, in the corner.
                little = lesson_mazes(SIZE, seed, FULL)
                assert len(little) > 500 and not any(key in little for key in keys)
        compared[size] = sum(base["mazes"] for base in hand["mazes"])
        ways[size] = sum(base["way_out"] for base in hand["mazes"])
        same_way[size] = sum(base["other_answer"] for base in hand["mazes"])
        same_moves[size] = sum(base["other_moves"] for base in hand["mazes"])
    assert compared == {"small": 2000, "full": 6000}
    text_of = "on each of 6,000 mazes of the comparison at the full size, for each of the 12"
    assert f"{text_of} seeds (sections 5 and 6)" in flat
    both, none = orders["full"], orders["full"]["none"]
    assert none == 6000 - ways["full"] and same_moves["full"] == both["moves"]
    cells = both["way"] + both["cells"]
    assert same_way["full"] == none + cells and 0 < both["cells"] < both["way"]
    text_of = f"Both find a way out of the same {ways['full']:,} of the 6,000 mazes, and the same"
    text_of += f" way for {both['way']:,} of them. For {same_moves['full']:,} of the 6,000 mazes"
    assert f"{text_of} they make the same moves in the same order (section 5)." in flat
    text_of = f"as they must: {none:,} of the 6,000 mazes of the full size have none. So the"
    text_of += f" {same_way['full']:,} same answers of the two orders at the full size are these"
    assert f"{text_of} {none:,} mazes and {cells:,} mazes with a way of the same cells." in flat
    text_of = f"for {both['way']:,} of the {cells:,} mazes the two ways are the same, cell for"
    assert f"{text_of} cell, and for {both['cells']} they have the same cells in another" in flat
    assert "An **answer** is the set of the cells of the way, or that there is no way" in flat
    # The mazes of the comparison and those of the lessons.
    assert shared_with["full"] == [0] * 12 and distinct == {"small": 1710, "full": 6000}
    text_of = "At the full size none of the 6,000 is a maze of the lesson of a seed or of its"
    text_of += " test, for each of the 12 seeds, and none is a maze of the lesson of the small"
    assert f"{text_of} grid of a seed, put in the corner of the full grid." in flat
    least, most = min(shared_with["small"]), max(shared_with["small"])
    assert 0 < least < most < 2000
    text_of = f"At the small size {least} to {most} of the 2,000 are a maze of the lesson of a"
    text_of += " seed or of its test: a grid of 12 cells has few mazes, and the 2,000 are"
    assert f"{text_of} {distinct['small']:,} different ones." in flat
    # The mean number of rounds of the models of the full size.
    hand, round_rows = logs["train_full"][2], []
    for place, base in enumerate(hand["mazes"]):
        runs = (*logs["train_full"][1], *logs["fresh_full"][1])
        # Each model with learned tables is the same search: one number of rounds.
        mine = {one["mazes"][place]["rounds_mean"] for one in runs}
        assert len(mine) == 1 and len(runs) == 12
        name = f"{base['kind']}, {base['rows']} by {base['columns']}"
        round_rows.append(f"| {name} | {base['rounds_mean']:,} | {mine.pop():,} |")
    # The tables of the mazes are under the name of their size, and that of the rounds
    # follows the table of the full size.
    part = part_of(rows, "## 5. The model with the learned tables")
    assert tables_under(part, "The small size:") == [(HEADS["mazes"], maze_rows["small"])]
    assert tables_under(part, "The full size:") == [
        (HEADS["mazes"], maze_rows["full"]),
        (HEADS["rounds"], round_rows),
    ]
    assert len(maze_rows["small"]) == 1 and len(maze_rows["full"]) == len(round_rows) == 3
    # The five blocks: the neurons of the model, the weights of the hand-written tables and
    # those of the learned tables of the logs.
    for block in ("option", "move", "can_move", "enters", "arrived"):
        (row,) = [row for row in rows if row.startswith(f"| `{block}` | `")]
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        expected = []
        for size_name, size in (("full", FULL), ("small", SIZE)):
            built = shared.build(
                size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
            )
            known = trained.block_of("maze", block)
            targets, _ = trained.neurons(built, "maze", known)
            by_hand = int(np.count_nonzero(trained.hand(built, "maze", known)))
            chain = "arrived" if block == "arrived" else "moves"
            some = lines_of(f"train_{size_name}", f"fresh_{size_name}", chain=chain)
            learned = sorted({line["weights"][block] for line in some})
            span = f"{learned[0]:,}"
            if len(learned) > 1:
                span = f"{learned[0]:,} to {learned[-1]:,}"
            expected += [f"{len(targets):,}", f"{by_hand:,}", span]
        assert cells[4:] == expected
    part = part_of(rows, "## 1. The five blocks")
    (head,) = [row for row in part if row.startswith("| Block | ")]
    assert head.split(" | ")[3] == "A neuron of the hand-written model says"
    assert "no check compares what a learned inner neuron says with it" in flat
    assert "none of its four tables of `moves` is the hand-written one" in flat
    assert "so the logs do not say what a learned inner neuron says" in flat
    # The numbers of the lesson are those of the code.
    assert (maze_answers.KEEP, maze_answers.STRAYED) == (48, 0.5)
    assert "for 48 random cells of it if it has more" in flat
    text_of = "With a chance of a half, such a state gets a random part of the grid as more"
    assert f"{text_of} entered cells" in flat
    assert "so fewer than half of the states get a cell" in flat
    text_of = "One of three has the grid of the model. Each other one has a random number of rows"
    assert f"{text_of} and of columns, from 1 to those of the model" in flat
    assert "Two of them read the links." in flat and "The third reads no link." in flat
    assert "A lesson has 2,000 mazes." in flat and "300,000 more states are random" in flat
    first = logs["train_full"][0]["moves"][0]
    text_of = f"the lesson of the first seed has {first['examples']:,} states, and its test"
    assert f"{text_of} {first['test_examples']:,}." in flat
    grids = {size: int(maze_answers.known_links(*GRIDS[size]).sum()) for size in GRIDS}
    assert grids == {"small": 34, "full": 960}
    text_of = "At the full size the lesson of each seed has 960 links, and at the small size 34:"
    assert text_of in flat
    # The tables of the trainings and of the checks: a row for each chain of each log.
    expected, tried_rows, check_rows = [], {}, {}
    for name in TRAININGS:
        tried_rows[name], check_rows[name] = [], []
        for chain in CHAINS:
            some = logs[name][0][chain]
            tried = ", ".join(str(line["trainings"]) for line in some)
            counts = [line["examples"] for line in some]
            whole = sum(counts)
            row = f"| `{chain}` | 6 of 6 | {tried} | {min(counts):,} to {max(counts):,} | "
            tried_rows[name].append(f"{row}0 of {whole:,} |")
            checks, checks_new = new_of(some, "test")
            told, told_new = new_of(some, "teacher")
            row = f"| `{chain}` | {checks:,} | 0 | {checks_new:,} | {told:,} | 0 | {told_new:,} |"
            check_rows[name].append(row)
        expected += tried_rows[name] + check_rows[name]
    assert len(expected) == len(set(expected)) == 16
    for row in expected:
        assert rows.count(row) == 1
    # Each table is under the name of its size and of its log: the first six seeds in the
    # part of the trainings, and the six other seeds in their part.
    part = part_of(rows, "## 4. The trainings")
    for size in ("small", "full"):
        name, lead = f"train_{size}", f"The {size} size"
        tried = [(HEADS["trainings"], tried_rows[name])]
        assert tables_under(part, f"{lead} (`logs/{name}.log`):") == tried
        assert tables_under(part, f"{lead}:") == [(HEADS["checks"], check_rows[name])]
    part = part_of(rows, "## 6. Six seeds that no trial ran")
    for size in ("small", "full"):
        name = f"fresh_{size}"
        assert tables_under(part, f"The {size} size (`logs/{name}.log`):") == [
            (HEADS["trainings"], tried_rows[name]),
            (HEADS["checks"], check_rows[name]),
        ]
    # No other row of these tables: one more row starts with the name of a chain, that of
    # the block `arrived` in the table of the blocks.
    assert sum(row.startswith(f"| `{chain}` | ") for row in rows for chain in CHAINS) == 17
    # The trainings that did not solve their chain: each one is a training of `moves`.
    assert inner.SHARED["tries"] == 8 and inner.SHARED["give_up"] == 0.1
    firsts, most = {}, 0
    for name in ("train_small", "fresh_small"):
        some = logs[name][0]["moves"]
        assert failed_of(some, "small") in flat
        firsts[name] = sum(line["trainings"] == 1 for line in some)
        most = max(most, max(line["trainings"] for line in some))
    assert "At the full size the trainings of `moves` are these again (section 4)" in flat
    small_first = firsts["train_small"] + firsts["fresh_small"]
    text_of = f"Over the 12 seeds of this text, the first training solves `moves` for {small_first}"
    assert f"{text_of}, and no seed needed more than {most} trainings." in flat
    assert "The full size has the same trainings of this chain, so it adds no seed" in flat
    assert "This is a count of these seeds, and no promise for another one." in flat
    text_of = f"The first training solves it for {small_first} of the 12 seeds, and no seed"
    assert f"{text_of} needed more than {most}: a count of these seeds" in main
    # The seconds of the two chains of a seed.
    seconds = {}
    for size in ("small", "full"):
        seconds[size] = [
            sum(logs[name][0][chain][place]["seconds"] for chain in CHAINS)
            for name in (f"train_{size}", f"fresh_{size}")
            for place in range(6)
        ]
    text_of = f"need {min(seconds['small']):.0f} to {max(seconds['small']):.0f} seconds at the"
    text_of += f" small size and {min(seconds['full']):.0f} to {max(seconds['full']):.0f} seconds"
    assert f"The two chains of a seed {text_of} at the full size" in flat
    assert "This is the sum of `seconds` of the two lines of a seed." in flat
    assert "So it is no time of a whole run, and no time of the fit alone." in flat
    # The settings of the chains: those of the chain with the teacher, and the source.
    moves, arrived = inner.ANSWER_MAZE
    (known,) = inner.SHARED_CHAINS["maze"]
    # The sites of `moves` come from the links since a later step: with the links of a
    # grid they are its cells, with the classes of the rows and the columns.
    assert moves == dataclasses.replace(known, source="answers", sites="links")
    assert (moves.steps, moves.small, known.sites) == (20_000, SIZE, None)
    assert (arrived.name, arrived.sites, arrived.inner) == ("arrived", "one", ())
    assert "20,000 steps, shared weights with the cells as the sites, and a training" in flat
    # The chain `arrived` has the numbers of a chain that names none. Its block had a
    # training of its own with the teacher, with other numbers.
    plain = inner.Chain("arrived", (), ("arrived",))
    assert (arrived.steps, arrived.cost) == (plain.steps, plain.cost) == (10_000, 0.001)
    assert arrived.tries is None and inner.SHARED["tries"] == 8
    old = inspect.signature(trained.learn).parameters
    assert trained.TRAINING["steps"] == old["steps"].default == 3000
    assert old["cost"].default == 0.0001
    text_of = "(`trained.py`: 3,000 steps, and a cost of 0.0001 for the size of a weight)"
    assert text_of in flat
    assert "10,000 steps, a cost of 0.001, and up to 8 trainings" in flat
    # How many mazes the links need.
    for name, size in (("links_small", "small"), ("links_full", "full")):
        command, head, lines = read(name)
        rows_of, columns = GRIDS[size]
        assert head == f"{size} size, {rows_of} rows, {columns} columns, draws 40"
        enough, link_rows = None, []
        for line in lines:
            assert line["draws"] == 40 == line["known"] + line["misfits"] + line["other"]
            assert line["links_grid"] == grids[size] >= line["links_least"]
            row = f"| {line['mazes']:,} | {line['known']} of 40 | {line['misfits']} | "
            row += f"{line['other']} | {line['links_least']:,} of {line['links_grid']:,} |"
            assert rows.count(row) == 1
            link_rows.append(row)
        # The table of a size is under its name and its log.
        part = part_of(rows, "## 3. How many mazes the links need")
        lead = f"The {size} size, {rows_of} by {columns} cells (`logs/{name}.log`):"
        assert tables_under(part, lead) == [(HEADS["links"], link_rows)]
        for line in reversed(lines):
            if line["known"] != 40:
                break
            enough = line["mazes"]
        assert enough is not None and enough <= 2000
        if size == "full":
            assert f"With {enough:,} mazes or more at the full size, and with" in flat
            risky = [line for line in lines if line["other"]]
            assert risky
            listed = "; ".join(
                f"with {line['mazes']:,} mazes, {line['other']} of 40" for line in risky
            )
            assert f"Some pass it: {listed}. A training would start with them" in flat
        else:
            assert f"and with {enough:,} or more at the small size, each of the 40" in flat
    assert "With 2,000 mazes, each of 40 draws gives each of the 960 links of the full grid" in flat
    # A lesson with a missing link that passes: what says so, and what reads it.
    assert "The facts of the lesson have `known`, which is false then" in flat
    assert "so it knows the grid, and no step of the method reads it" in flat
    assert "and a chain counts as solved with no look at this check" in flat
    # The mazes of the test of a lesson are not all other mazes: those of the seed 0 that
    # are mazes of its training too, with the same way. And they are the first mazes of the
    # training of the seed 5.
    lesson = 10 * trained.TASKS.index("maze")
    own = {}
    for name, size in (("small", SIZE), ("full", FULL)):
        quiz, paths = maze_answers.planted(2000, size, lesson)
        other, other_paths = maze_answers.planted(400, size, lesson + 5)
        keys = {one.tobytes() + way.tobytes() for one, way in zip(quiz, paths, strict=True)}
        again = [
            one
            for one, way in zip(other, other_paths, strict=True)
            if one.tobytes() + way.tobytes() in keys
        ]
        own[name] = len(again)
        if name == "full":
            # Each is a maze of a smaller grid: its last row or its last column is walls.
            for one in again:
                assert (one[-1] == maze.WALL).all() or (one[:, -1] == maze.WALL).all()
        later, later_paths = maze_answers.planted(2000, size, lesson + 5)
        assert np.array_equal(later[:400], other)
        assert all(np.array_equal(a, b) for a, b in zip(later_paths, other_paths, strict=False))
    text_of = f"At the small size {own['small']} of the 400 mazes of the test of the seed 0 are"
    assert f"{text_of} mazes of its training too, with the same way" in flat
    assert f"At the full size {own['full']} are, each in a smaller grid." in flat
    assert "the test of the seed 0 has the first 400 mazes of the training of the seed 5" in flat
    # The part of the main README.
    assert "### The maze from mazes and their ways out" in main
    text_of = f"and 0 of its {teacher:,} examples are wrong. At the full size, {big_new:,} of the"
    text_of += f" {big_whole:,} examples of the teacher of `moves` are new to the chain"
    assert text_of in main
    assert "no example of the lesson of the same seed at this size has the same values" in main
    text_of = f"The two orders find a way out of the same {ways['full']:,} of these mazes, and"
    assert f"{text_of} the same way, cell for cell, for {both['way']:,} of them." in main
    (half,) = [line for line in read("links_full")[2] if line["mazes"] == 500]
    text_of = f"with 500 mazes at the full size, {half['other']} of 40 lessons do. A fact of the"
    assert f"{text_of} lesson that compares the links with the grid says so" in main
    assert "which is new for the maze: each earlier training of it had the targets of the" in main
    assert "first one of this repository" not in main
    assert "The target of `arrived` reads no link" in main
    assert "Two tests read the logs in `experiments/maze_ways/logs/` or the text of" in main
    assert "The chain of the maze had it then: the next part is for it." in main
    # What is still by hand, against the two limits.
    assert "**Limit 1: a teacher gives the targets.**" in text
    assert "**Limit 2: people choose the layout.**" in text
    assert "the classes of its shared weights come from the rows and the columns" in flat
    assert "**The lesson is not free of the grid either.**" in text
    assert "**New, and by hand:** the settings of the chain `arrived`." in flat
    assert "One more thing is new for the maze and is no gain" in flat
    # What the logs cannot show is named as a report.
    assert "This is a report of how the runs were made" in flat
    assert "the six logs are from an earlier copy of the code" in flat
    text_of = "In what a run computes, the code of this text differs from the copy in one call."
    assert text_of in flat
    # The order of the directions of the runs of the scripts is a tuple, and the teacher of
    # the check of a chain of the maze gets the order of the cells.
    pairs = scripts["train"].ORDERS.values()
    assert all(isinstance(order, tuple) for pair in pairs for order in pair)
    assert isinstance(maze.CELL_ORDER, tuple) and isinstance(maze.DIRECTIONS, tuple)
