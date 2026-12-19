"""Tests of the experiment `experiments/guess_causes`: the scripts, and the texts against the
logs of the runs."""

import importlib.util
import json
import sys
import types

import numpy as np
import pytest

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, choice, trained
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "guess_causes"
BEFORE = "$ CUDA_VISIBLE_DEVICES= PYTHONPATH=../../src python"


@pytest.fixture(scope="module")
def scripts():
    """The two scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("count", "model"):
        spec = importlib.util.spec_from_file_location(f"guess_causes_{name}", FOLDER / f"{name}.py")
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


def run(script, monkeypatch, capsys, *arguments):
    """Run a script with arguments and return the lines of its output."""
    monkeypatch.setattr(sys, "argv", [f"{script.__name__}.py", *arguments])
    script.main()
    return capsys.readouterr().out.splitlines()


def read(name):
    """Return the command of a log, its first line of text, and its other lines as facts."""
    command, head, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    return command, head, [json.loads(line) for line in lines]


def test_the_script_of_the_count(scripts, monkeypatch, capsys):
    few = ("lesson=200", "puzzles=200", "states=200", "tried=3", "least=10", "clear=2.5")
    # The seeds that the script gives to the count, in their order.
    real, given = answers.choice_costs, []

    def noted(quiz, grids, found, order, seed, *others, **numbers):
        given.append(seed)
        return real(quiz, grids, found, order, seed, *others, **numbers)

    monkeypatch.setattr(answers, "choice_costs", noted)
    head, *lines = run(scripts["count"], monkeypatch, capsys, "size=small", "seeds=0,4", *few)
    monkeypatch.setattr(answers, "choice_costs", real)
    # The count of a check has the seed plus 1,000: random numbers of its own. With those
    # of the count of the training, its puzzles with few clues would have the same empty
    # cells.
    assert given == [0, 1000, 4, 1004] and scripts["count"].CHECK == 1000
    for seeds in ("seeds=0,1000", "seeds=-1", "seeds=2,1004"):
        with pytest.raises(SystemExit, match="A seed is from 0 to 999"):
            run(scripts["count"], monkeypatch, capsys, "size=small", seeds, *few)
    numbers = answers.CHOICE | {"puzzles": 200, "states": 200, "tried": 3, "least": 10}
    assert head == f"small size, {numbers | {'clear': 2.5}}"
    lines = [json.loads(line) for line in lines]
    # A count for the puzzles of each seed, and one for the puzzles of its check.
    assert [(line["seed"], line["fresh"]) for line in lines] == [
        (0, False),
        (0, True),
        (4, False),
        (4, True),
    ]
    other = {"puzzles": 200, "states": 200, "tried": 3, "least": 10, "clear": 2.5}
    for seed, pair in ((0, lines[:2]), (4, lines[2:])):
        quiz, grids = answers.puzzles_of(2, 200, seed=seed)
        found, _ = answers.causes(grids, 2)
        for fresh, line in zip((False, True), pair, strict=True):
            if fresh:
                quiz, grids = answers.puzzles_of(2, 200, seed=seed, fresh=True)
            mine = seed + 1000 if fresh else seed
            first, facts = answers.choice_costs(quiz, grids, found, 2, mine, **other)
            assert line["causes"] == 64 and line["known"] and line["seconds"] >= 0
            assert {name: line[name] for name in facts} == facts and line["order"] == first
            assert facts["few_clues"] and facts["capped_before"] == 0
        # With the seed of the training, the count of the check is another one.
        same = answers.choice_costs(quiz, grids, found, 2, seed, **other)[1]
        assert same != {name: pair[1][name] for name in same}
    assert lines[0]["gaps"] != lines[1]["gaps"] and lines[0]["gaps"] != lines[2]["gaps"]
    with pytest.raises(SystemExit, match="no argument `order`"):
        run(scripts["count"], monkeypatch, capsys, "size=small", "order=2")


def test_the_script_of_the_model(scripts, monkeypatch, capsys):
    model = scripts["model"]
    assert model.orders_of("all") == choice.orders()
    assert model.orders_of("open,place,cell,both/both,cell,place,open") == [
        ("open", "place", "cell", "both"),
        choice.CLASSES,
    ]
    with pytest.raises(ValueError, match="each of these names one time"):
        model.orders_of("open,place")
    # A correct grid with the clues, and four grids with one fault each. Two digits of a
    # row and of one box change places: only two columns are wrong. Two digits of a column
    # and of one box change places: only two rows are wrong. A grid with correct rows and
    # columns and wrong boxes. A correct grid that does not have a clue.
    grid = np.array([1, 2, 3, 4, 3, 4, 1, 2, 2, 1, 4, 3, 4, 3, 2, 1])
    clues = np.where(np.arange(16) % 3 == 2, grid, 0)
    columns, rows = grid.copy(), grid.copy()
    columns[[0, 1]] = columns[[1, 0]]
    rows[[0, 4]] = rows[[4, 0]]
    boxes = np.array([1, 2, 3, 4, 2, 3, 4, 1, 3, 4, 1, 2, 4, 1, 2, 3])
    other = clues.copy()
    other[2] = 4
    grids, given = [grid, columns, rows, boxes, grid], [clues, clues, clues, 0 * clues, other]
    for mine, one in zip(grids[:4], given[:4], strict=True):
        assert (mine[one > 0] == one[one > 0]).all()
    assert model.correct(grids, given, 2).tolist() == [True, False, False, False, False]

    orders = "orders=both,cell,place,open/open,cell,both,place"
    arguments = ("size=small", "puzzles=60", "seed=3", orders, "compare=25", "threads=2")
    head, *lines = run(model, monkeypatch, capsys, *arguments)
    assert head == "small size, 60 puzzles, 0 left out, seed 3, limit 4000000"
    present, first, second = (json.loads(line) for line in lines)
    assert present["classes"] is None and "compared" not in present
    assert first["classes"] == list(choice.CLASSES)
    assert second["classes"] == ["open", "cell", "both", "place"]
    for line in (present, first, second):
        assert line["puzzles"] == line["stopped"] == line["right"] == 60
        assert line["guesses"] >= line["backs"] >= 0 and line["rounds"] > 60 * 16
        assert 0 < line["y_active"] < line["x_active"] < 1
    assert present["same_answer"] == 60 and (present["neurons"], first["neurons"]) == (
        build(2).count,
        build(2, classes=choice.CLASSES).count,
    )
    assert first["weights"] == len(build(2, classes=choice.CLASSES).gx_weight)
    for line in (first, second):
        assert line["compared"] == line["same_guesses"] == 25
    assert (first["guesses"], first["rounds"]) != (second["guesses"], second["rounds"])
    # A limit of rounds that no run reaches the end with: no run stopped, and none is right.
    head, *lines = run(model, monkeypatch, capsys, "size=small", "puzzles=10", "limit=20")
    assert head.endswith("limit 20")
    for line in map(json.loads, lines):
        assert line["stopped"] == line["right"] == 0 and line["rounds"] == 200
    with pytest.raises(SystemExit, match="no argument `classes`"):
        run(model, monkeypatch, capsys, "size=small", "classes=all")
    # With this limit, the run of the present model on the last puzzle does not stop by
    # itself, and that of the other model does, with the same digits: it is no run with the
    # answer of the present model.
    lines = run(model, monkeypatch, capsys, "size=small", "puzzles=7", "limit=116")[1:]
    old, new = map(json.loads, lines)
    assert (old["stopped"], old["same_answer"]) == (4, 4)
    assert (new["stopped"], new["right"], new["same_answer"]) == (5, 5, 4)
    whole = run(model, monkeypatch, capsys, "size=small", "puzzles=7", "limit=117")[1:]
    assert [json.loads(line)["same_answer"] for line in whole] == [5, 5]
    # The kernel gets some puzzles at a time: the result is the same.
    monkeypatch.setattr(model, "PART", 7)
    head, *again = run(model, monkeypatch, capsys, *arguments)
    for one, two in zip(lines := list(map(json.loads, again)), (present, first, second)):
        assert {**one, "seconds": 0} == {**two, "seconds": 0}
    assert len(lines) == 3
    # Each puzzle of the file, with a made-up file.
    table = trained.sudoku_puzzles(9, 3, 0)[0]
    monkeypatch.setattr(data, "load_train", lambda file: types.SimpleNamespace(clues=table))
    head, *lines = run(model, monkeypatch, capsys, "size=full", "puzzles=all", "limit=300")
    assert head == "full size, 9 puzzles: the whole file, limit 300"
    assert [json.loads(line)["puzzles"] for line in lines] == [9, 9]


def test_the_puzzles_of_a_run_of_the_model_leave_out_those_of_the_checks(scripts, monkeypatch):
    model = scripts["model"]
    # A made-up file of 6,000 puzzles: the first four cells of the puzzle of the line n have
    # the four digits of n. The checks of `count.py` have 300 puzzles here.
    monkeypatch.setattr(data, "TRAIN_PUZZLES", 6000)
    monkeypatch.setattr(model, "LESSON", 300)
    table = np.zeros((6000, 9, 9), dtype=np.int64)
    table[:, 0, :4] = np.arange(6000)[:, None] // 10 ** np.arange(4) % 10
    # The answers of the file have a 9 in the last cell, and the puzzles a 0.
    full = table.copy()
    full[:, 8, 8] = 9
    file = types.SimpleNamespace(clues=table, solutions=full)
    monkeypatch.setattr(data, "load_train", lambda name: file)

    def lines_of(puzzles):
        return (puzzles[:, :4] * 10 ** np.arange(4)).sum(axis=1)

    whole, none = model.check_puzzles(1000, 0, ())
    lines = lines_of(whole)
    assert none == 0 and whole.shape == (1000, 81) and not whole[:, 4:].any()
    # Each puzzle is of the second half of the file, and no puzzle comes two times.
    assert lines.min() >= 3000 and (np.diff(lines) > 0).all()
    # The puzzles of the checks with the seeds 0 and 2: `answers.puzzles_of` for a check.
    checks = [lines_of(answers.puzzles_of(3, 300, seed, fresh=True)[0]) for seed in (0, 2)]
    used = np.concatenate(checks)
    assert used.min() >= 3000 and 100 < np.isin(lines, used).sum() < 300
    some, out = model.check_puzzles(1000, 0, (0, 2))
    assert out == np.isin(lines, used).sum() and some.shape == (1000 - out, 81)
    assert np.array_equal(lines_of(some), lines[~np.isin(lines, used)])
    # The puzzles of a training are of the first half: the run has none of them.
    first = lines_of(answers.puzzles_of(3, 300, 0)[0])
    assert first.max() < 3000 and not np.isin(lines, first).any()
    # Another seed of the run has other puzzles.
    assert not np.array_equal(model.check_puzzles(1000, 1, ())[0], whole)
    # A run whose puzzles are all puzzles of a check has no puzzle left.
    empty, out = model.check_puzzles(300, 0, (1000,))
    assert empty.shape == (0, 81) and out == 300
    monkeypatch.setattr(sys, "argv", ["model.py", "size=full", "puzzles=300", "skip=1000"])
    with pytest.raises(SystemExit, match="No puzzle is left"):
        model.main()


def test_the_texts_of_the_experiment_and_the_logs():
    flat = " ".join((FOLDER / "README.md").read_text().split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    rows = (FOLDER / "README.md").read_text().splitlines()
    # Each run of `runs.sh` has a log, and each log is of such a run.
    commands = {}
    for line in (FOLDER / "runs.sh").read_text().splitlines():
        if line.startswith("./run.sh"):
            _, name, *words = line.split()
            commands[name] = " ".join(words)
    assert sorted(commands) == sorted(path.stem for path in (FOLDER / "logs").glob("*.log"))
    logs = {name: read(name) for name in commands}
    for name, (command, _, _) in logs.items():
        assert command == f"{BEFORE} {commands[name]}", name

    def share(new, old):
        return f"{100 * (1 - new / old):.1f}%"

    def named(order):
        return ", ".join(f"`{name}`" for name in order)

    # The count at 81 cells: each of the 6 counts gives one order, with the causes of the
    # rules of Sudoku, which the answers gave.
    _, head, count = logs["count_full"]
    assert head == f"full size, {answers.CHOICE}"
    order = list(choice.CLASSES)
    assert [(line["seed"], line["fresh"]) for line in count] == [
        (seed, fresh) for seed in range(3) for fresh in (False, True)
    ]
    searches, nearest, means, errors = 0, [], [], []
    for line in count:
        assert line["order"] == order and line["known"] and line["causes"] == 324
        assert (line["puzzles"], line["states"], line["capped"]) == (1000, 8000, 0)
        assert not line["few_clues"] and line["capped_puzzles"] == 0
        means.append(line["gaps"]["cell-place"]["gap"])
        errors.append(line["gaps"]["cell-place"]["error"])
        gap = line["gaps"]["cell-place"]
        where = "second half" if line["fresh"] else "first half"
        row = f"| {line['seed']} | {where} | {line['kept']:,} | {gap['gap']:.4f} |"
        assert f"{row} {gap['error']:.4f} | {abs(gap['gap']) / gap['error']:.1f} |" in rows
        # The classes `cell` and `place` are the nearest two, and 3 errors apart or more.
        far = [abs(one["gap"]) / one["error"] for one in line["gaps"].values()]
        assert min(far) == abs(gap["gap"]) / gap["error"] > 3
        nearest.append(sorted(far)[1])
        searches += line["first_guesses"]
    assert f"Each of the 6 counts gives the order {named(order)}." in flat
    words = f"Each other two classes are {int(min(nearest))} errors or more apart in each"
    assert f"{words} count." in flat and min(nearest) > 20
    words = f"reached its limit of 20,000 guesses: none of the {searches:,} searches of a first"
    assert f"{words} guess, and none of the 6,000 searches of the step 1." in flat
    # The six counts read other puzzles, and their means are no more apart than the error
    # of one count says.
    spread = float(np.std(means, ddof=1))
    words = f"their six means of the table have a standard deviation of {spread:.4f}: no more"
    assert f"{words} than the error of one count." in flat and spread < min(errors)
    costs = [count[0]["classes"][name]["cost"] for name in order]
    words = ", ".join(f"{cost:.2f} for `{name}`" for name, cost in zip(order, costs, strict=True))
    assert f"the mean of the logarithm of the cost is {words}." in flat and costs == sorted(costs)
    # The count at 16 cells.
    _, head, small = logs["count_small"]
    assert head == f"small size, {answers.CHOICE}" and all(line["few_clues"] for line in small)
    assert [(line["seed"], line["fresh"]) for line in small] == [
        (seed, fresh) for seed in range(3) for fresh in (False, True)
    ]
    cheaper = {"both-cell": "cell", "both-place": "both", "both-open": "open"}
    cheaper |= {"cell-place": "cell", "cell-open": None, "place-open": "open"}
    for line in small:
        assert line["order"] is None and line["causes"] == 64 and line["known"]
        assert {name: fact["first"] for name, fact in line["gaps"].items()} == cheaper
        assert line["capped"] == line["capped_puzzles"] == 0 and line["states"] == line["kept"]
        assert line["capped_before"] == line["guesses_before"] == 0
    words = "Each of the 6 counts gives no order: none says which of `cell` and `open` is"
    words += " cheaper. The 5 other answers are the same in each count: `cell` and `open` are"
    assert f"{words} cheaper than `both` and `place`, and `both` is cheaper than `place`." in flat
    assert "- **The counts of 16 cells give no order**, and the answers that they do" in flat
    # The two counts of a seed are not one count. (`test_the_script_of_the_count` reads the
    # seeds that the script gives to the count.)
    for one, two in zip(count[::2] + small[::2], count[1::2] + small[1::2], strict=True):
        assert (one["seed"], one["fresh"], two["fresh"]) == (two["seed"], False, True)
        assert one["gaps"] != two["gaps"]

    # The model: the neurons of the table, and the sizes of the two models.
    model, present = build(3, classes=choice.CLASSES), build(3)
    for count_, names, text in (
        (1, ("two_up", "three_up", "four_up"), "The candidates of a cell less"),
        (1, ("two_places", "three_places", "four_places"), "The places of a digit in a row"),
        (2, ("in_open", "no_pair", "cell_pair", "cell_only"), "Four marks of a candidate."),
        (3, ("absent",), "1 if no candidate has one of the 1, 2, 3 or 4 best classes."),
        (4, ("pick",), "1 for each candidate of the best class that a candidate has."),
        (4, ("pick_over",), "0. Between two rests: what `pick` has above 1."),
        (4, ("can_branch",), "1 if a candidate has a class: there is a guess."),
        (5, ("cell_pick",), "The number of the picked candidates of a cell."),
        (6, ("first_cell",), "1 if no cell before this one has a picked candidate."),
        (7, ("branch",), "1 for the guess."),
    ):
        size = sum(model.groups[name].size for name in names)
        start = f"| {count_} | {', '.join(f'`{name}`' for name in names)} | {size:,} | {text}"
        assert sum(row.startswith(start) for row in rows) == 1, names
    _, head, (old, new) = logs["model_full"]
    assert (old["classes"], new["classes"]) == (None, order)
    assert (new["neurons"], new["weights"]) == (model.count, len(model.gx_weight))
    assert (old["neurons"], old["weights"]) == (present.count, len(present.gx_weight))
    words = f"With the order of the count, the model has {model.count:,} neurons and"
    words += f" {len(model.gx_weight):,} weights between them (the edges of gx), and the present"
    assert f"{words} model {present.count:,} and {len(present.gx_weight):,}." in flat
    words = f"{100 * new['x_active']:.2f}% of its neurons have an input above 0 in a round and"
    words += f" {100 * new['y_active']:.2f}% an output above 0, and in the present model"
    assert f"{words} {100 * old['x_active']:.2f}% and {100 * old['y_active']:.2f}%." in flat

    # The model with each of the 24 orders.
    _, head, (base, *lines) = logs["orders_full"]
    assert head == f"full size, {base['puzzles']} puzzles, 8 left out, seed 0, limit 1000000"
    assert base["classes"] is None and [tuple(line["classes"]) for line in lines] == choice.orders()
    assert {line["neurons"] for line in lines} == {model.count}
    weights = [line["weights"] for line in lines]
    words = f"Each order has the same number of neurons, and {min(weights):,} to"
    assert f"{words} {max(weights):,} weights." in flat and min(weights) < max(weights)
    for line in (base, *lines):
        assert line["stopped"] == line["right"] == line["same_answer"] == line["puzzles"] == 1992
        name = "the present model" if line["classes"] is None else named(line["classes"])
        row = f"| {name} | 1,992 | 1,992 | {line['guesses']:,} | {line['backs']:,} |"
        assert f"{row} {line['rounds']:,} |" in rows
    words = f"ran the model with each order on {base['puzzles']:,} puzzles of the second half of"
    assert f"{words} `data/train.csv`, with a limit of 1,000,000 rounds for a puzzle" in flat
    best = min(lines, key=lambda line: line["backs"])
    assert best["classes"] == order
    assert sum(line["backs"] == best["backs"] for line in lines) == 1
    words = f"The order of the count, {named(order)}, takes back the fewest guesses:"
    assert f"{words} {share(best['backs'], base['backs'])} fewer than the present model." in flat
    fewer = sum(line["backs"] < base["backs"] for line in lines)
    assert f"{fewer} of the 24 orders take back fewer guesses than the present model." in flat
    opened = [line["backs"] / base["backs"] for line in lines if line["classes"][0] == "open"]
    assert {f"{times:.0f}" for times in opened} == {"27"}
    assert "The 6 orders with `open` first take back 27 times the guesses of the present" in flat
    place = [line for line in lines if line["classes"][0] == "place"]
    assert len({(line["guesses"], line["backs"], line["rounds"]) for line in place}) == 1
    # The rows of the table are in the order of the guesses taken back.
    backs = [int(row.split("|")[5].replace(",", "")) for row in rows if "| 1,992 | 1,992 |" in row]
    assert len(backs) == 25 and backs[1:] == sorted(backs[1:])
    words = f"the {base['puzzles']:,} puzzles took {best['seconds']} seconds with the model of"
    assert f"{words} this order and {base['seconds']} seconds with the present model." in flat
    # The puzzles of the runs, counted again: the lines of the file that a run has. The
    # count needs no file.
    half, end = answers.most_puzzles(3), data.TRAIN_PUZZLES
    used = np.concatenate([answers.dataset_lines(2000, seed, half, end) for seed in range(3)])
    assert f"({len(np.unique(used)):,} different puzzles)" in flat

    def lines_of(count, seed):
        chosen = answers.dataset_lines(count, 1000 + seed, half, end)
        return chosen[~np.isin(chosen, used)]

    few = lines_of(2000, 0)
    assert len(few) == base["puzzles"]
    shared = int(np.isin(few, lines_of(200_000, 0)).sum())
    assert f"{shared} of these puzzles are also in the first run of part 5." in flat

    # The model with the order of the count, for three seeds.
    gains, rounds, compared, outs, different = [], [], [], [], []
    for seed, name in enumerate(("model_full", "model_full_seed1", "model_full_seed2")):
        _, head, (old, new) = logs[name]
        puzzles = old["puzzles"]
        out = int(head.split(" puzzles, ")[1].split(" left out")[0])
        assert head == f"full size, {puzzles} puzzles, {out} left out, seed {seed}, limit 4000000"
        assert puzzles + out == (200_000 if seed == 0 else 20_000)
        different.append(lines_of(puzzles + out, seed))
        assert len(different[-1]) == puzzles
        assert (old["classes"], new["classes"]) == (None, order)
        for kind, line in (("present", old), ("four causes", new)):
            assert line["stopped"] == line["right"] == line["same_answer"] == puzzles
            row = f"| {seed} | {puzzles:,} | {kind} | {puzzles:,} | {line['guesses'] / puzzles:.2f}"
            row += f" | {line['backs'] / puzzles:.2f} | {line['rounds'] / puzzles:.2f} |"
            assert row in rows
        assert new["compared"] == new["same_guesses"] == (2000 if seed == 0 else 500)
        gains.append(share(new["backs"], old["backs"]))
        rounds.append(share(new["rounds"], old["rounds"]))
        compared.append(f"{new['compared']:,}")
        outs.append(f"{out:,}")
    words = "The model with the four causes takes back {}, {} and {} fewer guesses, and it"
    words = words.format(*gains) + " needs {}, {} and {} fewer rounds.".format(*rounds)
    assert words in flat
    words = "In the first {}, {} and {} puzzles of the three runs, each guess of the model and"
    assert words.format(*compared) in flat
    assert "The runs left out {}, {} and {} puzzles that the checks".format(*outs) in flat
    different = len(np.unique(np.concatenate(different)))
    assert f"they have {different:,} different puzzles in all." in flat
    assert different < 199_391 + 19_941 + 19_925
    # Each puzzle of the file: a check that each search ends with a right answer.
    _, head, (old, new) = logs["model_all"]
    whole = old["puzzles"]
    assert head == f"full size, {whole} puzzles: the whole file, limit 4000000"
    assert whole == data.TRAIN_PUZZLES and (old["classes"], new["classes"]) == (None, order)
    for line in (old, new):
        assert line["stopped"] == line["right"] == line["same_answer"] == line["puzzles"] == whole
    words = f"Both models also ran on each of the {whole:,} puzzles of `data/train.csv`"
    assert words in flat
    # The line of the present model has the numbers of its stored run on the whole file.
    stored = json.loads((REPO_DIR / "results" / "backtracking" / "summary.json").read_text())
    stored = stored["all"]
    assert (stored["puzzles"], stored["solved"], stored["no_stop"]) == (whole, whole, 0)
    for name, mine in (("guesses", "guesses"), ("taken_back", "backs"), ("rounds", "rounds")):
        assert round(stored[name]["mean"] * whole) == old[mine]
    words = f"The model takes back {new['backs'] / whole:.2f} guesses for a puzzle and the"
    words += f" present model {old['backs'] / whole:.2f}, and it needs"
    words += f" {new['rounds'] / whole:.2f} rounds for a puzzle and the present model"
    assert f"{words} {old['rounds'] / whole:.2f}." in flat
    assert f"On each of the {whole:,} puzzles of the file, the model ends with a right" in flat
    words = f"On each of the {whole:,} puzzles of `train.csv`, this form ends with a right"
    assert f"{words} answer." in main
    # The short result, and the same numbers in the main text.
    _, _, (old, new) = logs["model_full"]
    puzzles = old["puzzles"]
    words = f"On {puzzles:,} puzzles of the second half of `data/train.csv`, it"
    words += f" takes back {new['backs'] / puzzles:.2f} guesses for a puzzle, and the present"
    words += f" model {old['backs'] / puzzles:.2f}: {gains[0]} fewer. It needs {rounds[0]} fewer"
    assert f"{words} rounds, and each answer is right." in flat
    words = "6 of 6 counts at 81 cells give the same order. In a run of 1,992 puzzles with each"
    assert f"{words} of the 24 orders, the model with this order takes back the fewest" in flat
    words = "In a run of 1,992 puzzles with each of the 24 orders of the classes, the model with"
    assert f"{words} this order takes back the fewest guesses." in main
    words = f"This form has {model.count:,} neurons. On {puzzles:,} puzzles of the second half"
    words += f" of `train.csv`, it takes back {new['backs'] / puzzles:.2f} guesses for a puzzle"
    words += f" and the model above {old['backs'] / puzzles:.2f} ({gains[0]} fewer), it needs"
    assert f"{words} {rounds[0]} fewer rounds, and each answer is right." in main
    assert "6 of 6 counts at 81 cells give the same order." in main
    assert "One test reads the logs in `experiments/guess_causes/logs/`, and one" in main

    # The small model: each guess of each run is that of the program.
    _, head, (base, *lines) = logs["model_small"]
    assert head == "small size, 2000 puzzles, 0 left out, seed 0, limit 4000000"
    assert [tuple(line["classes"]) for line in lines] == choice.orders()
    for line in (base, *lines):
        assert line["stopped"] == line["right"] == 2000
    assert all(line["compared"] == line["same_guesses"] == 2000 for line in lines)
    words = f"The present model makes {base['guesses']:,} guesses and takes back {base['backs']};"
    guesses = [line["guesses"] for line in lines]
    words += f" the orders make {min(guesses):,} to {max(guesses):,} guesses, and"
    assert f"{words} {sum(line['backs'] > 0 for line in lines)} of them take guesses back." in flat
