"""Tests of the experiment `experiments/sites_from_data`: the script of the count, and the
texts against the logs of the runs."""

import dataclasses
import importlib.util
import json

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import inner, maze, maze_answers, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "sites_from_data"
SIZE = inner.SMALL_SIZES
FULL = shared.Sizes(3, **shared.BASE)


@pytest.fixture(scope="module")
def grids():
    """The script of the count as a module, under a name of its own."""
    path = FOLDER / "grids.py"
    spec = importlib.util.spec_from_file_location("sites_from_data_grids", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def test_the_count_of_the_grids(grids, monkeypatch, capsys):
    """The script of the count: how often the links of the ways of a lesson give the rows
    and the columns of the grid, with no teacher and no training."""
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(trained, "maze_steps", no_teacher)
    monkeypatch.setattr(maze, "escape", no_teacher)
    monkeypatch.setattr(inner, "train", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    monkeypatch.setattr(inner, "_maze_roles", no_teacher)
    drawn, real = [], inner.maze_moves

    def spied(size, mazes, seed):
        drawn.append((size, mazes, seed))
        return real(size, mazes, seed)

    monkeypatch.setattr(inner, "maze_moves", spied)
    head, *lines = run(grids, monkeypatch, capsys, "counts=2,50,300", "draws=30")
    assert head == "small size, 3 rows, 4 columns, draws 30"
    assert drawn == [(SIZE, count, seed) for count in (2, 50, 300) for seed in range(30)]
    lines = [json.loads(line) for line in lines]
    kinds = ["grid", "failed", "no_grid", "other"]
    assert all(list(line) == ["mazes", "draws", *kinds, "rule", "seconds"] for line in lines)
    assert [line["mazes"] for line in lines] == [2, 50, 300]
    for line in lines:
        assert line["draws"] == 30 == sum(line[kind] for kind in kinds)
        assert line["rule"] <= line["grid"]
    # With 2 mazes the ways are too few. With 50, some lessons have the grid and some fail
    # a check. With 300, each lesson has the grid and the rule.
    assert lines[0]["grid"] == 0 and lines[0]["failed"] > 20
    assert min(lines[1][kind] for kind in ("grid", "failed")) >= 1
    assert lines[2] == lines[2] | {"grid": 30, "failed": 0, "no_grid": 0, "other": 0, "rule": 30}
    # Each count is the count of the lessons of its kind. A lesson that passes its checks
    # has the grid if it has each link of the grid, and no grid with fewer links.
    whole = maze_answers.known_links(3, 4)
    known = maze_answers.known_moves(3, 4)
    for line in lines:
        counts, rule = dict.fromkeys(kinds, 0), 0
        for seed in range(30):
            quiz, ways = maze_answers.planted(line["mazes"], SIZE, seed)
            links = maze_answers.links(ways, 12)
            found = maze_answers.moves(quiz, ways)
            others = maze_answers.planted(max(1, line["mazes"] // 5), SIZE, seed + 5)
            if maze_answers.misfits(others[1], links) or maze_answers.misfit_steps(*others, found):
                counts["failed"] += 1
            elif np.array_equal(links, whole):
                counts["grid"] += 1
                rule += maze_answers.same_moves(found, known)
            else:
                assert links.sum() < whole.sum()
                counts["no_grid"] += 1
        assert {kind: line[kind] for kind in kinds} == counts and line["rule"] == rule

    # Links that are a grid with other rows and columns than the model has: a line of 12
    # cells. The kind of such a lesson is `other`.
    line = np.zeros((12, 12), dtype=bool)
    path = [0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11]
    line[path[:-1], path[1:]] = line[path[1:], path[:-1]] = True
    fact = {"links": line, "facts": {"rule": False}}
    monkeypatch.setattr(inner, "maze_moves", lambda size, mazes, seed: fact)
    assert grids.kind_of(SIZE, 5, 0) == ("other", False)
    broken = whole.copy()
    broken[0, 1] = broken[1, 0] = False
    fact = {"links": broken, "facts": {"rule": True}}
    assert grids.kind_of(SIZE, 5, 0) == ("no_grid", False)
    fact = {"links": whole, "facts": {"rule": True}}
    assert grids.kind_of(SIZE, 5, 0) == ("grid", True)
    fact = {"failed": "made up"}
    assert grids.kind_of(SIZE, 5, 0) == ("failed", False)

    # The defaults, and the full size.
    monkeypatch.setattr(inner, "maze_moves", lambda size, mazes, seed: real(SIZE, 300, seed))
    head, *lines = run(grids, monkeypatch, capsys, "draws=1")
    assert [json.loads(line)["mazes"] for line in lines] == [250, 500, 1000, 2000]
    monkeypatch.setattr(inner, "maze_moves", real)
    head, *lines = run(grids, monkeypatch, capsys, "size=full", "counts=3", "draws=2")
    assert head == "full size, 16 rows, 16 columns, draws 2"
    assert json.loads(lines[0]) | {"seconds": 0} == {
        "mazes": 3, "draws": 2, "grid": 0, "failed": 2, "no_grid": 0, "other": 0, "rule": 0,
        "seconds": 0,
    }
    # Lessons of the full size that pass: the script compares the positions that the links
    # give with those of 16 rows and 16 columns. The lesson of the seed 1 has a rule that
    # is too narrow, and that of the seed 2 the links of the small size.
    asked = []

    def passing(size, mazes, seed):
        asked.append((size, mazes, seed))
        rows, columns = (3, 4) if seed == 2 else (size.rows, size.columns)
        return {"links": maze_answers.known_links(rows, columns), "facts": {"rule": seed != 1}}

    monkeypatch.setattr(inner, "maze_moves", passing)
    head, line = run(grids, monkeypatch, capsys, "size=full", "counts=7", "draws=4")
    assert json.loads(line) | {"seconds": 0} == {
        "mazes": 7, "draws": 4, "grid": 3, "failed": 0, "no_grid": 0, "other": 1, "rule": 2,
        "seconds": 0,
    }
    assert asked == [(FULL, 7, seed) for seed in range(4)] and (FULL.rows, FULL.columns) == (16, 16)
    monkeypatch.setattr(inner, "maze_moves", real)
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(grids, monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="The script has no argument `seeds`"):
        run(grids, monkeypatch, capsys, "seeds=3")
    for name in ("counts", "draws"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
            run(grids, monkeypatch, capsys, f"{name}=0")
    # An argument that is there twice is an error: the first one would have no effect.
    with pytest.raises(SystemExit, match="The argument `draws` is there twice"):
        run(grids, monkeypatch, capsys, "draws=0", "counts=5", "draws=2")


OLD = {
    "maze_small": ("maze_ways", "train_small"),
    "maze_full": ("maze_ways", "train_full"),
    "formulas_small": ("formula_answers", "train_small"),
    "formulas_full": ("formula_answers", "train_full"),
}
COUNTS = {"small": "5,10,20,50,100,300,2000", "full": "100,250,500,1000,2000,4000"}
START = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python "


def read(folder, name):
    """Return the command of a log, its first line of text, and its other lines as facts."""
    command, head, *lines = (folder / "logs" / f"{name}.log").read_text().splitlines()
    return command, head, [json.loads(line) for line in lines]


def plain(value):
    """Return a line of a log without its seconds."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items() if "seconds" not in key}
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value


def table_after(rows, start):
    """Return the lines of the first table after the line that starts with `start`,
    without its two lines of heads. There is one such line."""
    (place,) = [number for number, row in enumerate(rows) if row.startswith(start)]
    first = next(number for number in range(place, len(rows)) if rows[number].startswith("|"))
    assert not [row for row in rows[place + 1 : first] if row.startswith("#")]
    last = first
    while last < len(rows) and rows[last].startswith("|"):
        last += 1
    return rows[first + 2 : last]


def test_the_logs_of_the_trainings_are_those_of_the_experiments_before():
    """The four logs of the trainings: each line is the line of the log of the maze or of
    the formulas but for its seconds, and each chain is solved."""
    whole, solved = 0, 0
    for name, (folder, old_name) in OLD.items():
        command, head, lines = read(FOLDER, name)
        old_command, old_head, old = read(REPO_DIR / "experiments" / folder, old_name)
        assert command == old_command.replace("python train.py", f"python ../{folder}/train.py")
        assert command != old_command and head == old_head
        chains = 2 if folder == "maze_ways" else 4
        assert len(lines) == len(old) == 1 + 6 * (chains + 1)
        for new, before in zip(lines, old, strict=True):
            assert "seconds" in new and plain(new) == plain(before)
        found = [line for line in lines if "chain" in line]
        assert len(found) == 6 * chains and all(line["exact"] for line in found)
        # The seeds 0 to 5: a lesson of the maze then has a seed from 10 to 15, one of
        # the 40 draws of the count of the grids.
        assert " seeds=0,1,2,3,4,5 " in command
        assert sorted({line["seed"] for line in found}) == list(range(6))
        # A line says that the links or the causes of its lesson are those of the rule,
        # and the teacher finds no wrong example after the training.
        for line in found:
            assert line["known"] is True and line["source"] == "answers"
            assert line["teacher_examples"] > 0 and line["teacher_test_examples"] > 0
            assert line["teacher_wrong_examples"] == line["teacher_test_wrong_examples"] == 0
        whole, solved = whole + len(lines), solved + len(found)
    assert (whole, solved) == (100, 72)
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    text = " ".join((FOLDER / "README.md").read_text().split())
    assert f"Each of the {whole} lines is the line of the log before but for its seconds" in text
    assert f"and each of the {solved} chains is solved (section 5)." in text
    assert f"Each of the {whole} lines is the line of the log there but for its seconds" in text
    assert f"The logs have {solved} lines of a chain, and each chain is solved." in text
    assert "A line has counts, and no site and no weight." in text
    # The same lines are the same logs: the texts do not say that the trainings are the same.
    assert "**The logs of the trainings came out the same.** Four logs of trainings" in text
    assert "## 5. The logs of the trainings came out the same" in text
    assert "The logs of the trainings came out the same. Four logs of" in main
    assert "The trainings are the same" not in text and "The trainings are the same" not in main
    # The text says which code made the logs: no test can check this report.
    assert "The two logs of the counts are of the code of this text." in text
    assert "The four logs of the trainings are from an earlier copy of it" in text
    assert "finds no wrong example in a line." in text
    # The seed of a lesson: 10 times the number of the task more than that of its training.
    # So the lessons of the trainings of the maze are 6 of the 40 draws of the count.
    offset = 10 * trained.TASKS.index("maze")
    assert offset == 10
    text_of = "A training of the maze with the seed s has the lesson of the seed"
    assert f"{text_of} s + {offset}:" in text
    number = trained.TASKS.index("maze")
    assert "`inner.train` adds 10 times the number of the task, and the maze is" in text
    assert f"and the maze is the task number {number}." in text
    assert f"with the seeds 0 to 5, are the draws {offset} to {offset + 5} of these 40." in text
    # The list of what differs from the copy that made the logs, and that no run shows it.
    assert "the code of this text differs from the copy in these things:" in text
    # A second run of the four trainings with the code of the text: a report, as the first.
    text_of = "After the last change the four trainings ran again with the code of this text"
    assert f"{text_of}, on the same graphics card, and each of the {whole} lines of the" in text
    assert "The logs of this folder are those of the first runs." in text
    # The lesson of the small sizes of a training at the full size.
    by_maze = {chain.name: chain for chain in inner.ANSWER_MAZE}
    assert by_maze["moves"].small == inner.SMALL_SIZES and by_maze["moves"].sites == "links"
    assert "It is the lesson of the training at the small size with the same seed" in text
    assert not [chain for chain in inner.ANSWER_FORMULAS if chain.sites == "causes" and chain.small]
    assert "The two chains of the formulas with these sites have one lesson each." in text
    assert f"each of the {whole} lines is the line there but for its seconds. A line has" in main
    # The minutes that the lines of the four logs report, and those of the whole runs.
    minutes = sum(
        line.get("seconds", 0) for name in OLD for line in read(FOLDER, name)[2]
    ) / 60
    assert 57 < minutes < 58
    ends = "about 70 minutes with one graphics card and 16 threads."
    assert f"{ends} The lines of their logs have {round(minutes)} minutes of it." in text
    runs = " ".join(line.lstrip("# ") for line in (FOLDER / "runs.sh").read_text().splitlines())
    assert "about 70 minutes with one graphics card and 16 threads." in runs


def test_the_texts_of_the_experiment_and_the_logs():
    """The numbers of `README.md` of the experiment, and of the part of the main README, are
    those of the logs."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    rows = text.splitlines()
    # Each log is a run of `runs.sh`, with its command.
    runs_text = " ".join((FOLDER / "runs.sh").read_text().replace("\\\n", " ").split())
    names = ("grids_small", "grids_full", *OLD)
    for name in names:
        command = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0]
        assert command.startswith(START)
        assert f"./run.sh {name} {command[len(START):]}" in runs_text
        assert f"`logs/{name}.log`" in flat
    assert runs_text.count("./run.sh ") == len(names) == 6

    # The count of the grids, next to the count of the steps of `experiments/fewer_targets`.
    heads = {
        "small": "The small size, 3 rows and 4 columns (`logs/grids_small.log`):",
        "full": "The full size, 16 rows and 16 columns (`logs/grids_full.log`):",
    }
    before, no_grid, still, narrow, lessons = 0, 0, 0, [], 0
    for size, numbers in COUNTS.items():
        command, head, lines = read(FOLDER, f"grids_{size}")
        assert command == f"{START}grids.py size={size} counts={numbers} draws=40"
        steps = REPO_DIR / "experiments" / "fewer_targets"
        old_command, old_head, old = read(steps, f"steps_{size}")
        assert old_command == f"{START}steps.py size={size} counts={numbers} draws=40"
        assert head == old_head
        expected = []
        for line, step in zip(lines, old, strict=True):
            assert line["mazes"] == step["mazes"] and line["draws"] == step["draws"] == 40
            assert line["grid"] + line["failed"] + line["no_grid"] + line["other"] == 40
            assert line["other"] == 0
            # The two checks of a lesson are those of the count of the steps.
            assert line["failed"] == step["no_links"] + step["strays"]
            assert line["rule"] == step["rule"] <= line["grid"]
            now = line["grid"] - line["rule"]
            assert step["other"] == line["no_grid"] + now
            expected.append(
                f"| {line['mazes']:,} | {line['failed']} of 40 | {line['no_grid']} | "
                f"{line['grid']} | {line['rule']} | {step['other']} and {now} |"
            )
            before, no_grid, still = before + step["other"], no_grid + line["no_grid"], still + now
            narrow += [(size, line["mazes"])] if now else []
            lessons += 40
            if line["mazes"] == 2000:
                assert line["grid"] == line["rule"] == 40
        assert rows.count(heads[size]) == 1 and table_after(rows, heads[size]) == expected
    assert (before, no_grid, still, lessons) == (15, 11, 4, 520) and narrow == [("small", 50)]
    assert f"{before} lessons of {lessons} passed with a wrong rule. With {no_grid} of them" in flat
    narrow_text = f"The other {still} pass with the grid of the model, and their steps have more"
    assert f"{narrow_text} in common than the rule: they still pass." in flat
    (half,) = [line for line in read(FOLDER, "grids_full")[2] if line["mazes"] == 500]
    text_of = f"With 500 mazes at the full size, {half['no_grid']} of 40 lessons passed both checks"
    assert f"{text_of} with a link missing." in flat
    (fifty,) = [line for line in read(FOLDER, "grids_small")[2] if line["mazes"] == 50]
    assert fifty["grid"] - fifty["rule"] == still
    text_of = f"With 50 mazes at the small size, {fifty['grid']} of 40 lessons pass both checks"
    assert f"{text_of} with the grid of the model. In {still} of these {fifty['grid']}, the" in flat
    assert "The log does not say what." in flat
    # A count is of the lessons of one size, and of those that pass their checks.
    # Each of the two tables has this head for its last column.
    assert text.count("| Passes with a wrong lesson, before and now |\n|---|") == 2
    assert "A count is of the lessons of one size." in flat
    assert "**No lesson that passed its checks gave another grid.**" in flat
    assert "A lesson that fails a check is counted as failed, and the script does not look" in flat
    script = " ".join((FOLDER / "grids.py").read_text().split())
    assert "A count is of the lessons of one size." in script
    assert "The script does not look at its links." in script
    assert "With 2,000 mazes, each of 40 draws at each size gives the grid of the model" in flat
    assert "The script has a count for it (`other`), and it is 0 in each line." in flat
    text_of = f"{before} lessons of {lessons} passed with a wrong rule. With {no_grid} of them"
    assert f"{text_of} the links are no grid" in main
    text_of = f"The other {still} pass with the grid of the model and with more in common than"
    assert f"{text_of} the rule: they still pass." in main

    # The example of the text: the cell 6 of a grid of 3 rows and 4 columns.
    links = maze_answers.known_links(3, 4)
    corners = np.flatnonzero(links.sum(axis=1) == 2).tolist()
    assert corners == [0, 3, 8, 11]
    assert "The corners are 0, 3, 8 and 11." in flat

    def far(start):
        seen, edge = {start: 0}, [start]
        while edge:
            cell = edge.pop(0)
            for other in np.flatnonzero(links[cell]).tolist():
                if other not in seen:
                    seen[other] = seen[cell] + 1
                    edge.append(other)
        return seen

    first, second = far(0), far(3)
    assert (first[6], second[6], first[3]) == (3, 2, 3)
    assert "From the corner 0 the cell 6 is 3 links away, and from the corner 3 it is 2" in flat
    assert "The corners 0 and 3 are 3 links apart." in flat
    assert maze_answers.grid_of(links)[6].tolist() == [1, 2]
    assert "(3 - 2 + 3) / 2 = 2 steps along the line from 0 to 3, and (3 + 2 - 3) / 2 = 1" in flat
    assert "step away from it: the row 1 and the column 2." in flat
    # The record of a task has 9 fields, the ninth since `experiments/other_regions`, and
    # the chains have the sites that the text names.
    assert len(dataclasses.fields(inner.Problems)) == 9
    assert dataclasses.fields(inner.Problems)[-1].name == "teacher"
    assert "a record of 9 fields" in flat and "with 9 fields:" in flat
    assert "A later experiment, `experiments/other_regions`, added the ninth" in flat
    assert "`experiments/other_regions` does this for a Sudoku with other regions." in flat
    assert "a record of 9 fields (`inner.Problems`)" in main
    sites = {
        (task, chain.name): chain.sites
        for task, chains in inner.COST_CHAINS.items()
        for chain in chains
    }
    assert sites["maze", "moves"] == "links"
    assert sites["sat", "values"] == sites["sat", "writes"] == "causes"
    assert (sites["sat", "conflict"], sites["sudoku", "writes"]) == ("clauses", "digits")
    by_name = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
    assert by_name["guess"].sites == "cells"
    # The sites that the order of the neurons gives: the digits repeat in a group (the rest
    # of a division), and the cells and the clauses do not.
    repeats = {key: repeat for key, (_, repeat) in inner.COUNTED.items()}
    assert repeats["sudoku", "digits"] and not repeats["sudoku", "cells"]
    assert not repeats["sat", "clauses"]
    assert "the neuron number i is of the cell number i divided by the number of the digits" in flat
    assert "and its digit is the rest of this division." in flat
    # What the sites still read of the model, and what a person still gives.
    assert "Two checks read them (`inner._link_sites`):" in flat
    assert "a person still gives the rows and the columns, for a refusal." in flat
    assert "Links that are no grid, or a grid of another form, give the chain no training" in main
    assert "A person wrote this form, and in it the two literals of a variable are a cause" in flat
    assert "(`inner.LITERAL_GROUPS`, `inner.CAUSE_GROUPS`)" in flat
    assert inner.LITERAL_GROUPS == ("alive", "force", "false", "trail")
    assert inner.CAUSE_GROUPS == ("pick", "decide", "undecide")
    # `problems` of a training is a table from a task to a record, and one chain has none.
    assert '(`problems`, as in `{"sat": record}`)' in flat
    assert "(`inner._cost_chain`), and `problems` does not reach it." in flat
    assert "`inner.train` takes a table from a task to such a record (`problems`)" in main
    # The texts of the three experiments before say that this one moves what they left.
    notes = {
        "maze_ways": (
            "gets the grid by hand (section 7). A later experiment, "
            "`experiments/sites_from_data`, reads the rows and the columns from the links.",
            "this is not done here. A later experiment, `experiments/sites_from_data`, does it.",
        ),
        "formula_answers": (
            "here they do not. A later experiment, `experiments/sites_from_data`, takes the "
            "variables from the causes of the answers.",
        ),
        "fewer_targets": (
            "A person gives the rows and the columns for that. A later experiment, "
            "`experiments/sites_from_data`, reads them from the links.",
        ),
    }
    for folder, sentences in notes.items():
        other = " ".join((REPO_DIR / "experiments" / folder / "README.md").read_text().split())
        assert all(other.count(sentence) == 1 for sentence in sentences), folder
    # No line of the text is longer than 100 characters, but a line of a table.
    assert not [row for row in rows if len(row) > 100 and not row.startswith("|")]
