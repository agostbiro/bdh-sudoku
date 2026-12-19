"""Tests of the experiment `experiments/fewer_targets`: the scripts, and the texts against
the logs of the runs."""

import dataclasses
import importlib.util
import json

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import inner, maze, maze_answers, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "fewer_targets"
SIZE = inner.SMALL_SIZES
FULL = shared.Sizes(3, **shared.BASE)


@pytest.fixture(scope="module")
def scripts():
    """The scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("readers", "steps"):
        path = FOLDER / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"fewer_targets_{name}", path)
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


@pytest.fixture(scope="module")
def model():
    """The small model with the net of the module, with the hand-written weights."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, inner.NET_FORM)


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def taught_groups():
    """Each group of neurons that a chain of the model with the net teaches: its task, its
    chain with the method, its block, its name, and the role that gives its targets. The
    chain with the method "cost" has no such role."""
    return [
        (
            task,
            chain.name,
            chain.method,
            name,
            target,
            None if chain.method == "cost" else trained.block_of(task, name).value or target,
        )
        for task, chains in inner.COST_CHAINS.items()
        for chain in chains
        for name in chain.taught
        for target in trained.block_of(task, name).targets
    ]


COUNTS_OF_GROUPS = {
    "groups": 17,
    "cost": 3,
    "targets": 14,
    "roles": 11,
    "hand": 13,
    "inner": 1,
    "names": ["sat.force"],
}


def test_the_readers_of_the_groups_with_a_target(scripts, model, monkeypatch, capsys):
    readers = scripts["readers"]
    head, *lines = run(readers, monkeypatch, capsys)
    assert head == f"small size, {model.count} neurons"
    *groups, last = [json.loads(line) for line in lines]
    assert last == COUNTS_OF_GROUPS
    names = ["task", "chain", "method", "block", "group", "role", "neurons", "hand", "learned"]
    assert all(list(line) == [*names, "inner"] for line in groups)
    # Each group that a chain teaches, one time.
    expected = taught_groups()
    assert len(set(expected)) == len(expected) == 17
    assert [tuple(line[name] for name in names[:6]) for line in groups] == expected
    # The chain of the guess has the method "cost": no example gives a neuron of its
    # three groups a target, and a hand-written neuron reads each of them.
    cost = [line for line in groups if line["method"] == "cost"]
    assert [(line["task"], line["chain"], line["group"]) for line in cost] == [
        ("sudoku", "guess", "level"),
        ("sudoku", "guess", "pick"),
        ("sudoku", "guess", "pick_over"),
    ]
    assert all(line["role"] is None and line["hand"] for line in cost)
    assert [chain.name for chain in inner.COST_CHAINS["sudoku"] if chain.method == "cost"] == [
        "guess"
    ]
    # An example gives each neuron of each other group a target. Two groups of a block
    # with a role of its own have their targets from this one role: three such pairs.
    told = [line for line in groups if line["method"] != "cost"]
    assert len(told) == 14 and all(line["method"] == "shared" for line in told)
    roles = {}
    for line in told:
        roles.setdefault((line["task"], line["role"]), []).append(line["group"])
    assert len(roles) == 11
    assert {key: found for key, found in roles.items() if len(found) > 1} == {
        ("sudoku", "causes"): ["elim", "trail"],
        ("maze", "enters"): ["visit", "step"],
        ("sat", "falsify"): ["false", "trail"],
    }
    assert sum(bool(line["hand"]) for line in told) == 13
    # The lines of the script are the lines of the log of the run, at this size.
    stored = (FOLDER / "logs" / "readers_small.log").read_text().splitlines()
    assert stored[1:] == [head, *lines]
    by_name = {f"{line['task']}.{line['group']}": line for line in groups}
    for name, line in by_name.items():
        assert line["neurons"] == np.asarray(model.groups[name]).size
        assert line["inner"] == (not line["hand"])
        assert all(way in ("input", "gate", "memory") for way, _ in line["hand"])
        assert all(way == "input" for way, _ in line["learned"])
    # The one group that no hand-written neuron reads: the learned block `writes` of SAT
    # reads it, and nothing else does.
    force = by_name["sat.force"]
    assert force["hand"] == [] and force["inner"]
    assert force["learned"] == [["input", "sat.false"], ["input", "sat.trail"]]
    group = np.asarray(model.groups["sat.force"]).ravel()
    out = np.isin(model.gx_source, group)
    targets, sources = trained.neurons(model, "sat", trained.block_of("sat", "writes"))
    assert out.any() and np.isin(model.gx_target[out], targets).all()
    assert np.isin(group, sources).all()
    for edges in (model.gy_value, model.gs_key, model.gs_value):
        assert not np.isin(edges, group).any()
    # A hand-written neuron reads each other group. By an input weight: the neurons of
    # the control read `can_move` of the maze.
    assert by_name["maze.can_move"]["hand"] == [
        ["input", "failed"],
        ["input", "pop"],
        ["input", "push"],
    ]
    # By a gate and by the memory of the synapses: `visit` of the maze.
    visit = by_name["maze.visit"]["hand"]
    assert ["gate", "maze.free"] in visit and ["memory", "synapses"] in visit
    # A group with a learned reader and a hand-written one needs its target too.
    naked = by_name["sudoku.naked"]
    assert naked["hand"] == [["input", "sudoku.answer"]] and not naked["inner"]
    assert naked["learned"] == [["input", "sudoku.elim"], ["input", "sudoku.trail"]]
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(readers, monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="The script has no argument `seeds`"):
        run(readers, monkeypatch, capsys, "seeds=3")
    with pytest.raises(SystemExit, match="The argument `size` is there twice"):
        run(readers, monkeypatch, capsys, "size=large", "size=small")


def test_the_readers_of_the_full_size_are_those_of_the_log(scripts, monkeypatch, capsys):
    """The lines of the script at the full size are the lines of the log of the run, and
    the groups and their readers are those of the small size."""
    head, *lines = run(scripts["readers"], monkeypatch, capsys, "size=full")
    stored = (FOLDER / "logs" / "readers_full.log").read_text().splitlines()
    assert stored[1:] == [head, *lines] and json.loads(lines[-1]) == COUNTS_OF_GROUPS
    small = (FOLDER / "logs" / "readers_small.log").read_text().splitlines()[2:]
    assert len(small) == len(lines) == 18
    for line, other in zip(lines[:-1], small[:-1], strict=True):
        line, other = json.loads(line), json.loads(other)
        assert line["neurons"] >= other["neurons"]
        assert line | {"neurons": 0} == other | {"neurons": 0}


def test_a_new_reader_by_hand_ends_the_one_group(scripts, model):
    """The count follows the edges of the model: with one more edge from a neuron of
    `force` of SAT to a hand-written neuron, no group is left."""
    readers = scripts["readers"]
    lines = readers.readers(model)
    assert [line["group"] for line in lines if line["inner"]] == ["force"]
    force = int(np.asarray(model.groups["sat.force"]).ravel()[0])
    push = int(np.asarray(model.groups["push"]).ravel()[0])
    # An input weight, a gate, and a synapse of the memory: each one is a reader by hand.
    more = {
        "input": {"gx_source": force, "gx_target": push, "gx_weight": 1.0},
        "gate": {"gy_value": force, "gy_target": push, "gy_weight": 1.0},
        "memory": {"gs_key": force, "gs_value": push},
    }
    for way, edges in more.items():
        changed = dataclasses.replace(
            model, **{name: np.append(getattr(model, name), value) for name, value in edges.items()}
        )
        again = {f"{line['task']}.{line['group']}": line for line in readers.readers(changed)}
        assert not again["sat.force"]["inner"], way
        reader = "synapses" if way == "memory" else "push"
        assert again["sat.force"]["hand"] == [[way, reader]]
        assert not any(line["inner"] for line in again.values())
        # Each other line is as it was.
        for line in lines:
            name = f"{line['task']}.{line['group']}"
            assert name == "sat.force" or again[name] == line
    # An edge of a table of a chain is a learned reader, and no other edge is: an input
    # weight from `force` to a neuron of the block `pick`, which does not read `force`.
    pick = int(np.asarray(model.groups["sat.pick"]).ravel()[0])
    edges = {"gx_source": force, "gx_target": pick, "gx_weight": 1.0}
    changed = dataclasses.replace(
        model, **{name: np.append(getattr(model, name), value) for name, value in edges.items()}
    )
    again = {f"{line['task']}.{line['group']}": line for line in readers.readers(changed)}
    assert again["sat.force"]["hand"] == [["input", "sat.pick"]] and not again["sat.force"]["inner"]


def test_the_count_of_the_steps(scripts, monkeypatch, capsys):
    """The script of the count: how often the steps of the ways have the rule of the grid
    in common, with no teacher and no training."""
    steps = scripts["steps"]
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
    head, *lines = run(steps, monkeypatch, capsys, "counts=2,50,300", "draws=30")
    assert head == "small size, 3 rows, 4 columns, draws 30"
    assert drawn == [(SIZE, count, seed) for count in (2, 50, 300) for seed in range(30)]
    lines = [json.loads(line) for line in lines]
    kinds = ["rule", "no_links", "strays", "other"]
    names = ["mazes", "draws", *kinds, "needs_most", "needs_grid", "seconds"]
    assert all(list(line) == names for line in lines)
    assert [line["mazes"] for line in lines] == [2, 50, 300]
    for line in lines:
        assert line["draws"] == 30 == sum(line[kind] for kind in kinds)
        assert line["needs_grid"] == 12 <= line["needs_most"]
    # With 2 mazes the ways are too few. With 50, some lessons have each link and a step
    # of the test that strays. With 300, each lesson has the rule of the grid.
    assert lines[0]["rule"] == 0 and lines[0]["no_links"] > 20 and lines[0]["needs_most"] > 50
    assert min(lines[1][kind] for kind in ("rule", "no_links", "strays")) >= 1
    assert lines[2] == lines[2] | {"rule": 30, "no_links": 0, "strays": 0, "other": 0}
    assert lines[2]["needs_most"] == 12 < lines[1]["needs_most"] < lines[0]["needs_most"]
    # Each count is the count of the lessons of its kind.
    grid = maze_answers.known_moves(3, 4)
    for line in lines:
        counts, most = dict.fromkeys(kinds, 0), 0
        for seed in range(30):
            quiz, ways = maze_answers.planted(line["mazes"], SIZE, seed)
            found = maze_answers.moves(quiz, ways)
            most = max(most, int(found["always"]["here"].sum() + found["always"]["free"].sum()))
            others = maze_answers.planted(max(1, line["mazes"] // 5), SIZE, seed + 5)
            if maze_answers.misfits(others[1], maze_answers.links(ways, 12)):
                counts["no_links"] += 1
            elif maze_answers.misfit_steps(*others, found):
                counts["strays"] += 1
            else:
                counts["rule" if maze_answers.same_moves(found, grid) else "other"] += 1
        assert {kind: line[kind] for kind in kinds} == counts
        assert line["needs_most"] == most
    # The defaults.
    del drawn[:]
    head, *lines = run(steps, monkeypatch, capsys, "draws=1")
    assert [json.loads(line)["mazes"] for line in lines] == [250, 500, 1000, 2000]
    assert drawn == [(SIZE, count, 0) for count in (250, 500, 1000, 2000)]
    # The full size: the lessons are those of its grid, and each count is the count of
    # the lessons of its kind. With 3 mazes and with 30, the ways are too few.
    del drawn[:]
    head, *lines = run(steps, monkeypatch, capsys, "size=full", "counts=3,30", "draws=2")
    assert head == "full size, 16 rows, 16 columns, draws 2"
    assert drawn == [(FULL, count, seed) for count in (3, 30) for seed in range(2)]
    for line, count in zip(map(json.loads, lines), (3, 30), strict=True):
        counts, most = dict.fromkeys(kinds, 0), 0
        for seed in range(2):
            quiz, ways = maze_answers.planted(count, FULL, seed)
            found = maze_answers.moves(quiz, ways)
            most = max(most, int(found["always"]["here"].sum() + found["always"]["free"].sum()))
            others = maze_answers.planted(max(1, count // 5), FULL, seed + 5)
            if maze_answers.misfits(others[1], maze_answers.links(ways, 256)):
                counts["no_links"] += 1
            elif maze_answers.misfit_steps(*others, found):
                counts["strays"] += 1
            else:
                same = maze_answers.same_moves(found, maze_answers.known_moves(16, 16))
                counts["rule" if same else "other"] += 1
        assert {kind: line[kind] for kind in kinds} == counts and counts["rule"] == 0
        assert (line["mazes"], line["draws"], line["needs_grid"]) == (count, 2, 256)
        assert line["needs_most"] == most > 256
    # The seeds of the lessons, in the place of their number: those of a training with
    # the seed 0 and of one with the seed 100.
    del drawn[:]
    head, *lines = run(steps, monkeypatch, capsys, "counts=300", "seeds=10,110")
    assert head == "small size, 3 rows, 4 columns, seeds 10,110"
    assert drawn == [(SIZE, 300, 10), (SIZE, 300, 110)]
    (line,) = map(json.loads, lines)
    assert list(line) == names and (line["draws"], line["rule"]) == (2, 2)
    with pytest.raises(SystemExit, match="The arguments `draws` and `seeds` are not for one run"):
        run(steps, monkeypatch, capsys, "draws=2", "seeds=1,2")
    for seeds in ("1,1", "-1"):
        with pytest.raises(SystemExit, match="A seed of `seeds` is 0 or more"):
            run(steps, monkeypatch, capsys, f"seeds={seeds}")
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(steps, monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="The script has no argument `lesson`"):
        run(steps, monkeypatch, capsys, "lesson=3")
    # An argument that is there twice is an error: the first one would have no effect.
    with pytest.raises(SystemExit, match="The argument `draws` is there twice"):
        run(steps, monkeypatch, capsys, "draws=0", "counts=5", "draws=2")
    for name in ("counts", "draws"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
            run(steps, monkeypatch, capsys, f"{name}=0")


def test_a_training_has_the_lesson_of_its_seed_and_ten_more(model, monkeypatch):
    """A training of the maze with the seed s makes its lesson with the seed s + 10: the
    seeds of the lessons that `steps.py` counts for the trainings of the logs."""

    class Seen(Exception):
        pass

    def lesson(*given):
        raise Seen(given)

    monkeypatch.setattr(inner, "_maze_lesson", lesson)
    with pytest.raises(Seen) as caught:
        chains = {"maze": inner.ANSWER_MAZE}
        inner.train(SIZE, model, ("maze",), chains, searches=7, random=3, few=0, seed=4)
    # The size, the numbers of the mazes and of the random states, and the seed.
    assert caught.value.args[0][:5] == (SIZE, 7, 3, 0, 14)


WAYS = REPO_DIR / "experiments" / "maze_ways"
TRAININGS = ("train_small", "train_full", "fresh_small", "fresh_full")
LESSONS = "10,11,12,13,14,15,110,111,112,113,114,115"
COUNTS = {"small": "5,10,20,50,100,300,2000", "full": "100,250,500,1000,2000,4000"}
START = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python "
TASKS = {"sudoku": "Sudoku", "maze": "maze", "sat": "SAT"}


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


def test_the_logs_of_the_trainings_are_those_of_the_maze():
    """The four logs of the trainings: each line is the line of the log of
    `experiments/maze_ways` but for its seconds, and each chain is solved."""
    whole = 0
    for name in TRAININGS:
        command, head, lines = read(FOLDER, name)
        old_command, old_head, old = read(WAYS, name)
        assert command == old_command.replace("python train.py", "python ../maze_ways/train.py")
        assert command != old_command and head == old_head
        assert len(lines) == len(old) == 1 + 6 * 3
        for new, before in zip(lines, old, strict=True):
            assert "seconds" in new and plain(new) == plain(before)
        chains = [line for line in lines if "chain" in line]
        assert len(chains) == 12 and all(line["exact"] for line in chains)
        whole += len(lines)
    assert whole == 76
    text = " ".join((FOLDER / "README.md").read_text().split())
    assert f"and each of the {whole} lines is the line of the log there but for its seconds" in text
    assert f"Each of the {whole} lines is the line of the log there but for its seconds." in text
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    assert f"each of the {whole} lines is the line there but for its seconds." in main


def test_the_texts_of_the_experiment_and_the_logs():
    """The numbers of `README.md` of the experiment, and of the part of the main README, are
    those of the logs."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    rows = text.splitlines()
    # Each log is a run of `runs.sh`, with its command.
    runs_text = " ".join((FOLDER / "runs.sh").read_text().replace("\\\n", " ").split())
    counts = ("readers_small", "readers_full", "steps_small", "steps_full")
    names = (*counts, "lessons_small", "lessons_full", *TRAININGS)
    runs_text = runs_text.replace("$lessons", LESSONS)
    assert f" lessons={LESSONS} " in runs_text
    for name in names:
        command = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0]
        assert command.startswith(START)
        assert f"./run.sh {name} {command[len(START):]}" in runs_text
        assert f"`logs/{name}.log`" in flat
    assert runs_text.count("./run.sh ") == len(names) == 10
    assert "`runs.sh` has the runs of the ten logs in their order. The first six need no" in flat

    # The count of the readers: the groups are the same at both sizes.
    groups, neurons = {}, {}
    for size in ("small", "full"):
        command, head, lines = read(FOLDER, f"readers_{size}")
        assert command == f"{START}readers.py size={size}"
        *groups[size], last = lines
        assert last == COUNTS_OF_GROUPS
        neurons[size] = int(head.split(", ")[1].split()[0])
        assert head == f"{size} size, {neurons[size]} neurons"
    assert len(groups["small"]) == 17
    told = [line for line in groups["small"] if line["role"] is not None]
    cost = [line for line in groups["small"] if line["role"] is None]
    assert (len(told), len(cost)) == (14, 3) and all(line["hand"] for line in cost)
    assert all(line["method"] == "cost" and line["chain"] == "guess" for line in cost)
    assert len({(line["task"], line["role"]) for line in told}) == 11
    assert len([line for line in told if line["hand"]]) == 13
    # The kinds of the hand-written readers: the control of the search, its memory, and
    # single neurons.
    control, kinds = {"push", "pop", "done", "failed"}, {"control": [], "memory": [], "single": []}
    for line in groups["small"]:
        readers = {name for _, name in line["hand"]}
        if not readers:
            continue
        if readers <= control:
            kind = "control"
        elif any(way in ("gate", "memory") for way, _ in line["hand"]):
            kind = "memory"
        else:
            kind = "single"
            assert not readers & control
        kinds[kind].append(f"{line['task']}.{line['group']}")
    assert {kind: len(found) for kind, found in kinds.items()} == {
        "control": 5,
        "memory": 6,
        "single": 5,
    }
    assert kinds["single"] == [
        "sudoku.level",
        "sudoku.pick",
        "sudoku.pick_over",
        "sudoku.naked",
        "sat.pick",
    ]
    single = {name for line in groups["small"] for _, name in line["hand"]}
    for name in ("absent", "branch", "cell_pick", "answer"):
        assert f"sudoku.{name}" in single
    assert "sat.decide" in single
    (alone,) = [line for line in groups["small"] if not line["hand"]]
    assert (alone["task"], alone["chain"], alone["group"]) == ("sat", "values", "force")
    assert [name.split(".")[-1] for _, name in alone["learned"]] == ["false", "trail"]
    sizes = f"{neurons['small']:,} neurons at the small size and {neurons['full']:,} at the full"
    assert f"The model has {sizes} size." in flat
    expected = []
    for one, other in zip(groups["small"], groups["full"], strict=True):
        assert plain({**one, "neurons": 0}) == plain({**other, "neurons": 0})
        hand = {}
        for way, name in one["hand"]:
            hand.setdefault(name, []).append(way)
        hand_text = ", ".join(
            "the memory of the synapses"
            if name == "synapses"
            else f"`{name.split('.')[-1]}` ({', '.join(ways)})"
            for name, ways in hand.items()
        )
        learned = ", ".join(f"`{name.split('.')[-1]}`" for _, name in one["learned"])
        role = "none: a fit of costs" if one["role"] is None else f"`{one['role']}`"
        expected.append(
            f"| {TASKS[one['task']]} | `{one['chain']}` | `{one['group']}` | {role} | "
            f"{one['neurons']:,} and {other['neurons']:,} | {hand_text or 'none'} | "
            f"{learned or 'none'} |"
        )
    assert table_after(rows, "readers are the same at both sizes") == expected
    assert "The chains of the model teach 17 groups of neurons. An example gives a target" in flat
    assert "to each neuron of 14 of them, from 11 roles of a lesson. The 3 others are the" in flat
    assert "A hand-written neuron reads 13 of the 14 groups. With the present training of" in flat
    assert "would end the target of one group of 14, and the rule of this target would stay" in flat
    assert "**14 groups have a target of an example.**" in flat and "have 11 roles: the" in flat
    assert "**3 groups have none.** The chain `guess` of Sudoku has the method" in flat
    assert "**It ends the target of one group of 14.** Each other group keeps its target." in flat
    text_of = "A hand-written neuron reads 13 of the 14 groups with a target of an example, and"
    assert f"{text_of} each of the 3 groups of the guess." in flat
    assert "`failed`) read 5 groups, which say if the search can go on." in flat
    assert "The memory of the search reads 6 groups" in flat
    assert "Single hand-written neurons read the 5 others." in flat
    text_of = "A hand-written neuron reads 16 of the 17 groups that the chains teach: the control"
    assert f"{text_of} of the search reads 5, its memory 6, and single neurons 5." in flat
    assert "The count is a first check, for the present training, and no proof of more." in flat
    assert "The chains teach 17 groups of neurons. An example gives a target to each neuron" in main
    assert "neuron of 14 of them, from 11 roles of a lesson; the 3 others are the groups" in main
    assert "A hand-written neuron reads 13 of the 14 groups, in the control of the search" in main
    assert "`force` of the formulas, would end the target of one group of 14" in main
    assert "The count is a first check for the present training, and no proof of more." in main

    # The count of the steps, next to the count of the links of `experiments/maze_ways`.
    steps = {}
    heads = {
        "small": "The small size, 3 rows and 4 columns (`logs/steps_small.log`):",
        "full": "The full size, 16 rows and 16 columns (`logs/steps_full.log`):",
    }
    for size, numbers in COUNTS.items():
        command, head, lines = read(FOLDER, f"steps_{size}")
        assert command == f"{START}steps.py size={size} counts={numbers} draws=40"
        old_command, old_head, links = read(WAYS, f"links_{size}")
        assert old_command == f"{START}links.py size={size} counts={numbers} draws=40"
        assert head == old_head
        expected = []
        for line, link in zip(lines, links, strict=True):
            assert line["mazes"] == link["mazes"] and line["draws"] == link["draws"] == 40
            kinds = [line[kind] for kind in ("rule", "no_links", "strays", "other")]
            assert sum(kinds) == 40
            # The check of the links is the same check: the same lessons fail it.
            assert line["no_links"] == link["misfits"] and line["rule"] <= link["known"]
            expected.append(
                f"| {line['mazes']:,} | {line['rule']} of 40 | {line['no_links']} | "
                f"{line['strays']} | {line['other']} | {line['needs_most']:,} | "
                f"{link['known']} of 40 |"
            )
        assert rows.count(heads[size]) == 1 and table_after(rows, heads[size]) == expected
        steps[size] = (lines, links)
    enough = {}
    for size, (lines, _) in steps.items():
        fine = [line["mazes"] for line in lines if line["rule"] == 40]
        assert all(line["rule"] == 40 for line in lines if line["mazes"] >= fine[0])
        enough[size] = fine[0]
        (lesson,) = [line for line in lines if line["mazes"] == 2000]
        assert lesson["rule"] == 40 and lesson["needs_most"] == lesson["needs_grid"]
    assert enough == {"small": 300, "full": 1000}
    text_of = f"From {enough['small']:,} mazes at the small size and from {enough['full']:,} at the"
    assert f"{text_of} full size, each of 40 draws gives the rule of the grid and nothing" in flat
    assert "each of 40 draws at each size gives these two things and nothing more." in flat
    assert "each of 40 draws at each size gives two things and nothing more" in main
    # The lessons of the trainings of the logs: a training with the seed s has the lesson
    # of the seed s + 10 (a test above), and each of them has the rule of the grid.
    seeds = [seed + 10 for seed in (*range(6), *range(100, 106))]
    assert LESSONS == ",".join(str(seed) for seed in seeds)
    for name in TRAININGS:
        command = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0]
        first = "0,1,2,3,4,5" if name.startswith("train") else "100,101,102,103,104,105"
        assert f" seeds={first} " in command and " lesson=" not in command
    for size, cells in (("small", 12), ("full", 256)):
        command, head, lines = read(FOLDER, f"lessons_{size}")
        assert command == f"{START}steps.py size={size} counts=2000 seeds={LESSONS}"
        assert head.endswith(f"seeds {LESSONS}")
        (line,) = lines
        kinds = {kind: line[kind] for kind in ("rule", "no_links", "strays", "other")}
        assert kinds == {"rule": 12, "no_links": 0, "strays": 0, "other": 0}
        assert (line["mazes"], line["draws"]) == (2000, 12)
        assert line["needs_most"] == line["needs_grid"] == cells
    assert "lessons of the 12 seeds of the trainings of section 5, at each size: 12 of 12" in flat
    assert "12 of 12 have the rule of the grid and nothing more (`logs/lessons_small.log`," in flat
    assert "So does the lesson of each of the 24 trainings of the logs." in flat
    assert "So does the lesson of each training of the logs." in main
    # The check of the teacher after a training: no wrong example in a line of the logs.
    minutes = 0.0
    for name in TRAININGS:
        lines = read(FOLDER, name)[2]
        minutes += sum(line.get("seconds", 0) for line in lines) / 60
        for line in lines:
            if "chain" in line:
                assert line["teacher_examples"] > 0 and line["teacher_test_examples"] > 0
                assert line["teacher_wrong_examples"] == line["teacher_test_wrong_examples"] == 0
                assert "rule" not in line and line["known"] is True
    assert "(`exact`). Each is 0 in each line of the four logs." in flat
    # The text says which code made the logs: no test can check this report.
    assert "The six logs of the counts are of the code of this text." in flat
    assert "The four logs of the trainings are from an earlier copy of it" in flat
    assert 57 < minutes < 59
    text_of = "about 65 minutes with one graphics card and 16 threads. The lines of their logs"
    assert f"{text_of} have {round(minutes)} minutes of it." in flat
    assert "about 65 minutes with one graphics card and 16 threads." in runs_text
    fifty = steps["small"][0][3]
    assert fifty["mazes"] == 50 and steps["small"][1][3]["known"] == 30
    text_of = "With 50 mazes at the small size, 30 of 40 draws give each link, and"
    assert f"{text_of} {fifty['rule']} give the whole rule." in flat
    # The lessons that pass both checks with a wrong rule.
    passed = {
        size: {line["mazes"]: line["other"] for line in lines if line["other"]}
        for size, (lines, _) in steps.items()
    }
    assert passed == {"small": {5: 1, 10: 2, 20: 4, 50: 5}, "full": {500: 3}}
    most = max(count for found in passed.values() for count in found.values())
    assert most == passed["small"][50] == 5
    text_of = f"up to {most} of 40 lessons pass with a wrong rule: with 50 mazes or fewer at the"
    assert f"{text_of} small size, and with 500 at the full size. None passed with the" in flat
    assert f"With few mazes, up to {most} of 40 lessons passed both checks with other" in flat
    assert 'This is the column "Other things, and a training would start".' in flat
    assert "| Other things, and a training would start | Most pairs of a cell and a neuron" in text
    text_of = f"up to {most} of 40 passed it, with 50 mazes at the small size, and none with the"
    assert f"{text_of} 2,000 mazes of a lesson." in main
    # The check of a lesson is no proof: the test of the mazes that are all alike.
    assert "**The check is no proof, with any number of mazes.**" in flat
    assert "the check is no proof, and mazes that are all alike pass it with a wrong rule" in main
    other = (REPO_DIR / "tests" / "test_maze_answers.py").read_text()
    assert "def test_mazes_that_are_all_alike_pass_the_checks_with_a_wrong_rule():" in other
    assert "The 8 mazes have each link of the grid, and both checks pass" in flat

    # The example of the text is the one of `tests/test_maze_answers.py`.
    grid = [[3, 1, 0, 1], [0, 0, 2, 0], [0, 0, 1, 0]]
    for line in grid:
        assert "    " + " ".join(".#SG"[token] for token in line) in rows
    given, chosen = maze_answers.steps(np.array([grid]), [[6, 5, 4, 0]])
    assert chosen.tolist() == [5, 4, 0] and np.flatnonzero(given["here"][0]).tolist() == [6]
    assert np.flatnonzero(given["free"][0]).tolist() == [0, 2, 4, 5, 7, 8, 9, 11]
    assert "One way is 6, 5, 4, 0. Its first step enters the cell 5: the search is in the" in flat
    assert "cell 6, and the cells 0, 2, 4, 5, 7, 8, 9 and 11 are free." in flat
    near = np.flatnonzero(maze_answers.known_links(3, 4)[:, 5]).tolist()
    assert near == [1, 4, 6, 9]
    assert "was never in a cell other than 1, 4, 6 and 9: the four neighbors of the cell 5" in flat
    # No line of the text is longer than 100 characters, but a line of a table.
    assert not [row for row in rows if len(row) > 100 and not row.startswith("|")]
