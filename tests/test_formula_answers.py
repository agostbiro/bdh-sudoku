"""Tests of the experiment `experiments/formula_answers`: the scripts, and the texts against
the logs of the runs."""

import collections
import dataclasses
import importlib.util
import inspect
import json

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import graph, inner, sat, sat_answers, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "formula_answers"
SIZE = inner.SMALL_SIZES
BLOCKS = {"values": ("free", "force", "pick"), "conflict": ("empty", "sound")}
BLOCKS |= {"writes": ("writes",), "can_branch": ("can_branch",)}
SIZE_ARGUMENTS = (SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)


@pytest.fixture(scope="module")
def scripts():
    """The three scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("train", "causes", "tables"):
        path = FOLDER / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"formula_answers_{name}", path)
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def test_the_script_of_the_training(scripts, monkeypatch, capsys):
    """`train.py`: the four chains of the formulas from formulas and their answers, and the
    model with their tables. The model has the net, and the training has the numbers of
    the script but for its steps."""
    train = scripts["train"]
    assert train.STATES == {"random": 300_000, "few": 600_000}
    real, seen = inner.train, []

    def short(size, model, tasks, chains, **options):
        seen.append((size, model, tasks, chains, options))
        few = {"steps": 3000, "calm": 500, "harden": 1500, "batch": 1024}
        return real(size, model, tasks, chains, **options, **few)

    monkeypatch.setattr(inner, "train", short)
    arguments = ("seeds=2", "lesson=300", "random=20000", "few=5000", "compare=40", "threads=2")
    head, first, *lines, last = run(train, monkeypatch, capsys, *arguments)
    assert head == "small size, {'random': 20000, 'few': 5000}, device cpu, lesson 300, compare 40"
    ((size, model, tasks, chains, options),) = seen
    assert size == SIZE == shared.sizes(model) and tasks == ("sat",)
    assert chains == {"sat": inner.ANSWER_FORMULAS}
    # The model is the one with the net of the module.
    assert "sudoku.count_cause" in model.groups
    assert len(model.groups["sudoku.sent"].ravel()) == 64 * inner.NET_FORM.sends
    assert options == {"searches": 300, "seed": 2, "device": "cpu", "random": 20_000, "few": 5_000}
    # The hand-written model, before the trainings: the set of the small model.
    first, last = json.loads(first), json.loads(last)
    counts = {"kind": "mixed", "variables": 5, "formulas": 40, "stopped": 40}
    counts |= {"same_answer": 40, "same_guesses": 40}
    assert list(first) == ["model", "formulas", "seconds"] and first["model"] == "hand"
    (hand,) = first["formulas"]
    assert {name: hand[name] for name in counts} == counts and hand["rounds_mean"] > 50
    lines = [json.loads(line) for line in lines]
    assert [line["chain"] for line in lines] == list(BLOCKS)
    for line in lines:
        name = line["chain"]
        assert (line["seed"], line["method"], line["source"]) == (2, "shared", "answers")
        assert (line["causes"], line["known"], line["exact"]) == (5, True, True)
        examples = 20_000 if name == "conflict" else 25_000
        assert (line["examples"], line["test_examples"]) == (examples, examples // 5)
        assert line["wrong_examples"] == line["test_wrong_examples"] == 0
        assert line["teacher_examples"] > 25_000 and line["teacher_wrong_examples"] == 0
        assert line["teacher_test_examples"] > 5_000 and line["teacher_test_wrong_examples"] == 0
        # The examples of each check that the training has too.
        for key in ("test", "teacher", "teacher_test"):
            assert 0 < line[f"{key}_seen"] <= line[f"{key}_examples"]
        # One entry for each training, and the last one fits with no wrong example.
        assert len(line["tried"]) == line["trainings"] >= 1
        assert line["tried"][-1] == {"fits": True, "wrong": 0}
        assert all(one != {"fits": True, "wrong": 0} for one in line["tried"][:-1])
        assert all(set(one) <= {"stopped", "fits", "wrong"} for one in line["tried"])
        # Each block of the chain has the hand-written table.
        assert line["hand"] == {block: True for block in BLOCKS[name]}
        assert set(line["weights"]) == set(BLOCKS[name]) and min(line["weights"].values()) > 0
        assert line["seconds"] >= 0 and "failed" not in line and "small_examples" not in line
    assert lines[2]["weights"] == {"writes": 40} and lines[3]["weights"] == {"can_branch": 5}
    # The model with the learned tables: the same edges, and the same runs.
    assert list(last) == ["seed", "model", "solved", "blocks", "hand_edges", "formulas", "seconds"]
    assert (last["seed"], last["model"], last["solved"], last["blocks"]) == (2, "learned", 4, 7)
    assert last["hand_edges"] is True and last["formulas"] == first["formulas"]
    # A run of one chain alone has the training of the run of the four chains: the same
    # arguments of the module but for the chains, and the same line but for its seconds.
    head, alone = run(train, monkeypatch, capsys, *arguments[:4], "threads=2", "chains=values")
    assert head.endswith(", device cpu, lesson 300, compare 0, chains values")
    whole, (size, other, tasks, chains, again) = seen
    assert (size, tasks, again) == (SIZE, ("sat",), options) and again is not options
    assert chains == {"sat": (inner.ANSWER_FORMULAS[0],)} and chains["sat"][0].name == "values"
    assert train.same_edges(other, model)
    alone = json.loads(alone)
    assert alone | {"seconds": 0} == lines[0] | {"seconds": 0} and alone["chain"] == "values"
    # The formulas of the comparison are the first ones of the set, and the model is run.
    some = sat.mixed_formulas(40, 5, 0, 8, sat.SEED)
    assert train.sets_of(SIZE) == (("mixed", 5, 0, 8, 100_000),)
    assert train.compare(model, 40, 2) == first["formulas"]
    whole = shared.compare_formulas(train.FastKernel(model), some, None, 2)
    assert whole["formulas"] == 40 and round(whole["rounds_mean"], 1) == hand["rounds_mean"]
    # A run of a model has the limit of rounds of the module: a model with learned tables
    # that are wrong outside their lesson could search with no end.
    real, limits = shared.compare_formulas, []

    def limited(fast, formulas, max_rounds=None, threads=None):
        limits.append((len(formulas), max_rounds, threads))
        return real(fast, formulas, max_rounds, threads)

    monkeypatch.setattr(shared, "compare_formulas", limited)
    assert train.compare(model, 7, 2) == train.compare(model, 7, 1) != first["formulas"]
    assert limits == [(7, shared.ROUNDS, 2), (7, shared.ROUNDS, 1)]
    # With a limit below the rounds of a search, the run counts as not stopped.
    monkeypatch.setattr(shared, "ROUNDS", 3)
    (short,) = train.compare(model, 7, 2)
    assert limits[-1] == (7, 3, 2) and short["formulas"] == 7 and short["stopped"] < 7
    monkeypatch.undo()
    # `compare` is the largest number of the formulas of a set: a set with fewer formulas
    # has each of them.
    monkeypatch.setattr(train, "sets_of", lambda size: (("mixed", 5, 0, 8, 12),))
    (capped,) = train.compare(model, 40, 2)
    assert capped["formulas"] == 12 and capped["stopped"] == 12
    (fewer,) = train.compare(model, 5, 2)
    assert fewer["formulas"] == 5


def test_the_sets_of_the_comparison(scripts):
    train = scripts["train"]
    full = shared.Sizes(3, **shared.BASE)
    assert train.sets_of(full) == sat.SETS and len(sat.SETS) == 5
    # A model with 20 variables and 110 clauses has the sets that fit it. With 100 clauses
    # the set with up to 110 does not fit, and with 15 variables it does not too.
    middle = shared.Sizes(3, 16, 16, 20, 110)
    assert train.sets_of(middle) == (sat.SETS[0], sat.SETS[1], sat.SETS[4])
    assert sat.SETS[1][1:4] == (20, 60, 110)
    assert train.sets_of(shared.Sizes(3, 16, 16, 20, 100)) == (sat.SETS[0], sat.SETS[4])
    assert train.sets_of(shared.Sizes(3, 16, 16, 15, 110)) == (sat.SETS[0], sat.SETS[4])
    assert train.sets_of(shared.Sizes(2, 3, 4, 6, 12)) == (("mixed", 6, 0, 12, 100_000),)


def test_the_lines_of_the_script_of_the_training(scripts, monkeypatch, capsys):
    """Trainings that are made up: a table that is not the hand-written one, a chain that
    is not solved, a chain of the sizes of a smaller model, and the arguments."""
    train = scripts["train"]
    model = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, inner.NET_FORM)
    hands = {
        ("sat", name): trained.hand(model, "sat", trained.block_of("sat", name))
        for names in BLOCKS.values()
        for name in names
    }
    calls, compared, chosen = [], [], []

    def facts_of(solved):
        facts = []
        for chain in inner.ANSWER_FORMULAS:
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5}
            fact |= {"exact": chain.name in solved}
            if chain.name in solved:
                tried = [{"seed": 0, "fits": False, "stopped": "the stage of sound"}]
                tried += [{"seed": 1000, "fits": False, "wrong": 0}]
                tried += [{"seed": 2000, "fits": True, "wrong": 3}]
                fact |= {"tried": tried + [{"seed": 3000, "fits": True, "wrong": 0}]}
                fact |= {"answers": {"causes": 5, "known": False}, "examples": 7}
                fact |= {"small_examples": 9, "small": {"variables": 5}}
                fact |= {"teacher_examples": 11, "teacher_seen": 4, "teacher_test_seen": 0}
                fact |= {"test_examples": 3, "test_seen": 2}
            else:
                fact |= {"failed": "made up"}
            facts.append(fact)
        return facts

    def made_up(size, model, tasks, chains, **options):
        calls.append(options)
        chosen.append([chain.name for chain in chains["sat"]])
        assert all(chain in inner.ANSWER_FORMULAS for chain in chains["sat"])
        solved = list(BLOCKS) if options["seed"] == 0 else ["values", "writes"]
        solved = [name for name in solved if name in chosen[-1]]
        learned = {("sat", name): hands["sat", name] for one in solved for name in BLOCKS[one]}
        if options["seed"] == 0 and "writes" in solved:
            table = np.array(learned["sat", "writes"])
            assert table[0, 1] != 0
            table[0, 1] += 1
            learned["sat", "writes"] = table
        return learned, [fact for fact in facts_of(solved) if fact["chain"] in chosen[-1]]

    def stub(model, count, threads):
        compared.append((model, count, threads))
        return [{"kind": "made up"}]

    monkeypatch.setattr(inner, "train", made_up)
    monkeypatch.setattr(train, "compare", stub)
    arguments = ("seeds=0,3", "lesson=30", "random=7", "few=0", "device=cuda")
    head, *lines = run(train, monkeypatch, capsys, *arguments, "compare=5", "threads=3")
    assert head == "small size, {'random': 7, 'few': 0}, device cuda, lesson 30, compare 5"
    assert [call["device"] for call in calls] == ["cuda", "cuda"]
    assert [call["seed"] for call in calls] == [0, 3] and calls[0]["searches"] == 30
    lines = [json.loads(line) for line in lines]
    assert len(lines) == 1 + 2 * 5
    assert lines[0] == {"model": "hand", "formulas": [{"kind": "made up"}]} | {
        "seconds": lines[0]["seconds"]
    }
    # The seed 0: each chain is solved, and the table of `writes` is not the hand-written one.
    values, conflict, writes, can_branch, run_of = lines[1:6]
    assert values == {"seed": 0, "chain": "values", "method": "shared", "source": "answers"} | {
        "causes": 5,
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
            {"stopped": "the stage of sound", "fits": False},
            {"fits": False, "wrong": 0},
            {"fits": True, "wrong": 3},
            {"fits": True, "wrong": 0},
        ],
        "weights": {"free": 15, "force": 10, "pick": 15},
        "hand": {"free": True, "force": True, "pick": True},
        "seconds": 1.5,
    }
    assert writes["hand"] == {"writes": False} and writes["weights"] == {"writes": 40}
    assert conflict["hand"] == {"empty": True, "sound": True}
    assert can_branch["hand"] == {"can_branch": True}
    assert run_of == {"seed": 0, "model": "learned", "solved": 4, "blocks": 7} | {
        "hand_edges": False,
        "formulas": [{"kind": "made up"}],
        "seconds": run_of["seconds"],
    }
    # The model of the run of the seed has the table of the training, and that of the
    # first run is the hand-written model.
    assert [(count, threads) for _, count, threads in compared] == [(5, 3), (5, 3)]
    block = trained.block_of("sat", "writes")
    assert (trained.hand(compared[0][0], "sat", block) == hands["sat", "writes"]).all()
    changed = trained.hand(compared[1][0], "sat", block) - hands["sat", "writes"]
    assert changed[0, 1] == 1 and np.count_nonzero(changed) == 1
    assert train.same_edges(compared[0][0], model) and not train.same_edges(compared[1][0], model)
    # The seed 3: two chains are not solved. They have no table, and the seed has no run.
    values, conflict, writes, can_branch, run_of = lines[6:]
    assert values["exact"] and writes["exact"] and writes["hand"] == {"writes": True}
    for line, name in ((conflict, "conflict"), (can_branch, "can_branch")):
        assert line == {"seed": 3, "chain": name, "method": "shared", "source": "answers"} | {
            "exact": False,
            "failed": "made up",
            "trainings": 0,
            "tried": [],
            "weights": None,
            "hand": None,
            "seconds": 1.5,
        }
    assert run_of == {"seed": 3, "model": "learned", "solved": 2, "blocks": 4} | {
        "seconds": run_of["seconds"]
    }
    # With no comparison, no model runs.
    head, *lines = run(train, monkeypatch, capsys, "seeds=3")
    states = "{'random': 300000, 'few': 600000}"
    assert head == f"small size, {states}, device cpu, lesson 2000, compare 0"
    assert len(lines) == 4 and len(compared) == 2 and calls[-1]["searches"] == 2000
    assert all("chain" in json.loads(line) for line in lines)
    # The full size.
    built = []
    monkeypatch.setattr(shared, "build", lambda *sizes: built.append(sizes) or model)
    head, *lines = run(train, monkeypatch, capsys, "size=full")
    assert head.startswith("full size, ") and built == [(16, 16, 50, 240, 3, inner.NET_FORM)]
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(train, monkeypatch, capsys, "size=Full")
    with pytest.raises(SystemExit, match="The script has no argument `rounds`"):
        run(train, monkeypatch, capsys, "rounds=3")
    # Each run above trains the four chains. A run can train some of them, in the order
    # of the module: its first line has their names, and no model runs.
    assert all(names == list(BLOCKS) for names in chosen)
    compared.clear()
    head, *lines = run(train, monkeypatch, capsys, "seeds=0,3", "chains=writes,values")
    states = "{'random': 300000, 'few': 600000}"
    assert head == f"small size, {states}, device cpu, lesson 2000, compare 0, chains values,writes"
    assert chosen[-2:] == [["values", "writes"]] * 2 and not compared
    lines = [json.loads(line) for line in lines]
    assert [(line["seed"], line["chain"]) for line in lines] == [
        (0, "values"),
        (0, "writes"),
        (3, "values"),
        (3, "writes"),
    ]
    head, *lines = run(train, monkeypatch, capsys, "chains=conflict")
    assert head.endswith(", compare 0, chains conflict") and chosen[-1] == ["conflict"]
    assert [json.loads(line)["chain"] for line in lines] == ["conflict"]
    head, *lines = run(train, monkeypatch, capsys, "chains=can_branch,writes,conflict,values")
    assert head.endswith(", compare 0") and chosen[-1] == list(BLOCKS) and len(lines) == 4
    count = len(calls)
    for names in ("sat", "values,values", "values,guess", ""):
        with pytest.raises(SystemExit, match="The argument `chains` has names of values, "):
            run(train, monkeypatch, capsys, f"chains={names}")
    with pytest.raises(SystemExit, match="needs each chain: a run with some has none"):
        run(train, monkeypatch, capsys, "chains=values", "compare=5")
    # An argument that is there twice: the script would read the last one only.
    for twice in (("chains=values", "chains=conflict"), ("chains=guess", "chains=values")):
        with pytest.raises(SystemExit, match="The argument `chains` is there twice"):
            run(train, monkeypatch, capsys, *twice)
    with pytest.raises(SystemExit, match="The argument `seeds` is there twice"):
        run(train, monkeypatch, capsys, "seeds=0", "size=full", "seeds=1")
    assert len(calls) == count and not compared
    # Each of the four chains by its name is the run with no such argument: it can compare.
    every = "chains=values,conflict,writes,can_branch"
    head, *lines = run(train, monkeypatch, capsys, every, "compare=5")
    assert head.endswith(", compare 5") and len(compared) == 2 and len(lines) == 6
    assert chosen[-1] == list(BLOCKS) and len(calls) == count + 1
    compared.clear()
    count = len(calls)
    # The chain `conflict` has the states that are made from formulas only: a run with none
    # of them stops before a model runs.
    compared.clear()
    for name in ("lesson", "random", "threads"):
        for number in (0, -1):
            with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
                run(train, monkeypatch, capsys, f"{name}={number}", "compare=5")
    for name in ("seeds", "few", "compare"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 0 or more"):
            run(train, monkeypatch, capsys, f"{name}=-1")
    assert not compared
    count = len(calls)
    run(train, monkeypatch, capsys, "random=1", "few=0", "seeds=0", "compare=0")
    assert len(calls) == count + 1 and (calls[-1]["random"], calls[-1]["few"]) == (1, 0)


def test_the_script_of_the_causes(scripts, monkeypatch, capsys):
    """`causes.py`: how often the answers of some formulas give the causes. No training
    runs, and no teacher."""
    causes = scripts["causes"]
    monkeypatch.setattr(trained, "sat_roles", no_teacher)
    monkeypatch.setattr(inner, "train", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    drawn, real = [], inner.formula_causes

    def spied(size, formulas, seed):
        drawn.append((size, formulas, seed))
        return real(size, formulas, seed)

    with monkeypatch.context() as patch:
        patch.setattr(inner, "formula_causes", spied)
        head, *lines = run(causes, monkeypatch, capsys, "counts=1,4,30", "draws=40")
    assert head == "small size, 5 variables, draws 40"
    # The lessons of a count have the seeds 0, 1 and so on.
    assert drawn == [(SIZE, count, seed) for count in (1, 4, 30) for seed in range(40)]
    lines = [json.loads(line) for line in lines]
    names = ("known", "too_few", "misfits", "other_form", "other")
    assert [line["answers"] for line in lines] == [1, 4, 30]
    for line in lines:
        assert list(line) == ["answers", "draws", *names, "seconds"] and line["draws"] == 40
        assert sum(line[name] for name in names) == 40
        # The counts are those of the lessons of the module with the seeds 0 to 39.
        kinds = [
            causes.kind_of(inner.formula_causes(SIZE, line["answers"], seed)) for seed in range(40)
        ]
        assert {name: kinds.count(name) for name in names} == {name: line[name] for name in names}
    one, four, thirty = lines
    assert one["too_few"] == 40 and thirty["known"] == 40
    assert min(four["too_few"], four["misfits"], four["other_form"]) >= 2 and four["known"] == 0
    # The names of the counts.
    assert causes.kind_of({"facts": {"known": True}}) == "known"
    assert causes.kind_of({"facts": {"known": False}}) == "other"
    text = "A candidate is in no answer: the search needs more answers."
    assert causes.kind_of({"failed": text}) == "too_few"
    text = "3 pairs of an answer of the formulas of the test and a cause do not fit: the search"
    assert causes.kind_of({"failed": text}) == "misfits"
    text = "A cause has one literal. The search for the causes needs more answers."
    assert causes.kind_of({"failed": text}) == "other_form"
    # Fewer causes than variables, and a lesson that passes each check with other causes
    # than the two literals of each variable: the checks read no rule of the formulas.
    with monkeypatch.context() as patch:
        found = [[0, 1, 2, 3], [4, 5], [6, 7], [8, 9]]
        patch.setattr(sat_answers, "causes", lambda values: (found, {"causes": 4}))
        patch.setattr(sat_answers, "misfits", lambda values, causes: 0)
        assert causes.kind_of(inner.formula_causes(SIZE, 30, 0)) == "other_form"
        mixed = [[0, 2], [1, 3], [4, 5], [6, 7], [8, 9]]
        patch.setattr(sat_answers, "causes", lambda values: (mixed, {"causes": 5}))
        other = inner.formula_causes(SIZE, 30, 0)
        assert other["causes"] == mixed and causes.kind_of(other) == "other"
    # With the real check, an answer of the test does not fit such a cause.
    with monkeypatch.context() as patch:
        patch.setattr(sat_answers, "causes", lambda values: (mixed, {"causes": 5}))
        assert causes.kind_of(inner.formula_causes(SIZE, 30, 0)) == "misfits"
    # The full size, and the arguments.
    head, line = run(causes, monkeypatch, capsys, "size=full", "counts=3", "draws=2")
    assert head == "full size, 50 variables, draws 2" and json.loads(line)["too_few"] == 2
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(causes, monkeypatch, capsys, "size=large")
    with pytest.raises(SystemExit, match="The script has no argument `seeds`"):
        run(causes, monkeypatch, capsys, "seeds=1")
    for name in ("counts", "draws"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
            run(causes, monkeypatch, capsys, f"{name}=0")


def test_the_script_of_the_tables(scripts, monkeypatch, capsys):
    """`tables.py`: the weights of each learned table that is not the hand-written one, by
    the groups that its block reads. The trainings are made up here."""
    tables = scripts["tables"]
    assert tables.STATES == scripts["train"].STATES
    model = shared.build(*SIZE_ARGUMENTS)
    hand = {
        name: trained.hand(model, "sat", trained.block_of("sat", name))
        for names in BLOCKS.values()
        for name in names
    }
    calls = []

    def made_up(size, model, tasks, chains, **options):
        calls.append(options | {"size": size, "tasks": tasks, "chains": chains})
        learned = {("sat", name): table.copy() for name, table in hand.items()}
        facts = [{"chain": chain, "exact": True} for chain in BLOCKS]
        if options["seed"] == 3:
            # `sound` has other values at the same places, and `writes` has one weight
            # more, from a neuron of `decide`. `can_branch` is not solved.
            learned["sat", "sound"] = hand["sound"] * np.where(hand["sound"] < 0, 2, 3)
            more = hand["writes"].copy()
            start = model.groups["sat.force"].size
            (place,) = np.flatnonzero(more[0, start : start + SIZE.variables] == 0)[:1]
            more[0, start + place] = 7
            rows, columns = np.nonzero(more)
            sparse = graph.Sparse.of(more.shape, [rows], [columns], [more[rows, columns]])
            learned["sat", "writes"] = sparse
            del learned["sat", "can_branch"]
            facts[-1]["exact"] = False
        return learned, facts

    monkeypatch.setattr(inner, "train", made_up)
    monkeypatch.setattr(trained, "sat_roles", no_teacher)
    arguments = ("seeds=0,3", "lesson=30", "random=7", "few=0", "device=cuda")
    head, *lines = run(tables, monkeypatch, capsys, *arguments)
    assert head == "small size, {'random': 7, 'few': 0}, device cuda, lesson 30"
    assert [(call["seed"], call["searches"], call["random"], call["few"]) for call in calls] == [
        (0, 30, 7, 0),
        (3, 30, 7, 0),
    ]
    for call in calls:
        assert (call["size"], call["tasks"], call["device"]) == (SIZE, ("sat",), "cuda")
        assert call["chains"] == {"sat": inner.ANSWER_FORMULAS}
    same, sound, writes, last = [json.loads(line) for line in lines]
    # Each table of the seed 0 is the hand-written one: one line, with no block.
    assert same == {"seed": 0, "solved": 4, "blocks": 7, "other": []}
    assert sound == {
        "seed": 3,
        "chain": "conflict",
        "block": "sound",
        "places": True,
        "weights": {
            "empty": {"learned": {"-2": 8}, "hand": {"-1": 8}},
            "on": {"learned": {"3": 1}, "hand": {"1": 1}},
        },
    }
    assert (writes["seed"], writes["chain"], writes["block"]) == (3, "writes", "writes")
    assert writes["places"] is False and list(writes["weights"]) == ["force", "decide", "undecide"]
    start = 0
    for name, counts in writes["weights"].items():
        end = start + model.groups[f"sat.{name}"].size
        part, start = hand["writes"][:, start:end], end
        values, numbers = np.unique(part[part != 0], return_counts=True)
        mine = {str(int(value)): int(number) for value, number in zip(values, numbers)}
        assert counts["hand"] == mine and mine
        assert counts["learned"] == (mine | {"7": 1} if name == "decide" else mine)
    assert start == hand["writes"].shape[1]
    assert last == {"seed": 3, "solved": 3, "blocks": 6, "other": ["sound", "writes"]}
    # The numbers of the script with no argument, and the full size.
    built = []
    monkeypatch.setattr(shared, "build", lambda *sizes: built.append(sizes) or model)
    head, line = run(tables, monkeypatch, capsys)
    assert head == "small size, {'random': 300000, 'few': 600000}, device cpu, lesson 2000"
    assert json.loads(line)["seed"] == 0
    assert (calls[-1]["searches"], calls[-1]["device"]) == (2000, "cpu")
    assert built == [(*SIZE_ARGUMENTS, inner.NET_FORM)]
    built.clear()
    run(tables, monkeypatch, capsys, "size=full")
    assert built == [(16, 16, 50, 240, 3, inner.NET_FORM)]
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(tables, monkeypatch, capsys, "size=Full")
    for name in ("compare", "threads"):
        with pytest.raises(SystemExit, match=f"The script has no argument `{name}`"):
            run(tables, monkeypatch, capsys, f"{name}=2")
    count = len(calls)
    for name in ("lesson", "random"):
        for number in (0, -1):
            with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
                run(tables, monkeypatch, capsys, f"{name}={number}")
    for name in ("seeds", "few"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 0 or more"):
            run(tables, monkeypatch, capsys, f"{name}=-1")
    assert len(calls) == count
    run(tables, monkeypatch, capsys, "random=1", "few=0")
    assert len(calls) == count + 1 and (calls[-1]["random"], calls[-1]["few"]) == (1, 0)


CHAINS = tuple(BLOCKS)
TRAININGS = ("train_small", "train_full", "fresh_small", "fresh_full")
COUNTS = ("values_full", "values_small")
LOGS = ("causes_small", "causes_full", *TRAININGS, "tables_small", "tables_full", *COUNTS)
# The seeds of the count of the chain `values` alone.
MORE = list(range(200, 230))
STATES = "{'random': 300000, 'few': 600000}"
# The one learned table of the logs that is not the hand-written one: its seed, its chain
# and its block.
OTHER = (103, "conflict", "sound")


def read(name):
    """Return the command of a log, its first line of text, and its other lines as facts."""
    command, head, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    return command, head, [json.loads(line) for line in lines]


def chains_of(name):
    """Return the lines of the chains of a log of the trainings, by chain, the lines of the
    runs of the models, and the checks that each text below leans on."""
    _, head, (hand, *lines) = read(name)
    size = name.split("_")[1]
    assert head == f"{size} size, {STATES}, device cuda, lesson 2000, compare 200"
    assert hand["model"] == "hand" and "seed" not in hand
    seeds = [0, 1, 2, 3, 4, 5] if name.startswith("train") else [100, 101, 102, 103, 104, 105]
    by_chain = {chain: [line for line in lines if line.get("chain") == chain] for chain in CHAINS}
    runs = [line for line in lines if "model" in line]
    assert len(lines) == 30 and [line["seed"] for line in runs] == seeds
    for chain, some in by_chain.items():
        assert [line["seed"] for line in some] == seeds
        for line in some:
            assert line["exact"] and line["known"] and "failed" not in line
            assert (line["method"], line["source"]) == ("shared", "answers")
            assert line["causes"] == (5 if size == "small" else 50)
            # Each table is the hand-written one, but one.
            for block in BLOCKS[chain]:
                assert line["hand"][block] == ((line["seed"], chain, block) != OTHER)
            assert set(line["hand"]) == set(BLOCKS[chain])
            for part in ("", "test_", "teacher_", "teacher_test_"):
                assert line[f"{part}wrong_examples"] == 0
            assert len(line["tried"]) == line["trainings"]
            assert line["tried"][-1] == {"fits": True, "wrong": 0}
            assert all(one != {"fits": True, "wrong": 0} for one in line["tried"][:-1])
            examples = 300_000 if chain == "conflict" else 900_000
            assert (line["examples"], line["test_examples"]) == (examples, examples // 5)
            for part in ("test", "teacher", "teacher_test"):
                assert 0 <= line[f"{part}_seen"] <= line[f"{part}_examples"]
            small = chain == "conflict" and size == "full"
            assert line.get("small_examples") == (300_000 if small else None)
    for line in runs:
        assert (line["model"], line["solved"], line["blocks"]) == ("learned", 4, 7)
        assert line["hand_edges"] == (line["seed"] != OTHER[0])
        assert line["formulas"] == hand["formulas"]
    for line in hand["formulas"]:
        assert line["formulas"] == line["stopped"] == line["same_answer"] == 200
        assert line["same_guesses"] == 200
    return by_chain, runs, hand


def new_of(lines, kind):
    """Return the numbers of the examples of a check of some lines, and of those of them
    that are new to their chain."""
    names = {"test": ("test",), "teacher": ("teacher", "teacher_test")}[kind]
    whole = sum(line[f"{name}_examples"] for line in lines for name in names)
    return whole, whole - sum(line[f"{name}_seen"] for line in lines for name in names)


def failed_of(by_chain):
    """Return the sentence of the trainings of a log that did not solve their chain, the
    number of the seeds whose first training solves `values`, and the seeds with the most
    trainings that the module runs."""
    kinds = {"stopped": 0, "no fit": 0, "wrong": 0}
    for chain in CHAINS[1:]:
        assert all(line["trainings"] == 1 for line in by_chain[chain])
    for line in by_chain["values"]:
        for one in line["tried"][:-1]:
            if "stopped" in one:
                kinds["stopped"] += 1
            elif one.get("wrong"):
                kinds["wrong"] += 1
            else:
                assert one == {"fits": False, "wrong": 0}
                kinds["no fit"] += 1
    texts = []
    if kinds["stopped"]:
        text = f"the module stopped {kinds['stopped']} at a check, with more than a tenth of"
        texts.append(f"{text} the examples far from their targets")
    if kinds["no fit"]:
        text = f"{kinds['no fit']} gave right whole numbers whose inner neurons did not fit"
        texts.append(f"{text} the places of the model")
    assert not kinds["wrong"]
    count = sum(kinds.values())
    trainings = sum(line["trainings"] for some in by_chain.values() for line in some)
    assert trainings == 24 + count
    text = f"the {trainings} trainings of the six seeds have {count} that did not solve their"
    text += f" chain: `values` has {count} ({', and '.join(texts)})."
    first = sum(line["trainings"] == 1 for line in by_chain["values"])
    last = [line["seed"] for line in by_chain["values"] if line["trainings"] == 8]
    assert all(line["trainings"] <= 8 for line in by_chain["values"])
    return text, first, last


def test_the_lessons_of_two_seeds_can_share_random_numbers(monkeypatch):
    """Section 7 of the text: the seeds of a count are no draws that share nothing. The
    states with few causes of a seed and the states of one formula of the seed 3 more
    have the same generator, and the formulas of the test of a seed have the first answers
    of the training of the seed 5 more, with other clauses."""
    real, seen = np.random.default_rng, []

    def recorded(seed=None):
        seen.append(seed)
        return real(seed)

    keys = {}
    for seed in (200, 203):
        found = inner.formula_causes(SIZE, 10, seed)
        monkeypatch.setattr(np.random, "default_rng", recorded)
        seen.clear()
        inner._formula_roles(SIZE, found["quiz"], found["values"], found["causes"], 20, 6, seed)
        monkeypatch.undo()
        keys[seed] = [key for key in seen if isinstance(key, list)]
    # The states of the formula 1 of the seed 203, and the states with few causes of 200.
    assert keys[203][:2] == [[204, 0], [204, 1]] and keys[200][-1] == [204, 1]
    assert keys[200][:2] == [[201, 0], [201, 1]] and [204, 1] not in keys[200][:-1]
    # The formulas of the test of a seed, and those of the training of the seed 5 more:
    # the answers are drawn first, so they are the same, and the clauses are other ones.
    first, later = inner.formula_causes(SIZE, 10, 200), inner.formula_causes(SIZE, 10, 205)
    assert len(first["fresh_quiz"]) == 2 and len(later["quiz"]) == 10
    assert np.array_equal(first["fresh_values"], np.asarray(later["values"])[:2])
    assert list(first["fresh_quiz"]) != list(later["quiz"])[:2]
    other = inner.formula_causes(SIZE, 10, 204)
    assert not np.array_equal(first["fresh_values"], np.asarray(other["values"])[:2])


def test_the_texts_of_the_experiment_and_the_logs():
    """The numbers of `README.md` of the experiment, and of the part of the main README, are
    those of the logs."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    rows = text.splitlines()
    # Each log is a run of `runs.sh`, with its command.
    commands = (FOLDER / "runs.sh").read_text().replace("\\\n", " ").splitlines()
    # A line of a comment is no command.
    commands = [" ".join(line.split()) for line in commands if not line.lstrip().startswith("#")]
    # The two runs of the count have their 30 seeds as a variable of the script: it gets
    # its value in a line of its own, before the two runs that read it.
    assert MORE == list(range(200, 230)) and commands.count("more=$(seq -s, 200 229)") == 1
    uses = [number for number, line in enumerate(commands) if "$more" in line]
    assert len(uses) == len(COUNTS) and min(uses) > commands.index("more=$(seq -s, 200 229)")
    assert all(' seeds="$more" ' in commands[number] for number in uses)
    runs_text = " ".join(commands).replace('"$more"', ",".join(map(str, MORE)))
    for name in LOGS:
        command, _, _ = read(name)
        start = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python "
        assert command.startswith(start)
        assert f"./run.sh {name} {command[len(start):]}" in runs_text
        assert f"`logs/{name}.log`" in flat
    assert runs_text.count("./run.sh ") == len(LOGS)
    logs = {name: chains_of(name) for name in TRAININGS}

    def lines_of(*names):
        return [line for name in names for some in logs[name][0].values() for line in some]

    every = lines_of(*TRAININGS)
    assert len(every) == 96
    # The short result.
    trainings = sum(line["trainings"] for line in every)
    own = sum(line["examples"] for line in every)
    test = sum(line["test_examples"] for line in every)
    assert f"96 of 96 chains, with {trainings:,} trainings." in flat
    assert f"0 of {own:,} wrong, and in each example of its test, 0 of {test:,} (sections" in flat
    teacher = new_of(every, "teacher")[0]
    assert f"with the targets of its rule function: 0 of {teacher:,} examples are wrong." in flat
    big, little = lines_of("train_full", "fresh_full"), lines_of("train_small", "fresh_small")
    assert len(big) == len(little) == 48
    big_whole, big_new = new_of(big, "teacher")
    text_of = f"At the full size, {big_new:,} of its {big_whole:,} examples are new to their"
    assert f"{text_of} chain" in flat
    small_whole, small_new = new_of(little, "teacher")
    assert f"At the small size {small_new:,} of {small_whole:,} are: a model with 5" in flat
    assert big_whole + small_whole == teacher
    tables = [same for line in every for same in line["hand"].values()]
    assert (len(tables), sum(tables)) == (168, 166)
    assert "The 96 chains have 168 learned tables, and 166 of them are the table" in flat
    assert "The 2 others are the table of the block `sound` of the seed 103 at each size" in flat
    text_of = "on each of 1,000 formulas of the comparison at the full size, for each of the 12"
    assert f"{text_of} seeds (sections 5 and 6)" in flat
    # The seven blocks: the neurons of the model and the weights of the logs.
    counts, weights = {}, {}
    for size_name, size in (("small", SIZE), ("full", shared.Sizes(3, **shared.BASE))):
        model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
        counts[size_name], weights[size_name] = {}, {}
        for chain in CHAINS:
            for block in BLOCKS[chain]:
                targets, _ = trained.neurons(model, "sat", trained.block_of("sat", block))
                table = trained.hand(model, "sat", trained.block_of("sat", block))
                counts[size_name][block] = len(targets)
                weights[size_name][block] = int(np.count_nonzero(table))
        for name in (f"train_{size_name}", f"fresh_{size_name}"):
            for chain in CHAINS:
                for line in logs[name][0][chain]:
                    mine = {block: weights[size_name][block] for block in BLOCKS[chain]}
                    assert line["weights"] == mine
    for block in counts["full"]:
        (row,) = [row for row in rows if row.startswith(f"| `{block}` | `")]
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert cells[4:] == [
            f"{counts['full'][block]:,}",
            f"{weights['full'][block]:,}",
            f"{counts['small'][block]:,}",
            f"{weights['small'][block]:,}",
        ]
    sums = {
        name: (sum(counts[name].values()), sum(weights[name].values())) for name in counts
    }
    text_of = f"That is {sums['full'][0]:,} neurons with {sums['full'][1]:,} weights at the"
    text_of += f" full size, and {sums['small'][0]:,} neurons with {sums['small'][1]:,} weights"
    assert f"{text_of} at the small size." in flat
    # The numbers of the lesson are those of the code.
    assert (sat_answers.NEAR, sat_answers.MARKS, max(sat_answers.FLIPS)) == (0.7, 0.3, 5)
    assert "70% of these states are near the answer, with 1 to 5 variables changed" in flat
    assert "30% of the states have a guess, and 30% a guess that is taken back" in flat
    assert "A lesson has 2,000 formulas." in flat and "A lesson has 300,000 states" in flat
    assert "A lesson has 600,000 more states with few causes" in flat
    # The tables of the trainings and of the checks: a row for each chain of each log. Two
    # logs can have the same row, so the test counts the rows.
    expected = collections.Counter()
    for by_chain, _, _ in logs.values():
        for chain in CHAINS:
            some = by_chain[chain]
            tried = ", ".join(str(line["trainings"]) for line in some)
            whole = sum(line["examples"] for line in some)
            row = f"| `{chain}` | 6 of 6 | {tried} | {some[0]['examples']:,} | 0 of {whole:,} |"
            expected[row] += 1
            checks, checks_new = new_of(some, "test")
            told, told_new = new_of(some, "teacher")
            row = f"| `{chain}` | {checks:,} | 0 | {checks_new:,} | {told:,} | 0 | {told_new:,} |"
            expected[row] += 1
    assert sum(expected.values()) == 32
    for row, count in expected.items():
        assert rows.count(row) == count
    # No other row of these tables: 2 more rows start with the name of a chain, those of the
    # blocks `writes` and `can_branch` in the table of the blocks.
    assert sum(row.startswith(f"| `{chain}` | ") for row in rows for chain in CHAINS) == 34
    # The trainings that did not solve their chain: each one is a training of `values`.
    assert inner.SHARED["tries"] == 8 and inner.SHARED["give_up"] == 0.1
    assert inner.ANSWER_FORMULAS[0].name == "values" and inner.ANSWER_FORMULAS[0].tries is None
    firsts, lasts = {}, {}
    for name in TRAININGS:
        sentence, firsts[name], lasts[name] = failed_of(logs[name][0])
        size = name.split("_")[1]
        assert f"At the {size} size {sentence}" in flat
        text_of = f"The first training of a seed solves `values` for {firsts[name]} of the 6"
        assert f"{text_of} seeds, and each other chain for each seed." in flat
    assert lasts == {"train_small": [], "train_full": [], "fresh_small": [], "fresh_full": [105]}
    text_of = "The seed 105 needed 8 trainings of `values`, and 8 is the most that the module"
    assert f"{text_of} runs for a chain" in flat
    first = firsts["train_full"] + firsts["fresh_full"]
    assert f"the first training solves `values` for {first} of the 12 seeds." in flat
    assert "up to 8 times, and one seed needed the 8 (sections 4 and 6)" in flat
    # The count of 30 more seeds of the chain `values` alone (section 7).
    counted = {}
    for name in COUNTS:
        size = name.split("_")[1]
        command, head, lines = read(name)
        seeds = ",".join(map(str, MORE))
        assert command.endswith(f" train.py size={size} seeds={seeds} device=cuda chains=values")
        assert head == f"{size} size, {STATES}, device cuda, lesson 2000, compare 0, chains values"
        assert [line["seed"] for line in lines] == MORE
        stopped = no_fit = 0
        # The line of a seed is one of its size: the causes, and the weights of the tables.
        variables = 5 if size == "small" else 50
        weights = {"free": 3 * variables, "force": 2 * variables}
        weights |= {"pick": variables * (variables + 1) // 2}
        for line in lines:
            assert line["chain"] == "values" and line["source"] == "answers" and line["known"]
            assert (line["method"], line["causes"]) == ("shared", variables)
            assert "failed" not in line and "small_examples" not in line
            assert line["exact"] and line["tried"][-1] == {"fits": True, "wrong": 0}
            assert line["trainings"] == len(line["tried"]) <= 8
            assert all(line["hand"].values()) and set(line["hand"]) == set(BLOCKS["values"])
            assert line["weights"] == weights
            # The examples of the lesson and of each check: none of them is an empty set.
            assert (line["examples"], line["test_examples"]) == (900_000, 180_000)
            assert line["teacher_examples"] > 900_000 and line["teacher_test_examples"] > 180_000
            for key in ("wrong_examples", "test_wrong_examples"):
                assert line[key] == line[f"teacher_{key}"] == 0
            for part in ("test", "teacher", "teacher_test"):
                assert 0 <= line[f"{part}_seen"] <= line[f"{part}_examples"]
            for tried in line["tried"][:-1]:
                # A training that did not solve the chain. The module stopped it: it then
                # has no count of wrong examples. Or its whole numbers were right in each
                # example, and its inner neurons did not fit.
                if "stopped" in tried:
                    assert tried == {"stopped": tried["stopped"], "fits": False}
                    stopped += 1
                else:
                    assert tried == {"fits": False, "wrong": 0}
                    no_fit += 1
        numbers = collections.Counter(line["trainings"] for line in lines)
        spread = ", ".join(
            f"{count} with {number} training{'s' if number > 1 else ''}"
            for number, count in sorted(numbers.items())
        )
        whole = sum(line["trainings"] for line in lines)
        assert stopped + no_fit == whole - 30
        row = f"| {size} | 30 | 30 of 30 | {numbers[1]} of 30 | {spread} | {max(numbers)} |"
        assert f"{row} {whole} |" in rows
        counted[size] = (numbers[1], max(numbers), stopped, no_fit)
    big_first, big_most, big_stopped, big_no_fit = counted["full"]
    few_first, few_most, few_stopped, few_no_fit = counted["small"]
    text_of = "A count with 30 more seeds for this chain alone had no seed that failed: 30 of 30"
    text_of += f" at each size, with up to {big_most} trainings for a seed at the full size"
    assert text_of in flat
    text_of = f"At the full size the first training solved {big_first} of the 30 seeds, and at the"
    text_of += f" small size {few_first}. The seed with the most trainings needed {big_most} at the"
    assert f"{text_of} full size and {few_most} at the small size, of 8 at most." in flat
    text_of = f"Of the {big_stopped + big_no_fit} trainings at the full size that did not solve"
    text_of += f" the chain, the module stopped {big_stopped} at a check, with more than a tenth"
    text_of += f" of the examples far from their targets, and {big_no_fit} gave right whole numbers"
    text_of += " whose inner neurons did not fit the places of the model. At the small size these"
    text_of += " are"
    assert f"{text_of} {few_stopped} and {few_no_fit} of {few_stopped + few_no_fit}." in flat
    text_of = "A training that the module stops has no count of wrong examples: its whole"
    text_of += " numbers are not checked. Each training that was not stopped had 0 wrong examples."
    assert text_of in flat
    assert "No training ended with whole numbers that fit" not in flat
    # The seeds of the count, as section 7 names them.
    part = flat[flat.index("## 7. Thirty more seeds") : flat.index("## 8. ")]
    text_of = f"for 30 seeds more at each size, the seeds {MORE[0]} to {MORE[-1]}."
    assert text_of in part and len(MORE) == 30
    # What 30 seeds with no failure say: two sums, with what they take for granted.
    assert round(1 / 0.9**30) == 24 and 0.45 < (1 - 1 / 40) ** 30 < 0.5
    text_of = "They take each seed as a draw of its own with the same chance to fail, which is"
    assert f"{text_of} not shown (the next point). If this chance were one in ten, 30 seeds" in part
    assert "30 seeds with no failure would come up about 1 time in 24." in part
    text_of = "So the count speaks against a share of failing seeds of a tenth or more. It does"
    text_of += " not speak against a share of some percent: with a chance of one in 40, 30 seeds"
    assert f"{text_of} have no failure about every second time." in part
    assert "Neither sum says how likely a share is, given the count." in part
    for word in ("ruled out", "unlikely", "proves", "shows that no seed"):
        assert word not in part
    assert "**The 30 seeds are not 30 draws that share nothing.**" in part
    assert "it refuses an argument that is there twice." in part
    assert "the seed 200 at the small size gave the line of `logs/values_small.log` again" in part
    text_of = "their answers are the first answers of that training, and their clauses are"
    assert f"{text_of} other ones." in part
    assert "The two sizes have the same 30 seeds, so they are two counts and not 60" in flat
    text_of = "**The seconds of these two logs say little.** Other runs shared the graphics"
    assert f"{text_of} card." in flat
    text_of = "A count of 30 more seeds of `values` alone had no seed that failed, at each size,"
    assert f"{text_of} with {max(big_most, few_most)} trainings at most for a seed." in main
    # The count is for these seeds: a check with no log had a seed that was not solved.
    assert "are a count of these seeds with these numbers, and no promise for another" in flat
    assert "`values` was solved for 15 of its 16 seeds, and one seed failed each of" in flat
    text_of = "no promise for another seed: in a check with the small numbers of the tests"
    assert text_of in main
    # What the checks say, over the twelve seeds of a size.
    values = new_of([line for line in big if line["chain"] == "values"], "teacher")
    conflict = new_of([line for line in big if line["chain"] == "conflict"], "teacher")
    text_of = f"At the full size, {values[1]:,} of the {values[0]:,} examples of the teacher of"
    assert f"{text_of} `values` are new to the chain, over the twelve seeds of this text" in flat
    assert f"and {conflict[1]:,} of {conflict[0]:,} of `conflict`, with no wrong example." in flat
    for some in (big, little):
        branch = new_of([line for line in some if line["chain"] == "can_branch"], "teacher")
        assert branch[1] == 0
    assert "it has 51 different inputs in all, and no example of a check is new" in flat
    values = new_of([line for line in little if line["chain"] == "values"], "teacher")
    conflict = new_of([line for line in little if line["chain"] == "conflict"], "teacher")
    text_of = f"At the small size {values[1]:,} of the {values[0]:,} examples of the teacher of"
    text_of += f" `values` are new, and {conflict[1]:,} of {conflict[0]:,} of `conflict`"
    assert text_of in flat
    # The seconds of the four chains of a seed at the full size.
    for name, end in (("train_full", " on one graphics card."), ("fresh_full", ".")):
        by_chain = logs[name][0]
        sums = [sum(by_chain[chain][place]["seconds"] for chain in CHAINS) for place in range(6)]
        text_of = f"the four chains of a seed take {min(sums):.0f} to {max(sums):.0f} seconds"
        assert f"{text_of} together{end}" in flat
    assert "the four trainings of a seed take" not in flat
    assert "For `conflict` it also has the making of the lesson of the small sizes." in flat
    # The states of the teacher of a seed: those that it draws, for its two sets, and the
    # states of its searches. Each chain has the same states.
    drawn = 300_000 + 600_000 + (300_000 + 600_000) // 5
    searched = {}
    for size, some in (("full", big), ("small", little)):
        counts = collections.Counter()
        for line in some:
            assert line["teacher_examples"] > 900_000 and line["teacher_test_examples"] > 180_000
            both = line["teacher_examples"] + line["teacher_test_examples"]
            counts[line["seed"], both - drawn] += 1
        assert len(counts) == 12 and set(counts.values()) == {4}
        searched[size] = sorted(count for _, count in counts)
    text_of = f"a seed has {drawn:,} of them at each size, next to {searched['full'][0]:,} to"
    text_of += f" {searched['full'][-1]:,} states of searches at the full size, and"
    assert f"{text_of} {searched['small'][0]:,} to {searched['small'][-1]:,} at the small" in flat
    assert "The second set has a fifth as many of each, with other seeds." in flat
    assert "No run counted how many states of the searches are of neither kind." in flat
    assert "mostly of neither kind" not in flat and "mostly of neither kind" not in main
    # The settings: those of the two chains of the runs with the teacher, and those of a
    # chain with no setting of its own for the two blocks that are new as chains.
    by_name = {chain.name: chain for chain in inner.ANSWER_FORMULAS}
    for name in ("writes", "can_branch"):
        chain = by_name[name]
        assert (chain.steps, chain.cost, chain.tries, chain.options) == (10_000, 0.001, None, ())
    # The sites of `values` and of `writes` come from the causes since a later step: with
    # the causes of the rules they are the variables.
    assert by_name["writes"].sites == by_name["values"].sites == "causes"
    assert by_name["can_branch"].sites == "one"
    learn = inspect.signature(trained.learn).parameters
    assert (learn["steps"].default, learn["cost"].default) == (3000, 0.0001)
    assert inner.SHARED["stages"] is True
    text_of = "with 3,000 steps and a cost of 0.0001 for the size of a weight (`trained.learn`)."
    assert text_of in flat
    text_of = "10,000 steps, a cost of 0.001, the stages of the method with shared weights, and"
    assert f"{text_of} up to 8 trainings. A variable is a site of `writes`." in flat
    assert "No setting was changed" not in flat
    for name in ("values", "conflict"):
        known = {chain.name: chain for chain in inner.SHARED_CHAINS["sat"]}[name]
        sites = "causes" if name == "values" else known.sites
        assert by_name[name] == dataclasses.replace(known, source="answers", sites=sites)
    teachers = {chain.name: chain.sites for chain in inner.SHARED_CHAINS["sat"]}
    assert teachers == {"values": "variables", "conflict": "clauses"}
    # The comparison.
    for name, variables in (("train_full", (10, 20, 30, 50, 12)), ("train_small", (5,))):
        hand = logs[name][2]
        assert [line["variables"] for line in hand["formulas"]] == list(variables)
        for line in hand["formulas"]:
            row = f"| {line['kind']} | {line['variables']} | 200 | 200 | 200 | 200 |"
            assert rows.count(row) == 1
    assert logs["fresh_full"][2]["formulas"] == logs["train_full"][2]["formulas"]
    assert logs["fresh_small"][2]["formulas"] == logs["train_small"][2]["formulas"]
    # The table that is not the hand-written one: the trainings of its seed again.
    for name, clauses in (("tables_small", 8), ("tables_full", 240)):
        command, head, (table, last) = read(name)
        assert command.endswith(f"tables.py size={name.split('_')[1]} seeds=103 device=cuda")
        assert head == f"{name.split('_')[1]} size, {STATES}, device cuda, lesson 2000"
        assert last == {"seed": 103, "solved": 4, "blocks": 7, "other": ["sound"]}
        assert (table["seed"], table["chain"], table["block"]) == OTHER and table["places"]
        assert table["weights"] == {
            "empty": {"learned": {"-2": clauses}, "hand": {"-1": clauses}},
            "on": {"learned": {"1": 1}, "hand": {"1": 1}},
        }
    assert "For 5 of these 6 seeds each table is the hand-written one again" in flat
    text_of = "the neuron of `sound` has the weight -2 from each of the 8 or 240 neurons of"
    assert f"In the replay, {text_of} `empty`, where the hand-written table has -1." in flat
    # The first runs have the number of the weights of the table that are not 0, and not
    # the weights: as many as the hand-written table has.
    for name, clauses in (("fresh_small", 8), ("fresh_full", 240)):
        (line,) = [one for one in logs[name][0]["conflict"] if one["seed"] == 103]
        assert line["weights"] == {"empty": 2 * clauses, "sound": clauses + 1}
        assert line["hand"] == {"empty": True, "sound": False}
    assert "how many of its weights are not 0: 9 and 241, as many as the hand-written" in flat
    assert "nothing else ties the weights of the replay to the first runs" in flat
    assert "Each of them runs a training of its own, but with the same examples" in flat
    assert "both come from one training" not in flat and "from one training" not in main
    # The program of the comparison has the variables of the model.
    assert "The program gets the variables of the model, 50 at the full size, for each set" in flat
    assert shared.BASE["variables"] == 50
    assert "The program gets the 50 variables of the model there" in main
    # The logs are those of the code before a review: the limit of rounds is one of its
    # changes, and each run of the logs stopped with no limit.
    assert "A run of a model in the comparison has a limit of rounds (`shared.ROUNDS`)." in flat
    assert "A replay with the code after the review gave each line again, but for its" in flat
    for name in TRAININGS:
        for run_of in (logs[name][2], *logs[name][1]):
            assert all(line["stopped"] == line["formulas"] for line in run_of["formulas"])
    # A clause can have the literals of a cause.
    assert "The clauses are no causes" not in flat
    assert "a clause with a variable and its opposite, which a made-up formula can have" in flat
    # How many answers the search needs.
    for name in LOGS[:2]:
        _, head, lines = read(name)
        variables = 5 if "small" in name else 50
        assert head == f"{name.split('_')[1]} size, {variables} variables, draws 40"
        enough = None
        for line in lines:
            assert line["draws"] == 40 and line["other"] == 0
            counts = (line["known"], line["too_few"], line["misfits"], line["other_form"])
            assert sum(counts) == 40
            row = f"| {line['answers']} | {counts[0]} of 40 | {counts[1]} | {counts[2]} |"
            assert f"{row} {counts[3]} |" in rows
            if line["known"] < 40:
                enough = None
            elif enough is None:
                enough = line["answers"]
        assert enough is not None
        if "full" in name:
            assert f"From {enough} formulas at the full size and from" in flat
            assert f"With {enough} formulas or more, each of 40 draws gives the two" in flat
        else:
            assert f"and from {enough} at the small size, each of the 40 draws gives" in flat
    # The part of the main README.
    assert "### The formulas from formulas and their answers" in main
    assert f"96 of 96 chains, with {trainings:,} trainings." in main
    assert f"at the full size it solves `values` for {first} of the 12 seeds" in main
    assert "166 of the 168 learned tables are the hand-written ones, weight for weight." in main
    text_of = f"states that it draws at random, {drawn:,} for a seed, and the others are the"
    middle = sum(searched["full"]) / 12
    assert 80_500 < middle < 81_500 and all(79_000 < one < 83_000 for one in searched["full"])
    assert f"{text_of} states of its searches, about 81,000 for a seed at the full size" in main
    assert "In a replay of these trainings the table has the weight -2" in main
    assert "The settings of `writes` and `can_branch` as chains are new choices" in main
    text_of = f"At the full size, 0 of its {big_whole:,} examples are wrong, and"
    assert f"{text_of} {big_new:,} of them are new to their chain" in main
    text_of = f"At the small size 0 of {small_whole:,} are wrong and {small_new:,} are new"
    assert text_of in main
    assert "- **The formulas from formulas and answers.** A chain of SAT can have this" in main
    assert "One test reads the logs in `experiments/formula_answers/logs/`." in main
