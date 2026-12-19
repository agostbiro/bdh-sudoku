"""Tests of the experiment `experiments/guess_inside`: the scripts, and the texts against
the logs of the runs."""

import dataclasses
import importlib.util
import json

import numpy as np
import pytest
from test_guess_turns import run
from test_relayed import made_up_rule

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, costed, inner, maze, relayed, sat, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "guess_inside"
# Small numbers for a training of the tests, as arguments of the script and as numbers.
FEW = {"puzzles": 150, "states": 300, "tried": 3, "least": 10, "turns": 2}
FEW |= {"steps": 300, "batch": 64, "bins": 64}
FORM = relayed.Form(3, 8, 5)
SMALL = ("lesson=300", "form=3,8,5", *(f"{name}={number}" for name, number in FEW.items()))
SIZE = inner.SMALL_SIZES


@pytest.fixture(scope="module")
def scripts():
    """The two scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("train", "model"):
        path = FOLDER / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"guess_inside_{name}", path)
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


def edges(model):
    return set(zip(model.gx_target.tolist(), model.gx_source.tolist(), model.gx_weight.tolist()))


def test_the_script_of_the_training(scripts, monkeypatch, capsys, tmp_path):
    train = scripts["train"]
    arguments = ("size=small", "seeds=0,4", *SMALL, f"save={tmp_path}")
    head, *lines = run(train, monkeypatch, capsys, *arguments)
    numbers = costed.NUMBERS | FEW | {"sends": 3, "marks": 8, "levels": 5, "classes": 6}
    assert head == f"small size, {numbers}, device cpu, lesson 300, loss group"
    lines = [json.loads(line) for line in lines]
    assert [(line["seed"], line["rule"]) for line in lines] == [
        (seed, rule) for seed in (0, 4) for rule in ("turn", "turn", "chain")
    ]
    empty = train.model_of(SIZE, FORM)
    assert train.sizes_of(2) == SIZE == shared.sizes(empty)
    assert train.sizes_of(3) == shared.Sizes(3, **shared.BASE)
    for seed, (*turns, chain) in ((0, lines[:3]), (4, lines[3:])):
        # The training is that of `costed.learned_rule` with the puzzles of the seed, the
        # causes of their answers and the numbers of the form of the model.
        quiz, grids = answers.puzzles_of(2, 300, seed)
        found, _ = answers.causes(grids, 2)
        few = FEW | {"sends": 3, "marks": 8, "classes": 6}
        rule, facts = costed.learned_rule(quiz, grids, found, 2, seed, loss="group", **few)
        for line, turn in zip(turns, facts["turns"], strict=True):
            assert {name: line[name] for name in turn} == turn
            assert line["causes"] == 64 and line["known"] and line["few_clues"]
            assert line["loss_form"] == "group" and line["kinds"] == [16, 32, 16]
            assert "check" not in line and line["seconds"] >= 0
        assert turns[-1]["score"] == rule.score.lists()
        assert chain["exact"] and chain["wrong_examples"] == chain["test_wrong_examples"] == 0
        assert chain["examples"] == 500 and chain["test_examples"] > 30
        assert chain["form"] == {"sends": 3, "marks": 8, "levels": 5} and "failed" not in chain
        # The file has the tables of the rule, and the model with them is the model that
        # is built with the rule.
        store = trained.load(tmp_path / f"seed{seed}.npz")
        assert list(store) == ["sudoku-2"] and list(store["sudoku-2"]) == list(relayed.BLOCKS)
        tables = relayed.tables(rule, FORM)
        for name, table in tables.items():
            mine = store["sudoku-2"][name]
            assert all(np.array_equal(getattr(mine, p), getattr(table, p)) for p in vars(table))
        assert chain["tables"] == {name: len(table.values) for name, table in tables.items()}
        direct = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, FORM, rule)
        assert (chain["neurons"], chain["edges"]) == (direct.count, len(direct.gx_weight))
        assert chain["neurons"] == empty.count and chain["edges_before"] == len(empty.gx_weight)
    assert lines[1]["score"] != lines[4]["score"]
    # The first form of the loss is an argument, and gives another score.
    state = run(train, monkeypatch, capsys, "size=small", *SMALL, "loss=state")
    assert state[0].endswith("lesson 300, loss state")
    first = json.loads(state[1])
    assert "loss_form" not in first and first["score"] != lines[0]["score"]
    assert first["kept"] == lines[0]["kept"]
    # A chain with no rule has its reason, and no file.
    lines = run(train, monkeypatch, capsys, "size=small", "seeds=7", *SMALL[:-6], "least=100000")
    turn, chain = (json.loads(line) for line in lines[1:])
    assert turn["score"] is None and not chain["exact"] and chain["tables"] is None
    assert chain["failed"] == "A turn of the training kept too few states."
    assert chain["edges"] == chain["edges_before"]
    saved = ("size=small", "seeds=7", *SMALL[:-6], "least=100000", f"save={tmp_path}")
    run(train, monkeypatch, capsys, *saved)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["seed0.npz", "seed4.npz"]
    with pytest.raises(SystemExit, match="no argument `sends`"):
        run(train, monkeypatch, capsys, "size=small", *SMALL, "sends=2")
    with pytest.raises(SystemExit, match="The argument `loss` is state or group"):
        run(train, monkeypatch, capsys, "size=small", *SMALL, "loss=mean")
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(train, monkeypatch, capsys, "size=Full", *SMALL)
    for name in ("random", "few"):
        with pytest.raises(SystemExit, match="`random` and `few` are for `chains=sudoku`"):
            run(train, monkeypatch, capsys, "size=small", *SMALL, f"{name}=500")
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 0 or more"):
            run(train, monkeypatch, capsys, "size=small", *SMALL, "chains=sudoku", f"{name}=-1")
    # A number that is too small is an error, and no shorter training: `puzzles=-1` would
    # be each puzzle but the last one.
    assert train.WHOLE == inner.COST_NUMBERS and len(train.WHOLE) == 12
    for name in (*train.WHOLE, "lesson", "workers"):
        for number in (0, -1):
            with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
                run(train, monkeypatch, capsys, "size=small", *SMALL, f"{name}={number}")
    with pytest.raises(SystemExit, match="The argument `seeds` is 0 or more"):
        run(train, monkeypatch, capsys, "size=small", *SMALL, "seeds=3,-1")


def test_the_scripts_with_each_chain_of_sudoku(scripts, monkeypatch, capsys, tmp_path):
    """With `chains=sudoku`, one run of the module trains the chain of the guess and the
    other chains of Sudoku of a model with the net, and the script of the model runs the
    model with the tables of each of them. Here the other chains are `conflict` and
    `naked`, and their trainings have fewer steps: the chain `writes` takes minutes."""
    train, model = scripts["train"], scripts["model"]
    real, seen, results = inner.train, [], []

    def short(size, empty, tasks, chains, **options):
        seen.append((tasks, [chain.name for chain in chains["sudoku"]], options))
        few = {"steps": 3000, "calm": 500, "harden": 1500, "batch": 1024}
        results.append(real(size, empty, tasks, chains, **options, **few))
        return results[-1]

    monkeypatch.setattr(inner, "train", short)
    known = tuple(chain for chain in inner.COST_CHAINS["sudoku"] if chain.name != "writes")
    names = ["guess", "writes", "conflict", "naked"]
    assert [chain.name for chain in inner.COST_CHAINS["sudoku"]] == names
    monkeypatch.setattr(inner, "COST_CHAINS", inner.COST_CHAINS | {"sudoku": known})
    # With no argument, the numbers of the states are those of the saved run with answers.
    assert train.STATES == {name: inner.TRAINING[name] for name in ("random", "few")}
    assert train.STATES == {"random": 300_000, "few": 600_000}
    arguments = ("size=small", "seeds=2", *SMALL, "chains=sudoku", "random=20000", "few=20000")
    head, *lines = run(train, monkeypatch, capsys, *arguments, f"save={tmp_path / 'weights'}")
    numbers = costed.NUMBERS | FEW | {"random": 20_000, "few": 20_000}
    numbers |= {"sends": 3, "marks": 8, "levels": 5, "classes": 6}
    assert head == f"small size, {numbers}, device cpu, lesson 300, loss group"
    ((tasks, names, options),) = seen
    assert (tasks, names) == (("sudoku",), ["guess", "conflict", "naked"])
    assert options == {"searches": 300, "seed": 2, "workers": 1, "device": "cpu"} | {
        "random": 20_000,
        "few": 20_000,
    }
    *turns, guess, conflict, naked, whole = (json.loads(line) for line in lines)
    assert [line["rule"] for line in turns] == ["turn", "turn"]
    assert guess["rule"] == conflict["rule"] == naked["rule"] == "chain"
    assert "chain" not in guess and guess["exact"]
    for line, name in ((conflict, "conflict"), (naked, "naked")):
        assert line["exact"] and line["chain"] == name
        assert (line["method"], line["source"]) == ("shared", "answers")
        assert line["wrong_examples"] == line["test_wrong_examples"] == 0
        assert line["examples"] == 40_000 and line["teacher_wrong_examples"] == 0
        assert line["teacher_examples"] > 40_000 and line["teacher_test_wrong_examples"] == 0
        assert line["trainings"] >= 1 and "failed" not in line
    # The chain with no inner block has the hand-written table. The other one has no such
    # comparison: its inner neurons have no fixed places.
    assert naked["hand"] is True and "hand" not in conflict and "hand" not in guess
    assert whole == {"seed": 2, "rule": "model", "solved": ["guess", "conflict", "naked"]} | {
        "edges": whole["edges"]
    }
    # The file has the tables of the three chains, and the model with them has the edges
    # of the last line. The line of the guess has the model with the tables of the net only.
    store = trained.load(tmp_path / "weights" / "seed2.npz")["sudoku-2"]
    others = ("empty_cell", "no_place", "sound", "naked")
    block = trained.block_of("sudoku", "naked")
    assert (store["naked"] == trained.hand(train.model_of(SIZE, FORM), "sudoku", block)).all()
    assert sorted(store) == sorted((*relayed.BLOCKS, *others))
    empty = train.model_of(SIZE, FORM)
    learned = {("sudoku", name): table for name, table in store.items()}
    both = inner.wire(empty, learned, SIZE)
    net = {key: table for key, table in learned.items() if key[1] in relayed.BLOCKS}
    assert whole["edges"] == len(both.gx_weight)
    assert guess["edges"] == len(inner.wire(empty, net, SIZE).gx_weight)
    # The same training with another table of `naked`: one weight of the hand-written
    # table has another size, and no other place has a weight. It is not the hand-written
    # one. And with no table of it: the chain is not solved, and its line has no `hand`.
    tables, facts = results[0]
    one_more = np.array(tables["sudoku", "naked"])
    assert one_more[0, 1] == -1
    one_more[0, 1] = -2
    assert np.count_nonzero(one_more) == np.count_nonzero(tables["sudoku", "naked"])
    twice = tables | {("sudoku", "naked"): one_more}
    monkeypatch.setattr(inner, "train", lambda *given, **named: (twice, facts))
    *_, other, _ = (json.loads(line) for line in run(train, monkeypatch, capsys, *arguments)[1:])
    assert other == naked | {"hand": False}
    less = {key: table for key, table in tables.items() if key != ("sudoku", "naked")}
    failed = [fact | ({"exact": False} if fact["chain"] == "naked" else {}) for fact in facts]
    monkeypatch.setattr(inner, "train", lambda *given, **named: (less, failed))
    *_, other, last = (json.loads(line) for line in run(train, monkeypatch, capsys, *arguments)[1:])
    assert other == {key: value for key, value in naked.items() if key != "hand"} | {
        "exact": False
    }
    assert last["solved"] == ["guess", "conflict"] and last["edges"] == whole["edges"]
    # The script of the model reads this log: the model of each line has the learned
    # conflict and the learned block `naked`, also before the training of its guess.
    monkeypatch.setattr(inner, "train", real)
    monkeypatch.setattr(model, "LOGS", tmp_path)
    monkeypatch.setattr(model, "HERE", tmp_path)
    command = "$ python train.py size=small seeds=2 chains=sudoku save=weights"
    (tmp_path / "all.log").write_text("\n".join([command, head, *lines]) + "\n")
    # The log says which chains the run solved, and where it saved their tables.
    *_, blocks, saved, hands = model.log_of("all")
    assert blocks == {2: {*relayed.BLOCKS, *others}} and saved == "weights"
    # The log says too that the table of `naked` is the hand-written one.
    assert hands == {2: {("naked",): True}}
    arguments = ("log=all", "check=60", "compare=25", "threads=2", "before=2")
    build, given = model.model_of, []

    def noted(tables, size, form, chains):
        given.append((None if tables is None else sorted(tables), form))
        return build(tables, size, form, chains)

    monkeypatch.setattr(model, "model_of", noted)
    present, before, after = (
        json.loads(line) for line in run(model, monkeypatch, capsys, *arguments)[1:]
    )
    assert sorted(given, key=lambda one: len(one[0] or ())) == [
        (None, None),
        (sorted(others), FORM),
        (sorted(store), FORM),
    ]
    assert (after["rule"], after["blocks"], after["tables_of_rule"]) == ("trained", 11, True)
    assert after["weights"] == len(both.gx_weight)
    rest = {key: table for key, table in learned.items() if key[1] in others}
    assert before["weights"] == len(inner.wire(empty, rest, SIZE).gx_weight)
    for line in (present, before, after):
        assert line["puzzles"] == line["stopped"] == line["right"] == 60
    assert before["compared"] == before["same_guesses"] == 25
    assert after["compared"] == after["same_guesses"] == 25
    # The file of another run of the same seed, with the tables of the net only: its net is
    # that of the log, and the other chains would be hand-written. It is an error.
    monkeypatch.setattr(model, "model_of", build)
    only = {name: table for name, table in store.items() if name in relayed.BLOCKS}
    trained.save(tmp_path / "net" / "seed2.npz", {"sudoku-2": only})
    with pytest.raises(SystemExit, match="has not the tables of the solved chains of this seed"):
        run(model, monkeypatch, capsys, "log=all", "check=20", "weights=net")
    capsys.readouterr()
    # A file with another table of `naked` than the log says: one weight has another
    # size, and the model has as many edges. It is an error. A log that says that the
    # table is not the hand-written one is the log of this file, and not of the first one.
    other_naked = np.array(store["naked"])
    other_naked[0, 1] = -2
    trained.save(tmp_path / "other" / "seed2.npz", {"sudoku-2": store | {"naked": other_naked}})
    text = "in `other` has other tables of naked than the log `all` says: `hand` is True"
    with pytest.raises(SystemExit, match=text):
        run(model, monkeypatch, capsys, "log=all", "check=20", "weights=other")
    capsys.readouterr()
    facts_of = [json.loads(line) for line in lines]
    facts_of = [fact | ({"hand": False} if "hand" in fact else {}) for fact in facts_of]
    assert sum("hand" in fact for fact in facts_of) == 1
    text = "\n".join([command, head, *map(json.dumps, facts_of)]) + "\n"
    (tmp_path / "not_hand.log").write_text(text)
    assert model.log_of("not_hand")[6] == {2: {("naked",): False}}
    (line,) = run(model, monkeypatch, capsys, "log=not_hand", "check=20", "weights=other")[1:]
    assert json.loads(line)["blocks"] == 11 and json.loads(line)["weights"] == after["weights"]
    text = "in `weights` has other tables of naked than the log `not_hand` says: `hand` is False"
    with pytest.raises(SystemExit, match=text):
        run(model, monkeypatch, capsys, "log=not_hand", "check=20")
    capsys.readouterr()
    # The other way round: a log of the guess alone, and the file with more chains.
    alone = [line for line in lines if "conflict" not in line and "naked" not in line]
    assert len(alone) == len(lines) - 3
    (tmp_path / "alone.log").write_text("\n".join([command, head, *alone]) + "\n")
    assert model.log_of("alone")[4] == {2: set(relayed.BLOCKS)}
    assert model.log_of("alone")[6] == {2: {}}
    with pytest.raises(SystemExit, match="in `weights` has not the tables of the solved chains"):
        run(model, monkeypatch, capsys, "log=alone", "check=20")
    capsys.readouterr()
    (line,) = run(model, monkeypatch, capsys, "log=alone", "check=20", "weights=net")[1:]
    assert json.loads(line)["blocks"] == len(relayed.BLOCKS)
    # A chain that the log does not call solved has no table in the file of its run: the
    # file with the tables of the net only is then the file of this log. The folder is the
    # last `save` of the command line, as for the script of the training.
    def log_without(name, missing, save):
        facts = [json.loads(line) for line in lines]
        facts = [
            fact | ({"exact": False} if fact.get("chain") in missing else {}) for fact in facts
        ]
        exact = [fact["exact"] for fact in facts if fact["rule"] == "chain"]
        assert exact == [True, "conflict" not in missing, "naked" not in missing]
        text = "\n".join([f"{command} save={save}", head, *map(json.dumps, facts)]) + "\n"
        (tmp_path / f"{name}.log").write_text(text)
        return model.log_of(name)[4:]

    blocks, saved, hands = log_without("unsolved", ("conflict", "naked"), "net")
    assert blocks == {2: set(relayed.BLOCKS)} and saved == "net"
    # A chain that is not solved has no table: the log says nothing of it.
    assert hands == {2: {}}
    (line,) = run(model, monkeypatch, capsys, "log=unsolved", "check=20")[1:]
    assert json.loads(line)["blocks"] == len(relayed.BLOCKS)
    with pytest.raises(SystemExit, match="in `weights` has not the tables of the solved chains"):
        run(model, monkeypatch, capsys, "log=unsolved", "check=20", "weights=weights")
    capsys.readouterr()
    # The same for the chain with no inner block: a log with only `conflict` not solved
    # is for a file with the tables of the net and of `naked`.
    blocks, saved, hands = log_without("half", ("conflict",), "half")
    assert blocks == {2: {*relayed.BLOCKS, "naked"}} and saved == "half"
    assert hands == {2: {("naked",): True}}
    trained.save(tmp_path / "half" / "seed2.npz", {"sudoku-2": only | {"naked": store["naked"]}})
    (line,) = run(model, monkeypatch, capsys, "log=half", "check=20")[1:]
    assert json.loads(line)["blocks"] == len(relayed.BLOCKS) + 1
    with pytest.raises(SystemExit, match="in `net` has not the tables of the solved chains"):
        run(model, monkeypatch, capsys, "log=half", "check=20", "weights=net")
    capsys.readouterr()
    with pytest.raises(SystemExit, match="The argument `chains` is guess or sudoku"):
        run(train, monkeypatch, capsys, "size=small", *SMALL, "chains=all")
    # A guess with no rule: the other chain is solved, and the run has no file.
    monkeypatch.setattr(inner, "train", short)
    arguments = ("size=small", "seeds=7", *SMALL[:-6], "least=100000", "chains=sudoku")
    arguments += ("random=20000", "few=20000", f"save={tmp_path / 'none'}")
    *_, guess, conflict, naked, whole = (
        json.loads(line) for line in run(train, monkeypatch, capsys, *arguments)[1:]
    )
    assert not guess["exact"] and conflict["exact"] and naked["exact"] and naked["hand"]
    assert whole["solved"] == ["conflict", "naked"]
    assert whole["edges"] == guess["edges"] == guess["edges_before"]
    assert not (tmp_path / "none").exists()


def test_the_script_of_the_block_naked(monkeypatch, capsys):
    """`naked.py`: the chain of the block `naked` alone, from puzzles and their answers,
    for each seed. The model has the net, and the training has the numbers of the script
    but for its steps."""
    path = FOLDER / "naked.py"
    spec = importlib.util.spec_from_file_location("guess_inside_naked", path)
    naked = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(naked)
    assert naked.STATES == {"random": 300_000, "few": 600_000}
    real, seen = inner.train, []

    def short(size, model, tasks, chains, **options):
        seen.append((size, model, tasks, chains, options))
        few = {"steps": 3000, "calm": 500, "harden": 1500, "batch": 1024}
        return real(size, model, tasks, chains, **options, **few)

    monkeypatch.setattr(inner, "train", short)
    arguments = ("seeds=1,6", "lesson=300", "random=20000", "few=20000")
    head, *lines = run(naked, monkeypatch, capsys, *arguments)
    assert head == "small size, {'random': 20000, 'few': 20000}, device cpu, lesson 300"
    first, second = (json.loads(line) for line in lines)
    assert [call[4]["seed"] for call in seen] == [first["seed"], second["seed"]] == [1, 6]
    for size, model, tasks, chains, options in seen:
        assert size == SIZE == shared.sizes(model) and tasks == ("sudoku",)
        assert chains == {"sudoku": (inner.ANSWER_NAKED,)}
        # The model is the one with the net of the module.
        assert "sudoku.count_cause" in model.groups
        assert len(model.groups["sudoku.sent"].ravel()) == 64 * inner.NET_FORM.sends
        assert {name: options[name] for name in ("searches", "random", "few", "device")} == {
            "searches": 300,
            "random": 20_000,
            "few": 20_000,
            "device": "cpu",
        }
    for line in (first, second):
        assert (line["chain"], line["method"], line["source"]) == ("naked", "shared", "answers")
        assert (line["causes"], line["known"], line["exact"]) == (64, True, True)
        assert (line["examples"], line["test_examples"]) == (40_000, 8_000)
        assert line["wrong_examples"] == line["test_wrong_examples"] == 0
        assert line["teacher_examples"] > 40_000 and line["teacher_wrong_examples"] == 0
        assert line["teacher_test_examples"] > 8_000 and line["teacher_test_wrong_examples"] == 0
        assert line["trainings"] >= 1 and line["weights"] == 256 and line["hand"] is True
        # One entry for each training, and the last one has no wrong example.
        assert len(line["tried"]) == line["trainings"] and line["tried"][-1] == {"wrong": 0}
        assert all(one != {"wrong": 0} and len(one) == 1 for one in line["tried"][:-1])
        assert line["seconds"] >= 0 and "failed" not in line
    # A training with a table that is not the hand-written one, and one with no table.
    def other(size, model, tasks, chains, **options):
        learned, facts = real(size, model, tasks, chains, **options, steps=3000, batch=1024)
        table = np.array(learned["sudoku", "naked"])
        assert table[0, 1] == -1
        table[0, 1] = -2
        return {("sudoku", "naked"): table}, facts

    monkeypatch.setattr(inner, "train", other)
    (line,) = run(naked, monkeypatch, capsys, *arguments[1:])[1:]
    assert (json.loads(line)["hand"], json.loads(line)["weights"]) == (False, 256)

    devices, trained_chains = [], []

    def none(size, model, tasks, chains, **options):
        devices.append(options["device"])
        trained_chains.append(chains)
        fact = {"chain": "naked", "method": "shared", "source": "answers", "exact": False}
        return {}, [fact | {"failed": "made up", "seconds": 0.0}]

    monkeypatch.setattr(inner, "train", none)
    # The device of the training is the argument.
    head, line = run(naked, monkeypatch, capsys, *arguments[1:], "device=cuda")
    assert head == "small size, {'random': 20000, 'few': 20000}, device cuda, lesson 300"
    assert devices == ["cuda"]
    # With `give_up`, the chain has this share for the stop of a training, and the head
    # says so. Without it, the chain is that of the module.
    assert trained_chains == [{"sudoku": (inner.ANSWER_NAKED,)}]
    assert dict(inner.ANSWER_NAKED.options) == {} and inner.SHARED["give_up"] == 0.1
    head, _ = run(naked, monkeypatch, capsys, *arguments[1:], "give_up=0")
    assert head.endswith(", device cpu, lesson 300, give_up 0.0")
    ((patient,),) = trained_chains[1].values()
    assert patient == dataclasses.replace(inner.ANSWER_NAKED, options=(("give_up", 0.0),))
    run(naked, monkeypatch, capsys, *arguments[1:], "give_up=0.25")
    assert dict(trained_chains[2]["sudoku"][0].options) == {"give_up": 0.25}
    for share in ("-0.1", "1.5"):
        with pytest.raises(SystemExit, match="The argument `give_up` is from 0 to 1"):
            run(naked, monkeypatch, capsys, f"give_up={share}")
    assert len(trained_chains) == 3
    assert json.loads(line) == {"seed": 0, "chain": "naked", "method": "shared"} | {
        "source": "answers",
        "exact": False,
        "failed": "made up",
        "trainings": 0,
        "tried": [],
        "weights": None,
        "hand": None,
        "seconds": 0.0,
    }
    # The trainings of a chain: one that the module stopped, one with wrong examples, and
    # the one that solved it.
    table = trained.hand(seen[0][1], "sudoku", trained.block_of("sudoku", "naked"))

    def third(size, model, tasks, chains, **options):
        fact = {"chain": "naked", "method": "shared", "source": "answers", "exact": True}
        tried = [{"seed": 0, "fits": False, "stopped": "the search"}]
        tried += [{"seed": 1000, "fits": True, "wrong": 3}, {"seed": 2000, "fits": True}]
        tried[-1]["wrong"] = 0
        return {("sudoku", "naked"): table}, [fact | {"tried": tried, "seconds": 1.5}]

    monkeypatch.setattr(inner, "train", third)
    (line,) = run(naked, monkeypatch, capsys, *arguments[1:])[1:]
    assert json.loads(line) == {"seed": 0, "chain": "naked", "method": "shared"} | {
        "source": "answers",
        "exact": True,
        "trainings": 3,
        "tried": [{"stopped": "the search"}, {"wrong": 3}, {"wrong": 0}],
        "weights": 256,
        "hand": True,
        "seconds": 1.5,
    }
    with pytest.raises(SystemExit, match="The argument `size` is small or full"):
        run(naked, monkeypatch, capsys, "size=Full")
    with pytest.raises(SystemExit, match="The script has no argument `chains`"):
        run(naked, monkeypatch, capsys, "chains=sudoku")
    with pytest.raises(SystemExit, match="The argument `lesson` is 1 or more"):
        run(naked, monkeypatch, capsys, "lesson=0")
    for name in ("seeds", "random", "few"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 0 or more"):
            run(naked, monkeypatch, capsys, f"{name}=-1")


def made_up_run(folder, name, rules, form, exact=None):
    """Write a made-up log of a training at 16 cells, and the tables of each seed: `rules`
    has the rule of the last turn of each seed. Return the rule of each seed with the graph
    of the causes of the answers of its puzzles."""
    head = "small size, made up, device cpu, lesson 150, loss group"
    lines, result = ["$ a command save=weights", head], {}
    for seed, rule in rules.items():
        found, _ = answers.causes(answers.puzzles_of(2, 150, seed)[1], 2)
        mine = relayed.Rule(relayed.Graph(found, 64), rule.score)
        other = made_up_rule(2, 1, 2, 1, 90 + seed).score.lists()
        for turn, lists in enumerate((other, mine.score.lists(), None)):
            fact = {"rule": "turn", "seed": seed, "turn": turn, "score": lists}
            lines.append(json.dumps(fact))
        solved = exact is None or seed in exact
        fact = {"rule": "chain", "seed": seed, "exact": solved, "form": vars(form)}
        lines.append(json.dumps(fact))
        tables = dict(relayed.tables(mine, form))
        trained.save(folder / "weights" / f"seed{seed}.npz", {"sudoku-2": tables})
        result[seed] = mine
    (folder / f"{name}.log").write_text("\n".join(lines) + "\n")
    return result


def test_the_script_of_the_model(scripts, monkeypatch, capsys, tmp_path):
    model = scripts["model"]
    monkeypatch.setattr(model, "LOGS", tmp_path)
    monkeypatch.setattr(model, "HERE", tmp_path)
    form = relayed.Form(3, 6, 6)
    rules = {0: made_up_rule(2, 2, 4, 5, 1), 4: made_up_rule(2, 0, 3, 3, 2)}
    rules = made_up_run(tmp_path, "made_up", rules, form)
    order, lesson, found, scores, blocks, saved, hands = model.log_of("made_up")
    assert hands == dict.fromkeys(scores, {})
    assert (order, lesson, found) == (2, 150, form) and list(scores) == [0, 4]
    assert blocks == {0: set(relayed.BLOCKS), 4: set(relayed.BLOCKS)} and saved == "weights"
    assert all(scores[seed] == rules[seed].score.lists() for seed in rules)
    # Small sets of mazes and of formulas, which fit the small model.
    # A maze of corridors needs 3 by 5 cells: none fits the small model.
    monkeypatch.setattr(maze, "SETS", (("random walls", 3, 4, 500), ("random walls", 2, 3, 9)))
    monkeypatch.setattr(maze, "SETS", (*maze.SETS, ("random walls", 8, 8, 500)))
    monkeypatch.setattr(sat, "SETS", (("mixed", 5, 0, 8, 500), ("3 literals", 10, 30, 55, 500)))
    arguments = ("log=made_up", "check=60", "compare=25", "threads=2", "before=4")
    arguments += ("mazes=30", "formulas=20")
    head, *lines = run(model, monkeypatch, capsys, *arguments)
    assert head == "log made_up, small size, check 60, limit 4000000, chains hand"
    lines = [json.loads(line) for line in lines]
    assert [(line["rule"], line["seed"]) for line in lines] == [
        ("trained", 0),
        ("present", 4),
        ("before", 4),
        ("trained", 4),
    ]
    empty = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, form)
    written = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2)
    present = lines.pop(1)
    assert (present["neurons"], present["weights"]) == (written.count, len(written.gx_weight))
    assert "compared" not in present and present["neurons"] < empty.count
    for line in (present, *lines):
        assert line["chains"] == "hand"
        assert line["puzzles"] == line["stopped"] == line["right"] == 60
        assert line["guesses"] > 60 and line["guesses"] > line["backs"] >= 0
        assert line["rounds"] > 60 * 16
        assert 0 < line["y_active"] < line["x_active"] < 1
    for line in lines:
        # Guess by guess, the model makes the guesses of the plain search with its rule.
        assert line["compared"] == line["same_guesses"] == 25
        assert line["neurons"] == empty.count
        # The mazes and the formulas of the sets that fit: the answers and the moves or the
        # guesses of the normal programs.
        assert [(one["kind"], one["rows"], one["columns"]) for one in line["mazes"]] == [
            ("random walls", 3, 4),
            ("random walls", 2, 3),
        ]
        for one, count in zip(line["mazes"], (30, 9), strict=True):
            assert one["mazes"] == one["stopped"] == one["same_answer"] == count
            assert one["same_moves"] == count
        (one,) = line["formulas"]
        assert (one["kind"], one["variables"]) == ("mixed", 5)
        assert one["formulas"] == one["stopped"] == one["same_answer"] == one["same_guesses"] == 20
        # The search of a model with the net waits longer at each rest: the mazes and the
        # formulas have the answers and the moves of the present model, and more rounds.
        for mine, other in zip(line["mazes"], present["mazes"], strict=True):
            more = {name for name in mine if mine[name] != other[name]}
            assert more == {"rounds_mean"} and mine["rounds_mean"] > other["rounds_mean"]
        assert line["formulas"][0]["rounds_mean"] > present["formulas"][0]["rounds_mean"]
    first, before, second = lines
    assert before["weights"] == len(empty.gx_weight) and "sends" not in before
    assert "tables_of_rule" not in before
    for line, (seed, rule) in zip((first, second), rules.items(), strict=True):
        score = rule.score
        assert (line["sends"], line["marks"]) == (len(score.send_bias), len(score.bias))
        assert line["levels"] == len(score.levels) and line["tables_of_rule"]
        assert line["blocks"] == len(relayed.BLOCKS)
        direct = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, form, rule)
        assert line["weights"] == len(direct.gx_weight)
        # The puzzles of a seed are those of the check of the training of the seed.
        clues = model.LEARNED.check_puzzles(2, 60, seed)
        result = shared.solve(model.FastKernel(direct), clues, 10**6)
        assert (line["guesses"], line["backs"]) == (result.pushes.sum(), result.pops.sum())
    assert (before["guesses"], before["backs"]) != (second["guesses"], second["backs"])
    # One seed alone, and no comparison.
    lines = run(model, monkeypatch, capsys, "log=made_up", "check=20", "seeds=4")[1:]
    (line,) = (json.loads(line) for line in lines)
    assert (line["rule"], line["seed"]) == ("trained", 4)
    assert not {"compared", "mazes", "formulas"} & set(line)
    # A plain search with another guess is not the same search. Here the first guess of
    # each plain search has another digit: only a puzzle with no guess is the same.
    search = costed.rule_search

    def other_digit(*given, events, **named):
        result = search(*given, events=events, **named)
        if events:
            kind, cell, digit = events[0]
            events[0] = (kind, cell, (digit + 1) % 4)
        return result

    arguments = ("log=made_up", "check=20", "seeds=0", "compare=20")
    (line,) = (json.loads(line) for line in run(model, monkeypatch, capsys, *arguments)[1:])
    assert line["compared"] == line["same_guesses"] == 20
    with monkeypatch.context() as patch:
        patch.setattr(costed, "rule_search", other_digit)
        (line,) = (json.loads(line) for line in run(model, monkeypatch, capsys, *arguments)[1:])
    direct = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, form, rules[0])
    clues = model.LEARNED.check_puzzles(2, 20, 0)
    none = int((shared.solve(model.FastKernel(direct), clues, 10**6).pushes == 0).sum())
    assert line["compared"] == 20 and line["same_guesses"] == none < 10
    # Tables that are not those of the score of the log.
    other = relayed.Rule(rules[4].graph, made_up_rule(2, 1, 4, 2, 7).score)
    tables = dict(relayed.tables(other, form))
    trained.save(tmp_path / "weights" / "seed4.npz", {"sudoku-2": tables})
    lines = run(model, monkeypatch, capsys, "log=made_up", "check=20", "seeds=4")[1:]
    assert not json.loads(lines[0])["tables_of_rule"]
    # A run is right only if its grid is correct and has the clues.
    with monkeypatch.context() as patch:
        patch.setattr(model.CAUSES, "correct", lambda digits, clues, order: digits[:, 0] > 2)
        lines = run(model, monkeypatch, capsys, "log=made_up", "check=20", "seeds=4")[1:]
    line = json.loads(lines[0])
    assert line["stopped"] == 20 and 0 < line["right"] < 20
    # A seed that the run does not have.
    with pytest.raises(SystemExit, match="no solved chain for a seed of `seeds`"):
        run(model, monkeypatch, capsys, "log=made_up", "check=20", "seeds=4,9")
    with pytest.raises(SystemExit, match="A seed of `before` is not a seed of the run"):
        run(model, monkeypatch, capsys, "log=made_up", "check=20", "seeds=4", "before=0")
    # A limit of rounds that no run reaches the end with: no run stopped, and none is right.
    arguments = ("log=made_up", "check=10", "seeds=0", "limit=20", "compare=5")
    head, *lines = run(model, monkeypatch, capsys, *arguments)
    line = json.loads(lines[0])
    assert head.endswith("limit 20, chains hand") and line["stopped"] == line["right"] == 0
    assert line["rounds"] == 200 and line["compared"] == line["same_guesses"] == 0
    with pytest.raises(SystemExit, match="no argument `puzzles`"):
        run(model, monkeypatch, capsys, "log=made_up", "puzzles=3")
    # A number below 0 is an error: `compare=-1` would be each puzzle but the last one.
    for name in ("compare", "mazes", "formulas"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 0 or more"):
            run(model, monkeypatch, capsys, "log=made_up", f"{name}=-1")
    for name in ("check", "limit", "threads"):
        with pytest.raises(SystemExit, match=f"The argument `{name}` is 1 or more"):
            run(model, monkeypatch, capsys, "log=made_up", f"{name}=0")
    # With no `weights`, the folder is that of the run of the log. A run that saved no
    # table has none.
    text = (tmp_path / "made_up.log").read_text()
    (tmp_path / "moved.log").write_text(text.replace("save=weights", "save=weights/moved"))
    (tmp_path / "weights" / "moved").mkdir()
    for seed in (0, 4):
        table = (tmp_path / "weights" / f"seed{seed}.npz").read_bytes()
        (tmp_path / "weights" / "moved" / f"seed{seed}.npz").write_bytes(table)
    (tmp_path / "weights" / "seed0.npz").unlink()
    lines = run(model, monkeypatch, capsys, "log=moved", "check=10", "seeds=0")[1:]
    assert json.loads(lines[0])["tables_of_rule"]
    with pytest.raises(FileNotFoundError):
        run(model, monkeypatch, capsys, "log=made_up", "check=10", "seeds=0")
    capsys.readouterr()
    (tmp_path / "unsaved.log").write_text(text.replace(" save=weights", ""))
    with pytest.raises(SystemExit, match="The run of the log `unsaved` saved no table"):
        run(model, monkeypatch, capsys, "log=unsaved", "check=10")
    lines = run(model, monkeypatch, capsys, "log=unsaved", "check=10", "weights=weights/moved")
    assert len(lines) == 3
    with pytest.raises(SystemExit, match="The argument `chains` is hand or answers"):
        run(model, monkeypatch, capsys, "log=made_up", "chains=all")
    # A seed whose chain is not solved has no model, and a log with no solved chain none.
    made_up_run(tmp_path, "part", {0: rules[0], 4: rules[4]}, form, exact={4})
    assert list(model.log_of("part")[3]) == [4]
    made_up_run(tmp_path, "none", {0: rules[0]}, form, exact=set())
    with pytest.raises(SystemExit, match="The log `none` has no solved chain"):
        run(model, monkeypatch, capsys, "log=none")


def test_the_model_of_the_script_with_learned_chains(scripts, monkeypatch, capsys, tmp_path):
    model = scripts["model"]
    assert model.BASE_FILE == REPO_DIR / trained.WEIGHTS_FILE
    assert model.ANSWERS_FILE == REPO_DIR / inner.ANSWERS_WEIGHTS_FILE
    monkeypatch.setattr(model, "LOGS", tmp_path)
    monkeypatch.setattr(model, "HERE", tmp_path)
    form = relayed.Form(3, 6, 6)
    rules = made_up_run(tmp_path, "made_up", {2: made_up_rule(2, 2, 4, 5, 1)}, form)
    # Made-up files of weights for the small model: the hand-written weights of each block
    # as those of `trained.py`, and the blocks of each chain as those of the run with
    # answers, with two inner neurons in other places.
    written = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2)
    base = {
        trained.key(task, SIZE): {
            block.name: trained.hand(written, task, block) for block in trained.BLOCKS[task]
        }
        for task in trained.TASKS
    }
    chains = {
        task: {name for chain in inner.ANSWER_CHAINS[task] for name in chain.inner + chain.taught}
        for task in trained.TASKS
    }
    store = {
        key: {name: table.copy() for name, table in blocks.items() if name in chains[task]}
        for task, (key, blocks) in zip(trained.TASKS, base.items(), strict=True)
    }
    assert set(trained.NO_NET) - {"can_branch"} < set(store["sudoku-2"])
    # Two neurons of `empty_cell` swap their places: `sound` has the same weight for each.
    table = store["sudoku-2"]["empty_cell"]
    table[[0, 3]] = table[[3, 0]]
    assert len(np.unique(store["sudoku-2"]["sound"][:, :-1])) == 1
    trained.save(tmp_path / "base.npz", base)
    trained.save(tmp_path / "answers.npz", store)
    monkeypatch.setattr(model, "BASE_FILE", tmp_path / "base.npz")
    monkeypatch.setattr(model, "ANSWERS_FILE", tmp_path / "answers.npz")
    arguments = ("log=made_up", "check=40", "compare=20", "threads=2", "before=2")
    head, *lines = run(model, monkeypatch, capsys, *arguments, "chains=answers")
    assert head == "log made_up, small size, check 40, limit 4000000, chains answers"
    present, before, line = (json.loads(one) for one in lines)
    hand = [json.loads(one) for one in run(model, monkeypatch, capsys, *arguments)[1:]]
    assert [one["rule"] for one in hand] == ["present", "before", "trained"]
    for mine, other in zip((present, before, line), hand, strict=True):
        assert mine["chains"] == "answers" and other["chains"] == "hand"
        assert mine["puzzles"] == mine["stopped"] == mine["right"] == 40
        assert mine.get("compared") == mine.get("same_guesses") == other.get("compared")
        # The same search as in the model with hand-written weights, with as many edges.
        for name in ("neurons", "weights", "guesses", "backs", "rounds"):
            assert mine[name] == other[name], name
    assert line["compared"] == 20 and "compared" not in present
    assert line["tables_of_rule"] and before["weights"] < line["weights"]
    # The present model of this kind has each chain of the file, with its chain `guess`.
    whole = inner.inner_model(store, base, 3, 4, 5, 8, order=2)
    assert edges(model.model_of(None, SIZE, None, "answers")) == edges(whole)
    # The model is that of `inner.inner_model` with the two files, and the tables of the
    # seed in the place of the chain `guess` of the file.
    tables = dict(relayed.tables(rules[2], form))
    mine = model.model_of(tables, SIZE, form, "answers")
    kept = {name: t for name, t in store["sudoku-2"].items() if name not in trained.NO_NET}
    whole = store | {"sudoku-2": kept | tables}
    direct = inner.inner_model(whole, base, 3, 4, 5, 8, order=2, form=form)
    assert edges(mine) == edges(direct) != edges(model.model_of(tables, SIZE, form, "hand"))
    # With no tables: the model before a training, with the chains of the file.
    none = inner.inner_model(store | {"sudoku-2": kept}, base, 3, 4, 5, 8, order=2, form=form)
    assert edges(model.model_of(None, SIZE, form, "answers")) == edges(none)
    # A file with no model of the size of the log.
    trained.save(tmp_path / "answers.npz", {"sudoku-3": store["sudoku-2"]})
    with pytest.raises(SystemExit, match="has no model of this size"):
        model.model_of(tables, SIZE, form, "answers")


BEFORE = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python"
OLD_LOGS = REPO_DIR / "experiments" / "guess_relayed" / "logs"


def read(name, folder=None):
    """Return the command, the head and the lines of a log."""
    path = (folder or FOLDER / "logs") / f"{name}.log"
    command, head, *lines = path.read_text().splitlines()
    return command, head, [json.loads(line) for line in lines if line.startswith("{")]


def turns_of(lines):
    return {(line["seed"], line["turn"]): line for line in lines if line["rule"] == "turn"}


def same_turns(new, old):
    """The number of the turns that have each number of the turn of the older log."""
    same = 0
    for key, turn in new.items():
        mine = {name: value for name, value in turn.items() if name != "seconds"}
        other = {k: v for k, v in old[key].items() if k not in ("seconds", "check")}
        same += mine == other
    return same


def test_the_texts_of_the_experiment_and_the_logs():
    text = (FOLDER / "README.md").read_text()
    flat, rows = " ".join(text.split()), text.splitlines()
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    # Each run of `runs.sh` has a log, and each log is of such a run.
    commands = {}
    for line in (FOLDER / "runs.sh").read_text().replace("\\\n", " ").splitlines():
        if line.startswith("./run.sh"):
            _, name, *words = line.split()
            commands[name] = " ".join(words)
    assert sorted(commands) == sorted(path.stem for path in (FOLDER / "logs").glob("*.log"))
    logs = {name: read(name) for name in commands}
    for name, (command, _, _) in logs.items():
        assert command == f"{BEFORE} {commands[name]}", name

    def fewer(new, old):
        assert new < old
        return f"{100 * (1 - new / old):.1f}%"

    def more(new, old):
        assert new > old
        return f"{100 * (new / old - 1):.1f}%"

    def span(values, form="{:,}"):
        low, high = form.format(min(values)), form.format(max(values))
        return low if low == high else f"{low} to {high}"

    def rounded(values):
        return f"{round(sum(values) / len(values)):,}"

    def by_rule(names):
        return {(line["rule"], line["seed"]): line for name in names for line in logs[name][2]}

    def model_row(name, line):
        counts = (line["neurons"], line["weights"], line["guesses"], line["backs"], line["rounds"])
        return f"| {name} | " + " | ".join(f"{count:,}" for count in counts) + " |"

    # The trainings at 81 cells: the form, the numbers and the puzzles of `guess_relayed`.
    seeds, parts = range(6), ("a", "b", "c")
    form = dataclasses.asdict(inner.NET_FORM)
    numbers = costed.NUMBERS | form | {"classes": inner.NET_FORM.levels + 1}
    train = []
    for part, pair in zip(parts, ("0,1", "2,3", "4,5"), strict=True):
        command, head, lines = logs[f"train_{part}"]
        assert head == f"full size, {numbers}, device cuda, lesson 2000, loss group"
        assert f"seeds={pair}" in command.split() and "size=full" in command.split()
        train += lines
    old_command, old_head, old = read("group_hear", OLD_LOGS)
    assert old_head == f"full size, {costed.NUMBERS}, device cuda, lesson 2000, check 2000"
    assert "loss=group" in old_command.split()
    turns, old_turns = turns_of(train), turns_of(old)
    assert sorted(turns) == [(seed, turn) for seed in seeds for turn in range(3)]
    assert same_turns(turns, old_turns) == 18
    assert "Each of the 18 lines has each of these fields as the line of the log" in flat
    assert "each of the 18 turns of the six trainings has the counts, the losses and the" in flat
    # A line of a turn has counts, losses and a score, and no puzzle, state or cost. The older
    # line has one field more: the plain searches of the puzzles of a check.
    counts = {"puzzles", "guesses", "capped_puzzles", "kept", "states", "first_guesses"}
    counts |= {"capped", "causes", "seed", "turn", "sends", "marks", "classes", "unit"}
    for key, turn in turns.items():
        assert set(old_turns[key]) - set(turn) == {"check"} <= set(old_turns[key])
        assert set(turn) <= set(old_turns[key]) and set(turn["loss"]) == {"none", "fit", "whole"}
        assert all(isinstance(turn[name], int) for name in counts), key
        rest = set(turn) - counts - {"loss", "score", "seconds", "lost"}
        assert rest == {"known", "rule", "few_clues", "loss_form", "kinds"}
        assert turn["known"] is True and turn["few_clues"] is False and turn["rule"] == "turn"
    assert "three losses (of a score that is the same for each candidate, of the fit, and" in flat
    assert "Two fields are left out of this comparison: the time, and the plain searches" in flat
    chains = {line["seed"]: line for line in train if line["rule"] == "chain"}
    assert sorted(chains) == list(seeds)
    for chain in chains.values():
        assert chain["exact"] and chain["form"] == form and "failed" not in chain
        assert chain["wrong_examples"] == chain["test_wrong_examples"] == 0
        assert chain["examples"] == inner.COST_CHECKS[0]
        assert 0 < chain["test_examples"] <= inner.COST_CHECKS[1]
    examples = sum(chain["examples"] for chain in chains.values())
    tests = sum(chain["test_examples"] for chain in chains.values())
    assert f"in {examples:,} of {examples:,} states of searches of the puzzles of the" in flat
    assert f"and in {tests:,} of {tests:,} states of searches of other puzzles" in flat
    assert f"**No state of a check is wrong:** 0 of {examples:,} and 0 of {tests:,}." in flat
    assert f"for each candidate {form['sends']} numbers to send, {form['marks']} marks and" in flat
    assert f"marks and {form['levels']} levels." in flat
    numbers_of = f"{form['sends']}, {form['marks']}, {form['levels']}"
    assert f"has the form {numbers_of} (`inner.NET_FORM`)" in flat
    assert f"neurons ({numbers_of}), which are now" in flat
    three_numbers = f"{form['sends']} numbers to send, {form['marks']} marks and"
    three_numbers += f" {form['levels']} levels"

    # The model: its neurons, those of the blocks, and those of the net with fixed weights.
    sizes = shared.Sizes(3, **shared.BASE)
    places = (sizes.rows, sizes.columns, sizes.variables, sizes.clauses, 3)
    empty, plain = shared.build(*places, inner.NET_FORM), shared.build(*places)

    def count(model, name):
        return int(np.asarray(model.groups[f"sudoku.{name}"]).size)

    blocks = {
        name: sum(count(empty, target) for target in targets)
        for name, (targets, _) in relayed.BLOCKS.items()
    }
    new = {name for name in relayed.ROLES if f"sudoku.{name}" in empty.groups}
    new = {name for name in new if f"sudoku.{name}" not in plain.groups}
    assert {target for targets, _ in relayed.BLOCKS.values() for target in targets} <= new
    fixed = sum(count(empty, name) for name in new) - sum(blocks.values())
    assert f"The net has {fixed:,} more neurons, with weights that no training changes" in flat
    assert all(chain["neurons"] == empty.count for chain in chains.values())
    assert all(chain["edges_before"] == len(empty.gx_weight) for chain in chains.values())
    assert f"The cost is the size of the model: {empty.count:,} neurons, against" in flat
    inside = sum(blocks.values())
    assert f"against {plain.count:,} for the present model. {inside:,} of them" in flat
    for name, neurons in blocks.items():
        weights = span([chain["tables"][name] for chain in chains.values()])
        assert f"| `{name}` | {neurons:,} | {weights} |" in rows
    weights = {seed: sum(chain["tables"].values()) for seed, chain in chains.items()}
    assert f"| All seven | {sum(blocks.values()):,} | {span(list(weights.values()))} |" in rows
    targets, sources = relayed.BLOCKS["mark"]
    wide = sum(count(empty, name) if name != "cand" else 729 for name in sources) + 1
    marks = span([chain["tables"]["mark"] for chain in chains.values()])
    shape = f"{blocks['mark']:,} rows and {wide:,} columns"
    assert f"the table of `mark` has {shape}, and {marks} weights" in flat
    edges = span([chain["edges"] for chain in chains.values()])
    assert f"**The model has the same neurons each time:** {empty.count:,}." in flat
    assert f"its graph has {len(empty.gx_weight):,} edges, and after it {edges}." in flat

    # The model runs: with hand-written weights and with learned weights for the others.
    hand = by_rule(f"model_{part}" for part in parts)
    learned = by_rule(f"answers_{part}" for part in parts)
    plain_backs = [old_turns[seed, 2]["check"]["backs"] for seed in seeds]
    plain_guesses = [old_turns[seed, 2]["check"]["guesses"] for seed in seeds]
    for part in parts:
        assert logs[f"model_{part}"][1].endswith("check 2000, limit 4000000, chains hand")
        assert logs[f"answers_{part}"][1].endswith("check 2000, limit 4000000, chains answers")
        assert logs[f"model_{part}"][1].startswith(f"log train_{part}, full size")
        assert logs[f"answers_{part}"][1].startswith(f"log train_{part}, full size")
    for lines in (hand, learned):
        assert sorted(lines) == sorted(
            [("trained", seed) for seed in seeds] + [("present", 0), ("before", 0)]
        )
        for (rule, seed), line in lines.items():
            assert line["puzzles"] == line["stopped"] == line["right"] == 2000, (rule, seed)
            if rule != "present":
                assert line["compared"] == line["same_guesses"] == 2000, (rule, seed)
                assert line["neurons"] == empty.count
            if rule == "trained":
                assert line["tables_of_rule"] and line["blocks"] == len(relayed.BLOCKS)
                assert line["backs"] == plain_backs[seed], seed
                assert line["guesses"] == plain_guesses[seed], seed
                score = old_turns[seed, 2]["score"]
                assert turns[seed, 2]["score"] == score
    for seed in seeds:
        both = (plain_backs[seed], hand["trained", seed]["backs"])
        both += (learned["trained", seed]["backs"],)
        assert f"| {seed} | " + " | ".join(f"{one:,}" for one in both) + " |" in rows
        used = hand["trained", seed]
        chain = chains[seed]
        row = f"| {seed} | {used['sends']} | {used['marks']} | {used['levels']} "
        row += f"| {weights[seed]:,} | {chain['edges']:,} | {chain['examples']} "
        assert row + f"| {chain['test_examples']} | {chain['seconds']:,.0f} |" in rows
        assert used["weights"] == chain["edges"]
    mean = rounded(plain_backs)
    assert f"| Mean | {mean} | {mean} | {mean} |" in rows
    assert f"Each of the {2000 * 8:,} runs ends with a correct grid that has the clues." in flat
    old_rules = {(line["rule"], line["seed"]): line for line in old if line["rule"] != "turn"}
    present, before, after = (hand[rule, 0] for rule in ("present", "before", "trained"))
    assert present["backs"] == old_rules["present", 0]["check"]["backs"]
    assert (present["neurons"], present["weights"]) == (plain.count, len(plain.gx_weight))
    assert before["weights"] == len(empty.gx_weight)
    assert model_row("Present model, no net", present) in rows
    assert model_row("With the net, before the training", before) in rows
    assert model_row("With the net, trained", after) in rows
    assert model_row("Model of the saved run, no net", learned["present", 0]) in rows
    assert model_row("With the net, before the training", learned["before", 0]) in rows
    assert model_row("With the net, trained", learned["trained", 0]) in rows
    assert learned["before", 0]["backs"] == before["backs"]
    assert learned["present", 0]["backs"] == present["backs"]
    text_of = f"it takes back {before['backs']:,} guesses. After the training of the seed 0 it"
    text_of += f" takes back {after['backs']:,}: {fewer(after['backs'], before['backs'])} fewer"
    assert text_of in flat
    text_of = f"takes back {present['backs']:,} on the same puzzles, and the trained model"
    assert f"{text_of} {fewer(after['backs'], present['backs'])} fewer than that" in flat
    four = old_rules["hand", 0]["check"]["backs"]
    assert f"The present model takes back {present['backs']:,} guesses: the number of" in flat
    assert f"that a person chose takes back {four:,} on these puzzles there." in flat
    x_active = span([hand["trained", seed]["x_active"] for seed in seeds], "{:.2%}")
    y_active = span([hand["trained", seed]["y_active"] for seed in seeds], "{:.2%}")
    assert f"{x_active} of the neurons have an input above 0, and {y_active} an output" in flat

    # The mazes and the formulas: each model with the net, and the present models.
    keys = [("trained", seed) for seed in seeds] + [("present", 0), ("before", 0)]
    totals = {}
    for name, lines in (("hand", hand), ("answers", learned)):
        mazes = formulas = 0
        for key in keys:
            for one in lines[key]["mazes"]:
                assert one["mazes"] == one["stopped"] == one["same_answer"] == one["same_moves"]
                mazes += one["mazes"]
            for one in lines[key]["formulas"]:
                assert one["formulas"] == one["stopped"] == one["same_answer"]
                assert one["formulas"] == one["same_guesses"]
                formulas += one["formulas"]
        totals[name] = (mazes, formulas)
    assert totals["hand"] == totals["answers"]
    mazes, formulas = (2 * count for count in totals["hand"])
    assert f"That is {mazes:,} runs of mazes and {formulas:,} runs of formulas." in flat
    one_mazes = sum(one["mazes"] for one in after["mazes"])
    one_formulas = sum(one["formulas"] for one in after["formulas"])
    assert f"On {one_mazes:,} mazes and {one_formulas:,} formulas, each model with the net" in flat
    shares = []
    for mine, other in zip(after["mazes"], present["mazes"], strict=True):
        assert {name for name in mine if mine[name] != other[name]} == {"rounds_mean"}
        name = f"Mazes, {mine['kind']}, {mine['rows']} by {mine['columns']}"
        pair = (other["rounds_mean"], mine["rounds_mean"])
        row = f"| {name} | {mine['mazes']:,} | {pair[0]:,.1f} | {pair[1]:,.1f} "
        assert row + f"| {more(*pair[::-1])} |" in rows
        shares.append(100 * (pair[1] / pair[0] - 1))
    for mine, other in zip(after["formulas"], present["formulas"], strict=True):
        assert {name for name in mine if mine[name] != other[name]} == {"rounds_mean"}
        kind = "mixed clauses" if mine["kind"] == "mixed" else "clauses of 3 literals"
        name = f"Formulas, {mine['variables']} variables, {kind}"
        pair = (other["rounds_mean"], mine["rounds_mean"])
        row = f"| {name} | {mine['formulas']:,} | {pair[0]:,.1f} | {pair[1]:,.1f} "
        assert row + f"| {more(*pair[::-1])} |" in rows
        shares.append(100 * (pair[1] / pair[0] - 1))
    higher = span(shares, "{:.1f}%")
    assert f"The mean of the rounds of a run of a set is {higher} higher (section 4)." in flat
    # The rounds of a maze or a formula are the same with each model with the net.
    for lines in (hand, learned):
        for key in keys:
            if key != ("present", 0):
                for kind in ("mazes", "formulas"):
                    assert lines[key][kind] == after[kind], key

    # One run of the module for each chain of Sudoku, and the model with its tables.
    command, head, every = logs["train_all"]
    states, lesson_of = {"random": 300_000, "few": 600_000}, 2000
    assert "chains=sudoku" in command.split() and "seeds=0" in command.split()
    every_numbers = costed.NUMBERS | states | form | {"classes": inner.NET_FORM.levels + 1}
    assert head == f"full size, {every_numbers}, device cuda, lesson 2000, loss group"
    saved = json.loads((REPO_DIR / inner.ANSWERS_TRAINING_FILE).read_text())
    options = saved["options"]
    assert {name: options[name] for name in ("searches", "seed", *states)} == {
        "searches": 2000,
        "seed": 0,
    } | states
    saved = {fact["chain"]: fact for fact in saved["weights"]["sudoku-3"]["chains"]}
    every_turns = turns_of(every)
    assert same_turns(every_turns, old_turns) == len(every_turns) == 3
    guess = next(line for line in every if line["rule"] == "chain" and "chain" not in line)
    others = {line["chain"]: line for line in every if line.get("chain") is not None}
    whole = next(line for line in every if line["rule"] == "model")
    assert list(others) == ["writes", "conflict", "naked"]
    assert whole["solved"] == ["guess", "writes", "conflict", "naked"]
    assert [chain.name for chain in inner.COST_CHAINS["sudoku"]] == whole["solved"]
    assert guess["exact"] and guess["tables"] == chains[0]["tables"]
    assert guess["wrong_examples"] == guess["test_wrong_examples"] == 0
    # The chain with no inner block has the hand-written table.
    assert others["naked"]["hand"] is True
    assert "hand" not in others["writes"] and "hand" not in others["conflict"]
    assert "The table of `naked` is the hand-written one, weight for weight: 1 for the" in flat

    def chain_row(name, method, fact):
        own, teacher = fact["examples"] + fact["test_examples"], "none"
        if "teacher_examples" in fact:
            teacher = f"0 of {fact['teacher_examples'] + fact['teacher_test_examples']:,}"
        row = f"| `{name}` | {method} | 0 of {own:,} | {teacher} | {fact.get('trainings', 1)} "
        return row + f"| {fact['seconds']:,.0f} |"

    assert chain_row("guess", "cost", guess) in rows
    for name, fact in others.items():
        assert fact["exact"] and (fact["method"], fact["source"]) == ("shared", "answers")
        assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
        assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
        assert chain_row(name, "shared", fact) in rows
        # The examples of the saved run of the module with answers, whose repeats the main
        # README counts. That run has no chain `naked`: this chain has the examples of the
        # two others.
        known = saved["writes" if name == "naked" else name]
        for count in ("examples", "test_examples", "teacher_examples", "teacher_test_examples"):
            assert fact[count] == known[count], (name, count)
    assert "naked" not in saved
    seconds = guess["seconds"] + sum(fact["seconds"] for fact in others.values())
    assert f"and the four trainings took {seconds / 60:.0f} minutes." in flat
    head = "log train_all, full size, check 2000, limit 4000000, chains hand"
    assert logs["model_all"][1] == head
    (line,) = logs["model_all"][2]
    assert (line["rule"], line["seed"], line["chains"]) == ("trained", 0, "hand")
    assert line["puzzles"] == line["stopped"] == line["right"] == 2000
    assert line["compared"] == line["same_guesses"] == 2000 and line["tables_of_rule"]
    assert (line["backs"], line["guesses"]) == (plain_backs[0], plain_guesses[0])
    assert (line["neurons"], line["weights"]) == (empty.count, whole["edges"])
    assert f"The model has the tables of the {line['blocks']} blocks of the four chains:" in flat
    # Each block of the Sudoku of the model that learns is a block of one of the chains.
    learning = [b.name for b in trained.BLOCKS["sudoku"] if b.name not in trained.NO_NET]
    assert line["blocks"] == len(learning) + len(relayed.BLOCKS) == 13
    assert f"The Sudoku of the model with the net has {line['blocks']} blocks that learn." in flat
    text_of = f"The chains `guess`, `writes` and `conflict` have {line['blocks'] - 1} of them."
    assert text_of in flat
    assert model_row("With the net, four chains of one run", line) in rows
    # With the hand-written table of `naked`, the model is that of the run with three
    # chains: the log of that run had these counts.
    assert (line["weights"], line["guesses"], line["rounds"]) == (4_892_159, 31_050, 2_412_719)
    text_of = "and the counts are those of the model of the run with three chains: the edges,"
    assert f"{text_of} the guesses, the guesses taken back and the rounds." in flat
    assert "edge for edge" not in flat
    assert f"it takes back the {line['backs']:,} guesses of the table at the top" in flat
    assert line["mazes"] == after["mazes"] and line["formulas"] == after["formulas"]
    assert f"On the {one_mazes:,} mazes and the {one_formulas:,} formulas of section 4, it" in flat

    # The chain `naked` alone: six trainings of each size.
    alone = {}
    runs_of = (("naked_small", 16, "small"), ("naked_full", 81, "full"))
    for name, cells, size_name in (*runs_of, ("naked_patient", "control", "full")):
        command, head, lines = logs[name]
        # The control has no stop of a training, and each other run has the chain of the
        # module.
        control = cells == "control"
        cells = 81 if control else cells
        more = ", give_up 0.0" if control else ""
        assert head == f"{size_name} size, {states}, device cuda, lesson 2000{more}"
        assert {f"size={size_name}", "seeds=0,1,2,3,4,5"} <= set(command.split())
        shares = [word for word in command.split() if word.startswith("give_up")]
        assert shares == (["give_up=0"] if control else [])
        assert [fact["seed"] for fact in lines] == list(range(6))
        side = round(cells**0.5)
        for fact in lines:
            assert (fact["chain"], fact["method"], fact["source"]) == (
                "naked",
                "shared",
                "answers",
            )
            assert fact["exact"] and fact["known"] and fact["hand"] is True
            assert fact["causes"] == 4 * cells
            assert 1 <= fact["trainings"] <= inner.SHARED["tries"] == 8
            # The last training solved the chain. The module stopped each one before it
            # at its first check.
            assert len(fact["tried"]) == fact["trainings"]
            assert fact["tried"][-1] == {"wrong": 0}
            assert all(one == {"stopped": "the search"} for one in fact["tried"][:-1])
            # A neuron has a weight for each candidate of its cell.
            assert fact["weights"] == cells * side * side
            for part in ("", "test_", "teacher_", "teacher_test_"):
                assert fact[f"{part}wrong_examples"] == 0 < fact[f"{part}examples"]
            assert (fact["examples"], fact["test_examples"]) == (900_000, 180_000)
        own = sum(fact["examples"] + fact["test_examples"] for fact in lines)
        told = sum(fact["teacher_examples"] + fact["teacher_test_examples"] for fact in lines)
        took = span([round(fact["seconds"]) for fact in lines])
        tried = ", ".join(str(fact["trainings"]) for fact in lines)
        label = "81 cells, no training stopped" if control else f"{cells} cells"
        row = f"| {label} | 6 | 6 | {tried} | 0 of {own:,} | 0 of {told:,} | 6 of 6 "
        assert row + f"| {lines[0]['weights']:,} | {took} |" in rows, name
        alone["control" if control else cells] = lines
    # The trainings of a seed: the first one solves the chain at 16 cells, and not for
    # each seed at 81 cells.
    assert [fact["trainings"] for fact in alone[16]] == [1] * 6
    tried = [fact["trainings"] for fact in alone[81]]
    assert tried == [1, 2, 1, 2, 1, 4] and sum(tried) == 11
    assert "It is solved for each of 6 seeds of each size, and its table is the" in flat
    text_of = "At 81 cells the first training does for 3 of the 6 seeds: the others take 2, 2"
    text_of += " and 4 trainings, because the module stopped the ones before at a check."
    assert text_of in flat
    # Each training of this chain starts with weights of 0: a next one has other batches.
    text_of = "Each training of this chain has the same examples and starts with weights of 0,"
    assert f"{text_of} so only its random batches differ." in flat
    assert "other first weights" not in flat.split("## 5.")[1].split("## 6.")[0]
    assert "In a control with no such stop, the first training solves the chain for each" in flat
    text_of = "At 81 cells it did for 3 of the 6 seeds. The seeds 1 and 3 took 2 trainings, and"
    assert f"{text_of} the seed 5 took 4." in flat
    assert f"up to {inner.SHARED['tries']} of them (`inner.SHARED`)" in flat
    stopped = sum(tried) - len(tried)
    text_of = f"At 81 cells the module stopped {stopped} of the {sum(tried)} trainings, and the"
    assert f"{text_of} control shows for 3 of them that the training finds the rule" in flat
    # The control: with no stop, the first training of each seed solves the chain. It is
    # the first training of the seed in the run above: the same examples and batches.
    assert [fact["tried"] for fact in alone["control"]] == [[{"wrong": 0}]] * 6
    first_stopped = [fact["seed"] for fact in alone[81] if "stopped" in fact["tried"][0]]
    assert first_stopped == [1, 3, 5]
    text_of = "So the first trainings of the seeds 1, 3 and 5, which the module stopped, find"
    assert f"{text_of} the rule with each of their steps" in flat
    assert "The first training then solves the chain for each of the 6 seeds, with the" in flat
    later = sum(len(fact["tried"]) - 2 for fact in alone[81] if len(fact["tried"]) > 1)
    assert later == 2 and alone[81][5]["trainings"] == 4
    assert "the two later trainings of the seed 5 that the module stopped are not in the" in flat
    for fact, other in zip(alone["control"], alone[81]):
        for count in ("examples", "test_examples", "teacher_examples", "teacher_test_examples"):
            assert fact[count] == other[count]
    assert "No model has the weights of the control." in flat
    text_of = f"The module stopped each of the {sum(tried) - len(tried)} other trainings at 81"
    assert f"{text_of} cells at its first check, before its end: more than a tenth" in flat
    assert inner.SHARED["give_up"] == 0.1
    text_of = f"an example with a sum farther than {inner.FAR} from its target (`inner.FAR`)"
    assert inner.FAR == 0.3 and text_of in flat
    assert "No training went to its end with a wrong example." in flat
    # The chain of the run of each chain is the training of the seed 0 alone again.
    for count in ("examples", "test_examples", "teacher_examples", "teacher_test_examples"):
        assert others["naked"][count] == alone[81][0][count]
    text_of = f"with the numbers of the run above: {lesson_of:,} puzzles, {states['random']:,}"
    text_of += f" random states made from the puzzles and their answers, and {states['few']:,}"
    assert f"{text_of} states with few candidates." in flat
    neurons = empty.groups["sudoku.naked"].size
    assert neurons == empty.groups["sudoku.cand"].size == 729
    text_of = f"at 81 cells each of its {neurons} neurons can read each of the {neurons}"
    assert f"{text_of} candidates" in flat

    # 16 cells.
    command, head, small = logs["train_small"]
    assert head == f"small size, {numbers}, device cuda, lesson 2000, loss group"
    small_turns = turns_of(small)
    assert same_turns(small_turns, turns_of(read("group_small", OLD_LOGS)[2])) == 9
    assert len(small_turns) == 9
    small_chains = [line for line in small if line["rule"] == "chain"]
    assert [line["seed"] for line in small_chains] == [0, 1, 2]
    assert all(line["exact"] and line["form"] == form for line in small_chains)
    for line in small_chains:
        assert line["wrong_examples"] == line["test_wrong_examples"] == 0
    counts = [sum(line[name] for line in small_chains) for name in ("examples", "test_examples")]
    text_of = f"Each chain is solved: 0 of {counts[0]:,} and 0 of {counts[1]:,} states"
    assert f"{text_of} are wrong." in flat
    small_model = by_rule(["model_small"])
    old_small = turns_of(read("group_small", OLD_LOGS)[2])
    for seed in range(3):
        line = small_model["trained", seed]
        assert line["puzzles"] == line["stopped"] == line["right"] == 2000
        assert line["compared"] == line["same_guesses"] == 2000 and line["tables_of_rule"]
        check = old_small[seed, 2]["check"]
        assert (line["guesses"], line["backs"]) == (check["guesses"], check["backs"])
        assert line["neurons"] == small_chains[seed]["neurons"]
    three = [small_model[rule, 0] for rule in ("present", "before", "trained")]
    assert three[1]["compared"] == three[1]["same_guesses"] == 2000
    assert all(line["right"] == 2000 for line in three)
    assert f"The model has {small_chains[0]['neurons']:,} neurons." in flat
    text_of = f"the present model makes {three[0]['guesses']:,} guesses, the model with the net"
    text_of += f" before its training {three[1]['guesses']:,}, and the trained model"
    assert f"{text_of} {three[2]['guesses']:,}." in flat
    backs = [line["backs"] for line in three]
    assert f"takes back few guesses: {backs[0]:,}, {backs[1]:,} and {backs[2]:,}." in flat
    # 16 cells: one run of the module for each of the four chains, for three seeds.
    command, head, every_small = logs["train_all_small"]
    assert {"size=small", "seeds=0,1,2", "chains=sudoku"} <= set(command.split())
    assert head == f"small size, {every_numbers}, device cuda, lesson 2000, loss group"
    assert same_turns(turns_of(every_small), old_small) == 9
    names = ["guess", "writes", "conflict", "naked"]
    solved = 0
    trainings = {name: [] for name in names[1:]}
    for seed in range(3):
        mine = [fact for fact in every_small if fact["seed"] == seed and fact["rule"] == "chain"]
        assert [fact.get("chain", "guess") for fact in mine] == names
        assert mine[0]["tables"] == small_chains[seed]["tables"]
        for fact in mine:
            assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
            solved += 1
        for fact in mine[1:]:
            assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
            assert (fact["examples"], fact["test_examples"]) == (900_000, 180_000)
            trainings[fact["chain"]].append(fact["trainings"])
        assert mine[3]["hand"] is True
        (last,) = [f for f in every_small if f["seed"] == seed and f["rule"] == "model"]
        assert last["solved"] == names
        line = by_rule(["model_all_small"])["trained", seed]
        assert line["puzzles"] == line["stopped"] == line["right"] == 2000
        assert line["compared"] == line["same_guesses"] == 2000 and line["tables_of_rule"]
        assert (line["blocks"], line["weights"]) == (13, last["edges"])
        other = small_model["trained", seed]
        assert (line["guesses"], line["backs"]) == (other["guesses"], other["backs"])
    assert f"Each of the {solved} chains is solved, and no example of the teacher is wrong." in flat

    def counted(values):
        if set(values) == {1}:
            return "the first one solved it for each seed"
        return "it took " + ", ".join(map(str, values[:-1])) + f" and {values[-1]} trainings"

    text_of = f"The trainings of `writes`: {counted(trainings['writes'])}. Those of `conflict`:"
    text_of += f" {counted(trainings['conflict'])}. Those of `naked`:"
    assert f"{text_of} {counted(trainings['naked'])}." in flat
    assert sorted(by_rule(["model_all_small"])) == sorted(
        [("trained", seed) for seed in range(3)] + [("present", 0), ("before", 0)]
    )
    before_small = by_rule(["model_all_small"])["before", 0]
    assert before_small["right"] == before_small["compared"] == before_small["same_guesses"]
    assert before_small["right"] == 2000 and before_small["guesses"] == three[1]["guesses"]

    # The numbers of the runs and of the code that the text names.
    lesson, check = 2000, 2000
    assert lesson == lesson_of
    assert all(f"lesson {lesson}," in logs[f"train_{part}"][1] for part in (*parts, "all"))
    for name in ("model", "answers"):
        for part in parts:
            words = logs[f"{name}_{part}"][0].split()
            assert f"check {check}," in logs[f"{name}_{part}"][1]
            assert {f"compare={check}", "mazes=1000", "formulas=200"} <= set(words)
    assert f"for 81 cells, {lesson:,} puzzles of the first half of `data/train.csv`" in flat
    assert f"are the {check:,} puzzles of its check in `guess_relayed`" in flat
    assert f"The table has the guesses that the searches of the {check:,} puzzles of" in flat
    assert f"are of {lesson // 5} puzzles of the second half of `data/train.csv`" in flat
    assert f"from {lesson:,} puzzles and their answers and with no teacher" in flat
    assert f"Each reads the same {lesson:,} puzzles and their answers." in flat
    assert "also runs the first 1,000 mazes and the first 200 formulas of each set" in flat
    assert f"for each of the {check:,} puzzles of each seed both models make, guess by" in flat
    assert f"For each of the {check:,} puzzles it makes, guess by guess, the guesses" in flat
    assert f"the plain search for each of the {check:,} puzzles of each seed." in flat
    assert f"and the formulas. On the {check:,} puzzles of the check of the seed 0:" in flat
    assert f"For each of the {check:,} puzzles, the model makes, guess by guess," in flat
    assert f"On the {check:,} puzzles of the check of each seed, each run stops by itself" in flat
    seeds = sorted(line["seed"] for line in chains.values())
    assert seeds == list(range(6))
    assert f"Six trainings, with the seeds {seeds[0]} to {seeds[-1]} and the second loss" in flat
    assert f"Each of the {len(small_turns)} turns is the turn of the log `group_small`" in flat
    little = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, inner.NET_FORM)
    assert little.count == small_chains[0]["neurons"]
    few_cells = SIZE.order**4
    assert little.groups["sudoku.cand"].size == few_cells * SIZE.order**2
    small_words = f"(a Sudoku of {few_cells} cells, a maze of {SIZE.rows} by {SIZE.columns} cells,"
    assert f"{small_words} formulas with {SIZE.variables} variables)" in flat
    assert f"## 6. {few_cells} cells" in rows and f"A puzzle of {few_cells} cells with one" in flat
    first, second = inner.COST_CHECKS
    assert f"The first check has up to {first} states of the puzzles of the training." in flat
    assert f"The second has up to {second} states of a fifth as many other puzzles" in flat
    cells, side = 81, 9
    causes = len(answers.known_causes(3))
    assert f"{cells} cells have {cells * side} candidates." in flat
    assert f"other puzzles: for {cells} cells, puzzles of the second half of" in flat
    assert f"For {few_cells} cells a puzzle with one answer needs no guess, so both checks" in flat
    assert f"{cells} cells have {causes} causes." in flat
    assert empty.groups["sudoku.cand"].size == cells * side
    assert f"waits {relayed.MORE} rounds longer at each rest than that of the present" in flat
    assert f"with the net waits {relayed.MORE} rounds longer at each rest, and the three" in flat
    assert relayed.BIG == 2**20 and "three groups hold a number times 2^20" in flat
    longest = max(chain["seconds"] for chain in chains.values())
    assert f"and about {longest / 60:.0f} minutes each on the graphics card" in flat
    other = " ".join((OLD_LOGS.parent / "README.md").read_text().split())
    # The puzzles of the older experiment that no choice read, and those of them that a
    # second check of a training here searched: counted again from the draws.
    fresh_command, fresh_head, _ = read("fresh", OLD_LOGS)
    half, end = answers.most_puzzles(3), data.TRAIN_PUZZLES
    drawn = answers.dataset_lines(20000, 1002, half, end)
    skipped = [(seed, check) for seed in seeds] + [(1000, 20000), (1001, 20000)]
    assert "seed=2" in fresh_command.split() and "skip=1000:20000,1001:20000" in fresh_command
    tried = [answers.dataset_lines(number, seed, half, end) for seed, number in skipped]
    unread = drawn[~np.isin(drawn, np.concatenate(tried))]
    left_out = len(drawn) - len(unread)
    assert fresh_head.endswith(f"{len(unread)} puzzles, {left_out} left out, seed 2")
    second = [answers.dataset_lines(lesson // 5, seed, half, end) for seed in seeds]
    second = np.unique(np.concatenate(second))
    again = int(np.isin(second, unread).sum())
    assert 0 < again < 100 and len(unread) == 19450
    text_of = f"the run of that experiment with {len(unread):,} puzzles that no choice read was"
    assert f"{text_of} not made again" in flat
    text_of = f"{again} of those {len(unread):,} puzzles are among the {len(second):,} puzzles of"
    assert f"{text_of} the second checks of the six trainings here." in flat
    # The tests of the six trainings of `naked` alone read the answers of the same puzzles:
    # a fifth as many as a lesson has, for each seed.
    text_of = f"the {lesson // 5} puzzles of the test of a seed are the puzzles of the second"
    text_of += " check of the training of the guess with this seed, of the second half of"
    text_of += f" `data/train.csv`: {len(second):,} different puzzles for the six seeds, which"
    assert f"{text_of} section 7 counts." in flat
    assert lesson == 2000 and "no training starts if one does not" in flat
    # The states of a training and of its test: those of the puzzles, and those with few
    # candidates, which need no puzzle.
    random, few = states["random"], states["few"]
    text_of = f"Of the {random + few:,} states of a training, {random:,} are random states made"
    text_of += f" from the {lesson:,} puzzles and their answers, and {few:,} are states with few"
    assert f"{text_of} candidates, which are made with no puzzle." in flat
    text_of = f"A test has a fifth as many of each: {random // 5:,} states made from"
    assert f"{text_of} {lesson // 5} other puzzles, and {few // 5:,} with few candidates." in flat
    assert "19,450 puzzles" in other
    assert "The seven blocks have " + f"{inside:,} of the neurons of the net. Its {fixed:,}" in flat
    assert f"Its {fixed:,} other neurons have hand-written weights and no table" in flat
    assert "It decides if the chain counts as solved" in flat and "No chain was refused" in flat
    assert "The checks do not run the neurons of the net with hand-written weights." in flat
    assert "Its target is the logarithm of the cost" in flat
    assert "`circuit.build` takes it from a table of the rows, the columns and the boxes" in flat

    # The part of the main README.
    assert f"On the {check:,} puzzles of the check of each seed, the model with the tables" in main
    text_of = f"together, from {lesson:,} puzzles and their answers, for the seed 0: the model"
    assert f"{text_of} with its tables takes back the same {after['backs']:,} guesses." in main
    assert "each neuron of these blocks has, with its table, the output of the learned" in main
    assert "the logarithm of the cost, compared among the candidates of one state" in main
    assert f"The search of a model with the net waits {relayed.MORE} rounds longer" in main
    assert f"for each candidate {three_numbers}" in main
    assert f"It has {empty.count:,} neurons, against {plain.count:,} with no net" in main
    assert f"No state of a check is wrong (0 of {examples + tests:,})." in main
    assert f"it takes back {mean} guesses as a mean of the six seeds" in main
    text_of = f"takes back {before['backs']:,} guesses before its training and"
    text_of += f" {after['backs']:,} after it, and the model with no net takes back"
    assert f"{text_of} {present['backs']:,}." in main
    assert f"On {one_mazes:,} mazes and {one_formulas:,} formulas, each model with the net" in main
    assert f"and the mean of the rounds of a run of a set is {higher} higher." in main
    # The part of the main README on the chain `naked`.
    assert "### The block `naked` of Sudoku from puzzles and answers" in main
    (line,) = logs["model_all"][2]
    assert f"The Sudoku of the model with the net has {line['blocks']} blocks that learn" in main
    text_of = f"The chains `writes`, `conflict` and `guess` have {line['blocks'] - 1} of them."
    assert text_of in main
    text_of = f"each of its {neurons} neurons can read each of the {neurons} candidates, and the"
    needed = alone[81][0]["weights"] // neurons
    assert needed == 9 and f"{text_of} training finds the {needed} that it needs" in main
    sums = {}
    for cells, lines in alone.items():
        own = sum(fact["examples"] + fact["test_examples"] for fact in lines)
        told = sum(fact["teacher_examples"] + fact["teacher_test_examples"] for fact in lines)
        sums[cells] = own, told
    assert sums[16][0] == sums[81][0]
    text_of = "The chain is solved for each of 6 seeds at 16 cells and for each of 6 seeds at 81"
    assert f"{text_of} cells" in main
    assert f"in each example of its own (0 of {sums[16][0]:,} wrong at each size)" in main
    assert f"of the teacher (0 of {sums[16][1]:,} and 0 of {sums[81][1]:,})" in main
    assert "Each time the table is the hand-written one, weight for weight." in main
    tried = [fact["trainings"] for fact in alone[81]]
    text_of = f"At 81 cells it does for {tried.count(1)} of the 6 seeds: the module stopped"
    assert f"{text_of} {sum(tried) - len(tried)} trainings at its first check" in main
    text_of = "and the next training of the seed followed, with other random batches of the"
    assert f"{text_of} same examples: 2, 2 and 4 trainings for the three other seeds." in main
    text_of = "In a control with no such stop, the first training solves the chain for each of"
    assert f"{text_of} the 6 seeds: for this chain the stop comes too early." in main
    assert sorted(count for count in tried if count > 1) == [2, 2, 4]
    text_of = f"At 81 cells, the model with the tables of the {line['blocks']} blocks takes back"
    text_of += " the same"
    assert f"{text_of} {line['backs']:,} guesses on the {line['puzzles']:,} puzzles" in main
    text_of = "In the model with no net, the blocks `naked` and `can_branch` of Sudoku are in no"
    assert f"{text_of} chain" in main
    assert "The formulas and the maze have chains with no teacher since later steps: the" in main
    assert "The chain of the maze still learns with the teacher." not in main
    assert "The chains of the maze and of the formulas still" not in main
    assert "- **The block `naked` as a chain.** A chain can have no inner block" in main
