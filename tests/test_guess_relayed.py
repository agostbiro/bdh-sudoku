"""Tests of the experiment `experiments/guess_relayed`: the scripts, and the texts against
the logs of the runs."""

import importlib.util
import json

import numpy as np
import pytest
from test_guess_learned import made_up_score as made_up_old
from test_guess_turns import made_up_file, run
from test_relayed import made_up_rule

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, choice, costed, patterns, relayed, trained
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "guess_relayed"
BEFORE = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python"
# Small numbers for a training of the tests, as arguments of the script and as numbers.
FEW = {"puzzles": 150, "states": 300, "tried": 3, "least": 10, "turns": 2}
FEW |= {"sends": 3, "marks": 8, "steps": 300, "batch": 64, "classes": 6, "bins": 64}
SMALL = ("lesson=300", "check=80", *(f"{name}={number}" for name, number in FEW.items()))


@pytest.fixture(scope="module")
def scripts():
    """The three scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("train", "searches", "model"):
        path = FOLDER / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"guess_relayed_{name}", path)
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


def read(name):
    """Return the command of a log, its first line of text, and its other lines as facts."""
    command, head, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    return command, head, [json.loads(line) for line in lines]


def place_of(things, one):
    """Return the place of the object `one` in `things`, or -1 if it is not one of them."""
    return next((place for place, thing in enumerate(things) if thing is one), -1)


def made_up_log(folder, name, size, turns, more=None):
    """Write a made-up log of a training: `turns` has (seed, turn) and a score, a rule or
    None. Each line of a turn has the facts `more` too."""
    head = f"{size} size, made up, lesson 150, check 40"
    lines = ["$ a command", head, json.dumps({"rule": "present", "seed": 0})]
    for (seed, turn), score in turns.items():
        score = getattr(score, "score", score)
        fact = {"rule": "turn", "seed": seed, "turn": turn} | (more or {})
        lines.append(json.dumps(fact | {"score": None if score is None else score.lists()}))
    (folder / f"{name}.log").write_text("\n".join(lines) + "\n")


def test_the_script_of_the_training(scripts, monkeypatch, capsys):
    train = scripts["train"]
    head, *lines = run(train, monkeypatch, capsys, "size=small", "seeds=0,4", *SMALL)
    numbers = costed.NUMBERS | FEW
    assert head == f"small size, {numbers}, device cpu, lesson 300, check 80"
    lines = [json.loads(line) for line in lines]
    # The lines of a seed: the two rules that are given, and the turns of the training.
    assert [(line["seed"], line["rule"]) for line in lines] == [
        (seed, rule) for seed in (0, 4) for rule in ("present", "hand", "turn", "turn")
    ]
    for seed, mine in ((0, lines[:4]), (4, lines[4:])):
        quiz, grids = answers.puzzles_of(2, 300, seed)
        found, _ = answers.causes(grids, 2)
        form = patterns.Form(found, 4, 4)
        # The puzzles of the check are those of the script of the learned score.
        check = train.LEARNED.check_puzzles(2, 80, seed)
        present, hand, *turns = mine
        assert all(line["causes"] == 64 and line["known"] for line in mine)
        old = patterns.searches(check, found, 2, patterns.present_classes(form), 4)
        assert present["check"] == old and old["solved"] == 80 and old["guesses"] > 80
        assert hand["check"] == patterns.searches(check, found, 2, patterns.hand_classes(form), 4)
        rule, facts = costed.learned_rule(quiz, grids, found, 2, seed, **FEW)
        assert facts["few_clues"] and len(facts["turns"]) == 2
        for line, turn in zip(turns, facts["turns"], strict=True):
            assert {name: line[name] for name in turn} == turn
            assert line["few_clues"] and line["seconds"] >= 0 and line["kinds"] == [16, 32, 16]
            # The check of a turn: searches with the rule of its score.
            score = relayed.Score.of(3, 3, turn["score"])
            assert line["check"] == costed.searches(check, found, 2, score)
            assert line["check"]["solved"] == 80
        assert turns[-1]["score"] == rule.score.lists()
    assert lines[2]["score"] != lines[6]["score"]
    # A net that reads only is an argument, and gives another score.
    plain = run(train, monkeypatch, capsys, "size=small", *SMALL, "sends=0")
    assert plain[0] == f"small size, {numbers | {'sends': 0}}, device cpu, lesson 300, check 80"
    assert json.loads(plain[3])["sends"] == 0 and json.loads(plain[3])["score"]["send"] == []
    assert all("by_hand" not in json.loads(line) for line in plain[1:])
    # A control: two kinds of causes that are chosen by hand.
    hand = run(train, monkeypatch, capsys, "size=small", *SMALL, "sends=0", "kinds=cell")
    assert hand[0] == plain[0] and hand[1:3] == plain[1:3]
    quiz, grids = answers.puzzles_of(2, 300, 0)
    found, _ = answers.causes(grids, 2)
    kind = relayed.cell_kinds(found, 4)
    few = FEW | {"sends": 0}
    rule, facts = costed.learned_rule(quiz, grids, found, 2, 0, kind=kind, **few)
    check = train.LEARNED.check_puzzles(2, 80, 0)
    for text, turn in zip(hand[3:], facts["turns"], strict=True):
        line = json.loads(text)
        assert line["by_hand"] == "cell" and line["kinds"] == [16, 48]
        assert line["score"] == turn["score"] != json.loads(plain[3])["score"]
        score = relayed.Score.of(2, 3, turn["score"])
        assert line["check"] == costed.searches(check, found, 2, score, kind=kind)
    assert json.loads(hand[-1])["score"] == rule.score.lists()
    with pytest.raises(SystemExit, match="The argument `kinds` is graph or cell"):
        run(train, monkeypatch, capsys, "size=small", *SMALL, "kinds=box")
    # The other form of the loss is an argument: the same searches of the first turn, and
    # another score.
    group = run(train, monkeypatch, capsys, "size=small", *SMALL, "sends=0", "loss=group")
    assert group[:3] == plain[:3]
    rule, facts = costed.learned_rule(quiz, grids, found, 2, 0, loss="group", **few)
    for text, old, turn in zip(group[3:], plain[3:], facts["turns"], strict=True):
        line, old = json.loads(text), json.loads(old)
        assert line["loss_form"] == "group" and "loss_form" not in old and "by_hand" not in line
        assert line["score"] == turn["score"] != old["score"] and line["loss"] == turn["loss"]
        score = relayed.Score.of(3, 3, turn["score"])
        assert line["check"] == costed.searches(check, found, 2, score)
    assert json.loads(group[3])["kept"] == json.loads(plain[3])["kept"]
    with pytest.raises(SystemExit, match="The argument `loss` is state or group"):
        run(train, monkeypatch, capsys, "size=small", *SMALL, "loss=mean")
    # A training that says nothing has no searches of a check.
    lines = run(train, monkeypatch, capsys, "size=small", *SMALL, "puzzles=3", "least=500")[1:]
    assert len(lines) == 3 and json.loads(lines[2])["score"] is None
    assert "check" not in json.loads(lines[2])
    with pytest.raises(SystemExit, match="no argument `order`"):
        run(train, monkeypatch, capsys, "size=small", *SMALL, "order=2")
    for seeds in ("seeds=0,1000", "seeds=-1"):
        with pytest.raises(SystemExit, match="A seed is from 0 to 999"):
            run(train, monkeypatch, capsys, "size=small", seeds, *SMALL)


def test_the_script_of_the_training_at_81_cells(scripts, monkeypatch, capsys):
    train = scripts["train"]
    clues = made_up_file(monkeypatch, 400)
    grids = np.asarray(data.load_train("the file").solutions).reshape(400, -1)
    real = {"causes": answers.causes, "training": costed.learned_rule}
    real |= {"searches": costed.searches, "old": patterns.searches}
    seen = {"checks": []}

    def causes(mine, order):
        seen["causes"] = np.asarray(mine)
        return real["causes"](mine, order)

    def training(quiz, mine, found, order, seed, workers, device, kind, loss, **numbers):
        # The kinds are those of the graph, and the loss has its first form: no kind is
        # given by hand.
        assert kind is None and loss == "state"
        seen["training"] = (np.asarray(quiz), np.asarray(mine), seed, found, device)
        return real["training"](quiz, mine, found, order, seed, workers, device, **numbers)

    def searched(puzzles, found, *rest):
        seen["checks"].append((np.asarray(puzzles), found))
        return real["searches"](puzzles, found, *rest)

    def searched_old(puzzles, found, *rest):
        seen["checks"].append((np.asarray(puzzles), found))
        return real["old"](puzzles, found, *rest)

    def teacher(*arguments, **more):
        raise AssertionError("The training read the teacher.")

    monkeypatch.setattr(answers, "causes", causes)
    monkeypatch.setattr(costed, "learned_rule", training)
    monkeypatch.setattr(costed, "searches", searched)
    monkeypatch.setattr(patterns, "searches", searched_old)
    # The teacher is the rule function of the normal search program, of a model or of the
    # Sudoku: no step reads one of the two.
    monkeypatch.setattr(trained, "roles_of", teacher)
    monkeypatch.setattr(trained, "sudoku_roles", teacher)
    few = ("lesson=100", "check=20", "puzzles=30", "states=60", "tried=2", "least=5")
    few += ("sends=2", "marks=6", "steps=200", "batch=32", "classes=4", "turns=1")
    head, *lines = run(train, monkeypatch, capsys, "size=full", "seeds=1", *few)
    assert head.startswith("full size, ") and head.endswith(", device cpu, lesson 100, check 20")
    lines = [json.loads(line) for line in lines]
    assert [line["rule"] for line in lines] == ["present", "hand", "turn"]
    # The training and its causes read puzzles and answers of the first half of the file.
    first = answers.dataset_lines(100, 1, 0, 200)
    assert first.max() < 200 and seen["training"][2] == 1 and seen["training"][4] == "cpu"
    assert np.array_equal(seen["training"][0], clues[first])
    assert np.array_equal(seen["training"][1], grids[first])
    assert np.array_equal(seen["causes"], grids[first])
    assert all(line["causes"] == 324 and line["known"] for line in lines)
    # Each search of the check has the puzzles of the check, which are of the second half,
    # and the causes of the training.
    second = answers.dataset_lines(20, 1, 200, 400)
    assert second.min() >= 200 and len(seen["checks"]) == 3
    assert all(np.array_equal(one, clues[second]) for one, _ in seen["checks"])
    assert all(found is seen["training"][3] for _, found in seen["checks"])
    # The puzzles of the file need guesses: the training makes no puzzles with few clues.
    turn = lines[2]
    assert turn["few_clues"] is False and turn["kept"] >= 5 and "guesses_before" not in turn
    assert turn["kinds"] == [81, 162, 81] and turn["check"]["puzzles"] == 20
    assert len(turn["score"]["levels"]) <= 3 and turn["check"]["solved"] == 20


def test_the_script_of_the_searches(scripts, monkeypatch, capsys, tmp_path):
    searches = scripts["searches"]
    clues = made_up_file(monkeypatch, 400)
    monkeypatch.setattr(searches, "LOGS", tmp_path / "mine")
    monkeypatch.setattr(searches, "LEARNED", tmp_path / "learned")
    (tmp_path / "mine").mkdir()
    (tmp_path / "learned").mkdir()
    # Made-up logs of two trainings of this folder and of one of the learned score.
    rules = {(0, 0): made_up_rule(3, 1, 3, 3, 1), (0, 1): made_up_rule(3, 0, 3, 4, 2)}
    rules[5, 0] = made_up_rule(3, 2, 2, 2, 3)
    made_up_log(tmp_path / "mine", "hear", "full", rules | {(5, 1): None})
    reads = made_up_rule(3, 0, 2, 2, 4)
    made_up_log(tmp_path / "mine", "read", "full", {(6, 0): reads})
    old = {(0, 0): made_up_old(3, 1), (0, 2): made_up_old(3, 2, 5)}
    made_up_log(tmp_path / "learned", "old", "full", old)
    few = ("logs=hear,read", "learned=old", "puzzles=60", "limit=5000")
    # Note the causes that the script finds, and those of each of its searches with a net.
    real, made, used = (answers.causes, costed.searches), [], []

    def causes(grids, order):
        found, known = real[0](grids, order)
        made.append(found)
        return found, known

    def searched(puzzles, found, *rest):
        used.append(found)
        return real[1](puzzles, found, *rest)

    monkeypatch.setattr(answers, "causes", causes)
    monkeypatch.setattr(costed, "searches", searched)
    head, *lines = run(searches, monkeypatch, capsys, *few, "turns=all")
    monkeypatch.setattr(answers, "causes", real[0])
    monkeypatch.setattr(costed, "searches", real[1])
    # The causes of a search are those of the seed of its score: the seeds 0, 5 and 6.
    assert len(made) == 3 and made == [made[0]] * 3
    assert [place_of(made, found) for found in used] == [0, 0, 1, 2]
    # The puzzles: those of the second half of the file, less the checks of the seeds of
    # each log.
    puzzles, out = searches.TURNS.unread_puzzles(60, 0, (0, 5, 6), 40)
    assert head == f"logs hear,read,old, {60 - out} puzzles, {out} left out, seed 0" and out > 0
    assert {tuple(one) for one in puzzles} <= {tuple(one) for one in clues[200:]}
    lines = [json.loads(line) for line in lines]
    kinds = [(line["rule"], line.get("log"), line.get("seed"), line.get("turn")) for line in lines]
    assert kinds == [
        ("present", None, None, None),
        ("hand", None, None, None),
        ("turn", "hear", 0, 0),
        ("turn", "hear", 0, 1),
        ("turn", "hear", 5, 0),
        ("turn", "read", 6, 0),
        ("learned", "old", 0, 0),
        ("learned", "old", 0, 2),
    ]
    # The causes of a seed are those of the answers of its puzzles of the training.
    found = {}
    for seed in (0, 5, 6):
        found[seed], _ = answers.causes(answers.puzzles_of(3, 150, seed)[1], 3)
    form = patterns.Form(found[0], 9, 9)
    for line, name in zip(lines[:2], ("present", "hand"), strict=True):
        classes = getattr(patterns, f"{name}_classes")(form)
        assert line["check"] == patterns.searches(puzzles, found[0], 3, classes, 9, 5000)
    for line, ((seed, _), rule) in zip(lines[2:6], [*rules.items(), ((6, 0), reads)], strict=True):
        score = rule.score
        assert line["check"] == costed.searches(puzzles, found[seed], 3, score, 5000)
        assert (line["sends"], line["marks"]) == (len(score.send_bias), len(score.bias))
        assert line["levels"] == len(score.levels)
    for line, score in zip(lines[6:], old.values(), strict=True):
        classes = score.classes(form)
        assert line["check"] == patterns.searches(puzzles, found[0], 3, classes, 9, 5000)
        assert (line["marks"], line["levels"]) == (4, len(score.levels))
    checks = [line["check"] for line in lines]
    assert all(check["solved"] == check["puzzles"] == 60 - out for check in checks)
    assert len({check["guesses"] for check in checks}) > 3
    # The last turn of each seed alone is the choice of the script, and another draw.
    last = run(searches, monkeypatch, capsys, *few)[1:]
    assert [json.loads(line) for line in last] == [lines[n] for n in (0, 1, 3, 4, 5, 7)]
    head, *other = run(searches, monkeypatch, capsys, *few, "seed=1", "skip=1000:60")
    _, both = searches.TURNS.unread_puzzles(60, 1, [0, 5, 6, (1000, 60)], 40)
    assert head == f"logs hear,read,old, {60 - both} puzzles, {both} left out, seed 1"
    assert json.loads(other[0]) != lines[0]
    with pytest.raises(SystemExit, match="no argument `cap`"):
        run(searches, monkeypatch, capsys, *few, "cap=4")
    # A log of a control has scores for two kinds of causes that are chosen by hand.
    kind = relayed.cell_kinds(found[6], 9)
    rng = np.random.default_rng(8)
    tables = [np.zeros((0, 16), dtype=int), [], rng.integers(-4, 5, size=(3, 16))]
    tables += [rng.integers(-6, 7, size=3), rng.integers(1, 4, size=3), [20, 60]]
    control = relayed.Score(2, 8, *tables)
    made_up_log(tmp_path / "mine", "cell", "full", {(6, 0): control}, {"by_hand": "cell"})
    head, *mine = run(searches, monkeypatch, capsys, "logs=read,cell", "puzzles=60", "limit=5000")
    fewer, out = searches.TURNS.unread_puzzles(60, 0, (0, 6), 40)
    assert head == f"logs read,cell, {60 - out} puzzles, {out} left out, seed 0"
    mine = [json.loads(line) for line in mine]
    assert [line.get("log") for line in mine] == [None, None, "read", "cell"]
    assert mine[2]["check"] == costed.searches(fewer, found[6], 3, reads.score, 5000)
    assert mine[3]["check"] == costed.searches(fewer, found[6], 3, control, 5000, kind=kind)
    assert mine[3]["check"]["solved"] == 60 - out and mine[3]["check"] != mine[2]["check"]
    assert (mine[3]["sends"], mine[3]["marks"], mine[3]["levels"]) == (0, 3, 2)
    with pytest.raises(SystemExit, match="No puzzle is left"):
        run(searches, monkeypatch, capsys, "logs=hear", "puzzles=40", "skip=1000")
    made_up_log(tmp_path / "mine", "empty", "full", {(0, 0): None})
    with pytest.raises(SystemExit, match="The log `empty` has no turn with a score"):
        run(searches, monkeypatch, capsys, "logs=empty")
    made_up_log(tmp_path / "mine", "little", "small", {(0, 0): made_up_rule(2, 1, 2, 2, 1)})
    with pytest.raises(SystemExit, match="`little` is not of a training for 81 cells"):
        run(searches, monkeypatch, capsys, "logs=little", "puzzles=60")
    with pytest.raises(SystemExit, match="The run needs a log"):
        run(searches, monkeypatch, capsys, "logs=")
    # Logs with other numbers of puzzles do not go together: their checks are other draws.
    text = (tmp_path / "mine" / "read.log").read_text().replace("check 40", "check 50")
    (tmp_path / "mine" / "other.log").write_text(text)
    with pytest.raises(SystemExit, match="do not have the same numbers of puzzles"):
        run(searches, monkeypatch, capsys, "logs=hear,other")


def test_the_script_of_the_model(scripts, monkeypatch, capsys, tmp_path):
    model = scripts["model"]
    monkeypatch.setattr(model, "LOGS", tmp_path)
    # A made-up log of a training at 16 cells: the score of a seed is that of its last turn
    # with a score.
    rules = {0: made_up_rule(2, 2, 3, 3, 1), 4: made_up_rule(2, 0, 3, 5, 2)}
    turns = {(0, 0): made_up_rule(2, 1, 2, 2, 9), (4, 1): rules[4], (0, 1): rules[0]}
    made_up_log(tmp_path, "made_up", "small", turns | {(4, 2): None})
    order, last = model.scores_of("made_up")
    assert order == 2 and list(last) == [0, 4]
    assert all(last[seed] == rules[seed].score.lists() for seed in rules)

    arguments = ("log=made_up", "puzzles=60", "seed=3", "compare=25", "threads=2")
    head, *lines = run(model, monkeypatch, capsys, *arguments)
    assert head == "log made_up, small size, 60 puzzles, 0 left out, seed 3, limit 4000000"
    present, hand, first, second = (json.loads(line) for line in lines)
    assert (present["rule"], hand["rule"]) == ("present", "hand")
    for line in (present, hand, first, second):
        assert line["puzzles"] == line["stopped"] == line["right"] == 60
        assert line["guesses"] >= line["backs"] >= 0 and line["rounds"] > 60 * 16
        assert 0 < line["y_active"] < line["x_active"] < 1
    assert present["same_answer"] == 60 and "compared" not in hand
    assert (present["neurons"], hand["neurons"]) == (
        build(2).count,
        build(2, classes=choice.CLASSES).count,
    )
    for line, (seed, rule) in zip((first, second), rules.items(), strict=True):
        assert (line["rule"], line["seed"]) == ("score", seed)
        score = rule.score
        assert (line["sends"], line["marks"]) == (len(score.send_bias), len(score.bias))
        assert line["levels"] == len(score.levels)
        # The model has the graph of the causes of the answers of the puzzles of the seed.
        found, _ = answers.causes(answers.puzzles_of(2, 150, seed)[1], 2)
        mine = build(2, score=relayed.Rule(relayed.Graph(found, 64), score))
        assert (line["neurons"], line["weights"]) == (mine.count, len(mine.gx_weight))
        # Guess by guess, the model makes the guesses of the plain search with the score.
        assert line["compared"] == line["same_guesses"] == 25
    assert first["neurons"] != second["neurons"]
    assert (first["guesses"], first["rounds"]) != (second["guesses"], second["rounds"])
    # The score of one seed alone.
    lines = run(model, monkeypatch, capsys, "log=made_up", "puzzles=20", "seeds=4")[1:]
    assert [json.loads(line).get("seed") for line in lines] == [None, None, 4]
    # A limit of rounds that no run reaches the end with: no run stopped, and none is right.
    head, *lines = run(model, monkeypatch, capsys, "log=made_up", "puzzles=10", "limit=20")
    assert head.endswith("limit 20") and len(lines) == 4
    for line in map(json.loads, lines):
        assert line["stopped"] == line["right"] == 0 and line["rounds"] == 200
    with pytest.raises(SystemExit, match="no argument `classes`"):
        run(model, monkeypatch, capsys, "log=made_up", "classes=all")
    made_up_log(tmp_path, "empty", "small", {(0, 0): None})
    with pytest.raises(SystemExit, match="The log `empty` has no score"):
        run(model, monkeypatch, capsys, "log=empty")
    # A log of a control has scores for kinds that are chosen by hand: no model of them.
    control = {(0, 0): made_up_rule(2, 0, 2, 2, 1)}
    made_up_log(tmp_path, "control", "small", control, {"by_hand": "cell"})
    with pytest.raises(SystemExit, match="The log `control` is of a control"):
        run(model, monkeypatch, capsys, "log=control")


def test_the_puzzles_of_the_script_of_the_model_at_81_cells(scripts, monkeypatch, capsys, tmp_path):
    model = scripts["model"]
    monkeypatch.setattr(model, "LOGS", tmp_path)
    clues = made_up_file(monkeypatch, 1000)
    rules = {2: made_up_rule(3, 1, 2, 2, 2), 6: made_up_rule(3, 2, 3, 4, 6)}
    made_up_log(tmp_path, "wide", "full", {(seed, 0): rule for seed, rule in rules.items()})
    real, seen = model.CAUSES.run_model, []

    def noted(fast, puzzles, limit, threads):
        seen.append((fast.model.count, np.array(puzzles), limit))
        return real(fast, puzzles, limit, threads)

    monkeypatch.setattr(model.CAUSES, "run_model", noted)
    arguments = ("log=wide", "puzzles=60", "seed=1", "seeds=6", "skip=7,8:150", "limit=300")
    head, *lines = run(model, monkeypatch, capsys, *arguments)
    # The run leaves out the puzzles of the checks of each seed of the log, also of the
    # seed whose score it does not run, and those of the argument `skip`.
    drawn = answers.dataset_lines(60, 1001, 500, 1000)
    checks = [(0, 40), (2, 40), (6, 40), (7, 40), (8, 150)]
    tried = [answers.dataset_lines(number, seed, 500, 1000) for seed, number in checks]
    keep = drawn[~np.isin(drawn, np.concatenate(tried))]
    out = 60 - len(keep)
    assert 10 < len(keep) < 60
    assert head == f"log wide, full size, {len(keep)} puzzles, {out} left out, seed 1, limit 300"
    assert len(seen) == 3 and all(limit == 300 for _, _, limit in seen)
    assert all(np.array_equal(puzzles, clues[keep]) for _, puzzles, _ in seen)
    lines = [json.loads(line) for line in lines]
    assert [(line["rule"], line.get("seed")) for line in lines] == [
        ("present", None),
        ("hand", None),
        ("score", 6),
    ]
    assert [count for count, _, _ in seen] == [line["neurons"] for line in lines]
    # Each puzzle of the file: also those of the first half, which a training reads.
    head, *lines = run(model, monkeypatch, capsys, "log=wide", "puzzles=all", "limit=300")
    assert head == "log wide, full size, 1000 puzzles: the whole file, limit 300"
    assert [json.loads(line)["puzzles"] for line in lines] == [1000] * 4
    assert all(np.array_equal(puzzles, clues) for _, puzzles, _ in seen[3:]) and len(seen) == 7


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

    def against(new, old):
        return f"{100 * (new / old - 1):+.1f}%"

    def fewer(new, old):
        assert new < old
        return f"{100 * (1 - new / old):.1f}%"

    def span(values, old=None):
        if old is None:
            return f"{min(values):,} to {max(values):,}"
        olds = old if isinstance(old, list) else [old] * len(values)
        shares = sorted(100 * (1 - one / two) for one, two in zip(values, olds, strict=True))
        assert shares[0] > 0
        return f"{shares[0]:.1f}% to {shares[-1]:.1f}%"

    def mean(values):
        return sum(values) / len(values)

    def whole(values):
        return f"{round(mean(values)):,}"

    def ahead(one, two):
        return sum(a < b for a, b in zip(one, two, strict=True))

    def cells(values):
        return " | ".join(f"{one:,}" for one in values)

    # The trainings at 81 cells: three nets with each of two forms of the loss.
    seeds, nets = range(6), ("cell", "read", "hear")
    old_logs = REPO_DIR / "experiments" / "guess_learned" / "logs"
    old = {}
    for name in ("train_full", "train_more"):
        for line in (old_logs / f"{name}.log").read_text().splitlines()[2:]:
            fact = json.loads(line)
            old[fact["seed"], fact["rule"], fact.get("turn")] = fact
    by = {}
    for loss, before in (("state", "train"), ("group", "group")):
        for net in nets:
            command, head, lines = logs[f"{before}_{net}"]
            numbers = costed.NUMBERS | ({} if net == "hear" else {"sends": 0})
            assert head == f"full size, {numbers}, device cuda, lesson 2000, check 2000"
            words = command.split()
            assert ("loss=group" in words) == (loss == "group") and "loss=state" not in words
            assert ("kinds=cell" in words) == (net == "cell")
            assert ("sends=0" in words) == (net != "hear")
            mine = {(line["seed"], line["rule"], line.get("turn")): line for line in lines}
            rules = (("present", None), ("hand", None), *(("turn", turn) for turn in range(3)))
            assert len(lines) == 30 and sorted(mine, key=str) == sorted(
                [(seed, *rule) for seed in seeds for rule in rules], key=str
            )
            for line in lines:
                assert line["causes"] == 324 and line["known"]
                assert line["check"]["solved"] == line["check"]["puzzles"] == 2000
                assert line["check"]["capped"] == 0
                if line["rule"] != "turn":
                    # The puzzles of a check are those of the learned score: the same searches.
                    assert line["check"] == old[line["seed"], line["rule"], None]["check"]
                    continue
                assert (line["few_clues"], line["states"], line["puzzles"]) == (False, 8000, 1000)
                assert line["capped"] == line["capped_puzzles"] == 0
                assert line.get("loss_form") == (None if loss == "state" else "group")
                assert line.get("by_hand") == ("cell" if net == "cell" else None)
                assert line["kinds"] == ([81, 243] if net == "cell" else [81, 162, 81])
                score = relayed.Score.of(len(line["kinds"]), 8, line["score"])
                assert line["classes"] == 16 and len(score.levels) == 15
                assert line["unit"] == 2**36 and 0 < line["marks"] == len(score.bias) <= 48
                assert line["sends"] == len(score.send_bias) <= numbers["sends"]
                # The puzzles and the first searches of a seed do not depend on the net.
                first = by.get((loss, "cell"), mine)[line["seed"], "turn", 0]
                if line["turn"] == 0:
                    assert (line["guesses"], line["kept"]) == (first["guesses"], first["kept"])
            by[loss, net] = mine
    for net in nets:
        # Two losses with the same net have the same costs in their first turn.
        for seed in seeds:
            one, two = (by[loss, net][seed, "turn", 0] for loss in ("state", "group"))
            assert (one["kept"], one["first_guesses"]) == (two["kept"], two["first_guesses"])
            assert one["score"] != two["score"]
    learned = [old[seed, "turn", 2]["check"]["backs"] for seed in seeds]
    hand = [old[seed, "hand", None]["check"]["backs"] for seed in seeds]
    present = [old[seed, "present", None]["check"]["backs"] for seed in seeds]
    turns = {
        key: [[mine[seed, "turn", turn]["check"]["backs"] for seed in seeds] for turn in range(3)]
        for key, mine in by.items()
    }
    last = {key: one[2] for key, one in turns.items()}
    names = {"cell": "control", "read": "reads only", "hear": "also hears"}
    long = {"cell": "Control: layout by hand, reads only"}
    long |= {"read": "Layout from the graph, reads only"}
    long |= {"hear": "Layout from the graph, also hears"}
    assert f"| Present model | {cells(present)} | {whole(present)} |" in rows
    assert f"| Four classes | {cells(hand)} | {whole(hand)} |" in rows
    assert f"| Learned score (`guess_learned`) | {cells(learned)} | {whole(learned)} |" in rows
    for loss, word in (("state", "First"), ("group", "Second")):
        for net in nets:
            values = last[loss, net]
            assert f"| {word} loss: {names[net]} | {cells(values)} | {whole(values)} |" in rows
            means = " | ".join(whole(one) for one in turns[loss, net])
            assert f"| {word} loss: {names[net]} | {means} |" in rows
    for net in nets:
        row = f"| {long[net]} | {whole(last['state', net])} | {whole(last['group', net])} |"
        assert row in rows
    words = f"the learned score of `guess_learned` has a mean of {whole(learned)}, and the four"
    assert f"{words} classes that a person chose {whole(hand)}." in flat
    # The two bars, with each loss.
    s_cell, s_read, s_hear = (last["state", net] for net in nets)
    g_cell, g_read, g_hear = (last["group", net] for net in nets)
    words = "**With the first loss, the first bar is missed and the second is met.** The net that"
    words += f" reads only has {against(mean(s_read), mean(learned))} against the learned score,"
    words += f" and it is behind in {6 - ahead(s_read, learned)} of the 6 trainings. The net that"
    words += f" also hears is below it in {ahead(s_hear, s_read)} of the 6 trainings, by"
    assert f"{words} {fewer(mean(s_hear), mean(s_read))} as a mean." in flat
    assert mean(s_read) > mean(learned) and ahead(s_hear, s_read) >= 5
    words = "**The first loss: the first bar is missed, the second is met.** The net that"
    words += f" reads only has {against(mean(s_read), mean(learned))} against the learned score"
    words += f" as a mean, and it is behind in {6 - ahead(s_read, learned)} of the 6 trainings."
    words += " The net that also hears is below the net that reads only in"
    words += f" {ahead(s_hear, s_read)} of the 6 trainings, by"
    assert f"{words} {fewer(mean(s_hear), mean(s_read))} as a mean." in flat
    met = mean(g_read) <= mean(learned)
    assert mean(g_hear) < mean(g_read) and ahead(g_hear, g_read) >= 5
    for start in ("**With the second loss, ", "**The second loss: "):
        if met:
            share = 100 * (mean(g_read) / mean(learned) - 1)
            words = f"{start}both bars are met.** The net that reads only has a mean of"
            words += f" {whole(g_read)}, {abs(share):.1f}% {'fewer' if share < 0 else 'more'}"
            words += " guesses taken back than the learned score, and it is ahead in"
            words += f" {ahead(g_read, learned)} of the 6 trainings."
        else:
            words = f"{start}the first bar is missed by less, and the second is met.** The net"
            words += f" that reads only has a mean of {whole(g_read)},"
            words += f" {against(mean(g_read), mean(learned))} against the learned score, and it"
            words += f" is behind in {6 - ahead(g_read, learned)} of the 6 trainings."
            assert mean(g_read) < mean(s_read)
        words += f" The net that also hears has {whole(g_hear)}: it is below the net that reads"
        words += f" only in {ahead(g_hear, g_read)} of the 6 trainings, by"
        assert f"{words} {fewer(mean(g_hear), mean(g_read))} as a mean." in flat
    words = "with the first loss it has"
    assert f"{words} {against(mean(s_cell), mean(learned))} against the learned score" in flat
    words = "**With the same loss, the layout from the graph is ahead of the layout by hand:** by"
    words += f" {fewer(mean(s_read), mean(s_cell))} with the first loss and by"
    assert f"{words} {fewer(mean(g_read), mean(g_cell))} with the second" in flat
    words = f"**The net that also hears takes back {fewer(mean(g_hear), mean(learned))} fewer"
    words += " guesses than the learned score of `guess_learned`** with the second loss, and"
    assert f"{words} {fewer(mean(s_hear), mean(learned))} fewer with the first." in flat
    words = f"{fewer(mean(g_hear), mean(learned))} fewer guesses taken back with the second loss,"
    assert f"{words} and {fewer(mean(g_hear), mean(hand))} fewer than the four classes." in flat
    share = 100 * (mean(g_hear) / mean(s_hear) - 1)
    words = "With the second loss the net that also hears takes back"
    words += f" {abs(share):.1f}% {'fewer' if share < 0 else 'more'} guesses than with the first,"
    assert f"{words} as a mean, and fewer in {ahead(g_hear, s_hear)} of the 6 trainings." in flat
    spread = 100 * (max(g_hear) / min(g_hear) - 1)
    assert f"the worst takes back {spread:.1f}% more guesses than the best one." in flat
    best = {loss: ahead(*turns[loss, "hear"][1:]) for loss in ("state", "group")}
    words = f"than that of the last turn in {best['group']} of the 6 trainings with the second"
    assert f"{words} loss, and in {best['state']} of 6 with the first." in flat
    # The control.
    words = f"the control has {against(mean(s_cell), mean(learned))} against the learned score as"
    assert f"{words} a mean ({whole(s_cell)} and {whole(learned)})." in flat
    words = f"With the second loss the control has a mean of {whole(g_cell)}:"
    words += f" {against(mean(g_cell), mean(learned))} against the learned score, where the first"
    words += f" loss has {against(mean(s_cell), mean(learned))}. It takes back fewer guesses"
    assert f"{words} than the learned score in {ahead(g_cell, learned)} of the 6 trainings." in flat
    words = f"takes back {fewer(mean(s_read), mean(s_cell))} fewer guesses than the control with"
    words += f" the first loss, and {fewer(mean(g_read), mean(g_cell))} fewer with the second. It"
    words += f" is ahead in {ahead(s_read, s_cell)} of the 6 trainings with the first loss, and"
    assert f"{words} in {ahead(g_read, g_cell)} of 6 with the second." in flat
    # The facts of the turns.
    every = [line for mine in by.values() for line in mine.values() if line["rule"] == "turn"]
    assert len(every) == 108
    # The numbers of the training and of the net that the text names.
    numbers = costed.NUMBERS
    assert f"`costed.learned_rule` runs {numbers['turns']} turns." in flat
    assert f"A search runs for each of {numbers['puzzles']:,} puzzles of the seed" in flat
    assert f"In {numbers['states']:,} of the kept states, chosen at random," in flat
    assert f"Up to {numbers['tried']} candidates of each group of a state are tried" in flat
    words = f"in {numbers['steps']:,} steps with the rule of Adam, each step with"
    assert f"{words} {numbers['batch']:,} states." in flat
    assert f"A search stops at {numbers['limit']:,} guesses: no search of these runs" in flat
    levels = numbers["classes"] - 1
    words = f"{levels} levels cut the cost into {numbers['classes']} classes. The costs of the"
    words += f" open candidates of the states are first put into about {numbers['bins']} bins,"
    assert f"{words} and a bin counts as its largest cost." in flat
    words = f"{levels} rising levels cut the cost into {numbers['classes']}"
    assert f"{words} classes, as in `guess_learned`." in flat
    assert f"(second form only): {numbers['sends']} numbers." in flat
    assert f"The fit starts with {numbers['marks']} marks." in flat
    steps, kinds = 8, by["state", "read"][0, "turn", 0]["kinds"]
    assert f"A cause with n candidates has {steps} counters, one for each k from 2 to 9:" in flat
    assert f"**What the candidate reads:** {steps} numbers for each kind." in flat
    reads = len(kinds) * steps
    assert f"For Sudoku that is {reads} numbers: the counters of its cell" in flat
    words = f"has no step 3 to 5: its marks read {reads} numbers. **The net that also hears**"
    words += f" has each step: its marks read {reads} + {len(kinds)} x {numbers['sends']} ="
    assert f"{words} {reads + len(kinds) * numbers['sends']} numbers." in flat
    cell = by["state", "cell"][0, "turn", 0]["kinds"]
    assert f"So its marks read the {len(cell) * steps} numbers that the net of" in flat
    words = f"- the {kinds[0]} causes of the cells, - the {kinds[1]} causes of the rows and of"
    assert f"{words} the columns, - the {kinds[2]} causes of the boxes." in flat
    assert f"finds the {sum(kinds)} causes of the rules of Sudoku and these three kinds." in flat
    words = f"{relayed.MORE} rounds later than with the score of `guess_learned`: the search of"
    assert f"{words} this model waits {relayed.MORE} rounds longer for a rest." in flat
    words = f"A candidate has {numbers['sends']} neurons for what it sends, {numbers['marks']}"
    words += f" for its marks and {numbers['classes'] - 1} for its levels, and a cause has"
    assert f"{words} {steps} counters and {numbers['sends']} neurons for what it relays." in flat
    kept = [line["kept"] for line in every if line["turn"] == 0]
    later = [line["kept"] for key, line in by["group", "hear"].items() if (key[2] or 0) > 0]
    words = f"The first turn of a training keeps {span(kept)} states. A later turn of a net that"
    assert f"{words} also hears, with the second loss, keeps {span(later)}:" in flat
    assert len(later) == 12 and max(later) < min(kept)
    searches = sum(line["first_guesses"] for line in every)
    assert f"The 108 turns of the six logs ran {searches:,} searches of a first guess." in flat
    for net in nets:
        taken = []
        for loss in ("state", "group"):
            lines = [line for key, line in by[loss, net].items() if (key[2] or 0) > 0]
            shares = [100 * (1 - line["loss"]["fit"] / line["loss"]["none"]) for line in lines]
            shares = sorted(shares)
            assert len(shares) == 12 and shares[0] > 0
            taken.append(f"{shares[0]:.1f}% to {shares[-1]:.1f}%")
        assert f"| {long[net]} | {taken[0]} | {taken[1]} |" in rows
    rounding = max(abs(line["loss"]["whole"] / line["loss"]["fit"] - 1) for line in every)
    assert f"The whole numbers change the loss of a turn by {100 * rounding:.2f}% at most." in flat
    lost = max(line["lost"] for line in every)
    words = f"Against a class for each bin of step 5, the 16 classes lose {lost:.5f} at most as"
    assert f"{words} a mean of the states of a turn, as a logarithm of a cost." in flat
    # The groups of the two layouts: the first turn of a seed has the same states with both,
    # and the layout by hand has fewer groups, so fewer first guesses.
    both = ("state", "group")
    zero = {(loss, net): by[loss, net][0, "turn", 0] for loss in both for net in nets}
    for name in ("guesses", "kept", "states", "first_guesses"):
        assert zero["state", "cell"][name] == zero["group", "cell"][name]
        assert zero["state", "read"][name] == zero["group", "read"][name]
        assert zero["state", "read"][name] == zero["state", "hear"][name]
        same = zero["state", "cell"][name] == zero["state", "read"][name]
        assert same == (name != "first_guesses")
    cell_first, read_first = (zero["state", net]["first_guesses"] for net in ("cell", "read"))
    assert f"and a turn tries up to {numbers['tried']} candidates of each group." in flat
    words = f"the two have the same {zero['state', 'cell']['states']:,} states, and the control"
    words += f" has {cell_first:,} first guesses where the layout from the graph has"
    assert f"{words} {read_first:,}." in flat and cell_first < read_first
    for seed in seeds:
        for loss in both:
            mine = [by[loss, net][seed, "turn", 0]["first_guesses"] for net in ("cell", "read")]
            assert mine[0] < mine[1]

    # Another draw, with which no choice was made: the last score of each training.
    half, end = answers.most_puzzles(3), data.TRAIN_PUZZLES
    assert (half, end) == (1915997, 3831994)
    drawn = answers.dataset_lines(20000, 1002, half, end)
    others = [answers.dataset_lines(20000, 1000 + one, half, end) for one in (0, 1)]
    checks = [answers.dataset_lines(2000, seed, half, end) for seed in seeds]
    kept = drawn[~np.isin(drawn, np.concatenate([*others, *checks]))]
    puzzles = len(kept)
    left = 20000 - puzzles
    # The last model run of `guess_learned` has 200,000 other puzzles of the second half, less
    # the checks of its three seeds: some of them are puzzles of this draw.
    large = answers.dataset_lines(200000, 1000, half, end)
    large = large[~np.isin(large, np.concatenate(checks[:3]))]
    old_head = (REPO_DIR / "experiments/guess_learned/logs/model_full.log").read_text()
    old_head = old_head.splitlines()[1]
    assert old_head.startswith(f"log train_full, full size, {len(large)} puzzles, 609 left out,")
    shared = int(np.isin(kept, large).sum())
    assert 0 < shared < puzzles // 5
    assert f"One model run of `guess_learned` had {shared:,} of them." in flat
    notes = " ".join((FOLDER / "runs.sh").read_text().replace("\n# ", " ").split())
    words = f"The {200000:,} puzzles of the last model run of that experiment are not left out:"
    assert f"{words} {shared:,} of them are puzzles of this draw." in notes
    words = f"One run of that experiment did read {shared:,} of them, and they are not left out:"
    words += " its last model run (`experiments/guess_learned/logs/model_full.log`), which has"
    assert f"{words} {len(large):,} puzzles of the second half." in flat
    # No other run of that experiment has puzzles of this draw: each of its searches of
    # puzzles of the file has one of the two draws that are left out, or its own check.
    runs = (REPO_DIR / "experiments/guess_learned/runs.sh").read_text().splitlines()
    runs = [line.split() for line in runs if line.startswith("./run.sh")]
    assert len(runs) == 11
    for _, name, script, *options in runs:
        options = dict(one.split("=") for one in options)
        if script == "train.py" or options["log"] == "train_small":
            continue
        count, seed = int(options.get("puzzles", 20000)), int(options.get("seed", 0))
        assert (script, count, seed) in (("searches.py", 20000, 0), ("searches.py", 20000, 1)) or (
            (name, script, count, seed) == ("model_full", "model.py", 200000, 0)
        )
    _, head, fresh = logs["fresh"]
    mine = [f"{before}_{net}" for before in ("group", "train") for net in ("hear", "read", "cell")]
    listed = ",".join([*mine, "train_full", "train_more"])
    assert head == f"logs {listed}, {puzzles} puzzles, {left} left out, seed 2"
    assert [line["rule"] for line in fresh[:2]] == ["present", "hand"]
    keys = [(name, seed) for name in mine for seed in seeds]
    keys += [("train_full" if seed < 3 else "train_more", seed) for seed in seeds]
    assert [(line["log"], line["seed"]) for line in fresh[2:]] == keys
    for line in fresh:
        assert line["check"]["solved"] == line["check"]["puzzles"] == puzzles
        assert line["check"]["capped"] == 0
    for line in fresh[2:]:
        assert line["turn"] == 2 and line["levels"] == 15
        if line["log"] in mine:
            source = {f"{before}_{net}": (loss, net) for loss, before in
                      (("state", "train"), ("group", "group")) for net in nets}[line["log"]]
            trained_ = by[source][line["seed"], "turn", 2]
            assert (line["rule"], line["sends"]) == ("turn", trained_["sends"])
            assert line["marks"] == trained_["marks"]
        else:
            assert line["rule"] == "learned"
            assert line["marks"] == len(old[line["seed"], "turn", 2]["score"]["bias"])
    f_present, f_hand = (line["check"]["backs"] for line in fresh[:2])
    free = {(line["log"], line["seed"]): line["check"]["backs"] for line in fresh[2:]}
    f_old = [free["train_full" if seed < 3 else "train_more", seed] for seed in seeds]
    f_of = {(loss, net): [free[f"{before}_{net}", seed] for seed in seeds]
            for loss, before in (("state", "train"), ("group", "group")) for net in nets}

    def more_cells(values):
        return " | ".join(f"{one:,} ({against(one, f_hand)})" for one in values)

    assert f"| Learned score (`guess_learned`) | {more_cells(f_old)} |" in rows
    for loss, word in (("state", "First"), ("group", "Second")):
        for net in nets:
            assert f"| {word} loss: {names[net]} | {more_cells(f_of[loss, net])} |" in rows
    words = f"of the second half of the file: {left + puzzles:,} puzzles, chosen at random with"
    assert f"{words} another seed, less the {left:,} that are in" in flat and len(drawn) == 20000
    words = f"less the {left:,} that are in one of the two draws of the searches of"
    words += " `experiments/guess_learned` or are puzzles of a check of one of the six seeds."
    assert f"{words} That leaves {puzzles:,} puzzles." in flat
    words = f"The rule of the present model takes back {f_present:,} guesses, and the four classes"
    assert f"{words} {f_hand:,}." in flat
    f_hear, f_read = f_of["group", "hear"], f_of["group", "read"]
    words = f"So a last run has other puzzles: {puzzles:,} puzzles of the second half"
    assert words in flat
    words = f"On these puzzles the four classes take back {f_hand:,} guesses, the six learned"
    words += f" scores of `guess_learned` {span(f_old)}, and the six nets that also hear, with the"
    words += f" second loss, {span(f_hear)}: {span(f_hear, f_hand)} fewer than the four classes,"
    words += f" and {span(f_hear, f_old)} fewer than the learned score of the same seed."
    assert words in flat
    words = f"**The nets that also hear, second loss:** {span(f_hear, f_hand)} fewer guesses than"
    words += f" the four classes, and {span(f_hear, f_old)} fewer than the learned score of the"
    assert f"{words} same seed." in flat
    every_one = "Each of the six takes back fewer guesses than each of the six learned scores."
    assert (every_one in flat) == (max(f_hear) < min(f_old))
    spread = 100 * (max(f_hear) / min(f_hear) - 1)
    assert f"The worst of the six takes back {spread:.1f}% more than the best one." in flat
    six = [f_hand] * 6
    words = f"**The nets that read only, second loss:** {ahead(f_read, f_old)} of the 6 take back"
    words += " fewer guesses than the learned score of the same seed, and"
    words += f" {ahead(f_read, six)} of the 6 fewer than the four classes. With the first loss:"
    words += f" {ahead(f_of['state', 'read'], f_old)} and {ahead(f_of['state', 'read'], six)} of"
    assert f"{words} the 6." in flat
    words = "**The two losses:** the second loss takes back fewer guesses than the first in"
    words += f" {ahead(f_hear, f_of['state', 'hear'])} of the 6 trainings for the net that also"
    words += f" hears, in {ahead(f_read, f_of['state', 'read'])} of 6 for the net that reads only,"
    words += f" and in {ahead(f_of['group', 'cell'], f_of['state', 'cell'])} of 6 for the control."
    assert words in flat
    words = "seed in"
    words += f" {ahead(f_read, f_of['group', 'cell'])} of the 6 trainings with the second loss,"
    words += f" and in {ahead(f_of['state', 'read'], f_of['state', 'cell'])} of 6 with the first."
    assert words in flat

    # The model with the nets of three trainings, on the same puzzles.
    _, head, model = logs["model_full"]
    assert head == f"log group_hear, full size, {puzzles} puzzles, {left} left out, seed 2, " + (
        "limit 4000000"
    )
    assert [(line["rule"], line.get("seed")) for line in model] == [
        ("present", None), ("hand", None), ("score", 0), ("score", 1), ("score", 2)
    ]
    for line in model:
        assert line["stopped"] == line["right"] == line["puzzles"] == puzzles
        name = {"present": "present", "hand": "four classes"}.get(line["rule"])
        name = name or f"net of the seed {line['seed']}"
        row = f"| {name} | {line['neurons']:,} | {line['weights']:,} | {line['backs']:,} |"
        assert f"{row} {line['rounds']:,} | {100 * line['y_active']:.2f}% |" in rows
    m_present, m_hand, *scores = model
    assert f"and runs it on the {puzzles:,} puzzles of section 6." in flat
    assert f"Each of the {puzzles:,} runs of each model stops by itself" in flat
    words = "the same for 2,000 of 2,000 puzzles, for each of the three scores."
    assert words in flat and len(scores) == 3
    old_head = (old_logs / "model_full.log").read_text().splitlines()[1]
    assert old_head.startswith("log train_full, full size, 199391 puzzles,")
    assert "so the run has these puzzles and not the 200,000 of `guess_learned`." in flat
    assert f"or on each of the {data.TRAIN_PUZZLES:,} puzzles of `data/train.csv`." in flat
    for line in scores:
        trained_ = by["group", "hear"][line["seed"], "turn", 2]
        assert (line["sends"], line["marks"]) == (trained_["sends"], trained_["marks"])
        assert line["levels"] == 15 and line["compared"] == line["same_guesses"] == 2000
    backs = [line["backs"] for line in scores]
    # The model takes back the guesses of the plain searches of the same puzzles.
    assert backs == f_hear[:3]
    words = ", ".join(f"{one:,}" for one in backs[:2]) + f" and {backs[2]:,}"
    words = f"for all {puzzles:,} puzzles, the model takes back {words} guesses with the three"
    assert f"{words} scores: the numbers of the plain searches of section 6." in flat
    neurons = sorted({line["neurons"] for line in scores})
    assert len(neurons) == 1 and f"It has {neurons[0]:,} neurons with each of them." in flat
    words = f"On the same {puzzles:,} puzzles, each of its runs ends with a correct grid that has"
    words += f" the clues, and it takes back {span(backs, m_hand['backs'])} fewer guesses than the"
    assert f"{words} model with the four classes." in flat
    words = f"{span(backs, m_hand['backs'])} fewer guesses taken back, and"
    rounds = [line["rounds"] for line in scores]
    words += f" {span(rounds, m_hand['rounds'])} fewer rounds. Against the present model:"
    assert f"{words} {span(backs, m_present['backs'])} fewer guesses taken back." in flat
    ratio = neurons[0] / m_hand["neurons"]
    old_model = (old_logs / "model_full.log").read_text().splitlines()[2:]
    old_model = [json.loads(line) for line in old_model]
    old_neurons = [line["neurons"] for line in old_model if line["rule"] == "score"]
    words = f"The model has {ratio:.1f} times the neurons of the model with the four classes, and"
    words += f" the model with a learned score of `guess_learned` has {span(old_neurons)} neurons."
    assert words in flat and len(old_neurons) == 3
    words = f"with a net that hears on more than {puzzles:,} puzzles"
    assert words in flat

    # 16 cells.
    small = {}
    for loss, name in (("state", "train_small"), ("group", "group_small")):
        command, head, lines = logs[name]
        assert head == f"small size, {costed.NUMBERS}, device cuda, lesson 2000, check 2000"
        assert ("loss=group" in command.split()) == (loss == "group")
        small[loss] = {(line["seed"], line["rule"], line.get("turn")): line for line in lines}
        assert len(lines) == len(small[loss]) == 15
        for line in lines:
            assert line["causes"] == 64 and line["known"]
            assert line["check"]["solved"] == line["check"]["puzzles"] == 2000
            if line["rule"] == "turn":
                assert line["few_clues"] and line["kinds"] == [16, 32, 16]
                assert line.get("loss_form") == (None if loss == "state" else "group")
    few = small["state"][0, "turn", 0]["kinds"]
    words = f"has three kinds too: {few[0]} causes of cells, {few[1]} of rows and columns, and"
    assert f"{words} {few[2]} of boxes." in flat
    old_small = {}
    for line in (old_logs / "train_small.log").read_text().splitlines()[2:]:
        fact = json.loads(line)
        old_small[fact["seed"], fact["rule"], fact.get("turn")] = fact["check"]["guesses"]
    s_last = {loss: [small[loss][seed, "turn", 2]["check"]["guesses"] for seed in range(3)]
              for loss in small}
    s_hand = [small["state"][seed, "hand", None]["check"]["guesses"] for seed in range(3)]
    s_old = [old_small[seed, "turn", 2] for seed in range(3)]
    for seed in range(3):
        for rule in ("present", "hand"):
            mine = small["state"][seed, rule, None]["check"]["guesses"]
            assert mine == old_small[seed, rule, None]
        row = f"| {seed} | {old_small[seed, 'present', None]:,} | {s_hand[seed]:,} |"
        row += f" {s_old[seed]:,} | {s_last['state'][seed]:,} | {s_last['group'][seed]:,} |"
        assert row in rows
    words = f"With the second loss the nets need {span(s_last['group'], s_hand)} fewer guesses"
    words += f" than the four classes, and {span(s_last['group'], s_old)} fewer than the learned"
    words += f" score of the same seed. With the first loss: {span(s_last['state'], s_hand)} and"
    words += f" {span(s_last['state'], s_old)}. The second loss needs fewer guesses than the"
    better = ahead(s_last["group"], s_last["state"])
    assert f"{words} first in {better} of the 3 trainings: at 16 cells it is no better." in flat
    assert better <= 1
    words = f"the nets that also hear need {span(s_last['group'], s_hand)} fewer guesses than"
    assert f"At 16 cells, on puzzles with few clues, {words} the four classes" in flat
    _, head, lines = logs["model_small"]
    assert head == "log train_small, small size, 2000 puzzles, 0 left out, seed 0, limit 4000000"
    ms_present, ms_hand, *ms_scores = lines
    assert [line["rule"] for line in lines] == ["present", "hand", "score", "score", "score"]
    for line in lines:
        assert line["stopped"] == line["right"] == line["puzzles"] == 2000
    for line in ms_scores:
        assert line["compared"] == line["same_guesses"] == 2000
    neurons = sorted({line["neurons"] for line in ms_scores})
    words = f"It has {neurons[0]:,} neurons with each of them, and the model with the four classes"
    assert len(neurons) == 1 and f"{words} {ms_hand['neurons']:,}." in flat
    guesses = [line["guesses"] for line in ms_scores]
    words = f"It needs {span(guesses, ms_hand['guesses'])} fewer guesses than the model with the"
    assert f"{words} four classes." in flat

    # The text of the project.
    words = f"On {puzzles:,} puzzles of the second half of `train.csv` with which no choice of"
    assert f"{words} this part or of the part above was made," in main
    words = f"take back {span(f_hear, f_hand)} fewer guesses than the four classes, and"
    assert f"{words} {span(f_hear, f_old)} fewer than the learned score above of the same" in main
    words = f"it takes back {span(backs, m_hand['backs'])} fewer guesses than the model with the"
    assert f"{words} four classes" in main
    assert f"has {neurons_full(scores):,} neurons" in main
    words = "With a first form of the loss, the first bar is missed"
    words += f" ({against(mean(s_read), mean(learned))} guesses taken back, as a mean of six"
    assert f"{words} trainings on the puzzles of their checks) and the second is met." in main
    share = 100 * (mean(g_read) / mean(learned) - 1)
    if met:
        words = "both bars are met: the net that reads only takes back"
        words += f" {abs(share):.1f}% {'fewer' if share < 0 else 'more'} guesses than the"
        words += " learned score above,"
    else:
        words = "the first bar is missed by less: the net that reads only has"
        words += f" {against(mean(g_read), mean(learned))} against the learned score above,"
    words += " as a mean of six trainings on the puzzles of their checks, and the net that also"
    words += f" hears takes back {fewer(mean(g_hear), mean(learned))} fewer than the learned"
    assert f"{words} score." in main
    words = "`experiments/guess_relayed/README.md` has the layout, the training and the runs."
    assert words in main
    assert "One test reads the logs in `experiments/guess_relayed/logs/`." in main


def neurons_full(scores):
    """Return the number of the neurons of the model with a net, the same for each score."""
    (neurons,) = {line["neurons"] for line in scores}
    return neurons
