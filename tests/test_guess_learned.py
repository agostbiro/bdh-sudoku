"""Tests of the experiment `experiments/guess_learned`: the scripts, and the texts against
the logs of the runs."""

import importlib.util
import json
import types

import numpy as np
import pytest
from test_guess_turns import made_up_file, run

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, choice, learned, patterns, scored, trained
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "guess_learned"
BEFORE = "$ CUDA_VISIBLE_DEVICES= PYTHONPATH=../../src python"
# Small numbers for a training of the tests, as arguments of the script and as numbers.
FEW = {"puzzles": 150, "states": 300, "tried": 3, "least": 10, "turns": 2}
FEW |= {"marks": 12, "steps": 1500, "classes": 6}
SMALL = ("lesson=300", "check=80", *(f"{name}={number}" for name, number in FEW.items()))


@pytest.fixture(scope="module")
def scripts():
    """The three scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("train", "searches", "model"):
        path = FOLDER / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"guess_learned_{name}", path)
        loaded[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded[name])
    return loaded


def read(name):
    """Return the command of a log, its first line of text, and its other lines as facts."""
    command, head, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    return command, head, [json.loads(line) for line in lines]


def made_up_score(order, seed, levels=3):
    """Return a made-up score with 4 marks: random whole numbers, and levels that are costs
    of patterns."""
    side = order * order
    rng = np.random.default_rng(seed)
    marks = rng.integers(-3, 4, size=(4, 2 * (side - 1)))
    bias, out = rng.integers(-2, 3, size=4), rng.integers(1, 5, size=4)
    form = patterns.Form(answers.known_causes(order), side, side)
    counts = learned.counts_of(form, [form.code(name) for name in form.names()])
    costs = scored.Score(side, marks, bias, out, []).costs(counts[:, 0], counts[:, 1:])
    distinct = np.unique(costs)
    assert len(distinct) > levels
    chosen = distinct[np.linspace(0, len(distinct) - 2, levels).astype(int)]
    return scored.Score(side, marks, bias, out, np.unique(chosen))


def made_up_log(folder, name, size, turns):
    """Write a made-up log of `train.py`: `turns` has (seed, turn) and a score or None."""
    head = f"{size} size, made up, lesson 150, check 40"
    lines = ["$ a command", head, json.dumps({"rule": "present", "seed": 0})]
    for (seed, turn), score in turns.items():
        fact = {"rule": "turn", "seed": seed, "turn": turn}
        lines.append(json.dumps(fact | {"score": None if score is None else score.lists()}))
    (folder / f"{name}.log").write_text("\n".join(lines) + "\n")


def test_the_script_of_the_training(scripts, monkeypatch, capsys):
    train = scripts["train"]
    head, *lines = run(train, monkeypatch, capsys, "size=small", "seeds=0,4", *SMALL)
    assert head == f"small size, {learned.NUMBERS | FEW}, lesson 300, check 80"
    lines = [json.loads(line) for line in lines]
    # The lines of a seed: the two rules that are given, and the turns of the training.
    assert [(line["seed"], line["rule"]) for line in lines] == [
        (seed, rule) for seed in (0, 4) for rule in ("present", "hand", "turn", "turn")
    ]
    for seed, mine in ((0, lines[:4]), (4, lines[4:])):
        quiz, grids = answers.puzzles_of(2, 300, seed)
        found, _ = answers.causes(grids, 2)
        form = patterns.Form(found, 4, 4)
        # The puzzles of the check have few clues, and random numbers of their own.
        fresh = answers.puzzles_of(2, 80, seed, fresh=True)[1]
        rng = np.random.default_rng([seed + 1000, 23])
        check = answers.few_clues(np.asarray(fresh), rng, *answers.CHOICE["clues"])
        assert np.array_equal(train.check_puzzles(2, 80, seed), check)

        def searched(classes):
            return patterns.searches(check, found, 2, classes, 4)

        present, hand, *turns = mine
        assert all(line["causes"] == 64 and line["known"] for line in mine)
        assert present["check"] == searched(patterns.present_classes(form))
        assert hand["check"] == searched(patterns.hand_classes(form))
        assert present["check"]["solved"] == 80 and present["check"]["guesses"] > 80
        score, facts = learned.learned_score(quiz, grids, found, 2, seed, **FEW)
        assert facts["few_clues"] and len(facts["turns"]) == 2
        for line, turn in zip(turns, facts["turns"], strict=True):
            assert {name: line[name] for name in turn} == turn
            assert line["few_clues"] and line["seconds"] >= 0
            # The check of a turn: searches with the rule of its score.
            rule = scored.Score.of(4, turn["score"]).classes(form)
            assert line["check"] == searched(rule) and line["check"]["solved"] == 80
        assert turns[-1]["score"] == score.lists()
    assert lines[2]["score"] != lines[6]["score"]
    # The numbers of the weights of the loss are arguments too, and give another score.
    wide = run(train, monkeypatch, capsys, "size=small", "width=0.5", "near=4", *SMALL)
    numbers = learned.NUMBERS | FEW | {"width": 0.5, "near": 4.0}
    assert wide[0] == f"small size, {numbers}, lesson 300, check 80" and len(wide) == 5
    assert json.loads(wide[3])["score"] != lines[2]["score"]
    # A training that says nothing has no searches of a check.
    lines = run(train, monkeypatch, capsys, "size=small", *SMALL, "puzzles=3", "least=500")[1:]
    assert len(lines) == 3 and json.loads(lines[2])["score"] is None
    assert "check" not in json.loads(lines[2])
    with pytest.raises(SystemExit, match="no argument `order`"):
        run(train, monkeypatch, capsys, "size=small", "order=2")
    for seeds in ("seeds=0,1000", "seeds=-1"):
        with pytest.raises(SystemExit, match="A seed is from 0 to 999"):
            run(train, monkeypatch, capsys, "size=small", seeds, *SMALL)
    # For 81 cells, the puzzles of a check are puzzles of the second half of the file.
    clues = made_up_file(monkeypatch, 400)
    check = train.check_puzzles(3, 50, 1)
    assert np.array_equal(check, answers.puzzles_of(3, 50, 1, fresh=True)[0])
    assert np.array_equal(check, clues[answers.dataset_lines(50, 1, 200, 400)])


def test_the_script_of_the_training_at_81_cells(scripts, monkeypatch, capsys):
    train = scripts["train"]
    clues = made_up_file(monkeypatch, 400)
    grids = np.asarray(data.load_train("the file").solutions).reshape(400, -1)
    real = {"causes": answers.causes, "training": learned.learned_score}
    real["searches"] = patterns.searches
    seen = {"checks": []}

    def causes(mine, order):
        seen["causes"] = np.asarray(mine)
        return real["causes"](mine, order)

    def training(quiz, mine, found, order, seed, workers=1, **numbers):
        seen["training"] = (np.asarray(quiz), np.asarray(mine), seed, found)
        return real["training"](quiz, mine, found, order, seed, workers, **numbers)

    def searched(puzzles, found, *rest):
        seen["checks"].append((np.asarray(puzzles), found))
        return real["searches"](puzzles, found, *rest)

    def teacher(*arguments, **more):
        raise AssertionError("The training read the teacher.")

    monkeypatch.setattr(answers, "causes", causes)
    monkeypatch.setattr(learned, "learned_score", training)
    monkeypatch.setattr(patterns, "searches", searched)
    # The teacher is the rule function of the normal search program: no step reads it.
    monkeypatch.setattr(trained, "roles_of", teacher)
    few = ("lesson=100", "check=20", "puzzles=30", "states=90", "tried=4", "least=5")
    few += ("marks=6", "steps=300", "classes=4", "turns=1")
    head, *lines = run(train, monkeypatch, capsys, "size=full", "seeds=1", *few)
    assert head.startswith("full size, ") and head.endswith(", lesson 100, check 20")
    lines = [json.loads(line) for line in lines]
    assert [line["rule"] for line in lines] == ["present", "hand", "turn"]
    # The training and its causes read puzzles and answers of the first half of the file.
    first = answers.dataset_lines(100, 1, 0, 200)
    assert first.max() < 200 and seen["training"][2] == 1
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
    assert turn["score"] is not None and turn["check"]["puzzles"] == 20
    assert len(turn["score"]["levels"]) == 3 and turn["check"]["solved"] == 20


def test_the_script_of_the_searches(scripts, monkeypatch, capsys, tmp_path):
    searches = scripts["searches"]
    clues = made_up_file(monkeypatch, 400)
    monkeypatch.setattr(searches, "LOGS", tmp_path)
    # A made-up log of a training: two seeds, and a turn that says nothing.
    rules = {(0, 0): made_up_score(3, 1), (0, 1): made_up_score(3, 2, 5)}
    rules[5, 0] = made_up_score(3, 3)
    made_up_log(tmp_path, "made_up", "full", rules | {(5, 1): None})
    assert [(one["seed"], one["turn"]) for one in searches.turns_of("made_up")] == list(rules)

    # What the script reads and searches: the puzzles of each seed, the causes that their
    # answers give, and the causes of each run of searches.
    asked, given, used = [], [], []
    puzzles_of, causes, searched_with = answers.puzzles_of, answers.causes, patterns.searches

    def noted_puzzles(*arguments, **more):
        asked.append((arguments, more))
        return puzzles_of(*arguments, **more)

    def noted_causes(grids, order):
        given.append((np.asarray(grids).copy(), causes(grids, order)))
        return given[-1][1]

    def noted_searches(puzzles, found, *rest):
        used.append(found)
        return searched_with(puzzles, found, *rest)

    monkeypatch.setattr(answers, "puzzles_of", noted_puzzles)
    monkeypatch.setattr(answers, "causes", noted_causes)
    monkeypatch.setattr(patterns, "searches", noted_searches)
    few = ("log=made_up", "puzzles=60", "limit=5000")
    head, *lines = run(searches, monkeypatch, capsys, *few)
    for name, real in (("puzzles_of", puzzles_of), ("causes", causes)):
        monkeypatch.setattr(answers, name, real)
    monkeypatch.setattr(patterns, "searches", searched_with)
    # The puzzles of a seed are the 150 puzzles of its training, of the first half of the
    # file, and the searches of a seed have the causes of the answers of this seed.
    assert asked == [((3, 150, 0), {}), ((3, 150, 5), {})]
    for (grids, _), seed in zip(given, (0, 5), strict=True):
        assert np.array_equal(grids, answers.dataset_puzzles(150, seed, 0, 200)[1])
    mine = {0: given[0][1][0], 5: given[1][1][0]}
    assert mine[0] is not mine[5]
    assert [found is mine[0] for found in used] == [True, True, True, True, False]
    assert used[4] is mine[5]
    puzzles, out = searches.TURNS.unread_puzzles(60, 0, (0, 5), 40)
    assert head == f"log made_up, {60 - out} puzzles, {out} left out, seed 0" and out > 0
    lines = [json.loads(line) for line in lines]
    assert [line["rule"] for line in lines] == ["present", "hand", "turn", "turn", "turn"]
    # The causes of a seed are those of the answers of its puzzles of the training.
    found = {}
    for seed in (0, 5):
        found[seed], _ = answers.causes(answers.puzzles_of(3, 150, seed)[1], 3)
        assert sorted(found[seed]) == answers.known_causes(3)

    def searched(classes, seed):
        return patterns.searches(puzzles, found[seed], 3, classes, 9, 5000)

    form = patterns.Form(found[0], 9, 9)
    assert lines[0]["check"] == searched(patterns.present_classes(form), 0)
    assert lines[1]["check"] == searched(patterns.hand_classes(form), 0)
    for line, ((seed, turn), score) in zip(lines[2:], rules.items(), strict=True):
        assert (line["seed"], line["turn"]) == (seed, turn)
        assert (line["marks"], line["levels"]) == (4, len(score.levels))
        # The rule of a score: its classes of the patterns with numbers up to 9.
        rule = score.classes(patterns.Form(found[seed], 9, 9))
        assert line["check"] == searched(rule, seed)
    checks = [line["check"] for line in lines]
    assert all(check["solved"] == check["puzzles"] == 60 - out for check in checks)
    assert len({check["guesses"] for check in checks}) > 2
    # The last turn of each seed alone, and another choice of the puzzles.
    last = run(searches, monkeypatch, capsys, *few, "turns=last")[1:]
    assert [json.loads(line) for line in last] == [lines[0], lines[1], lines[3], lines[4]]
    head, *other = run(searches, monkeypatch, capsys, *few, "seed=1")
    assert head.endswith("seed 1") and json.loads(other[0]) != lines[0]
    # The puzzles are of the second half of the file.
    assert {tuple(one) for one in puzzles} <= {tuple(one) for one in clues[200:]}
    with pytest.raises(SystemExit, match="no argument `cap`"):
        run(searches, monkeypatch, capsys, *few, "cap=4")
    with pytest.raises(SystemExit, match="no argument `check`"):
        run(searches, monkeypatch, capsys, *few, "check=40")
    with pytest.raises(SystemExit, match="No puzzle is left"):
        run(searches, monkeypatch, capsys, "log=made_up", "puzzles=40", "skip=1000")
    made_up_log(tmp_path, "empty", "full", {(0, 0): None})
    with pytest.raises(SystemExit, match="The log `empty` has no turn with a score"):
        run(searches, monkeypatch, capsys, "log=empty")
    # A log of a training for 16 cells is refused: its seeds have no puzzles of the file.
    made_up_log(tmp_path, "little", "small", {(0, 0): made_up_score(2, 1)})
    with pytest.raises(SystemExit, match="`little` is not of a training for 81 cells"):
        run(searches, monkeypatch, capsys, "log=little", "puzzles=60")
    # The draw of a run with the seed 0 is that of a check with the seed 1000: a run with
    # another seed and `skip=1000:60` has no puzzle of the run with the seed 0.
    first = {tuple(one) for one in searches.TURNS.unread_puzzles(60, 0, (), 40)[0]}
    other = {tuple(one) for one in searches.TURNS.unread_puzzles(60, 1, (), 40)[0]}
    apart, out_apart = searches.TURNS.unread_puzzles(60, 1, [(1000, 60)], 40)
    assert len(first & other) == out_apart > 0 and len(apart) == 60 - out_apart
    assert {tuple(one) for one in apart} == other - first
    head = run(searches, monkeypatch, capsys, *few, "seed=1", "skip=1000:60", "turns=last")[0]
    _, both = searches.TURNS.unread_puzzles(60, 1, [0, 5, (1000, 60)], 40)
    assert head == f"log made_up, {60 - both} puzzles, {both} left out, seed 1" and both > out_apart
    # More seeds to leave out, one of them with a check of another number of puzzles.
    wide = run(searches, monkeypatch, capsys, *few, "skip=7,8:150")[0]
    _, more = searches.TURNS.unread_puzzles(60, 0, [0, 5, 7, (8, 150)], 40)
    assert wide == f"log made_up, {60 - more} puzzles, {more} left out, seed 0" and more > out


def test_the_script_of_the_model(scripts, monkeypatch, capsys, tmp_path):
    model = scripts["model"]
    monkeypatch.setattr(model, "LOGS", tmp_path)
    # A made-up log of a training at 16 cells: the score of a seed is that of its last turn
    # with a score.
    scores = {0: made_up_score(2, 1), 4: made_up_score(2, 2, 5)}
    turns = {(0, 0): made_up_score(2, 9), (4, 1): scores[4], (0, 1): scores[0], (4, 2): None}
    made_up_log(tmp_path, "made_up", "small", turns)
    order, last = model.scores_of("made_up")
    assert order == 2 and list(last) == [0, 4]
    assert all(last[seed].lists() == scores[seed].lists() for seed in scores)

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
    for line, (seed, score) in zip((first, second), scores.items(), strict=True):
        assert (line["rule"], line["seed"]) == ("score", seed)
        assert (line["marks"], line["levels"]) == (4, len(score.levels))
        mine = build(2, score=score)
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
    # Each puzzle of the file, with a made-up file and a made-up log for 81 cells.
    made_up_log(tmp_path, "wide", "full", {(2, 0): made_up_score(3, 4)})
    table = trained.sudoku_puzzles(9, 3, 0)[0]
    monkeypatch.setattr(data, "load_train", lambda file: types.SimpleNamespace(clues=table))
    head, *lines = run(model, monkeypatch, capsys, "log=wide", "puzzles=all", "limit=300")
    assert head == "log wide, full size, 9 puzzles: the whole file, limit 300"
    assert [json.loads(line)["puzzles"] for line in lines] == [9, 9, 9]
    assert json.loads(lines[2])["neurons"] == build(3, score=made_up_score(3, 4)).count


def test_the_puzzles_of_the_script_of_the_model_at_81_cells(scripts, monkeypatch, capsys, tmp_path):
    model = scripts["model"]
    monkeypatch.setattr(model, "LOGS", tmp_path)
    clues = made_up_file(monkeypatch, 1000)
    # A made-up log with the scores of three seeds, and with a line of the seed 0 for the
    # present rule: the checks of its four seeds have 40 puzzles each.
    scores = {2: made_up_score(3, 2), 6: made_up_score(3, 6, 5), 9: made_up_score(3, 9)}
    made_up_log(tmp_path, "wide", "full", {(seed, 0): score for seed, score in scores.items()})
    real, seen = model.CAUSES.run_model, []

    def noted(fast, puzzles, limit, threads):
        seen.append((fast.model.count, np.array(puzzles), limit))
        return real(fast, puzzles, limit, threads)

    monkeypatch.setattr(model.CAUSES, "run_model", noted)
    arguments = ("log=wide", "puzzles=60", "seed=1", "seeds=6", "skip=7,8:150", "limit=300")
    head, *lines = run(model, monkeypatch, capsys, *arguments)

    def left(checks):
        """The drawn puzzles of the second half of the file that are in no check."""
        drawn = answers.dataset_lines(60, 1001, 500, 1000)
        tried = [answers.dataset_lines(number, seed, 500, 1000) for seed, number in checks]
        return drawn[~np.isin(drawn, np.concatenate(tried))]

    # The run leaves out the puzzles of the checks of each seed of the log, also of the
    # seeds whose score it does not run, and those of the argument `skip`.
    mine = [(0, 40), (2, 40), (6, 40), (9, 40)]
    keep = left([*mine, (7, 40), (8, 150)])
    assert keep.min() >= 500 and 10 < len(keep) < len(left(mine)) < 60
    assert len(keep) < len(left([(6, 40), (7, 40), (8, 150)]))
    assert len(keep) < len(left([*mine, (7, 40), (8, 40)]))
    out = 60 - len(keep)
    assert head == f"log wide, full size, {len(keep)} puzzles, {out} left out, seed 1, limit 300"
    # Each model runs these puzzles: the present one, that of the hand classes, and that of
    # the one score that is asked for.
    assert len(seen) == 3 and all(limit == 300 for _, _, limit in seen)
    assert all(np.array_equal(puzzles, clues[keep]) for _, puzzles, _ in seen)
    lines = [json.loads(line) for line in lines]
    assert [(line["rule"], line.get("seed")) for line in lines] == [
        ("present", None),
        ("hand", None),
        ("score", 6),
    ]
    assert [line["puzzles"] for line in lines] == [len(keep)] * 3
    assert [count for count, _, _ in seen] == [line["neurons"] for line in lines]
    assert lines[2]["neurons"] == build(3, score=scores[6]).count
    assert lines[2]["neurons"] != build(3, score=scores[2]).count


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

    def against(new, old):
        return f"{100 * (new / old - 1):+.1f}%"

    def less(values, old):
        shares = sorted(100 * (1 - one / old) for one in values)
        assert shares[0] > 0
        return f"{shares[0]:.1f}% to {shares[-1]:.1f}%"

    def more(values, old):
        shares = sorted(100 * (one / old - 1) for one in values)
        assert shares[0] > 0
        return f"{shares[0]:.1f}% to {shares[-1]:.1f}%"

    def many(values):
        return ", ".join(f"{one:,}" for one in values[:-1]) + f" and {values[-1]:,}"

    def signed(values, old):
        shares = [against(one, old) for one in values]
        return ", ".join(shares[:-1]) + f" and {shares[-1]}"

    # The trainings at 81 cells, and the puzzles of the checks.
    seeds = range(3)
    _, head, train = logs["train_full"]
    assert head == f"full size, {learned.NUMBERS}, lesson 2000, check 2000"
    assert learned.NUMBERS["near"] == 0 and learned.NUMBERS["marks"] == 48
    by = {(line["seed"], line["rule"], line.get("turn")): line for line in train}
    assert sorted(by, key=str) == sorted(
        [
            (seed, *rule)
            for seed in seeds
            for rule in (("present", None), ("hand", None), *(("turn", turn) for turn in range(3)))
        ],
        key=str,
    )
    for line in train:
        assert line["causes"] == 324 and line["known"]
        assert line["check"]["solved"] == line["check"]["puzzles"] == 2000
        assert line["check"]["capped"] == 0
    turns = [line for line in train if line["rule"] == "turn"]
    for line in turns:
        assert (line["few_clues"], line["states"], line["puzzles"]) == (False, 8000, 1000)
        assert line["capped"] == line["capped_puzzles"] == 0
        score = scored.Score.of(9, line["score"])
        assert line["classes"] == 16 and len(score.levels) == 15
        assert 0 < len(score.bias) <= 48 and np.abs(score.marks).max() == 256
    for seed in seeds:
        base = by[seed, "hand", None]["check"]["backs"]
        old = by[seed, "present", None]["check"]["backs"]
        assert f"| {seed} | present model | | {old:,} | {against(old, base)} |" in rows
        assert f"| {seed} | four classes | | {base:,} | |" in rows
        for turn in range(3):
            line = by[seed, "turn", turn]
            backs, marks = line["check"]["backs"], len(line["score"]["bias"])
            row = f"| {seed} | turn {turn} | {marks} | {backs:,} | {against(backs, base)} |"
            assert row in rows
    kept = [line["kept"] for line in turns if line["turn"] == 0]
    later = [line["kept"] for line in turns if line["turn"] > 0]
    words = f"the first turn keeps {min(kept):,} to {max(kept):,} states, and a later turn"
    assert f"{words} {min(later):,} to {max(later):,}." in flat and max(later) < min(kept)
    seen = [line["patterns"] for line in turns]
    assert f"The states of a turn have {min(seen)} to {max(seen)} of the 960 patterns." in flat
    assert len(patterns.Form(answers.known_causes(3), 9, 9).names()) == 960
    searches = sum(line["first_guesses"] for line in turns)
    assert f"The turns ran {searches:,} searches of a first guess." in flat
    none, fit = ([line["loss"][name] for line in turns] for name in ("none", "fit"))
    whole = [line["loss"]["whole"] for line in turns]
    words = f"The loss is {min(none):.3f} to {max(none):.3f} for a net that gives each pattern"
    words += f" one cost, {max(fit):.5f} at most after the fit, and {max(whole):.5f} at most with"
    assert f"{words} whole numbers." in flat and max(whole) < 0.05 * min(none)
    marks = [len(line["score"]["bias"]) for line in turns]
    assert f"{min(marks)} to {max(marks)} of the 48 marks are left." in flat
    lost = max(line["lost"] for line in turns)
    assert f"the 16 classes lose {lost:.5f} at most as a mean of the states of a turn" in flat
    assert "No log has the largest loss of one state." in flat

    # The puzzles that no training read: those of the count in turns.
    _, head, unread = logs["searches_full"]
    puzzles = unread[0]["check"]["puzzles"]
    assert head == f"log train_full, {puzzles} puzzles, {20000 - puzzles} left out, seed 0"
    assert [line["rule"] for line in unread[:2]] == ["present", "hand"]
    present, hand = (line["check"]["backs"] for line in unread[:2])
    free = {(line["seed"], line["turn"]): line for line in unread[2:]}
    assert sorted(free) == [(seed, turn) for seed in seeds for turn in range(3)]
    for line in unread:
        # Each search of each rule ended with a full grid, and none at the limit.
        assert line["check"]["solved"] == line["check"]["puzzles"] == puzzles == 19955
        assert line["check"]["capped"] == 0
    for (seed, turn), line in free.items():
        score = by[seed, "turn", turn]["score"]
        assert (line["marks"], line["levels"]) == (len(score["bias"]), len(score["levels"]))
    counted = (REPO_DIR / "experiments" / "guess_turns" / "logs" / "searches_full.log")
    counted = [json.loads(line) for line in counted.read_text().splitlines()[2:]]
    assert [line["check"] for line in counted[:2]] == [line["check"] for line in unread[:2]]
    count_last = [line["check"]["backs"] for line in counted[2:] if line["turn"] == 3]

    def cells(values):
        return " | ".join(f"{one:,} ({against(one, hand)})" for one in values)

    by_turn = [[free[seed, turn]["check"]["backs"] for seed in seeds] for turn in range(3)]
    first, middle, last = by_turn
    for turn, values in enumerate(by_turn):
        assert f"| Turn {turn} | {cells(values)} |" in rows
    assert f"| Counted classes, cap 4 (`guess_turns`) | {cells(count_last)} |" in rows
    words = f"`searches.py` searches {puzzles:,} other puzzles of the second half of the file"
    assert words in flat and f"less the {20000 - puzzles} that are also puzzles of a check" in flat
    words = f"The rule of the present model takes back {present:,} guesses, and the four classes"
    assert f"{words} {hand:,}." in flat
    # The numbers of this draw in the short result.
    words = f"`experiments/guess_turns` take back {more(count_last, hand)} more than the four"
    assert f"{words} classes." in flat and max(last) < hand < present
    assert "`experiments/guess_causes/logs/model_all.log` has a run of each puzzle" in flat
    # Three more trainings, with other puzzles: the puzzles of their checks are left out too.
    _, head, train_more = logs["train_more"]
    assert head == f"full size, {learned.NUMBERS}, lesson 2000, check 2000"
    more_by = {(line["seed"], line.get("turn")): line for line in train_more}
    assert sorted(more_by, key=str) == sorted(
        [(seed, turn) for seed in (3, 4, 5) for turn in (None, 0, 1, 2)], key=str
    )
    for line in train_more:
        assert line["causes"] == 324 and line["known"]
        assert line["check"]["solved"] == 2000 and line["check"]["capped"] == 0
        if line["rule"] == "turn":
            assert (line["few_clues"], line["states"], line["classes"]) == (False, 8000, 16)
            assert line["capped"] == line["capped_puzzles"] == 0
    _, head, unread_more = logs["searches_more"]
    fewer = unread_more[0]["check"]["puzzles"]
    assert head == f"log train_more, {fewer} puzzles, {20000 - fewer} left out, seed 0"
    assert fewer < puzzles and [line["rule"] for line in unread_more[:2]] == ["present", "hand"]
    present_more, hand_more = (line["check"]["backs"] for line in unread_more[:2])
    assert [(line["seed"], line["turn"]) for line in unread_more[2:]] == [(3, 2), (4, 2), (5, 2)]
    for line in unread_more:
        assert line["check"]["solved"] == fewer and line["check"]["capped"] == 0
    for line in unread_more[2:]:
        assert line["marks"] == len(more_by[line["seed"], 2]["score"]["bias"])
    more_last = [line["check"]["backs"] for line in unread_more[2:]]
    ahead = sum(one < hand for one in last) + sum(one < hand_more for one in more_last)
    count_of = "each of the 6 trainings is" if ahead == 6 else f"{ahead} of the 6 trainings are"
    words = f"An earlier draw of {puzzles:,} puzzles gives the same picture: the three first"
    words += f" trainings take back {less(last, hand)} fewer guesses than the four classes, and"
    words += f" three more trainings, on {fewer:,} of these puzzles,"
    assert f"{words} {signed(more_last, hand_more)} against them." in flat
    # This draw leaves out the checks of the first three seeds only, and the form of the
    # loss was chosen with it: the texts say so.
    half, end = answers.most_puzzles(3), data.TRAIN_PUZZLES
    assert (half, end) == (1915997, 3831994)
    draw = answers.dataset_lines(20000, 1000, half, end)
    checks = [answers.dataset_lines(2000, seed, half, end) for seed in range(6)]
    assert puzzles == (~np.isin(draw, np.concatenate(checks[:3]))).sum()
    assert fewer == (~np.isin(draw, np.concatenate(checks))).sum()
    words = f"less the {20000 - puzzles} that are also puzzles of a check of the seeds 0 to 2"
    assert words in flat
    words = f"No training of this experiment read them. {puzzles - fewer} of them are puzzles"
    words += " of a check of the seeds 3 to 5, and one choice was made with them: the form of"
    assert f"{words} the loss (section 5). Section 6 has puzzles with neither." in flat
    assert "The form of the loss was chosen with this draw, so it is no fair measure" in flat
    assert "no check of this experiment read" not in flat.split("## 4.")[1].split("## 5.")[0]
    words = f"The puzzles are the {puzzles:,} less the {puzzles - fewer} that are puzzles of a"
    assert f"{words} check of these seeds: {fewer:,} puzzles." in flat
    words = f"The rule of the present model takes back {present_more:,} guesses of them, and the"
    assert f"{words} four classes {hand_more:,}." in flat
    row = " | ".join(f"{one:,} ({against(one, hand_more)})" for one in more_last)
    assert f"| Turn 2 | {row} |" in rows
    words = f"**With the learned score, {count_of} ahead of the four classes.**"
    words += f" The three trainings of the first table take back {less(last, hand)} fewer"
    words += " guesses with their last score. The three of the second table:"
    assert f"{words} {signed(more_last, hand_more)} against the four classes." in flat
    words = f"and it takes back {more(first, hand)} more guesses than the four classes."
    assert words in flat
    better = sum(two < one for one, two in zip(middle, last, strict=True))
    assert f"In {better} of the 3 trainings the turn 2 takes back fewer guesses than" in flat
    spread = 100 * (max(last) / min(last) - 1)
    assert f"The score of one seed takes back {spread:.1f}% more guesses than that of" in flat
    words = f"And in {3 - better} of them the last turn is no better than the turn before it."
    assert words in flat and spread > 3

    # The control: the states near the best pattern count more.
    _, head, near = logs["train_full_near"]
    assert head == f"full size, {learned.NUMBERS | {'near': 50.0}}, lesson 2000, check 2000"
    _, head, near_free = logs["searches_full_near"]
    assert head == f"log train_full_near, {puzzles} puzzles, {20000 - puzzles} left out, seed 0"
    assert [line["check"] for line in near_free[:2]] == [line["check"] for line in unread[:2]]
    assert [(line["seed"], line["turn"]) for line in near_free[2:]] == [(seed, 2) for seed in seeds]
    near_by = {(line["seed"], line.get("turn")): line for line in near if line["rule"] == "turn"}
    for line in near_free[2:]:
        assert line["check"]["solved"] == puzzles and line["check"]["capped"] == 0
        assert line["marks"] == len(near_by[line["seed"], 2]["score"]["bias"])
    near_last = [line["check"]["backs"] for line in near_free[2:]]
    assert f"| Each state counts the same (`near=0`) | {cells(last)} |" in rows
    assert f"| States near the best pattern count more (`near=50`) | {cells(near_last)} |" in rows
    worse = sum(one > two for one, two in zip(near_last, last, strict=True))
    behind = sum(one > hand for one in near_last)
    words = f"In {worse} of the 3 trainings the form with `near=50` takes back more guesses than"
    words += f" the simple form, and {behind} of its 3 trainings are behind the four classes."
    assert words in flat and worse >= 2
    # The same two forms on the puzzles of the checks, and what the choice means.
    near_check = [near_by[seed, 2]["check"]["backs"] for seed in seeds]
    plain_check = [by[seed, "turn", 2]["check"]["backs"] for seed in seeds]
    worse = sum(one > two for one, two in zip(near_check, plain_check, strict=True))
    words = f"the form with `near=50` takes back more guesses in {worse} of the 3 trainings."
    assert f"On the puzzles of the checks of section 3, {words}" in flat
    words = f"So the {puzzles:,} puzzles chose between two forms, and they are no fair measure"
    assert f"{words} of the form that they chose." in flat

    # Another draw, with which no choice was made: the last score of each of six trainings.
    drawn = answers.dataset_lines(20000, 1001, half, end)
    keep = ~np.isin(drawn, np.concatenate([draw, *checks]))
    fresh, new = int(keep.sum()), []
    for name, log, mine, skip in (
        ("fresh_full", "train_full", (0, 1, 2), "3,4,5"),
        ("fresh_more", "train_more", (3, 4, 5), "0,1,2"),
    ):
        command, head, lines = logs[name]
        words = f"searches.py log={log} seed=1 turns=last skip={skip},1000:20000 workers=40"
        assert command == f"{BEFORE} {words}"
        assert head == f"log {log}, {fresh} puzzles, {20000 - fresh} left out, seed 1"
        assert [line["rule"] for line in lines[:2]] == ["present", "hand"]
        assert [(line["seed"], line["turn"]) for line in lines[2:]] == [(seed, 2) for seed in mine]
        for line in lines:
            assert line["check"]["solved"] == line["check"]["puzzles"] == fresh
            assert line["check"]["capped"] == 0
        scores = by if log == "train_full" else more_by
        for line in lines[2:]:
            key = (line["seed"], "turn", 2) if log == "train_full" else (line["seed"], 2)
            assert line["marks"] == len(scores[key]["score"]["bias"]) and line["levels"] == 15
        new.append(lines)
    assert [line["check"] for line in new[0][:2]] == [line["check"] for line in new[1][:2]]
    present_new, hand_new = (line["check"]["backs"] for line in new[0][:2])
    new_last = [line["check"]["backs"] for lines in new for line in lines[2:]]
    assert len(new_last) == 6 and max(new_last) < hand_new < present_new
    words = f"are measured on {fresh:,} puzzles that no training and no check of this experiment"
    words += " read, and with which no choice of it was made. A plain search with the score of"
    assert f"{words} the last turn takes back {many(new_last)} guesses." in flat
    words = f"The four classes that a person chose take back {hand_new:,}, and the rule of the"
    words += f" present model {present_new:,}. So the learned scores take back"
    words += f" {less(new_last, hand_new)} fewer guesses than the four classes, and"
    words += f" {less(new_last, present_new)} fewer than the rule of the present model."
    assert f"{words} Each of the 6 trainings is ahead of the four classes." in flat
    words = f"less the {20000 - fresh} that are in the draw of section 4 or are puzzles of a"
    assert f"{words} check of one of the six seeds. That leaves {fresh:,} puzzles." in flat
    words = f"The rule of the present model takes back {present_new:,} guesses, and the four"
    assert f"{words} classes {hand_new:,}." in flat
    row = " | ".join(f"{one:,} ({against(one, hand_new)})" for one in new_last)
    assert f"| Turn 2 | {row} |" in rows
    words = "Each of the 6 trainings is ahead of the four classes: they take back"
    assert f"{words} {less(new_last, hand_new)} fewer guesses." in flat
    before = [100 * (one / hand - 1) for one in last]
    before += [100 * (one / hand_more - 1) for one in more_last]
    apart = [abs(100 * (one / hand_new - 1) - old) for one, old in zip(new_last, before)]
    words = f"the difference to the four classes is within {max(apart):.1f} points of that on"
    assert f"{words} the puzzles of section 4." in flat and max(apart) < 1.5
    words = f"On {fresh:,} puzzles of the second half of `train.csv` that no training and no"
    words += " check of this part read, and with which no choice of it was made, plain searches"
    words += f" with the last scores of six trainings take back {less(new_last, hand_new)} fewer"
    assert f"{words} guesses than the four classes: each of the six is ahead" in main

    # The model with a learned score.
    _, head, model = logs["model_full"]
    count = model[0]["puzzles"]
    words = f"log train_full, full size, {count} puzzles, {200000 - count} left out, seed 0"
    assert head == f"{words}, limit 4000000"
    assert [(line["rule"], line.get("seed")) for line in model] == [
        ("present", None),
        ("hand", None),
        *(("score", seed) for seed in seeds),
    ]
    old, four, *mine = model
    for line in model:
        assert line["stopped"] == line["right"] == line["puzzles"] == count
        name = {"present": "present", "hand": "four classes"}.get(line["rule"])
        name = name or f"score of the seed {line['seed']}"
        words = f"| {name} | {line['neurons']:,} | {line['weights']:,} | {line['backs']:,} |"
        assert f"{words} {line['rounds']:,} | {100 * line['y_active']:.2f}% |" in rows
    assert (old["neurons"], four["neurons"]) == (12178, 17204) and old["same_answer"] == count
    for line in mine:
        score = by[line["seed"], "turn", 2]["score"]
        assert (line["marks"], line["levels"]) == (len(score["bias"]), len(score["levels"]))
        assert line["compared"] == line["same_guesses"] == 2000
        assert line["same_answer"] == count
    backs, rounds = ([line[name] for line in mine] for name in ("backs", "rounds"))
    neurons = [line["neurons"] for line in mine]
    words = "The model was run with the scores of the three first trainings. It has"
    assert f"{words} {many(neurons)} neurons for them." in flat
    assert "no run has the model with a score of the seeds 3 to 5." in flat
    words = f"takes back {less(backs, four['backs'])} fewer guesses than the model with the four"
    assert f"{words} classes, and it needs {less(rounds, four['rounds'])} fewer rounds." in flat
    words = f"{less(backs, four['backs'])} fewer guesses taken back, and"
    words += f" {less(rounds, four['rounds'])} fewer rounds. Against the present model:"
    assert f"{words} {less(backs, old['backs'])} fewer guesses taken back." in flat
    ratio = [one / four["neurons"] for one in neurons]
    assert f"The model has {min(ratio):.1f} to {max(ratio):.1f} times the neurons" in flat
    words = f"On {count:,} puzzles that no training read, each run of each model ends with a"
    assert words in flat
    words = "The model was run with the scores of three of the trainings, and has"
    assert f"{words} {min(neurons):,} to {max(neurons):,} neurons with them." in main
    words = f"it takes back {less(backs, four['backs'])} fewer guesses than the model with the"
    assert f"{words} four classes." in main
    assert f"On {count:,} puzzles that no training read, each of its runs ends" in main

    # 16 cells.
    _, head, small = logs["train_small"]
    assert head == f"small size, {learned.NUMBERS}, lesson 2000, check 2000"
    tiny = {(line["seed"], line["rule"], line.get("turn")): line for line in small}
    each = []
    for seed in seeds:
        row = [tiny[seed, "present", None], tiny[seed, "hand", None]]
        row += [tiny[seed, "turn", turn] for turn in range(3)]
        for line in row:
            assert line["causes"] == 64 and line["known"]
            assert line["check"]["solved"] == 2000 and line["check"]["capped"] == 0
            assert line["rule"] != "turn" or line["few_clues"]
            assert line["check"]["backs"] < 0.05 * line["check"]["guesses"]
        assert (row[2]["guesses_before"], row[2]["capped_before"]) == (0, 0)
        guesses = [line["check"]["guesses"] for line in row]
        assert f"| {seed} | " + " | ".join(f"{one:,}" for one in guesses) + " |" in rows
        each += [1 - one / guesses[1] for one in guesses[2:]]
    gains = each[2::3]
    words = f"the learned scores need {100 * min(gains):.1f}% to {100 * max(gains):.1f}% fewer"
    assert f"{words} guesses than the four classes." in flat
    words = f"The learned scores need {100 * min(each):.1f}% to {100 * max(each):.1f}% fewer"
    assert f"{words} guesses than the four classes, from the first turn on." in flat
    _, head, little = logs["model_small"]
    assert head == "log train_small, small size, 2000 puzzles, 0 left out, seed 0, limit 4000000"
    for line in little:
        assert line["stopped"] == line["right"] == line["puzzles"] == 2000
    assert all(line["compared"] == line["same_guesses"] == 2000 for line in little[2:])
    gain = [1 - line["guesses"] / little[1]["guesses"] for line in little[2:]]
    words = f"It needs {100 * min(gain):.1f}% to {100 * max(gain):.1f}% fewer guesses than the"
    assert f"{words} model with the four classes." in flat and min(gain) > 0
    words = f"{many([line['neurons'] for line in little[2:]])} neurons for the three scores, and"
    assert f"{words} the model with the four classes {little[1]['neurons']:,}." in flat
    assert "One test reads the logs in `experiments/guess_learned/logs/`." in main
