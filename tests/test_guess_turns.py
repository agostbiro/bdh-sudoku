"""Tests of the experiment `experiments/guess_turns`: the scripts, and the texts against the
logs of the runs."""

import importlib.util
import json
import sys
import types

import numpy as np
import pytest

from bdh_sudoku import data
from bdh_sudoku.backtracking import answers, patterns, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "guess_turns"
BEFORE = "$ CUDA_VISIBLE_DEVICES= PYTHONPATH=../../src python"
# Small numbers for a count of the tests, as arguments of the script and as numbers.
FEW = {"puzzles": 60, "states": 120, "tried": 3, "least": 10, "turns": 2}
SMALL = ("lesson=200", "check=80", *(f"{name}={number}" for name, number in FEW.items()))


@pytest.fixture(scope="module")
def scripts():
    """The two scripts of the experiment as modules, under names of their own."""
    loaded = {}
    for name in ("count", "searches"):
        spec = importlib.util.spec_from_file_location(f"guess_turns_{name}", FOLDER / f"{name}.py")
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


def made_up_file(monkeypatch, count, seed=7):
    """Put a made-up file of puzzles of 81 cells in the place of `data/train.csv`, and
    return its puzzles (count, cells)."""
    clues, grids = trained.sudoku_puzzles(count, 3, seed, least=0.25, most=0.4)[:2]
    file = types.SimpleNamespace(
        clues=clues.reshape(count, 9, 9), solutions=grids.reshape(count, 9, 9)
    )
    monkeypatch.setattr(data, "TRAIN_PUZZLES", count)
    monkeypatch.setattr(data, "load_train", lambda name: file)
    return clues


def test_the_script_of_the_count(scripts, monkeypatch, capsys):
    count = scripts["count"]
    head, *lines = run(count, monkeypatch, capsys, "size=small", "seeds=0,4", *SMALL)
    assert head == f"small size, {patterns.NUMBERS | FEW}, lesson 200, check 80"
    lines = [json.loads(line) for line in lines]
    # The lines of a seed: the two rules that are given, and the turns of the count.
    assert [(line["seed"], line["rule"]) for line in lines] == [
        (seed, rule) for seed in (0, 4) for rule in ("present", "hand", "turn", "turn")
    ]
    for seed, mine in ((0, lines[:4]), (4, lines[4:])):
        quiz, grids = answers.puzzles_of(2, 200, seed)
        found, _ = answers.causes(grids, 2)
        form = patterns.Form(found, 4, 4)
        # The puzzles of the check have few clues, and random numbers of their own: with
        # those of the count, they would have the same empty cells as its puzzles.
        fresh = answers.puzzles_of(2, 80, seed, fresh=True)[1]
        rng = np.random.default_rng([seed + 1000, 23])
        check = answers.few_clues(np.asarray(fresh), rng, *answers.CHOICE["clues"])
        assert np.array_equal(count.check_puzzles(2, 80, seed), check)
        clues = (check > 0).sum(axis=1)
        assert check.shape == (80, 16) and clues.max() < 12 and clues.mean() < 5

        def searched(classes):
            return patterns.searches(check, found, 2, classes, 4)

        present, hand, *turns = mine
        assert all(line["causes"] == 64 and line["known"] for line in mine)
        assert present["check"] == searched(patterns.present_classes(form))
        assert hand["check"] == searched(patterns.hand_classes(form))
        assert present["check"]["solved"] == 80 and present["check"]["guesses"] > 80
        classes, facts = patterns.counted_classes(quiz, grids, found, 2, seed, **FEW)
        assert facts["few_clues"] and len(facts["turns"]) == 2
        for line, turn in zip(turns, facts["turns"], strict=True):
            assert {name: line[name] for name in turn} == turn
            assert line["cap"] == 4 and line["few_clues"] and line["seconds"] >= 0
            assert line["check"] == searched(turn["classes"])
        assert turns[-1]["classes"] == classes
    assert lines[2]["patterns"] != lines[6]["patterns"]
    # Another cap gives other patterns.
    lines = run(count, monkeypatch, capsys, "size=small", "cap=3", "clear=2.5", *SMALL)[1:]
    names = set(patterns.Form(answers.known_causes(2), 4, 3).names())
    for line in map(json.loads, lines[2:]):
        assert line["cap"] == 3 and set(line["patterns"]) <= names
    assert len(lines) == 4
    # A count that says nothing has no searches of a check.
    lines = run(count, monkeypatch, capsys, "size=small", *SMALL, "puzzles=3", "least=500")[1:]
    assert len(lines) == 3 and json.loads(lines[2])["classes"] is None
    assert "check" not in json.loads(lines[2])
    with pytest.raises(SystemExit, match="no argument `order`"):
        run(count, monkeypatch, capsys, "size=small", "order=2")
    for seeds in ("seeds=0,1000", "seeds=-1"):
        with pytest.raises(SystemExit, match="A seed is from 0 to 999"):
            run(count, monkeypatch, capsys, "size=small", seeds, *SMALL)
    # For 81 cells, the puzzles of a check are puzzles of the second half of the file.
    clues = made_up_file(monkeypatch, 400)
    check = count.check_puzzles(3, 50, 1)
    assert np.array_equal(check, answers.puzzles_of(3, 50, 1, fresh=True)[0])
    assert np.array_equal(check, clues[answers.dataset_lines(50, 1, 200, 400)])


def test_the_script_of_the_count_at_81_cells(scripts, monkeypatch, capsys):
    count = scripts["count"]
    clues = made_up_file(monkeypatch, 400)
    grids = np.asarray(data.load_train("the file").solutions).reshape(400, -1)
    real = {"causes": answers.causes, "count": patterns.counted_classes}
    real["searches"] = patterns.searches
    seen = {"checks": []}

    def causes(mine, order):
        seen["causes"] = np.asarray(mine)
        return real["causes"](mine, order)

    def counted(quiz, mine, found, order, seed, workers=1, **numbers):
        seen["count"] = (np.asarray(quiz), np.asarray(mine), seed)
        return real["count"](quiz, mine, found, order, seed, workers, **numbers)

    def searched(puzzles, *rest):
        seen["checks"].append(np.asarray(puzzles))
        return real["searches"](puzzles, *rest)

    monkeypatch.setattr(answers, "causes", causes)
    monkeypatch.setattr(patterns, "counted_classes", counted)
    monkeypatch.setattr(patterns, "searches", searched)
    few = ("lesson=100", "check=20", "puzzles=20", "states=30", "tried=1", "least=5")
    head, *lines = run(count, monkeypatch, capsys, "size=full", "seeds=1", "turns=1", *few)
    assert head.startswith("full size, ") and head.endswith(", lesson 100, check 20")
    lines = [json.loads(line) for line in lines]
    assert [line["rule"] for line in lines] == ["present", "hand", "turn"]
    # The count and its causes read puzzles and answers of the first half of the file.
    first = answers.dataset_lines(100, 1, 0, 200)
    assert first.max() < 200 and seen["count"][2] == 1
    assert np.array_equal(seen["count"][0], clues[first])
    assert np.array_equal(seen["count"][1], grids[first])
    assert np.array_equal(seen["causes"], grids[first])
    assert all(line["causes"] == 324 and line["known"] for line in lines)
    # Each search of the check has the puzzles of the check: of the second half.
    second = answers.dataset_lines(20, 1, 200, 400)
    assert second.min() >= 200 and len(seen["checks"]) == 3
    assert all(np.array_equal(one, clues[second]) for one in seen["checks"])
    # The puzzles of the file need guesses: the count makes no puzzles with few clues.
    turn = lines[2]
    assert turn["few_clues"] is False and turn["kept"] >= 5 and "guesses_before" not in turn
    assert turn["classes"] is not None and turn["check"]["puzzles"] == 20
    # The two rules that are given need the cap 3 or more.
    with pytest.raises(SystemExit, match="The cap is 3 or more"):
        run(count, monkeypatch, capsys, "size=small", "cap=2")


def test_the_puzzles_of_the_searches_leave_out_those_of_the_checks(scripts, monkeypatch):
    searches = scripts["searches"]
    # A made-up file of 6,000 puzzles: the first four cells of the puzzle of the line n have
    # the four digits of n.
    monkeypatch.setattr(data, "TRAIN_PUZZLES", 6000)
    table = np.zeros((6000, 9, 9), dtype=np.int64)
    table[:, 0, :4] = np.arange(6000)[:, None] // 10 ** np.arange(4) % 10
    file = types.SimpleNamespace(clues=table, solutions=table)
    monkeypatch.setattr(data, "load_train", lambda name: file)

    def lines_of(puzzles):
        return (puzzles[:, :4] * 10 ** np.arange(4)).sum(axis=1)

    whole, none = searches.unread_puzzles(1000, 0, (), 300)
    lines = lines_of(whole)
    assert none == 0 and whole.shape == (1000, 81) and not whole[:, 4:].any()
    # Each puzzle is of the second half of the file, and no puzzle comes two times.
    assert lines.min() >= 3000 and (np.diff(lines) > 0).all()
    # The puzzles of the checks of `count.py` with 300 puzzles and the seeds 0 and 2.
    checks = [lines_of(answers.puzzles_of(3, 300, seed, fresh=True)[0]) for seed in (0, 2)]
    used = np.concatenate(checks)
    assert used.min() >= 3000 and 100 < np.isin(lines, used).sum() < 300
    some, out = searches.unread_puzzles(1000, 0, (0, 2), 300)
    assert out == np.isin(lines, used).sum() and some.shape == (1000 - out, 81)
    assert np.array_equal(lines_of(some), lines[~np.isin(lines, used)])
    # A check with other numbers of puzzles has other puzzles.
    assert searches.unread_puzzles(1000, 0, (0, 2), 200)[1] != out
    # The puzzles of a count are of the first half: the searches have none of them.
    first = lines_of(answers.puzzles_of(3, 300, 0)[0])
    assert first.max() < 3000 and not np.isin(lines, first).any()
    # Another seed of the run has other puzzles.
    assert not np.array_equal(searches.unread_puzzles(1000, 1, (), 300)[0], whole)
    # A run whose puzzles are all puzzles of a check has no puzzle left.
    empty, out = searches.unread_puzzles(300, 0, (1000,), 300)
    assert empty.shape == (0, 81) and out == 300


def test_the_script_of_the_searches(scripts, monkeypatch, capsys, tmp_path):
    searches = scripts["searches"]
    clues = made_up_file(monkeypatch, 400)
    monkeypatch.setattr(searches, "LOGS", tmp_path)
    # A made-up log of a count with the cap 3: two seeds, and a turn that says nothing.
    rules = {
        (0, 0): [["2:223", "3:233"], ["2:222"]],
        (0, 1): [["3:333"], ["2:333", "2:233"]],
        (5, 0): [["3:222", "3:223"]],
    }
    head = "full size, made up, lesson 150, check 40"
    lines = ["$ a command", head, json.dumps({"rule": "present", "seed": 0})]
    for (seed, turn), classes in rules.items():
        fact = {"rule": "turn", "seed": seed, "turn": turn, "cap": 3, "classes": classes}
        lines.append(json.dumps(fact))
    lines.append(json.dumps({"rule": "turn", "seed": 5, "turn": 1, "cap": 3, "classes": None}))
    lines_of_log = lines[2:]
    (tmp_path / "made_up.log").write_text("\n".join(lines) + "\n")
    assert [(one["seed"], one["turn"]) for one in searches.turns_of("made_up")] == list(rules)
    # The log says the numbers of the puzzles of a seed and of its check, and its seeds: the
    # script leaves out the puzzles of the checks of these seeds.
    assert searches.split_of(tmp_path / "made_up.log") == (150, 40, [0, 5])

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
    # The puzzles of a seed are the 150 puzzles of its count, of the first half of the file.
    assert asked == [((3, 150, 0), {}), ((3, 150, 5), {})]
    for (grids, _), seed in zip(given, (0, 5), strict=True):
        assert np.array_equal(grids, answers.dataset_puzzles(150, seed, 0, 200)[1])
    # The searches of a seed have the causes of the answers of this seed.
    mine = {0: given[0][1][0], 5: given[1][1][0]}
    assert mine[0] is not mine[5]
    assert [found is mine[0] for found in used] == [True, True, True, True, False]
    assert used[4] is mine[5]
    puzzles, out = searches.unread_puzzles(60, 0, (0, 5), 40)
    assert head == f"log made_up, {60 - out} puzzles, {out} left out, seed 0" and out > 0
    lines = [json.loads(line) for line in lines]
    assert [line["rule"] for line in lines] == ["present", "hand", "turn", "turn", "turn"]
    # The causes of a seed are those of the answers of its puzzles of the count.
    found = {}
    for seed in (0, 5):
        grids = answers.puzzles_of(3, 150, seed)[1]
        assert np.array_equal(grids, answers.dataset_puzzles(150, seed, 0, 200)[1])
        found[seed], _ = answers.causes(grids, 3)
        assert sorted(found[seed]) == answers.known_causes(3)

    def searched(classes, seed):
        return patterns.searches(puzzles, found[seed], 3, classes, 3, 5000)

    form = patterns.Form(found[0], 9, 3)
    assert lines[0]["check"] == searched(patterns.present_classes(form), 0)
    assert lines[1]["check"] == searched(patterns.hand_classes(form), 0)
    for line, ((seed, turn), classes) in zip(lines[2:], rules.items(), strict=True):
        assert (line["seed"], line["turn"], line["cap"]) == (seed, turn, 3)
        assert line["classes"] == len(classes) and line["check"] == searched(classes, seed)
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
    # A log of a count for 16 cells is refused: its seeds have no puzzles of the file.
    small = "\n".join(["$ a command", "small size, made up, lesson 150, check 40", *lines_of_log])
    (tmp_path / "little.log").write_text(small + "\n")
    with pytest.raises(SystemExit, match="`little` is not of a count for 81 cells"):
        run(searches, monkeypatch, capsys, "log=little", "puzzles=60")
    # More seeds to leave out, one of them with a check of another number of puzzles: the
    # puzzles of a seed depend on their number.
    assert searches.skips_of("") == [] and searches.skips_of("7,8:25") == [7, (8, 25)]
    with pytest.raises(SystemExit, match="seeds like 7 or 7:1000"):
        searches.skips_of("7:25:3")
    wide = run(searches, monkeypatch, capsys, *few, "skip=7,8:150")[0]
    _, more = searches.unread_puzzles(60, 0, [0, 5, 7, (8, 150)], 40)
    assert wide == f"log made_up, {60 - more} puzzles, {more} left out, seed 0" and more > out
    assert searches.unread_puzzles(60, 0, [0, 5, 7, 8], 40)[1] < more
    # More seeds whose puzzles of a check are left out.
    head = run(searches, monkeypatch, capsys, *few, "skip=7", "turns=last")[0]
    more = searches.unread_puzzles(60, 0, (0, 5, 7), 40)[1]
    assert head == f"log made_up, {60 - more} puzzles, {more} left out, seed 0" and more > out
    with pytest.raises(SystemExit, match="No puzzle is left"):
        run(searches, monkeypatch, capsys, "log=made_up", "puzzles=40", "skip=1000")
    (tmp_path / "empty.log").write_text("$ a command\nfull size, made up, lesson 9, check 9\n")
    with pytest.raises(SystemExit, match="The log `empty` has no turn with classes"):
        run(searches, monkeypatch, capsys, "log=empty")
    # A log whose first line does not say the numbers of its puzzles.
    old = (tmp_path / "made_up.log").read_text().replace(", lesson 150, check 40", "")
    (tmp_path / "old.log").write_text(old)
    with pytest.raises(SystemExit, match="The log `old` does not say the numbers"):
        run(searches, monkeypatch, capsys, "log=old")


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

    def more(values, old):
        shares = sorted(100 * (one / old - 1) for one in values)
        return f"{shares[0]:.1f}% to {shares[-1]:.1f}%"

    def fewer(values, old):
        shares = sorted(100 * (1 - one / old) for one in values)
        return f"{shares[0]:.1f}% to {shares[-1]:.1f}%"

    # The counts at 81 cells: the numbers of the count, and the puzzles of the checks.
    seeds, heads = range(3), {}
    for cap in (4, 3, 6):
        name = "count_full" if cap == 4 else f"count_full_cap{cap}"
        _, head, lines = logs[name]
        assert head == f"full size, {patterns.NUMBERS | {'cap': cap}}, lesson 2000, check 2000"
        assert [(line["seed"], line["rule"], line.get("turn")) for line in lines] == [
            (seed, *rule)
            for seed in seeds
            for rule in (("present", None), ("hand", None), *(("turn", turn) for turn in range(4)))
        ]
        for line in lines:
            assert line["causes"] == 324 and line["known"]
            assert line["check"]["solved"] == line["check"]["puzzles"] == 2000
            assert line["check"]["capped"] == 0
            if line["rule"] == "turn":
                assert (line["cap"], line["few_clues"], line["states"]) == (cap, False, 8000)
                assert line["capped"] == line["capped_puzzles"] == 0 and line["puzzles"] == 1000
        heads[cap] = [line for line in lines if line["rule"] == "turn"]
    _, _, count = logs["count_full"]
    by = {(line["seed"], line["rule"], line.get("turn")): line for line in count}
    for seed in seeds:
        base = by[seed, "hand", None]["check"]["backs"]
        old = by[seed, "present", None]["check"]["backs"]
        assert f"| {seed} | present model | 2 | {old:,} | {against(old, base)} |" in rows
        assert f"| {seed} | four classes | 4 | {base:,} | |" in rows
        for turn in range(4):
            line = by[seed, "turn", turn]
            backs, size = line["check"]["backs"], len(line["classes"])
            assert f"| {seed} | turn {turn} | {size} | {backs:,} | {against(backs, base)} |" in rows
            # Each of the 30 patterns of the cap 4 is in a class.
            assert sorted(sum(line["classes"], [])) == sorted(line["patterns"])
            assert len(line["patterns"]) == 30
    first = [line["kept"] for line in heads[4] if line["turn"] == 0]
    later = [line["kept"] for line in heads[4] if line["turn"] > 0]
    words = f"The first turn keeps {min(first):,} to {max(first):,} states of its 1,000 searches,"
    assert words in flat and max(later) < min(first) / 4
    assert f"A later turn keeps {min(later):,} to {max(later):,}: the searches" in flat
    searches = sum(line["first_guesses"] for line in heads[4])
    assert f"The 12 turns ran {searches:,} searches of a first guess." in flat
    sizes = [len(line["patterns"]) for line in heads[6]]
    assert f"With the cap 6 a turn has {min(sizes)} to {max(sizes)} patterns." in flat
    assert all(len(line["patterns"]) == 8 for line in heads[3])

    # The puzzles that no count read. Other experiments read some of them: one log has a
    # run of each puzzle of the file.
    assert "which no count and no check of this experiment read" in flat
    assert "that no count and no check of this part read" in main
    assert "`experiments/guess_causes/logs/model_all.log` has a run of each puzzle" in flat
    everything = REPO_DIR / "experiments" / "guess_causes" / "logs" / "model_all.log"
    assert f"{data.TRAIN_PUZZLES} puzzles: the whole file" in everything.read_text()
    assert "a puzzle can be in both: one with no clue is such a puzzle." in flat
    _, head, unread = logs["searches_full"]
    puzzles = unread[0]["check"]["puzzles"]
    assert head == f"log count_full, {puzzles} puzzles, {20000 - puzzles} left out, seed 0"
    assert [line["rule"] for line in unread[:2]] == ["present", "hand"]
    present, hand = (line["check"]["backs"] for line in unread[:2])
    free = {(line["seed"], line["turn"]): line for line in unread[2:]}
    assert sorted(free) == [(seed, turn) for seed in seeds for turn in range(4)]
    for (seed, turn), line in free.items():
        assert (line["cap"], line["classes"]) == (4, len(by[seed, "turn", turn]["classes"]))
    last = {4: [free[seed, 3]["check"]["backs"] for seed in seeds]}
    for cap in (3, 6):
        _, head, lines = logs[f"searches_full_cap{cap}"]
        text = f"log count_full_cap{cap}, {puzzles} puzzles, {20000 - puzzles} left out, seed 0"
        assert head == text and [line["check"]["backs"] for line in lines[:2]] == [present, hand]
        assert [(line["seed"], line["turn"], line["cap"]) for line in lines[2:]] == [
            (seed, 3, cap) for seed in seeds
        ]
        for line, turn in zip(lines[2:], heads[cap][3::4], strict=True):
            assert line["classes"] == len(turn["classes"]) and turn["turn"] == 3
        last[cap] = [line["check"]["backs"] for line in lines[2:]]
        unread = unread + lines[2:]
    for line in unread:
        assert line["check"]["solved"] == line["check"]["puzzles"] == puzzles
        assert line["check"]["capped"] == 0

    def cells(values):
        return " | ".join(f"{one:,} ({against(one, hand)})" for one in values)

    for turn in range(4):
        values = [free[seed, turn]["check"]["backs"] for seed in seeds]
        assert f"| Cap 4, turn {turn} | {cells(values)} |" in rows
    assert f"| Cap 3, turn 3 | {cells(last[3])} |" in rows
    assert f"| Cap 6, turn 3 | {cells(last[6])} |" in rows
    words = f"`searches.py` searches {puzzles:,} other puzzles of the second half of the file"
    assert words in flat and f"less the {20000 - puzzles} that are also puzzles of a check" in flat
    words = f"The rule of the present model takes back {present:,} guesses, and the four classes"
    assert f"{words} {hand:,}." in flat
    # The short result, and the same numbers in the main text.
    words = f"the classes of the last turn take back {last[4][0]:,}, {last[4][1]:,} and"
    assert f"{words} {last[4][2]:,} guesses: three counts, each with other puzzles." in flat
    words = f"So the counted classes take back {more(last[4], hand)} more guesses than the four"
    words += f" classes, and {fewer(last[4], present)} fewer than the rule of the present model."
    assert f"{words} They do not beat the four classes." in flat and min(last[4]) > hand
    words = f"the classes of three counts take back {more(last[4], hand)} more guesses than the"
    words += f" four classes, and {fewer(last[4], present)} fewer than the rule of the model above."
    assert words in main and f"On {puzzles:,} puzzles of the second half of `train.csv`" in main
    start = [free[seed, 0]["check"]["backs"] for seed in seeds]
    words = f"take back {more(start, hand)} more guesses than the four classes: in each of the"
    words += " three counts, the later turns give better classes."
    assert words in flat and min(start) > 1.2 * max(last[4])
    # In each count, one more turn takes most of the difference to the four classes away.
    for seed in seeds:
        backs = [free[seed, turn]["check"]["backs"] for turn in range(4)]
        assert max(backs[1:]) - hand < 0.3 * (backs[0] - hand)
    assert f"take back {more(start, hand)} more than the four classes." in main
    behind = sorted(one for one in last[6] if one > hand)
    words = f"two of the three counts take back {more(behind, hand)} more guesses than the four"
    words += f" classes, and one takes back {100 * (1 - min(last[6]) / hand):.1f}% fewer."
    assert words in flat and len(behind) == 2
    words = f"Two of its three counts take back {more(behind, hand)} more guesses than the four"
    words += f" classes, and one takes back {100 * (1 - min(last[6]) / hand):.1f}% fewer."
    assert words in flat
    words = f"and the classes take back {more(last[3], hand)} more guesses than the four classes."
    assert words in flat and min(last[3]) > max(last[4])
    spread = 100 * (max(last[6]) / min(last[6]) - 1)
    assert f"the classes of one seed take back {spread:.0f}% more guesses than those" in flat
    assert f"Each of the three counts is behind them, by {more(last[4], hand)}." in flat

    # 16 cells: puzzles with few clues, and the guesses.
    _, head, small = logs["count_small"]
    assert head == f"small size, {patterns.NUMBERS}, lesson 2000, check 2000"
    tiny = {(line["seed"], line["rule"], line.get("turn")): line for line in small}
    gains, each = [], []
    for seed in seeds:
        row = [tiny[seed, "present", None], tiny[seed, "hand", None]]
        row += [tiny[seed, "turn", turn] for turn in range(4)]
        for line in row:
            assert line["causes"] == 64 and line["known"]
            assert line["check"]["solved"] == 2000 and line["check"]["capped"] == 0
            assert line["rule"] != "turn" or line["few_clues"]
            # Few guesses are taken back: a puzzle with few clues has many answers.
            assert line["check"]["backs"] < 0.05 * line["check"]["guesses"]
        guesses = [line["check"]["guesses"] for line in row]
        assert f"| {seed} | " + " | ".join(f"{one:,}" for one in guesses) + " |" in rows
        gains.append(1 - guesses[-1] / guesses[1])
        each += [1 - one / guesses[1] for one in guesses[2:]]
        classes = row[-1]["classes"]
        assert "4:444" in classes[0] + classes[1]
    words = f"the counted classes need {100 * min(gains):.1f}% to {100 * max(gains):.1f}% fewer"
    assert f"{words} guesses than the four classes." in flat
    words = f"The counted classes need {100 * min(each):.1f}% to {100 * max(each):.1f}% fewer"
    assert f"{words} guesses than the four classes, from the first turn on." in flat

    # The classes of the last turn of the seed 0, and what the counts agree on.
    line = by[0, "turn", 3]
    assert f"The {len(line['classes'])} classes of the last turn of the seed 0 at 81 cells" in flat
    for number, group in enumerate(line["classes"]):
        assert f"| {number} | " + ", ".join(f"`{name}`" for name in group) + " |" in rows
    assert line["classes"][0] == ["2:234", "2:244"] and "2:233" in line["classes"][1]
    for seed in seeds:
        assert {"2:234", "2:244"} <= set(by[seed, "turn", 3]["classes"][0])
    assert "One test reads the logs in `experiments/guess_causes/logs/`, and one those in" in main
