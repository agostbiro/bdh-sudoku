"""These tests cover the scores and the report of the study. They use made-up puzzles and a small
model on the central processing unit (CPU).

If the test of the score code does not give the planned counts, the score command stops before the
scores of the study. If it gives them, the command does all scores of the study in the planned
order. After a stop, a new command continues in the same folders. If the next score can take the
total above the limit, the command stops. A score of training puzzles uses the rows of the draw of
its run. The report gives the counts of the results, the differences of the solved shares in the
planned direction and the statements of the plan.
"""

import argparse
import json
import signal
from pathlib import Path

import numpy as np
import pytest
import torch
from made_up import made_up_puzzles

from bdh_sudoku import (
    analysis,
    checkpoint,
    evaluate,
    model,
    run_training,
    small_data,
    small_data_scores,
    train,
)
from bdh_sudoku.records import write_json

PUZZLES, GRIDS = made_up_puzzles(24, seed=110)
TEST_PUZZLES = made_up_puzzles(6, seed=111)[0]
ROWS = np.random.default_rng(112).permutation(len(PUZZLES.clues)).astype(np.int32)
ARRAYS = {
    "grids": GRIDS.astype(np.int32),
    "training": np.sort(ROWS[:24]),
    "selection": ROWS[24:34],
    "selection_random": np.arange(10) % 3 != 0,
    "confirmation": np.sort(ROWS[34:]),
    "confirmation_random": np.arange(len(ROWS) - 34) % 2 == 0,
}
ARGS = argparse.Namespace(train=None, split=None, test=None, runs=None)
VERSIONS = {"commit": "c", "clean_tree": True, "gpu": "g", "driver": "d", "pytorch": "p"}
FINAL = "named/update_00000002.pt"
SMALL = {"p_max": 3, "r_steps": 2, "k_group": 1, "groups": 2, "group_size": 3}
SMALL |= {"updates": 2, "decay_start": 1, "warmup": 1, "progress_puzzles": 5}


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch):
    """Use new runs folders, made-up data and small numbers. Restore the changed values."""
    pytest.importorskip("safetensors")  # The frozen model has exported weights.
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    main = tmp_path / "runs"
    for owner, name, value in (
        (small_data, "MAIN_RUNS", main),
        (small_data, "RUNS", main / "small_data"),
        (run_training, "RUNS", main / "small_data"),
        (run_training, "LIMIT_HOURS", run_training.LIMIT_HOURS),
        (run_training, "TRAINER", run_training.TRAINER),
        (train, "DEVICE", torch.device("cpu")),
        (model, "NEURONS", 64),
        (evaluate, "training_rows", evaluate.training_rows),
        (evaluate.split, "load_split", lambda *_: (ARRAYS, None, None)),
        (evaluate.data, "load_train", lambda _: PUZZLES),
        (evaluate.data, "load_test", lambda _: (TEST_PUZZLES, "test checksum")),
        (evaluate, "versions", lambda: dict(VERSIONS)),
        (evaluate, "BATCH_SIZE", 4),
        (evaluate, "FIRST_PUZZLES", 5),
        (evaluate, "saved_passes", lambda layers: [2, 4, 8]),
        (small_data_scores, "FINAL", FINAL),
        (small_data_scores, "SEARCH_2", f"search_2/{FINAL}"),
        (small_data_scores, "SEARCH_2_SCORE", "selection_search_2_2_run1"),
        (small_data_scores, "LIMITS", {"confirmation": 8, "training": 8, "test": 4}),
        (small_data_scores, "REPORT_PASSES", (2, 4, 8)),
        (small_data_scores, "TEST_REPORT_PASSES", (2, 4)),
    ):
        monkeypatch.setattr(owner, name, value)
    make_runs(main)
    yield main
    for number, handler in handlers.items():
        signal.signal(number, handler)


def save_model(folder, seed):
    """Save the last checkpoint of a complete run with two updates."""
    torch.manual_seed(seed)
    settings = train.make_settings(2, **SMALL)
    trainer = train.Trainer(settings, PUZZLES, ARRAYS, train.DEVICE)
    for _ in range(2):
        trainer.update()
    return checkpoint.save(folder, trainer.state(), named=True), trainer


def make_runs(main):
    """Make the runs of the study, `search_2`, the frozen model and the official test result."""
    from bdh_sudoku import weights

    study = main / "small_data"
    for number, name in enumerate(small_data_scores.RUN_NAMES):
        save_model(study / name, number)
        draw = ARRAYS["training"][number : number + 6].tolist()
        write_json(study / name / "draw.json", {"rows": draw})
        (study / name / "progress.jsonl").write_text('{"update": 2, "solved": 1}\n')
    path, trainer = save_model(main / "search_2", 7)
    (main / "search_2" / "progress.jsonl").write_text('{"update": 2, "solved": 2}\n')
    model_sha256 = checkpoint.file_sha256(path)
    job = {"model": f"search_2/{FINAL}", "model_sha256": model_sha256}
    (main / "scores" / "selection_search_2_2_run1").mkdir(parents=True)
    write_json(main / "scores" / "selection_search_2_2_run1" / "job.json", job)
    (main / "frozen").mkdir()
    weights.export(trainer.ema, main / "frozen" / "official.safetensors")
    record = {
        "weights_sha256": checkpoint.file_sha256(main / "frozen" / "official.safetensors"),
        "checkpoint_sha256": model_sha256,
    }
    write_json(main / "frozen" / "frozen.json", record)
    # The official scores of the main project, with the score code.
    small_data_scores.link_main_models()
    for kind, name in small_data_scores.OFFICIAL_SCORES.items():
        folder = main / "scores" / name
        folder.mkdir()
        test_sha256 = "test checksum" if kind == "test" else None
        job = small_data_scores.make_job(kind, evaluate.FROZEN_WEIGHTS, 8, test_sha256)
        write_json(folder / "job.json", job)
        evaluate.work(folder, ARGS)


@pytest.fixture
def score_command(runs, monkeypatch):
    """Do the score command in this process. Return the function that gives its exit code."""
    clues, launched = {}, []
    real = evaluate.score_batches

    def score_batches(folder, model, puzzle_clues, passes, should_stop):
        clues[folder.name] = puzzle_clues.numpy()
        return real(folder, model, puzzle_clues, passes, should_stop)

    def run_job(name, argv, report, lock, stops, start_update=0, log=None, death_signal="TERM"):
        worker = len(small_data_scores.WORKER)
        assert argv[:worker] == small_data_scores.WORKER and death_signal == "KILL"
        folder = Path(argv[worker])
        assert log == folder / "speed.jsonl" and name == folder.name
        launched.append(name)
        if name == command.stop_at:
            return -signal.SIGTERM, "The script got the signal SIGTERM.", False
        try:
            small_data_scores.worker(folder, ARGS)
        except SystemExit as error:
            return error.code, None, False
        return 0, None, False

    monkeypatch.setattr(evaluate, "score_batches", score_batches)
    monkeypatch.setattr(run_training, "run_job", run_job)

    def command():
        with pytest.raises(SystemExit) as error:
            small_data_scores.score_main(ARGS, argparse.ArgumentParser())
        return error.value.code

    command.clues, command.launched, command.stop_at = clues, launched, None
    return command


def study_folder(runs):
    return runs / "small_data"


def status(runs):
    return json.loads((study_folder(runs) / "monitor" / "status.json").read_text())


def score_names(runs):
    return sorted(path.parent.name for path in study_folder(runs).glob("scores/*/result.json"))


def official_counts(runs):
    """Return the counts of the official score of the main project, which the fixture made."""
    path = runs / "scores" / "confirmation_official_run1" / "result.json"
    result = json.loads(path.read_text())
    counts = dict(zip(result["passes"], result["groups"]["overall"]["solved"], strict=True))
    return {count: counts[count] for count in (2, 4)}


MODELS = ("run_1", "run_2", "run_3", "search_2")
STUDY_ORDER = (
    [f"confirmation_{name}_2_run1" for name in MODELS]
    + [f"training_{name}_2_run1" for name in MODELS[:3]]
    + [f"test_{name}_2_run1" for name in MODELS]
)
STUDY_SCORES = sorted(STUDY_ORDER)


# ---- The scores ----


def test_wrong_result_of_the_code_test_stops_the_command(runs, score_command, monkeypatch):
    monkeypatch.setattr(small_data_scores, "CODE_TEST", {2: -1, 4: -1})
    assert score_command() == run_training.FAILED
    assert score_names(runs) == ["confirmation_official_run1"]
    assert "The test of the score code gave" in status(runs)["message"]
    assert status(runs)["state"] == "failed"


def test_code_test_and_then_all_scores_of_the_study(runs, score_command, monkeypatch):
    planned = official_counts(runs)
    for count in planned:  # One wrong count stops the command.
        monkeypatch.setattr(small_data_scores, "CODE_TEST", planned | {count: planned[count] + 1})
        assert score_command() == run_training.FAILED
        assert score_names(runs) == ["confirmation_official_run1"]
    monkeypatch.setattr(small_data_scores, "CODE_TEST", planned)
    assert score_command() == 0
    assert score_names(runs) == sorted(["confirmation_official_run1", *STUDY_SCORES])
    assert score_command.launched == ["confirmation_official_run1", *STUDY_ORDER]
    assert status(runs)["state"] == "complete"
    # A new command does not do a complete score again.
    assert score_command() == 0
    assert score_command.launched == ["confirmation_official_run1", *STUDY_ORDER]


def test_new_command_continues_in_the_folders_of_the_stopped_command(
    runs, score_command, monkeypatch
):
    monkeypatch.setattr(small_data_scores, "code_test_problem", lambda folder: None)
    score_command.stop_at = "confirmation_run_3_2_run1"
    assert score_command() == run_training.STOPPED
    assert score_names(runs) == ["confirmation_official_run1", *STUDY_ORDER[:2]]
    score_command.stop_at = None
    assert score_command() == 0
    assert score_command.launched[-len(STUDY_ORDER[2:]) :] == STUDY_ORDER[2:]
    folders = sorted(path.name for path in study_folder(runs).glob("scores/*/"))
    assert folders == score_names(runs) == sorted(["confirmation_official_run1", *STUDY_SCORES])


def test_command_stops_if_the_next_score_can_take_the_total_above_the_limit(
    runs, score_command, monkeypatch
):
    monkeypatch.setattr(small_data_scores, "code_test_problem", lambda folder: None)
    study_folder(runs).mkdir(exist_ok=True)
    (study_folder(runs) / "total_hours.json").write_text(json.dumps({"hours": 70.0}))
    assert score_command() == run_training.STOPPED
    assert score_command.launched == ["confirmation_official_run1", *STUDY_ORDER[:7]]
    assert "The next score can use 2.2 hours." in status(runs)["message"]


def test_code_test_uses_its_own_estimate(runs, score_command, monkeypatch):
    study_folder(runs).mkdir(exist_ok=True)
    (study_folder(runs) / "total_hours.json").write_text(json.dumps({"hours": 71.0}))
    monkeypatch.setattr(small_data_scores, "CODE_TEST", official_counts(runs))
    assert score_command() == run_training.STOPPED
    assert score_command.launched == ["confirmation_official_run1"]
    assert "The next score can use 1.35 hours." in status(runs)["message"]


def test_jobs_have_the_planned_models_sets_and_passes(runs):
    small_data.use_study_folder()
    jobs = small_data_scores.study_jobs()
    finals = [f"{name}/{FINAL}" for name in small_data_scores.RUN_NAMES]
    models = [*finals, f"search_2/{FINAL}"]
    planned = [("confirmation", model, [2, 4, 8]) for model in models]
    planned += [("training", model, [2, 4, 8]) for model in finals]
    planned += [("test", model, [2, 4]) for model in models]
    assert [(job["kind"], job["model"], job["passes"]) for job in jobs] == planned
    for job in jobs:
        assert job["study_code_sha256"] == small_data_scores.study_code_sha256()
        assert job["test_sha256"] == ("test checksum" if job["kind"] == "test" else None)
        assert (job["approved"] is None) == (job["kind"] != "test")
    draws = [job["draw"] for job in jobs if job["kind"] == "training"]
    assert draws == [ARRAYS["training"][n : n + 6].tolist() for n in range(3)]


def test_real_limits_give_the_planned_passes(monkeypatch):
    monkeypatch.undo()
    passes = evaluate.saved_passes(2)
    limits = small_data_scores.LIMITS
    test_passes = [count for count in passes if count <= limits["test"]]
    assert len(test_passes) == 10 and {358, 672} <= set(test_passes) and test_passes[-1] == 672
    assert [count for count in passes if count <= limits["confirmation"]] == passes
    assert len(passes) == 37 and passes[-1] == 4_096 == limits["training"]
    assert small_data_scores.CODE_TEST == {358: 38_057, 672: 38_541}
    assert small_data_scores.REPORT_PASSES == (358, 672, 4_096)


def test_training_score_uses_the_puzzles_of_the_draw(runs, score_command, monkeypatch):
    monkeypatch.setattr(small_data_scores, "code_test_problem", lambda folder: None)
    assert score_command() == 0
    for number, name in enumerate(small_data_scores.RUN_NAMES):
        rows = ARRAYS["training"][number : number + 6]
        clues = score_command.clues[f"training_{name}_2_run1"]
        np.testing.assert_array_equal(clues, PUZZLES.clues[rows])
    clues = score_command.clues["confirmation_run_1_2_run1"]
    np.testing.assert_array_equal(clues, PUZZLES.clues[ARRAYS["confirmation"]])


def test_changed_study_code_stops_the_score(runs, score_command, monkeypatch):
    real = small_data_scores.study_code_sha256
    calls = []

    def changed():
        calls.append(True)
        return real() if len(calls) == 1 else "changed"

    monkeypatch.setattr(small_data_scores, "study_code_sha256", changed)
    with pytest.raises(RuntimeError, match="The study code is different from the job"):
        score_command()


def test_search_2_must_be_the_model_of_its_selection_score(runs, score_command):
    path = runs / "scores" / "selection_search_2_2_run1" / "job.json"
    write_json(path, json.loads(path.read_text()) | {"model_sha256": "other"})
    with pytest.raises(ValueError, match="is not the model of"):
        score_command()


def test_incomplete_run_is_an_error(runs):
    small_data.use_study_folder()
    settings = train.make_settings(2, **(SMALL | {"updates": 3, "decay_start": 2}))
    trainer = train.Trainer(settings, PUZZLES, ARRAYS, train.DEVICE)
    trainer.update()
    trainer.update()
    checkpoint.save(study_folder(runs) / "run_1", trainer.state(), named=True)
    with pytest.raises(ValueError, match="is not the last checkpoint of a complete run"):
        small_data_scores.study_jobs()


# ---- The report ----


FULL = "than BDH trained on the full data on both draws"
LARGE = "by 3 points or more."
SMALL_ON_ONE = "by less than 3 points on at least one draw."


@pytest.mark.parametrize(
    ("differences", "expected"),
    [
        ([-3.0, -5.2], f"scored lower {FULL}, {LARGE}"),
        ([4.1, 3.5], f"scored higher {FULL}, {LARGE}"),
        ([-3.5, -2.9], f"scored lower {FULL}, {SMALL_ON_ONE}"),
        ([-3.5, 0.5], "The two draws do not agree."),
    ],
)
def test_statements_follow_the_plan(differences, expected):
    text = small_data_scores.statement(differences, small_data_scores.STATEMENT_1)
    assert text.endswith(expected)
    second = small_data_scores.statement(
        differences, small_data_scores.STATEMENT_2, small_data_scores.NO_AGREEMENT_2
    )
    start = "With these settings and a new symmetry for each use of a puzzle (TRM had 1,001 fixed"
    assert second.startswith(start)
    if expected == small_data_scores.NO_AGREEMENT:
        mixed = "lower than TRM-1k (87.4%) on one draw and higher on the other draw. "
        assert second.endswith(mixed + expected)
    else:
        direction, size = expected.split(" than ")[0], expected.split(", ")[-1]
        assert second.endswith(f"{direction} than TRM-1k (87.4%) on both draws, {size}")


def test_report_gives_the_counts_and_the_differences(runs, score_command, monkeypatch):
    monkeypatch.setattr(small_data_scores, "code_test_problem", lambda folder: None)
    assert score_command() == 0
    report = small_data_scores.make_report(ARGS)
    scores = study_folder(runs) / "scores"

    def counts(folder, group="overall"):
        result = json.loads((folder / "result.json").read_text())
        return result["groups"][group]

    table = report["comparison_1"]["confirmation"]
    for name in ("run_1", "run_2", "run_3", "search_2"):
        folder = scores / f"confirmation_{name}_2_run1"
        for group in ("overall", "hardest_lists"):
            assert table[name][group]["solved"] == counts(folder, group)["solved"]
    official = counts(runs / "scores" / "confirmation_official_run1")
    assert table["official"]["overall"]["solved"] == official["solved"]

    with np.load(scores / "confirmation_run_1_2_run1" / "solved.npz") as saved:
        np.testing.assert_array_equal(saved["rows"], ARRAYS["confirmation"])
        run_1 = saved["correct"][-1]
    with np.load(scores / "confirmation_search_2_2_run1" / "solved.npz") as saved:
        search_2 = saved["correct"][-1]
    random = ARRAYS["confirmation_random"]
    expected = 100 * (run_1[random].mean() - search_2[random].mean())
    found = report["comparison_1"]["differences_at_4096"]["run_1"]["difference"]
    assert found == pytest.approx(expected)
    assert not (runs / "scores" / "confirmation_official_run1" / "solved.npz").exists()

    test = report["comparison_2"]["test"]
    for name in ("run_1", "run_2", "run_3", "search_2"):
        assert test[name]["solved"] == counts(scores / f"test_{name}_2_run1")["solved"][:2]
        assert test[name]["puzzles"] == len(TEST_PUZZLES.clues)
    found = report["comparison_2"]["differences_at_358"]["run_2"]
    assert found == pytest.approx(test["run_2"]["percent"][0] - 87.4)
    training = report["training_puzzles"]["run_3"]
    assert training["scores"]["puzzles"] == 6
    assert training["gap_at_4096"]["training"]["puzzles"] == 6
    assert report["curves"]["search_2"] == [{"update": 2, "solved": 2}]
    for part in ("comparison_1", "comparison_2"):
        assert isinstance(report[part]["statement"], str)


def test_report_differences_use_the_planned_pairs_signs_and_points(
    runs, score_command, monkeypatch
):
    """Each model solves its puzzles at the point of the report. It solves the other puzzles at the
    other points. On the test set, run 1 solves all puzzles. The figure has a saved point that is
    not in the tables."""
    monkeypatch.setattr(small_data_scores, "code_test_problem", lambda folder: None)
    assert score_command() == 0
    monkeypatch.setattr(small_data_scores, "REPORT_PASSES", (2, 8))
    real = small_data_scores.load_correct

    def rule(name, count):
        index = np.arange(count)
        steps = {"run_1": 2, "run_2": 3, "run_3": 4, "official": 1}
        return index % steps[name] == 0 if name in steps else np.zeros(count, bool)

    def load_correct(folder, solutions):
        passes, correct = real(folder, solutions)
        name = next(name for name in (*MODELS, "official") if f"_{name}_" in folder.name)
        solved = rule(name, correct.shape[1])
        if folder.name.startswith("test_run_1_"):
            solved[:] = True
        correct[:] = ~solved
        correct[passes.index(2 if folder.name.startswith("test_") else 8)] = solved
        return passes, correct

    monkeypatch.setattr(small_data_scores, "load_correct", load_correct)
    report = small_data_scores.make_report(ARGS)
    random = ARRAYS["confirmation_random"]
    count = len(ARRAYS["confirmation"])
    share = {name: 100 * rule(name, count)[random].mean() for name in (*MODELS, "official")}

    run_1 = report["comparison_1"]["differences_at_4096"]["run_1"]
    assert run_1["difference"] == pytest.approx(share["run_1"]) and run_1["difference"] > 0
    assert 0 <= run_1["margin"][0] <= run_1["difference"] <= run_1["margin"][1]
    run_3 = report["run_3_minus_run_1_at_4096"]
    assert run_3["overall"]["difference"] == pytest.approx(share["run_3"] - share["run_1"])
    everything = 100 * (rule("run_3", count).mean() - rule("run_1", count).mean())
    assert run_3["all"]["difference"] == pytest.approx(everything) and everything < 0
    assert run_3["all"]["margin"][1] <= 0

    table = report["comparison_1"]["confirmation"]
    assert table["official"]["overall"]["percent"][-1] == pytest.approx(100)
    assert table["run_2"]["overall"]["percent"][-1] == pytest.approx(share["run_2"])
    figure = report["comparison_1"]["figure"]["run_2"]
    assert figure["passes"] == [2, 4, 8]
    assert figure["percent"] == pytest.approx([100 - share["run_2"]] * 2 + [share["run_2"]])

    assert table["run_2"]["overall"]["passes"] == [2, 8]

    gap = report["training_puzzles"]["run_2"]["gap_at_4096"]
    draw = ARRAYS["training"][1:7]
    grids = ARRAYS["grids"][ARRAYS["confirmation"]]
    expected, _ = analysis.share_gap(
        rule("run_2", 6), ARRAYS["grids"][draw], rule("run_2", count)[random], grids[random]
    )
    assert gap["difference"] == pytest.approx(100 * expected["difference"])
    assert gap["margin"] == pytest.approx([100 * end for end in expected["margin"]])

    tests = len(TEST_PUZZLES.clues)
    differences = report["comparison_2"]["differences_at_358"]
    assert differences["run_1"] == pytest.approx(100 - 87.4)
    assert differences["run_2"] == pytest.approx(100 * rule("run_2", tests).mean() - 87.4)
    assert report["comparison_2"]["statement"] == small_data_scores.NO_AGREEMENT_2
