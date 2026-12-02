"""Tests of the public results.

The results command reads the real files of the trainer and of the evaluator. The made-up stages
use the real split, the real evaluator and the real freeze. The rules of the winner and of the
official model give the correct model. A model needs the complete last checkpoint of its run, and
a selection score of this file. The frozen model uses the score of the freeze. The analysis code
and the selection analysis of the official model cannot change after their freeze. A score with
different score code, or a result that does not agree with its job or its answers, is an error. The
public results have no group with one puzzle. The refusal path starts with the split and ends with
the results. It has no test puzzle.
"""

import dataclasses
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch
from made_up import made_up_puzzles

from bdh_sudoku import checkpoint, evaluate, model, results, run_training, split, train
from bdh_sudoku.paths import REPO_DIR

AUTHOR = "356333061+agost-bot@users.noreply.github.com"  # The address of the commits.

SMALL = {"p_max": 3, "r_steps": 2, "k_group": 1, "groups": 2, "group_size": 3, "warmup": 1}
SMALL |= {"progress_puzzles": 5, "progress_every": 2, "progress_passes": 4, "log_every": 2}


def load(folder, stage):
    return json.loads((folder / stage / "results" / "results.json").read_text())


# ---- The rules ----


def test_winner_has_the_most_solved_puzzles_and_then_fewer_layers():
    assert results.choose_winner({1: 5, 2: 5, 4: 3}) == 1
    assert results.choose_winner({1: 5, 2: 6, 4: 6}) == 2
    assert results.choose_winner({4: 1}) == 4


def test_final_run_must_solve_at_least_as_many_puzzles():
    assert results.choose_official(10, 10) == "final"
    assert results.choose_official(10, 9) == "search"
    assert results.choose_official(10, None) == "search"


def fake_models(solved):
    """Return made-up models with these solved puzzles. Their scored puzzles are the same."""
    scored = analysis_scored()
    return {
        name: {"record": {"groups": {"overall": {"solved": [value]}}}, "scored": scored}
        for name, value in solved.items()
    }


def analysis_scored():
    from test_analysis import SCORED

    return SCORED


def test_choice_with_an_early_end_an_extra_model_and_a_freeze():
    models = fake_models({"search_1": 5, "search_2": 6, "extra_2": 9})
    assert results.choose(models, {}, None)["winner"] is None  # The search is not complete.
    end = {"search_end": {"answer": "yes"}}
    choice = results.choose(models, end, None)
    assert (choice["winner"], choice["official"], choice["official_rule"]) == (
        "search_2",
        "search_2",
        "search",
    )
    assert [(d["first"], d["second"]) for d in choice["differences"]] == [("search_1", "search_2")]
    extra = end | {"extra_training": {"answer": "yes", "official": "extra_2"}}
    choice = results.choose(models, extra, {"checkpoint": "extra_2/named/update_00010000.pt"})
    assert (choice["official"], choice["official_rule"]) == ("extra_2", "extra")
    with pytest.raises(ValueError, match="not the model of the rule"):
        results.choose(models, end, {"checkpoint": "extra_2/named/update_00010000.pt"})
    with pytest.raises(ValueError, match="no complete selection score"):
        results.choose(models, end | {"extra_training": {"answer": "yes", "official": "x"}}, None)


def test_hours_of_each_job_from_the_gpu_readings():
    def reading(run, second):
        time = f"2026-01-01T00:{second // 60:02d}:{second % 60:02d}+00:00"
        return {"time": time, "run": run}

    readings = [reading("a", s) for s in (0, 15, 30)] + [reading("b", s) for s in (40, 55)]
    readings += [reading("a", s) for s in (900, 915)]  # A new job of the same run.
    hours = results.job_hours(readings)
    assert hours == pytest.approx({"a": 45 / 3600, "b": 15 / 3600})


def test_decisions_need_the_correct_names_and_keys(tmp_path):
    path = tmp_path / "decisions.json"
    assert results.load_decisions(path) == {}
    good = {"date": "d", "answer": "yes", "reason": "r", "evidence": "e"}
    extra = good | {"plan": "p", "official": "extra_2"}
    path.write_text(json.dumps({"final_run": good, "extra_training": extra}))
    assert results.load_decisions(path)["extra_training"]["plan"] == "p"
    for wrong in (
        {"other": good},
        {"final_run": good | {"plan": "p"}},
        {"final_run": good | {"answer": "maybe"}},
        {"official_test": {"date": "d", "answer": "no"}},
    ):
        path.write_text(json.dumps(wrong))
        with pytest.raises(ValueError):
            results.load_decisions(path)


# ---- The files of the trainer ----


def test_training_run_reads_the_files_of_the_trainer(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "NEURONS", 64)
    monkeypatch.setattr(train, "BATCH_SIZE", 4)
    puzzles, grids = made_up_puzzles(12, seed=600)
    rows = np.random.default_rng(601).permutation(len(grids)).astype(np.int32)
    arrays = {
        "grids": grids.astype(np.int32),
        "training": np.sort(rows[8:]),
        "selection": rows[:8],
        "selection_random": np.ones(8, dtype=bool),
    }
    cpu = torch.device("cpu")
    config = {"name": "search_2", "layers": 2, "updates": 4, "decay_start": 2} | SMALL
    settings = train.new_run_settings(config)
    trainer, folder = train.open_run(config, tmp_path, puzzles, arrays, cpu)
    assert train.train(trainer, folder)
    monkeypatch.setattr(run_training, "RUNS", tmp_path)
    monkeypatch.setattr(results, "LOSS_UPDATES", 2)
    run = results.training_run("search_2")
    assert run["updates"] == 4 and run["complete_updates"] == 4 and run["start"] == 0
    assert [point["update"] for point in run["loss"]] == [2, 4]
    rates = [train.learning_rate(update, settings) for update in (2, 4)]
    assert [point["rate"] for point in run["loss"]] == rates
    assert [point["update"] for point in run["progress"]] == [2, 4]
    assert results.last_checkpoint("search_2", run) == "search_2/named/update_00000004.pt"
    assert (tmp_path / results.last_checkpoint("search_2", run)).exists()

    config = {"name": "final_2", "start": "search_2/named/update_00000002.pt"}
    config["changes"] = {"updates": 8, "decay_start": 6}
    trainer, folder = train.open_run(config, tmp_path, puzzles, arrays, cpu)
    assert train.train(trainer, folder)
    run = results.training_run("final_2")
    assert run["start"] == 2 and run["complete_updates"] == 8
    # A branch uses only its own updates, and the progress score at its start.
    assert [point["update"] for point in run["loss"]] == [4, 6, 8]
    assert [point["update"] for point in run["progress"]] == [2, 4, 6, 8]
    assert results.training_run("search_4") is None


# ---- The code of the scores and of the analysis ----


def test_checksum_of_the_score_files_does_not_have_the_lock():
    files = {"src/a.py": "1", "requirements.lock": "2"}
    other_lock = files | {"requirements.lock": "3"}
    assert results.score_files_sha256(files) == results.score_files_sha256(other_lock)
    other_file = files | {"src/a.py": "4"}
    assert results.score_files_sha256(files) != results.score_files_sha256(other_file)


def test_score_files_come_from_the_commit_of_the_job(tmp_path, monkeypatch):
    names = list(evaluate.code_checksums())
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_DIR / name, tmp_path / name)

    def git(*arguments):
        command = ["git", "-c", "user.name=a", "-c", f"user.email={AUTHOR}"]
        command += ["-c", "commit.gpgsign=false"]
        command += arguments
        return subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "a")
    commit = git("rev-parse", "HEAD").stdout.strip()
    (tmp_path / "requirements.lock").write_text("a new lock")  # This is not in the commit.
    monkeypatch.setattr(results, "REPO_DIR", tmp_path)
    job = {"versions": {"commit": commit}, "score_code_sha256": evaluate.score_code_sha256()}
    expected = results.score_files_sha256(evaluate.code_checksums())
    assert results.job_score_files(job) == expected
    with pytest.raises(ValueError, match="not the code of its commit"):
        results.job_score_files(job | {"score_code_sha256": "other"})


def copy_runs(stages, tmp_path, monkeypatch, ignore=()):
    """Copy the made-up runs, and use the changes of the made-up results. Return the data."""
    from made_up_results import changes, made_up_data

    runs = tmp_path / "runs"
    shutil.copytree(stages / "runs", runs, ignore=shutil.ignore_patterns(*ignore))
    for owner, name, value in changes(runs):
        monkeypatch.setattr(owner, name, value)
    arrays, _, _ = split.load_split(stages / "data" / "split")
    return made_up_data(), arrays, runs


def test_analysis_and_its_inputs_cannot_change_after_the_freeze(stages, tmp_path, monkeypatch):
    ignore = ("frozen_analysis.json", "confirmation_*", "test_*", "repeat_*", "symmetry_*")
    puzzles, arrays, runs = copy_runs(stages, tmp_path, monkeypatch, ignore + ("more_passes_*",))
    decisions = results.load_decisions(stages / "final" / "results" / "decisions.json")
    found = results.freeze_analysis(puzzles, arrays, decisions)
    saved = json.loads((runs / results.FROZEN_ANALYSIS).read_text())
    assert saved["code"] == results.analysis_code() == found["analysis_freeze"]["code"]
    assert set(saved["code"]) == {f"src/bdh_sudoku/{name}" for name in results.ANALYSIS_CODE}
    assert "src/bdh_sudoku/results.py" in saved["code"]
    assert saved["selection_analysis"]["model"] == "final_2/named/update_00125000.pt"
    again = results.make_results(puzzles, arrays, decisions)
    assert again["analysis_freeze"]["time"] == saved["time"]
    with pytest.raises(FileExistsError):
        results.freeze_analysis(puzzles, arrays, decisions)
    # A different input of the analysis changes the selection analysis.
    with monkeypatch.context() as change:
        change.setattr(results.analysis, "NEAR_MISS", 1)
        with pytest.raises(ValueError, match="selection analysis of the official model changed"):
            results.make_results(puzzles, arrays, decisions)
    monkeypatch.setattr(results, "analysis_code", lambda: {"src/bdh_sudoku/results.py": "0"})
    with pytest.raises(ValueError, match="analysis code changed after its freeze"):
        results.make_results(puzzles, arrays, decisions)


def test_freeze_needs_the_training_score_and_comes_before_the_confirmation(
    stages, tmp_path, monkeypatch
):
    ignore = ("frozen_analysis.json", "test_*", "repeat_*", "symmetry_*", "more_passes_*")
    puzzles, arrays, runs = copy_runs(stages, tmp_path, monkeypatch, ignore)
    decisions = results.load_decisions(stages / "final" / "results" / "decisions.json")
    with pytest.raises(ValueError, match="must come before it"):
        results.freeze_analysis(puzzles, arrays, decisions)
    with pytest.raises(ValueError, match="needs a freeze of the analysis code first"):
        results.make_results(puzzles, arrays, decisions)
    shutil.rmtree(runs / "scores" / "confirmation_official_run1")
    shutil.rmtree(runs / "scores" / "training_final_2_125000_run1")
    with pytest.raises(ValueError, match="with a training score"):
        results.freeze_analysis(puzzles, arrays, decisions)
    assert not (runs / results.FROZEN_ANALYSIS).exists()


def test_model_needs_a_score_of_its_complete_checkpoint_file(stages, tmp_path, monkeypatch):
    ignore = ("frozen*", "*_official_*")
    puzzles, arrays, runs = copy_runs(stages, tmp_path, monkeypatch, ignore)
    decisions = results.load_decisions(stages / "final" / "results" / "decisions.json")
    assert "search_1" in results.make_results(puzzles, arrays, decisions)["models"]
    path = runs / "search_1" / "named" / "update_00062500.pt"
    state = checkpoint.load(path)
    state["ema"] = {key: value + 1 for key, value in state["ema"].items()}
    torch.save(state, path)  # A new file has a different checksum. It has no score.
    assert "search_1" not in results.make_results(puzzles, arrays, decisions)["models"]
    final = runs / "final_2" / "named" / "update_00125000.pt"
    state = checkpoint.load(final)
    del state["progress"][125_000]  # The last progress score of the run is missing.
    torch.save(state, final)
    assert "final_2" not in results.make_results(puzzles, arrays, decisions)["models"]


def test_freeze_of_a_later_score_of_the_chosen_model(stages, tmp_path, monkeypatch):
    ignore = ("frozen_analysis.json", "confirmation_*", "test_*")
    puzzles, arrays, runs = copy_runs(stages, tmp_path, monkeypatch, ignore)
    first = runs / "scores" / "selection_final_2_125000_run1"
    shutil.copytree(first, runs / "scores" / "selection_final_2_125000_run2")
    frozen = json.loads((runs / "frozen" / "frozen.json").read_text())
    second = first.name[:-1] + "2"
    (runs / "frozen" / "frozen.json").write_text(json.dumps(frozen | {"score": second}))
    decisions = results.load_decisions(stages / "complete" / "results" / "decisions.json")
    found = results.make_results(puzzles, arrays, decisions)
    # The ranking and the analysis use the first score. The comparisons need the score of the
    # freeze. The made-up comparisons used the first score, so the results do not show them.
    assert found["choice"]["official"] == "final_2"
    assert found["models"]["final_2"]["score"] == first.name
    assert found["repeat"] is None and found["symmetry"] is None and found["more_passes"] is None


def test_public_rows_and_the_rows_of_the_source_conclusion(stages, tmp_path, monkeypatch):
    puzzles, arrays, _ = copy_runs(stages, tmp_path, monkeypatch, ("frozen*",))
    rows, eligible = results.table_rows(puzzles, arrays)
    assert sorted(sum(rows, [])) == list(range(len(puzzles.source_names)))
    for row in eligible:  # Each row of the conclusion has 20 puzzles in both held-out sets.
        for name in ("selection", "confirmation"):
            sources = puzzles.sources[arrays[name][arrays[f"{name}_random"]]]
            assert np.isin(sources, row).sum() >= 20
    real = evaluate.make_set

    def make_set(puzzles, grids, set_rows, random):
        # A made-up group has the puzzles of the first row and one more puzzle.
        found = real(puzzles, grids, set_rows, random)
        mask = random & np.isin(puzzles.sources[set_rows], rows[0])
        mask[np.flatnonzero(~mask)[0]] = True
        return dataclasses.replace(found, groups=found.groups | {"made_up": mask})

    monkeypatch.setattr(evaluate, "make_set", make_set)
    with pytest.raises(ValueError, match="differ by one puzzle"):
        results.table_rows(puzzles, arrays)


def test_result_must_agree_with_its_job(stages, tmp_path, monkeypatch):
    puzzles, arrays, runs = copy_runs(stages, tmp_path, monkeypatch, ("frozen*", "*_official_*"))
    path = runs / "scores" / "selection_search_1_62500_run1" / "result.json"
    saved = json.loads(path.read_text())
    saved["passes"][1] += 1  # The same number of saved points with a different label.
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="not the passes of its job"):
        results.make_results(puzzles, arrays, {})


# ---- The stages ----


def test_results_of_each_stage(stages):
    running = load(stages, "running")
    assert running["made_up"] and not running["choice"]["complete"]
    assert running["choice"]["winner"] is None and running["analyses"] == []
    assert running["runs"]["search_4"]["complete_updates"] == 30_000
    assert set(running["models"]) == {"search_1", "search_2"}

    search = load(stages, "search")
    assert search["choice"]["winner"] == search["choice"]["official"] == "search_2"
    assert search["choice"]["official_rule"] == "search"
    (first,) = search["analyses"]
    assert first["kind"] == "first" and first["model"] == "search_2/named/update_00062500.pt"
    assert first["training_score"]["set"] == "training" and first["gap"] is not None
    assert list(first["training_score"]["groups"]) == ["overall"]
    assert search["shared_failures"]["puzzles"] == first["puzzles"]
    pairs = [(v["first"], v["second"]) for v in search["choice"]["differences"]]
    assert pairs == [("search_1", "search_2"), ("search_1", "search_4"), ("search_2", "search_4")]

    final = load(stages, "final")
    assert final["choice"]["official"] == "final_2" and final["choice"]["official_rule"] == "final"
    assert [a["kind"] for a in final["analyses"]] == ["first", "official"]
    assert final["runs"]["final_2"]["start"] == 50_000 and final["frozen"] is None

    no_test = load(stages, "no_test")
    assert [a["kind"] for a in no_test["analyses"]] == ["first", "official", "final"]
    assert no_test["frozen"]["checkpoint"] == "final_2/named/update_00125000.pt"
    assert no_test["test"] is None and no_test["decisions"]["official_test"]["answer"] == "no"
    assert set(no_test["comparison"]) == set(no_test["analyses"][-1]["conclusions"])
    assert no_test["repeat"]["different_answers"] == [0] * 37
    assert no_test["analyses"][-1]["score"]["groups"]["overall"]["puzzles"] == (
        no_test["analyses"][-1]["puzzles"]
    )

    complete = load(stages, "complete")
    assert complete["test"]["groups"]["overall"]["puzzles"] > 0
    assert {"grids", "training_grids", "test_sha256"} <= complete["test"].keys()
    assert "margins" not in complete["test"]["groups"]["overall"]


def test_scores_agree_with_the_files_of_the_evaluator(stages):
    found = load(stages, "complete")
    for name, record in found["models"].items():
        path = stages / "runs" / "scores" / record["score"] / "result.json"
        saved = json.loads(path.read_text())
        for group, values in saved["groups"].items():
            assert record["groups"][group]["solved"] == values["solved"]
            assert record["groups"][group]["puzzles"] == values["puzzles"]
        assert record["passes"] == saved["passes"]
    hours = found["hours"]
    assert hours["total"] > sum(hours["jobs"].values())  # The other GPU work.


def groups_of_rows(found):
    """Give the numbers of puzzles of each row of a table by source, and of each bin."""
    for values in found["analyses"]:
        for row in values["features"]["sources"]:
            yield row["puzzles"]
        if values["gap"]:
            for row in values["gap"]["sources"]:
                yield row["training"]["puzzles"]
                yield row["held_out"]["puzzles"]
        for feature in ("clues", "rating", "grid_puzzles"):
            yield from (row["puzzles"] for row in values["features"][feature])
        yield from (row["puzzles"] for row in values["confidence"]["bins"])


def test_public_results_have_no_group_with_one_puzzle(stages):
    found = load(stages, "complete")
    assert 1 not in set(groups_of_rows(found))

    def lists(value):
        if isinstance(value, dict):
            for item in value.values():
                yield from lists(item)
        elif isinstance(value, list):
            yield value
            for item in value:
                yield from lists(item)

    # A list for each puzzle would have hundreds of numbers. A list of numbers has at most one
    # number for each saved point.
    numbers = [v for v in lists(found) if v and not isinstance(v[0], (dict, list, str))]
    assert numbers and max(map(len, numbers)) == 37


def test_answers_must_agree_with_the_result_of_the_score(stages, tmp_path, monkeypatch):
    puzzles, arrays, runs = copy_runs(stages, tmp_path, monkeypatch, ("frozen*", "*_official_*"))
    folder = runs / "scores" / "selection_search_1_62500_run1"
    saved = json.loads((folder / "result.json").read_text())
    saved["groups"]["overall"]["solved"][-1] += 1
    job = json.loads((folder / "job.json").read_text())
    with pytest.raises(ValueError, match="do not agree with its result"):
        results.read_score((job, saved, folder), puzzles, arrays)


def test_load_results_tests_the_checksum_the_code_and_the_data(stages, tmp_path):
    folder = tmp_path / "results"
    shutil.copytree(stages / "complete" / "results", folder)
    found = results.load_results(folder)
    path = folder / results.RESULTS_FILE
    path.write_text(path.read_text().replace('"made_up": true', '"made_up": false'))
    with pytest.raises(ValueError, match="does not have the checksum"):
        results.load_results(folder)
    for change, message in (
        ({"made_up": False}, "not for the dataset"),
        ({"code": {}}, "code of the results is different"),
        (
            {"models": found["models"] | {"x": {"score_files_sha256": "0"}}},
            "different score code",
        ),
        ({"frozen": found["frozen"] | {"score_files_sha256": "0"}}, "different score code"),
    ):
        results.save_results(folder, found | change)
        with pytest.raises(ValueError, match=message):
            results.load_results(folder)


def test_refusal_path_has_no_test_file(refusal):
    """The made-up data goes from the split to the results. There is no test puzzle."""
    found = load(refusal, "no_test")
    assert not (refusal / "data" / "test.csv").exists()
    assert not list((refusal / "runs" / "scores").glob("test_*"))
    assert found["test"] is None and found["decisions"]["official_test"]["answer"] == "no"
    assert found["choice"]["official"] == "final_2" and found["comparison"] is not None
    assert not (refusal / "complete").exists()
    pytest.importorskip("matplotlib")
    from bdh_sudoku import report

    assert "did not approve the official test" in report.official_test_text(found)
    assert "confirmation set" in report.summary_text(found)


def test_command_writes_the_results(stages, tmp_path, monkeypatch):
    # The command sees the runs before the freeze.
    puzzles, _, runs = copy_runs(stages, tmp_path, monkeypatch, ("frozen*", "*_official_*"))
    out = tmp_path / "out"
    arguments = ["--runs", str(runs), "--out", str(out), "--split", str(stages / "data" / "split")]
    monkeypatch.setattr("sys.argv", ["results", *arguments])
    monkeypatch.setattr(results.data, "load_train", lambda path: puzzles)
    results.main()
    found = json.loads((out / results.RESULTS_FILE).read_text())
    assert found["choice"]["official"] == "final_2" and found["frozen"] is None
    assert not found["made_up"] and found["analyses"][-1]["kind"] == "official"
    assert list(json.loads((out / results.CHECKSUMS).read_text())) == [results.RESULTS_FILE]
