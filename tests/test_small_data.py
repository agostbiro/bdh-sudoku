"""These tests cover the study with 1,000 training puzzles. They use made-up puzzles on the central
processing unit (CPU).

A draw takes different rows of the training set. A study run is the same as a run of the main
trainer on the rows of its draw, with the seed of its config. The training script of the study uses
its own runs folder and limit. If a script of the main project has its lock, the training script of
the study cannot start. The check finds a draw with a wrong row.
"""

import argparse
import fcntl
import json
import signal
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from made_up import made_up_puzzles

from bdh_sudoku import checkpoint, data, model, run_training, small_data, split, train
from bdh_sudoku.paths import REPO_DIR

CPU = torch.device("cpu")
PUZZLES, GRIDS = made_up_puzzles(60, seed=72)
SETS = np.repeat([0, 1, 2], 20)[GRIDS]  # The grids 0 to 19 are for training.
ARRAYS = {
    "grids": GRIDS.astype(np.int32),
    "training": np.flatnonzero(SETS == 0).astype(np.int32),
    "selection": np.flatnonzero(SETS == 1).astype(np.int32),
    "confirmation": np.flatnonzero(SETS == 2).astype(np.int32),
}
ARRAYS["selection_random"] = np.arange(len(ARRAYS["selection"])) % 4 != 0
ARRAYS["confirmation_random"] = np.ones(len(ARRAYS["confirmation"]), dtype=bool)
HARDEST = split.group_masks(PUZZLES, ARRAYS["grids"])["hardest_lists"]
DRAW_SIZE = small_data.DRAW_SIZE  # The tests change this constant.
SIZE = 6  # The tests use draws of 6 puzzles.

# These are the settings of a small run. One update uses 6 puzzles. Thus each update uses all
# puzzles once.
SMALL = {
    "layers": 2,
    "p_max": 3,
    "r_steps": 4,
    "k_group": 2,
    "updates": 6,
    "decay_start": 4,
    "warmup": 2,
    "groups": 2,
    "group_size": 3,
    "progress_every": 3,
    "progress_puzzles": 4,
    "progress_passes": 4,
    "log_every": 2,
}


def study_config(name="run_1", seed=11, draw_seed=12, source="training"):
    values = {"seed": seed, "draw_seed": draw_seed, "draw_source": source}
    return {"name": name} | SMALL | values


@pytest.fixture(autouse=True)
def small_numbers(monkeypatch):
    monkeypatch.setattr(model, "NEURONS", 64)
    monkeypatch.setattr(train, "BATCH_SIZE", 2)
    monkeypatch.setattr(train, "SEED", train.SEED)  # A study run changes the seed.
    monkeypatch.setattr(small_data, "DRAW_SIZE", SIZE)


@pytest.fixture(autouse=True)
def signal_handlers():
    """Restore the signal handlers after each test, because the commands change them."""
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in handlers.items():
        signal.signal(number, handler)


# ---- The draws ----


def test_made_up_training_set_has_enough_puzzles_of_the_hardest_lists():
    assert HARDEST[ARRAYS["training"]].sum() >= 2 * SIZE
    assert (~HARDEST[ARRAYS["training"]]).sum() >= 2 * SIZE


@pytest.mark.parametrize("source", small_data.SOURCES)
def test_draw_has_different_sorted_rows_of_the_training_set(source):
    rows = small_data.draw_rows(ARRAYS, PUZZLES, 5, source)
    assert len(rows) == len(np.unique(rows)) == SIZE and np.array_equal(rows, np.sort(rows))
    assert np.isin(rows, ARRAYS["training"]).all()
    assert HARDEST[rows].all() or source == "training"
    np.testing.assert_array_equal(small_data.draw_rows(ARRAYS, PUZZLES, 5, source), rows)


def test_draw_does_not_use_the_order_of_the_training_rows():
    rows = small_data.draw_rows(ARRAYS, PUZZLES, 5, "training")
    reverse = ARRAYS | {"training": ARRAYS["training"][::-1]}
    np.testing.assert_array_equal(small_data.draw_rows(reverse, PUZZLES, 5, "training"), rows)


def test_each_training_puzzle_can_be_in_a_draw_and_new_seeds_give_new_draws():
    draws = [small_data.draw_rows(ARRAYS, PUZZLES, seed, "training") for seed in range(200)]
    assert len({tuple(rows) for rows in draws}) == 200
    assert set(np.concatenate(draws)) == set(ARRAYS["training"])


def test_draw_from_the_hardest_lists_takes_only_their_puzzles():
    hardest = ARRAYS["training"][HARDEST[ARRAYS["training"]]]
    draws = [small_data.draw_rows(ARRAYS, PUZZLES, seed, "hardest_lists") for seed in range(200)]
    assert set(np.concatenate(draws)) == set(hardest)


def test_unknown_source_is_an_error():
    with pytest.raises(ValueError, match="The source of a draw must be one of"):
        small_data.draw_rows(ARRAYS, PUZZLES, 5, "forum_hardest")


# ---- The runs ----


def open_study_run(runs, config=None, resume=False):
    config = config or study_config()
    return small_data.open_study_run(config, runs, PUZZLES, ARRAYS, CPU, resume)


def test_study_run_trains_only_on_its_draw_with_its_seed(tmp_path):
    trainer, folder, rows = open_study_run(tmp_path)
    assert folder == tmp_path / "run_1" and train.SEED == 11
    np.testing.assert_array_equal(trainer.data.rows, rows)
    np.testing.assert_array_equal(rows, small_data.draw_rows(ARRAYS, PUZZLES, 12, "training"))
    progress = train.progress_rows(ARRAYS, SMALL["progress_puzzles"])
    np.testing.assert_array_equal(trainer.data.progress_clues.numpy(), PUZZLES.clues[progress])
    assert trainer.state()["seed"] == 11


def test_study_run_is_the_same_as_a_main_run_on_its_draw(tmp_path):
    trainer, folder, rows = open_study_run(tmp_path / "study")
    assert train.train(trainer, folder)
    train.SEED = 11
    config = {"name": "main"} | SMALL
    arrays = ARRAYS | {"training": rows}
    control, control_folder = train.open_run(config, tmp_path / "main", PUZZLES, arrays, CPU)
    assert train.train(control, control_folder)
    for name in ("model", "ema"):
        first, second = getattr(trainer, name).state_dict(), getattr(control, name).state_dict()
        assert all(torch.equal(first[key], second[key]) for key in first)
    assert trainer.data.checksum == control.data.checksum
    assert [line["loss"] for line in trainer.log] == [line["loss"] for line in control.log]


def test_seed_of_the_config_changes_the_start_weights_but_not_the_draw(tmp_path):
    first, _, first_rows = open_study_run(tmp_path, study_config(name="a", seed=11))
    second, _, second_rows = open_study_run(tmp_path, study_config(name="b", seed=13))
    np.testing.assert_array_equal(first_rows, second_rows)
    first_weights, second_weights = first.model.state_dict(), second.model.state_dict()
    assert not all(torch.equal(first_weights[key], second_weights[key]) for key in first_weights)


def test_stopped_study_run_continues_with_the_same_draw_and_seed(tmp_path, monkeypatch):
    control, folder, _ = open_study_run(tmp_path / "control")
    assert train.train(control, folder)
    trainer, folder, _ = open_study_run(tmp_path / "run")
    assert not train.train(trainer, folder, lambda: trainer.updates == 4)
    train.SEED = train.SEED + 1  # A new process starts with the default seed.
    trainer, folder, _ = open_study_run(tmp_path / "run", resume=True)
    assert trainer.updates == 4 and train.train(trainer, folder)
    first, second = trainer.model.state_dict(), control.model.state_dict()
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_resume_with_a_new_draw_is_an_error(tmp_path):
    trainer, folder, _ = open_study_run(tmp_path)
    assert not train.train(trainer, folder, lambda: trainer.updates == 2)
    with pytest.raises(ValueError, match="The data is different"):
        open_study_run(tmp_path, study_config(draw_seed=99), resume=True)


def write_config(folder, config):
    path = folder / f"{config['name']}.json"
    path.write_text(json.dumps(config))
    return path


def test_trainer_command_saves_the_draw_and_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "DEVICE", CPU)
    monkeypatch.setattr(small_data.split, "load_split", lambda *_: (ARRAYS, {}, {}))
    monkeypatch.setattr(small_data.data, "load_train", lambda path: PUZZLES)
    config = study_config()
    path = write_config(tmp_path, config)
    args = SimpleNamespace(config=path, runs=tmp_path / "runs", split=None, train=None)
    parser = argparse.ArgumentParser()
    # The first command stops after update 2. The second command continues the run.
    real = train.train

    def stop_at_update_2(trainer, folder, should_stop):
        return real(trainer, folder, lambda: trainer.updates == 2)

    monkeypatch.setattr(train, "train", stop_at_update_2)
    with pytest.raises(SystemExit) as error:
        small_data.trainer_main(SimpleNamespace(**vars(args), resume=False), parser)
    assert error.value.code == train.STOPPED
    monkeypatch.setattr(train, "train", real)
    train.SEED = 71001  # A new process starts with the default seed.
    small_data.trainer_main(SimpleNamespace(**vars(args), resume=True), parser)
    folder = tmp_path / "runs" / "run_1"
    saved = json.loads((folder / "draw.json").read_text())
    rows = small_data.draw_rows(ARRAYS, PUZZLES, 12, "training")
    assert saved == {"draw_seed": 12, "draw_source": "training", "rows": rows.tolist()}
    assert checkpoint.number_of_updates(checkpoint.latest(folder)) == SMALL["updates"]
    assert json.loads((folder / "settings.json").read_text())["seed"] == 11
    control, control_folder, _ = open_study_run(tmp_path / "control")
    assert train.train(control, control_folder)
    weights = checkpoint.load(checkpoint.latest(folder))["model"]
    assert all(torch.equal(weights[key], control.model.state_dict()[key]) for key in weights)


# ---- The training script ----

# This job writes its options to a file and ends.
JOB = """
import sys
from pathlib import Path

with open(Path(sys.argv[1]).parent / "calls", "a") as file:
    file.write(" ".join([Path(sys.argv[1]).name, *sys.argv[2:]]) + "\\n")
"""


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Return a folder with a made-up job, a made-up `nvidia-smi` and the study runs folder."""
    (tmp_path / "job.py").write_text(JOB)
    command = tmp_path / "bin" / "nvidia-smi"
    command.parent.mkdir()
    gpu = "40, 48, 30, 250.12, 0x0000000000000000, Not Active, Not Active"
    command.write_text(f"#!/bin/sh\necho '{gpu}'\n")
    command.chmod(0o755)
    monkeypatch.setenv("PATH", f"{command.parent}:/usr/bin:/bin")
    for name in ("RUNS", "LIMIT_HOURS", "TRAINER"):
        monkeypatch.setattr(run_training, name, getattr(run_training, name))
    monkeypatch.setattr(run_training, "INTERVAL", 0.1)
    monkeypatch.setattr(small_data, "MAIN_RUNS", tmp_path / "runs")
    monkeypatch.setattr(small_data, "RUNS", tmp_path / "runs" / "small_data")
    monkeypatch.setattr(small_data, "TRAINER", [sys.executable, str(tmp_path / "job.py")])
    return tmp_path


def train_command(folder, names):
    paths = [write_config(folder, {"name": name}) for name in names]
    args = SimpleNamespace(configs=paths)
    with pytest.raises(SystemExit) as error:
        small_data.train_main(args, argparse.ArgumentParser())
    return error.value.code


def test_training_script_uses_the_study_folder_limit_and_trainer(folder):
    assert train_command(folder, ["run_1", "run_2"]) == 0
    assert (folder / "calls").read_text().splitlines() == ["run_1.json", "run_2.json"]
    assert run_training.RUNS == folder / "runs" / "small_data"
    assert run_training.LIMIT_HOURS == 72 and run_training.TRAINER == small_data.TRAINER
    study = folder / "runs" / "small_data"
    assert json.loads((study / "total_hours.json").read_text())["hours"] > 0
    assert json.loads((study / "monitor" / "status.json").read_text())["state"] == "complete"
    assert not (folder / "runs" / "total_hours.json").exists()


def test_training_script_does_not_start_while_the_main_project_has_its_lock(folder, capsys):
    (folder / "runs" / "monitor").mkdir(parents=True)
    with open(folder / "runs" / "monitor" / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert train_command(folder, ["run_1"]) == 2
    error = "A script of the main project or of the study, or its job, is active."
    assert error in capsys.readouterr().err
    assert not (folder / "calls").exists()


def test_training_script_stops_at_the_limit_of_the_study(folder):
    study = folder / "runs" / "small_data"
    study.mkdir(parents=True)
    (study / "total_hours.json").write_text(json.dumps({"hours": 71.95}))
    assert train_command(folder, ["run_1"]) == run_training.STOPPED
    assert not (folder / "calls").exists()
    status = json.loads((study / "monitor" / "status.json").read_text())
    assert "of 72 hours" in status["message"]


def test_command_gives_the_config_and_the_resume_option_to_the_trainer(monkeypatch):
    calls = []
    monkeypatch.setattr(small_data, "trainer_main", lambda args, parser: calls.append(args))
    assert small_data.TRAINER[1:3] == ["-m", "bdh_sudoku.small_data"]
    monkeypatch.setattr(sys, "argv", ["small_data", *small_data.TRAINER[3:], "a.json", "--resume"])
    small_data.main()
    assert calls[0].config.name == "a.json" and calls[0].resume
    monkeypatch.setattr(small_data, "train_main", lambda args, parser: calls.append(args))
    monkeypatch.setattr(sys, "argv", ["small_data", "train"])
    small_data.main()
    assert calls[1].configs == small_data.CONFIGS


# ---- The configs and the check ----


def test_configs_are_the_planned_runs_with_the_settings_of_search_2():
    search_2 = json.loads((REPO_DIR / "configs" / "search_2.json").read_text())
    planned = {
        "run_1": (71001, 72001, "training"),
        "run_2": (72004, 72002, "training"),
        "run_3": (71001, 72003, "hardest_lists"),
    }
    assert [path.stem for path in small_data.CONFIGS] == ["run_1", "run_2", "run_3"]
    for path in small_data.CONFIGS:
        config = json.loads(path.read_text())
        trainer_config, seed, draw = small_data.split_config(config)
        assert config["name"] == path.stem and (seed, *draw) == planned[path.stem]
        assert trainer_config == search_2 | {"name": path.stem}
    assert DRAW_SIZE == 1_000 and small_data.LIMIT_HOURS == 72


def test_check_passes_and_gives_the_draws(tmp_path, monkeypatch):
    monkeypatch.setattr(small_data.split, "load_split", lambda *_: (ARRAYS, {}, {}))
    monkeypatch.setattr(small_data.data, "load_train", lambda path: PUZZLES)
    configs = [
        write_config(tmp_path, study_config("run_1", 11, 12)),
        write_config(tmp_path, study_config("run_2", 13, 14)),
        write_config(tmp_path, study_config("run_3", 11, 15, "hardest_lists")),
    ]
    seed = train.SEED
    results = small_data.check(None, None, configs)
    assert list(results) == ["run_1", "run_2", "run_3"]
    assert results["run_3"]["hardest_lists"] == SIZE and train.SEED == seed
    rows = small_data.draw_rows(ARRAYS, PUZZLES, 12, "training")
    assert results["run_1"]["rows_sha256"] == data.sha256(rows.astype(np.int64).tobytes())


def test_check_finds_two_draws_that_are_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(small_data.split, "load_split", lambda *_: (ARRAYS, {}, {}))
    monkeypatch.setattr(small_data.data, "load_train", lambda path: PUZZLES)
    configs = [write_config(tmp_path, study_config(name, 11, 12)) for name in ("run_1", "run_2")]
    with pytest.raises(ValueError, match="Draws 1 and 2 are the same"):
        small_data.check(None, None, configs)


def test_check_finds_a_draw_on_a_grid_of_a_held_out_set():
    # A wrong split puts one row of a confirmation grid in the training set. The other rows of this
    # grid stay in the confirmation set.
    counts = np.bincount(ARRAYS["grids"][ARRAYS["confirmation"]])
    row = next(row for row in ARRAYS["confirmation"] if counts[ARRAYS["grids"][row]] > 1)
    arrays = ARRAYS | {
        "training": np.append(ARRAYS["training"], row).astype(np.int32),
        "confirmation": ARRAYS["confirmation"][ARRAYS["confirmation"] != row],
    }
    assert not np.isin(arrays["training"], arrays["confirmation"]).any()
    draws = (small_data.draw_rows(arrays, PUZZLES, n, "training") for n in range(500))
    seed = next(n for n, rows in enumerate(draws) if row in rows)
    rows, problems = small_data.check_draw(PUZZLES, arrays, study_config(draw_seed=seed), HARDEST)
    assert row in rows
    assert problems == ["A row of the draw has a solution grid of a held-out set."]


@pytest.mark.parametrize(
    ("rows", "problem"),
    [
        (lambda rows: np.append(rows, rows[0]), "does not have 1,000 different rows."),
        (lambda rows: np.append(rows[:-1], ARRAYS["selection"][0]), "is not in the training set."),
    ],
)
def test_check_finds_a_wrong_row_in_a_draw(monkeypatch, rows, problem):
    real = small_data.draw_rows
    monkeypatch.setattr(small_data, "draw_rows", lambda *values: rows(real(*values)))
    _, problems = small_data.check_draw(PUZZLES, ARRAYS, study_config(), HARDEST)
    assert any(text.endswith(problem) for text in problems)


def test_check_finds_a_draw_that_is_not_only_of_the_hardest_lists(monkeypatch):
    config = study_config(source="hardest_lists")
    other = ARRAYS["training"][~HARDEST[ARRAYS["training"]]][0]
    real = small_data.draw_rows
    wrong = lambda *values: np.sort(np.append(real(*values)[1:], other))  # noqa: E731
    monkeypatch.setattr(small_data, "draw_rows", wrong)
    _, problems = small_data.check_draw(PUZZLES, ARRAYS, config, HARDEST)
    assert problems == ["A row of the draw is not in the hardest lists."]
