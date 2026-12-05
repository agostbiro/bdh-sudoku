"""The study with 1,000 training puzzles (BDH-1k).

The study trains BDH on 1,000 puzzles of the training set and compares it with `search_2`, which
trained on the full training set, and with the published result of TRM-MLP (87.4%). Each run uses
the main trainer, the settings of `search_2` and a new random symmetry for each use of a puzzle.
Only the training puzzles and the seed can be different.

- Run 1: draw 1, 1,000 puzzles of the training set, with the seed of `search_2`.
- Run 2: draw 2, 1,000 different puzzles of the training set, with a new seed.
- Run 3: draw 3, 1,000 puzzles of the hardest lists in the training set, with the seed of run 1.

A draw takes its puzzles at random from the training set of the split. Each puzzle has the same
chance. The split never puts the puzzles of one solution grid in two sets. Thus no training puzzle
of the study is on a grid of the selection set or the confirmation set.

These commands do the work of the study. Each one uses the data and the runs folder of the main
project:

    python -m bdh_sudoku.small_data check
    python -m bdh_sudoku.small_data train

- `check` tests the three draws and the training data on the CPU. It uses no GPU.
- `train` does the three runs, one after another, with the training script of the main project
  (`bdh_sudoku.run_training`). It also uses its GPU monitor and its stops. After a stop, the same
  command continues the runs.

The study has its own runs folder, `runs/small_data/`, with its own lock, total time and scores. The
limit of the study is 72 GPU hours. This limit is separate from the 168 hours of the main project.
The study also gets the lock of the main project. Thus no job of the main project can run at the
same time.
"""

import argparse
import contextlib
import fcntl
import json
import signal
import sys
from pathlib import Path

import numpy as np
import torch

from bdh_sudoku import data, run_training, split, train
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.records import write_json

MAIN_RUNS = REPO_DIR / "runs"
RUNS = MAIN_RUNS / "small_data"
CONFIGS = [REPO_DIR / "configs" / "small_data" / f"run_{number}.json" for number in (1, 2, 3)]
LIMIT_HOURS = 72
TRAINER = [sys.executable, "-m", "bdh_sudoku.small_data", "trainer"]  # The job of each run.
DRAW_SIZE = 1_000
SOURCES = ("training", "hardest_lists")  # The puzzles that a draw can take.
STUDY_KEYS = ("seed", "draw_seed", "draw_source")  # The keys of a config that are not settings.


# ---- The draws and the runs ----


def draw_rows(arrays, puzzles, seed, source):
    """Return the sorted rows of one draw of training puzzles.

    `source` is "training" for all puzzles of the training set, or "hardest_lists" for only the
    puzzles of the hardest lists in the training set.
    """
    rows = np.sort(arrays["training"])
    if source == "hardest_lists":
        rows = rows[split.group_masks(puzzles, arrays["grids"])["hardest_lists"][rows]]
    elif source != "training":
        raise ValueError(f"The source of a draw must be one of {SOURCES}, and not {source!r}.")
    generator = np.random.Generator(np.random.PCG64(seed))
    return np.sort(generator.choice(rows, DRAW_SIZE, replace=False))


def split_config(config):
    """Return the config for the trainer, the training seed, and the seed and source of the draw."""
    trainer_config = {name: value for name, value in config.items() if name not in STUDY_KEYS}
    return trainer_config, config["seed"], (config["draw_seed"], config["draw_source"])


def open_study_run(config, runs, puzzles, arrays, device, resume=False):
    """Return the trainer, the folder and the training rows of a study run.

    The trainer of the main project uses the seed in `bdh_sudoku.train.SEED` for all random draws.
    Thus the function sets this seed before it makes the trainer. Only the training rows of the
    arrays change. The progress puzzles stay the same as in the runs of the main project.
    """
    trainer_config, seed, (draw_seed, source) = split_config(config)
    rows = draw_rows(arrays, puzzles, draw_seed, source)
    train.SEED = seed
    arrays = arrays | {"training": rows}
    trainer, folder = train.open_run(trainer_config, runs, puzzles, arrays, device, resume)
    return trainer, folder, rows


def save_draw(folder, config, rows):
    """Save the rows of the draw of a run in its folder."""
    folder.mkdir(parents=True, exist_ok=True)
    values = {"draw_seed": config["draw_seed"], "draw_source": config["draw_source"]}
    write_json(folder / "draw.json", values | {"rows": rows.tolist()})


def trainer_main(args, parser):
    """Start or continue one study run. This is the job of the training script."""
    # A shell can start a background job with ignored signals. Use the normal handlers here.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if train.DEVICE.type == "cuda" and not torch.cuda.is_available():
        parser.error("The trainer needs a graphics processing unit (GPU).")

    config = json.loads(args.config.read_text())
    arrays, _, _ = split.load_split(args.split, split.PROJECT_SHA256)
    puzzles = data.load_train(args.train)
    trainer, folder, rows = open_study_run(
        config, args.runs, puzzles, arrays, train.DEVICE, args.resume
    )
    save_draw(folder, config, rows)

    # Before this point, a signal ends the process immediately. This is the same as in the trainer.
    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stops.append(True))
    if not train.train(trainer, folder, lambda: bool(stops)):
        raise SystemExit(train.STOPPED)


# ---- The training script ----


def use_study_folder():
    """Make the training script use the runs folder, the trainer and the limit of the study."""
    run_training.RUNS = RUNS
    run_training.LIMIT_HOURS = LIMIT_HOURS
    run_training.TRAINER = TRAINER


@contextlib.contextmanager
def main_lock(parser):
    """Get the lock of the main project. If a script of the main project has it, end with an error."""
    (MAIN_RUNS / "monitor").mkdir(parents=True, exist_ok=True)
    with open(MAIN_RUNS / "monitor" / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A script of the main project or its job is active.")
        yield


def stop_signals():
    """Return the list that gets the names of the stop signals of the script."""
    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda number, _: stops.append(signal.Signals(number).name))
    return stops


def train_main(args, parser):
    """Do the runs of the study, one after another, with the training script."""
    use_study_folder()
    paths = [(path, json.loads(path.read_text())) for path in args.configs]
    stops = stop_signals()
    with main_lock(parser), run_training.open_report(parser) as (report, lock):
        code = run_training.run_configs(paths, report, lock, stops)
    raise SystemExit(code)


# ---- The check of the draws ----


def check_draw(puzzles, arrays, config, hardest):
    """Test the draw and the training data of one study run. Return the list of the problems."""
    trainer_config, seed, (draw_seed, source) = split_config(config)
    rows = draw_rows(arrays, puzzles, draw_seed, source)
    settings = train.new_run_settings(trainer_config)
    held_out = np.concatenate([arrays["selection"], arrays["confirmation"]])
    problems = []
    if len(np.unique(rows)) != DRAW_SIZE or not np.isin(rows, arrays["training"]).all():
        problems.append("The draw does not have 1,000 different rows of the training set.")
    if np.isin(arrays["grids"][rows], arrays["grids"][held_out]).any():
        problems.append("A row of the draw has a solution grid of a held-out set.")
    if source == "hardest_lists" and not hardest[rows].all():
        problems.append("A row of the draw is not in the hardest lists.")
    study_arrays = arrays | {"training": rows}
    training_data = train.TrainingData(puzzles, study_arrays, settings, torch.device("cpu"))
    if not np.array_equal(training_data.clues.numpy(), puzzles.clues[rows]):
        problems.append("The training data does not have the puzzles of the draw.")
    progress = train.progress_rows(arrays, settings.progress_puzzles)
    if not np.array_equal(training_data.progress_clues.numpy(), puzzles.clues[progress]):
        problems.append("The progress puzzles are different from the main runs.")
    old_seed, train.SEED = train.SEED, seed
    try:
        draws = train.Draws(settings, DRAW_SIZE)
        groups = -(-DRAW_SIZE // settings.group_size)
        used = np.concatenate([draws.next_group()[0].numpy() for _ in range(groups)])
    finally:
        train.SEED = old_seed
    if not np.array_equal(np.sort(used[:DRAW_SIZE]), np.arange(DRAW_SIZE)):
        problems.append("The first use of all puzzles does not use each puzzle one time.")
    return rows, problems


def check(train_path, split_path, configs=CONFIGS):
    """Test the draws and the training data of the study runs on the CPU. Return the results.

    If a test fails, raise an error.
    """
    arrays, _, _ = split.load_split(split_path, split.PROJECT_SHA256)
    puzzles = data.load_train(train_path)
    hardest = split.group_masks(puzzles, arrays["grids"])["hardest_lists"]
    results, draws = {}, {}
    for path in configs:
        config = json.loads(path.read_text())
        rows, problems = check_draw(puzzles, arrays, config, hardest)
        if problems:
            raise ValueError(f"{path.name}: {' '.join(problems)}")
        draws[config["name"]] = rows
        results[config["name"]] = {
            "seed": config["seed"],
            "draw_seed": config["draw_seed"],
            "draw_source": config["draw_source"],
            "rows": len(rows),
            "hardest_lists": int(hardest[rows].sum()),
            "rows_sha256": data.sha256(rows.astype(np.int64).tobytes()),
        }
    if np.array_equal(draws["run_1"], draws["run_2"]):
        raise ValueError("Draws 1 and 2 are the same.")
    return results


# ---- The command ----


def main():
    parser = argparse.ArgumentParser(description="Do the work of the study with 1,000 puzzles.")
    parser.add_argument("command", choices=("check", "train", "trainer"))
    parser.add_argument("config", nargs="?", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--train", type=Path, default=REPO_DIR / "data" / "train.csv")
    parser.add_argument("--split", type=Path, default=REPO_DIR / "data" / "split")
    parser.add_argument("--runs", type=Path, default=RUNS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command == "check":
        print(json.dumps(check(args.train, args.split), indent=1))
    elif args.command == "train":
        args.configs = CONFIGS
        train_main(args, parser)
    else:
        trainer_main(args, parser)


if __name__ == "__main__":
    main()
