"""Made-up results for the tests and for the outputs of notebook 2.

`make_stages` writes a made-up `train.csv` and its split. After that, it writes the files of the
training runs and the scores, one stage after the other. The real evaluator makes the scores and the
freeze. A made-up model gives a planned answer for each puzzle after each step, because a model
with random weights solves no puzzle. The files of the training runs have the form of the trainer's
files, with made-up values. After each stage, the function makes the public results.

The stages are:

- `running`: the search runs with 1 and 2 layers are complete. The run with 4 layers is not.
- `search`: the three search runs, their selection scores and the training score of the winner.
- `final`: the final run of the winner, its scores and the decision of the project owner.
- `no_test`: the freeze, the repeat test, the confirmation score and the two extra score runs. The
  project owner does not approve the official test.
- `complete`: the project owner approves the official test, and the test score is complete.

This command writes all stages in a new folder. The results of each stage are in `FOLDER/STAGE`:

    python tests/made_up_results.py FOLDER

The files in `results/` of the repo are the results of the stage `complete`.
"""

import argparse
import dataclasses
import json
import sys
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from made_up import made_up_puzzles, write_csv  # noqa: E402

from bdh_sudoku import (  # noqa: E402
    checkpoint,
    data,
    evaluate,
    model,
    results,
    run_training,
    split,
    train,
)
from bdh_sudoku.canonical import grid_numbers  # noqa: E402
from bdh_sudoku.data import Puzzles  # noqa: E402
from bdh_sudoku.propagation import fill_cells  # noqa: E402
from bdh_sudoku.score import saved_passes  # noqa: E402

STAGES = ("running", "search", "final", "no_test", "complete")
GRIDS = 1_500
# The planned share of the solved puzzles of each model. The model of the final run wins.
QUALITY = {"search_1": 0.80, "search_2": 0.86, "search_4": 0.84, "final_2": 0.90}
PROGRESS_PUZZLES = 200
VERSIONS = {"commit": "made up", "clean_tree": True, "gpu": "made up", "driver": "made up"}
VERSIONS["pytorch"] = torch.__version__
NEVER = 1 << 30  # A number of passes that no score uses.
OTHER_HOURS = 2.0  # The made-up GPU hours of the startup tests.


# ---- The made-up model ----


class Plans:
    """The planned answers of one model for all puzzles of `train.csv` and of the test file.

    Each puzzle has a first correct number of passes, or NEVER. Some puzzles lose their correct
    answer between two numbers of passes. Before a number of passes, a failure has its first wrong
    answer. After it, the failure has its second wrong answer. Each answer has a certainty: the
    larger logit of the answer.
    """

    def __init__(self, puzzles, training, name):
        n = len(puzzles.clues)
        shared = np.random.default_rng(300)  # All models agree on the difficult puzzles.
        rng = np.random.default_rng(list(name.encode()))
        difficulty = shared.random(n) * 0.6 + puzzles.ratings / 100 * 0.4
        difficulty -= 0.05 * training  # The model solves more training puzzles.
        difficulty += rng.normal(0, 0.08, n)
        failures = difficulty > np.quantile(difficulty, QUALITY[name])
        points = np.array(saved_passes(4))
        weights = 1 / np.arange(1, len(points) + 1)
        first = rng.choice(points, n, p=weights / weights.sum())
        self.first = np.where(failures, NEVER, first)
        lose = rng.random(n) < 0.06
        self.lost_start = np.where(lose, rng.choice(points, n) + 1, NEVER)
        self.lost_start = np.maximum(self.lost_start, np.minimum(self.first, NEVER - 1) + 1)
        self.lost_end = np.where(rng.random(n) < 0.5, self.lost_start + 512, NEVER)
        self.flip = np.where(rng.random(n) < 0.3, 4_000, NEVER)  # Some failures are not settled.
        self.solutions = puzzles.solutions
        self.wrong = [self.wrong_answers(puzzles, rng) for _ in range(2)]
        self.certainty = np.where(failures, rng.uniform(1, 6, n), rng.uniform(4, 9, n))

    @staticmethod
    def wrong_answers(puzzles, rng):
        """Return answers with 1 to 12 wrong cells. Some wrong cells are clues."""
        n = len(puzzles.clues)
        counts = np.where(rng.random(n) < 0.4, rng.integers(1, 3, n), rng.integers(3, 13, n))
        order = rng.random((n, 81)).argsort(axis=1).argsort(axis=1)
        changed = order < counts[:, None]
        wrong = (puzzles.solutions + rng.integers(1, 9, (n, 81)) - 1) % 9 + 1
        return np.where(changed, wrong, puzzles.solutions).astype(np.uint8)

    def answers(self, rows, passes):
        """Return the answers (n, 81) and the certainties (n) of puzzles after these passes."""
        lost = (passes >= self.lost_start[rows]) & (passes < self.lost_end[rows])
        correct = (passes >= self.first[rows]) & ~lost
        later = (passes >= self.flip[rows])[:, None]
        wrong = np.where(later, self.wrong[1][rows], self.wrong[0][rows])
        answers = np.where(correct[:, None], self.solutions[rows], wrong)
        return answers, np.where(correct, 9.0, self.certainty[rows])


class AnswerModel:
    """This model gives the planned answer of each known puzzle.

    A different puzzle, for example a puzzle with a new symmetry, gets the answer of the simple
    rules. Each cell that they do not fill gets the digit 1.
    """

    def __init__(self, layers, plans, rows_of_clues):
        self.layers, self.plans, self.rows_of_clues = layers, plans, rows_of_clues

    def to(self, device):
        return self

    def requires_grad_(self, value):
        return self

    def embed(self, clues):
        self.clues = clues.numpy()
        rows = [self.rows_of_clues.get(puzzle.tobytes(), -1) for puzzle in self.clues]
        return torch.tensor([[row, 0] for row in rows], dtype=torch.float64)

    def step(self, v, v0):
        return v + torch.tensor([0.0, 1.0], dtype=torch.float64)

    def logits(self, v):
        rows, steps = v[:, 0].long().numpy(), int(v[0, 1])
        known = rows >= 0
        answers = np.maximum(fill_cells(self.clues, locked_candidates=True), 1)
        certainty = np.full(len(rows), 5.0)
        answers[known], certainty[known] = self.plans.answers(rows[known], steps * self.layers)
        one_hot = F.one_hot(torch.from_numpy(answers).long() - 1, 9).double()
        return one_hot * torch.from_numpy(certainty)[:, None, None]


# ---- The files of the training runs ----


def made_up_loss(update, layers, decay_start):
    loss = 0.05 + 2.1 * np.exp(-update / (8_000 + 1_000 * layers)) + 0.01 * np.sin(update / 700)
    return loss * (0.7 if update > decay_start else 1)


def write_run(runs, name, settings, done, layers, branch=None):
    """Write the files of a run after `done` updates. Save the checkpoint of a complete run."""
    folder = runs / name
    folder.mkdir(parents=True, exist_ok=True)
    values = {"settings": dataclasses.asdict(settings), "seed": train.SEED, "data": "made up"}
    (folder / "settings.json").write_text(json.dumps(values | {"branch": branch}, indent=1) + "\n")
    start = 0 if branch is None else checkpoint.number_of_updates(Path(branch["start"]))
    lines, progress = [], {}
    if branch is not None:  # A branch also has the results of the run that it continues.
        parent = runs / Path(branch["start"]).parts[0]
        lines = results.read_lines(parent / "train.jsonl")
        lines = [line for line in lines if line["update"] <= start]
        for line in results.read_lines(parent / "progress.jsonl"):
            if line["update"] <= start:
                progress[line["update"]] = line
    for update in range(start + settings.log_every, done + 1, settings.log_every):
        lines.append(
            {
                "update": update,
                "loss": float(made_up_loss(update, layers, settings.decay_start)),
                "gradient_norm": 0.5,
                "rate": train.learning_rate(update, settings),
                "seconds": 40.0,
            }
        )
    for update in range(start + settings.progress_every, done + 1, settings.progress_every):
        # At 512 passes, the made-up model solves about 65% of the puzzles that it solves.
        share = 0.65 * QUALITY.get(name, 0.8) * (1 - np.exp(-update / 15_000))
        solved_count = int(PROGRESS_PUZZLES * share) + (update > settings.decay_start) * 4
        progress[update] = {
            "update": update,
            "passes": settings.progress_passes,
            "solved": solved_count,
            "puzzles": PROGRESS_PUZZLES,
        }
    train.write_lines(folder / "train.jsonl", lines)
    train.write_lines(folder / "progress.jsonl", progress.values())
    if done == settings.updates:
        weights = model.BDH(layers, torch.Generator().manual_seed(len(name) + layers)).state_dict()
        state = {"settings": values["settings"], "updates": done, "progress": progress}
        state["ema"] = weights
        checkpoint.save(folder, state, named=True)


class Clock:
    """The made-up time of the GPU readings."""

    def __init__(self):
        self.time = datetime(2026, 1, 1, tzinfo=UTC)

    def readings(self, runs, name, hours):
        """Add the GPU readings of a job of this length."""
        lines = []
        for _ in range(int(hours * 240) + 1):
            text = self.time.isoformat(timespec="seconds")
            lines.append(json.dumps({"time": text, "run": name, "temperature": "60"}) + "\n")
            self.time += timedelta(seconds=15)
        self.time += timedelta(minutes=5)
        (runs / "monitor").mkdir(parents=True, exist_ok=True)
        with open(runs / "monitor" / "gpu.jsonl", "a") as file:
            file.writelines(lines)


# ---- The stages ----


def changes(runs):
    """Return the changes for the made-up data and runs: (owner, name, value)."""
    return [
        (split, "BASES", (60,)),
        (split, "EXTRAS", (40,)),
        (split, "MOST_REMOVED", Fraction(1)),
        (split, "MOST_REMOVED_FROM_GROUP", Fraction(1)),
        (split, "PROJECT_SHA256", {}),
        (model, "NEURONS", 64),
        (train, "DEVICE", torch.device("cpu")),
        (run_training, "RUNS", runs),
        (evaluate, "versions", lambda: dict(VERSIONS)),
        (evaluate, "BATCH_SIZE", 100),
        (evaluate, "TRAINING_PUZZLES", 300),
        (evaluate, "FIRST_PUZZLES", 200),
        # The made-up commit is not a commit of the repo. The score code is the current code.
        (results, "job_score_files", lambda job: results.score_files_sha256(
            evaluate.code_checksums()
        )),
    ]


def made_up_data():
    """Return the made-up puzzles of train.csv."""
    return made_up_puzzles(GRIDS, seed=200)[0]


def made_up_test():
    """Return the made-up puzzles of the test file."""
    return made_up_puzzles(300, seed=201)[0]


def make_stages(folder, test=True):
    """Write the made-up data, runs and scores in a new folder, and the results of each stage.

    If `test` is False, there is no test puzzle and no stage `complete`.
    """
    folder.mkdir(parents=True)
    puzzles = made_up_data()
    paths = {name: folder / "data" / name for name in ("train.csv", "split", "test.csv")}
    paths["train.csv"].parent.mkdir()
    write_csv(paths["train.csv"], puzzles)
    if test:
        test_puzzles = made_up_test()
        write_csv(paths["test.csv"], test_puzzles)
    runs = folder / "runs"

    with ExitStack() as stack:

        def patch(owner, name, value):
            stack.enter_context(mock.patch.object(owner, name, value))

        patch(data, "TRAIN_SHA256", data.sha256(paths["train.csv"].read_bytes()))
        patch(data, "TRAIN_PUZZLES", len(puzzles.clues))
        if test:
            patch(data, "TEST_PUZZLES", len(test_puzzles.clues))
        for owner, name, value in changes(runs):
            patch(owner, name, value)

        grids = grid_numbers(puzzles.solutions)
        arrays, settings = split.make_split(puzzles, grids)
        split.save_split(paths["split"], puzzles, grids, arrays, settings, {})
        arrays, _, _ = split.load_split(paths["split"])
        # The plans have the puzzles of train.csv, and after them the test puzzles.
        everything = puzzles
        if test:
            everything = Puzzles(
                *(np.concatenate([getattr(puzzles, key), getattr(test_puzzles, key)]) for key in
                  ("clues", "solutions", "ratings", "sources")),
                source_names=puzzles.source_names,
            )
        training = np.isin(np.arange(len(everything.clues)), arrays["training"])
        rows_of_clues = {clues.tobytes(): row for row, clues in enumerate(everything.clues)}
        plans = {}
        real_load = evaluate.load_model

        def load_model(job):
            real = real_load(job)
            name = Path(job["model"]).parts[0]
            if name == "frozen":
                name = Path(evaluate.load_frozen()["checkpoint"]).parts[0]
            if name not in plans:
                plans[name] = Plans(everything, training, name)
            return AnswerModel(real.layers, plans[name], rows_of_clues)

        def run_job(name, command, report, lock, stops, start_update=0, log=None, **_):
            with mock.patch.object(evaluate, "load_model", load_model):
                evaluate.work(evaluate.scores_folder() / name, args)
            return 0, None, False

        patch(run_training, "run_job", run_job)
        args = argparse.Namespace(
            train=paths["train.csv"], split=paths["split"], test=paths["test.csv"]
        )
        args.runs, args.approved = runs, None
        clock = Clock()

        def score(kind, names=(), approved=None):
            args.approved = approved
            (runs / "monitor").mkdir(parents=True, exist_ok=True)
            jobs = evaluate.make_jobs(kind, list(names), args)
            report = run_training.Report(0)
            assert evaluate.run_scores(jobs, args, report, None, []) == 0
            for job in jobs:
                folder_name = evaluate.new_folder_name(job).rpartition("_run")[0]
                clock.readings(runs, f"{folder_name}_run1", 0.2 if kind == "training" else 1.3)

        def search_run(layers, start, done):
            name = f"search_{layers}"
            settings = train.make_settings(layers, progress_puzzles=PROGRESS_PUZZLES)
            write_run(runs, name, settings, done, layers)
            clock.readings(runs, name, 14.3 * (done - start) / 62_500)

        def snapshot(stage, decisions):
            out = folder / stage / "results"
            out.mkdir(parents=True)
            (out / "decisions.json").write_text(json.dumps(decisions, indent=1) + "\n")
            readings = results.read_lines(runs / "monitor" / "gpu.jsonl")
            run_training.save_total(sum(results.job_hours(readings).values()) + OTHER_HOURS)
            loaded = results.load_decisions(out / "decisions.json")
            made = results.make_results(puzzles, arrays, loaded)
            results.save_results(out, made | {"made_up": True})

        decisions = {}
        for layers in (1, 2):
            search_run(layers, 0, 62_500)
        search_run(4, 0, 30_000)
        score("selection", [f"search_{layers}/named/update_00062500.pt" for layers in (1, 2)])
        snapshot("running", decisions)

        search_run(4, 30_000, 62_500)
        score("selection", ["search_4/named/update_00062500.pt"])
        score("training", ["search_2/named/update_00062500.pt"])
        snapshot("search", decisions)

        decisions["final_run"] = {
            "date": "2026-01-03",
            "answer": "yes",
            "reason": "This is a made-up decision.",
            "evidence": "The made-up results of the search.",
        }
        decisions["extra_training"] = decisions["final_run"] | {"answer": "no"}
        branch = {
            "start": "search_2/named/update_00050000.pt",
            "start_sha256": "made up",
            "changes": {"updates": 125_000, "decay_start": 100_000},
            "settings_sha256": "made up",
            "order_sha256": "made up",
        }
        final_settings = train.make_settings(
            2, progress_puzzles=PROGRESS_PUZZLES, updates=125_000, decay_start=100_000
        )
        write_run(runs, "final_2", final_settings, 125_000, 2, branch)
        clock.readings(runs, "final_2", 17.2)
        score("selection", ["final_2/named/update_00125000.pt"])
        score("training", ["final_2/named/update_00125000.pt"])
        snapshot("final", decisions)

        evaluate.freeze("selection_final_2_125000_run1", lambda: False)
        results.freeze_analysis(puzzles, arrays, results.load_decisions(
            folder / "final" / "results" / "decisions.json"
        ))
        for kind in ("repeat", "confirmation"):
            score(kind)
        decisions["official_test"] = decisions["final_run"] | {"answer": "no"}
        for kind in ("symmetry", "more_passes"):
            score(kind)
        snapshot("no_test", decisions)
        if not test:
            return

        decisions["official_test"]["answer"] = "yes"
        score("test", approved="made up")
        snapshot("complete", decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write made-up results for notebook 2.")
    parser.add_argument("folder", type=Path, help="a new folder")
    make_stages(parser.parse_args().folder)
