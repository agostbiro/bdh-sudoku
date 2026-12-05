"""The scores and the report of the study with 1,000 training puzzles.

These commands use the runs folder of the study (`runs/small_data/`) and the data of the main
project:

    python -m bdh_sudoku.small_data_scores score
    python -m bdh_sudoku.small_data_scores report

The `score` command does the scores of the study, one after another, on the graphics processing unit
(GPU). It uses the score code of the main project (`bdh_sudoku.evaluate`). Thus the puzzles, their
order and the batches are the same as in the scores of the official model. The command does these
steps in this order:

1. It tests the score code. It scores the official model on the confirmation set, up to 672 passes.
   The result must be the result of the main project: 38,057 solved puzzles at 358 passes and
   38,541 at 672 passes. If the result is different, the command stops.
2. It scores runs 1, 2 and 3 and `search_2` on the confirmation set, at all saved points up to
   4,096 passes.
3. It scores the 1,000 training puzzles of each run, at the same points.
4. It scores runs 1, 2 and 3 and `search_2` on the test set, up to 672 passes.

Before the first score, the command makes sure that the checkpoint of `search_2` is the model of
its selection score in the main project. The test scores use the test file of the official test.

The command uses the training script of the study (`bdh_sudoku.small_data`): its lock, its total
time, its limit of 72 hours and the lock of the main project. Before each score, it adds the
estimate of the plan to the hours that the jobs used. If the total is more than 72 hours, the
command stops. Each score runs in its own process, as in the main evaluator. If the command stops,
use it again. It continues the scores. If a complete score has the same job, the command does not
do that score again. The folder of each score is in `runs/small_data/scores/`.

The `report` command uses only the central processing unit (CPU). It writes the totals of the study
in `runs/small_data/report.json`. It also writes the solved result of each puzzle in the folder of
each score of the study (`solved.npz`). These files are private. The report has the statements of
the plan, with the text that the plan fixed before the runs.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from bdh_sudoku import analysis, checkpoint, data, evaluate, run_training, small_data, split
from bdh_sudoku.canonical import grid_numbers
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.records import write_json
from bdh_sudoku.score import solved

RUN_NAMES = ("run_1", "run_2", "run_3")
FINAL = "named/update_00062500.pt"  # The final checkpoint of a run.
SEARCH_2 = "search_2/named/update_00062500.pt"
SEARCH_2_SCORE = "selection_search_2_62500_run1"  # The selection score of `search_2`.
OFFICIAL_SCORES = {"confirmation": "confirmation_official_run1", "test": "test_official_run1"}
MAIN_MODELS = ("search_2", "frozen")  # The runs folder of the study has a link to these folders.
CODE_TEST = {358: 38_057, 672: 38_541}  # The solved puzzles of the official model.
LIMITS = {"confirmation": 4_096, "training": 4_096, "test": 672}  # The largest numbers of passes.
APPROVAL = "The plan of the study, approved by the project owner on 2026-12-05"
STUDY_CODE = ("small_data.py", "small_data_scores.py")
WORKER = [sys.executable, "-m", "bdh_sudoku.small_data_scores", "worker"]

REPORT_PASSES = (358, 672, 4_096)  # The saved points of the confirmation tables. 4,096 is last.
TEST_REPORT_PASSES = (358, 672)  # The saved points of the test table.
TRM_SCORE = 87.4  # The published test score of TRM-MLP after training on 1,000 puzzles (percent).
HOURS = {"confirmation": 1.35, "training": 0.1, "test": 2.2}  # The estimates of the plan (hours).
CODE_TEST_HOURS = 0.25  # The estimate of the plan for the test of the score code (hours).
POINTS = 3  # The size of a difference for a statement (percentage points).
STATEMENT_1 = (
    "With these settings, BDH trained on 1,000 puzzles scored {direction} than BDH trained on the "
    "full data on both draws, {size}."
)
START_2 = (
    "With these settings and a new symmetry for each use of a puzzle (TRM had 1,001 fixed variants "
    "of each puzzle), BDH-1k scored "
)
STATEMENT_2 = START_2 + "{direction} than TRM-1k (87.4%) on both draws, {size}."
NO_AGREEMENT = "The two draws do not agree."
# A test score cannot be 87.4% exactly. Thus the two differences have different signs.
NO_AGREEMENT_2 = (
    START_2 + "lower than TRM-1k (87.4%) on one draw and higher on the other draw. " + NO_AGREEMENT
)


def study_code_sha256():
    """Return one checksum for the files of the study code."""
    folder = REPO_DIR / "src" / "bdh_sudoku"
    checksums = {name: checkpoint.file_sha256(folder / name) for name in STUDY_CODE}
    return data.sha256(json.dumps(checksums, sort_keys=True).encode())


# ---- The jobs ----


def link_main_models():
    """Give the runs folder of the study links to the folders of `search_2` and the frozen model."""
    for name in MAIN_MODELS:
        link = run_training.RUNS / name
        if not link.is_symlink():
            link.symlink_to(os.path.relpath(small_data.MAIN_RUNS / name, run_training.RUNS))


def check_search_2():
    """Make sure that `search_2` is the model of its selection score. If not, raise an error."""
    job = evaluate.read_json(small_data.MAIN_RUNS / "scores" / SEARCH_2_SCORE / "job.json")
    checksum = checkpoint.file_sha256(run_training.RUNS / SEARCH_2)
    if job["model"] != SEARCH_2 or job["model_sha256"] != checksum:
        raise ValueError(f"{SEARCH_2} is not the model of {SEARCH_2_SCORE}.")


def make_job(kind, model, limit, test_sha256=None, draw=None):
    """Return the job of one score. `limit` is the largest number of passes.

    The values are the values of the jobs of the main evaluator, with the checksum of the study
    code. A score of training puzzles also has the rows of its draw.
    """
    path = run_training.RUNS / model
    checksum = checkpoint_sha256 = checkpoint.file_sha256(path)
    if model == evaluate.FROZEN_WEIGHTS:
        record = evaluate.read_json(path.parent / "frozen.json")
        if record["weights_sha256"] != checksum:
            raise ValueError("The frozen weights are different from the weights of the freeze.")
        checkpoint_sha256 = record["checkpoint_sha256"]
    elif not run_training.is_complete(path):
        raise ValueError(f"{model} is not the last checkpoint of a complete run.")
    job = {
        "kind": kind,
        "model": model,
        "model_sha256": checksum,
        "checkpoint_sha256": checkpoint_sha256,
        "passes": [count for count in evaluate.saved_passes(2) if count <= limit],
        "batch_size": evaluate.BATCH_SIZE,
        "compare": None,
        "approved": APPROVAL if kind == "test" else None,
        "test_sha256": test_sha256,
        "versions": evaluate.versions(),
        "score_code_sha256": evaluate.score_code_sha256(),
        "study_code_sha256": study_code_sha256(),
    }
    return job if draw is None else job | {"draw": draw}


def code_test_jobs():
    """Return the job of the test of the score code."""
    return [make_job("confirmation", evaluate.FROZEN_WEIGHTS, max(CODE_TEST))]


def study_jobs():
    """Return the jobs of the scores of the study, in their order."""
    main_scores = small_data.MAIN_RUNS / "scores"
    test_sha256 = evaluate.read_json(main_scores / OFFICIAL_SCORES["test"] / "result.json")
    finals = [f"{name}/{FINAL}" for name in RUN_NAMES]
    jobs = [make_job("confirmation", model, LIMITS["confirmation"]) for model in finals]
    jobs.append(make_job("confirmation", SEARCH_2, LIMITS["confirmation"]))
    for name, model in zip(RUN_NAMES, finals, strict=True):
        draw = evaluate.read_json(run_training.RUNS / name / "draw.json")["rows"]
        jobs.append(make_job("training", model, LIMITS["training"], draw=draw))
    for model in [*finals, SEARCH_2]:
        jobs.append(make_job("test", model, LIMITS["test"], test_sha256["test_sha256"]))
    return jobs


def complete_score(job):
    """Return the folder of a complete score of the study with this job, or None."""
    for path in sorted(run_training.RUNS.joinpath("scores").glob("*/result.json")):
        if evaluate.read_json(path.parent / "job.json") == job:
            return path.parent
    return None


def code_test_problem(folder):
    """Return the problem of a complete test of the score code, or None."""
    result = evaluate.read_json(folder / "result.json")
    counts = dict(zip(result["passes"], result["groups"]["overall"]["solved"], strict=True))
    found = {count: counts.get(count) for count in CODE_TEST}
    if found != CODE_TEST:
        return f"The test of the score code gave {found}, and not {CODE_TEST}."
    return None


# ---- The scores ----


def budget_problem(hours, job):
    """Return the reason to stop if the score can take the total above the limit, or None."""
    # Only the test of the score code uses the official model.
    code_test = job["model"] == evaluate.FROZEN_WEIGHTS
    estimate = CODE_TEST_HOURS if code_test else HOURS[job["kind"]]
    if hours + estimate > run_training.LIMIT_HOURS:
        used = f"The jobs used {hours:.2f} of {run_training.LIMIT_HOURS} hours."
        return f"{used} The next score can use {estimate} hours."
    return None


def run_scores(jobs, args, report, lock, stops):
    """Do each score in its own process. Return the exit code of the script and the folders.

    This is `evaluate.run_scores` with the worker of the study.
    """
    folders, names = evaluate.command_folders(jobs)
    evaluate.record_ends()  # The script can die after a score is complete.
    for folder in folders:
        if (folder / "result.json").exists():
            report.message(f"{folder.name}: The score is complete. The script skips it.")
            continue
        hours, job = report.status["hours"], evaluate.read_json(folder / "job.json")
        reason = run_training.early_stop(hours, stops) or budget_problem(hours, job)
        code, killed = None, False
        if reason is None:
            event = "continue" if evaluate.in_ledger("start", folder) else "start"
            evaluate.add_to_ledger(event, folder)
            command = [*WORKER, str(folder)]
            for name in ("train", "split", "test", "runs"):
                command += [f"--{name}", str(getattr(args, name))]
            code, reason, killed = run_training.run_job(
                folder.name,
                command,
                report,
                lock,
                stops,
                log=folder / "speed.jsonl",
                death_signal="KILL",
            )
            evaluate.record_ends()  # A score can also be complete after a stop signal.
        exit_code = run_training.end_job(folder.name, code, reason, killed, report)
        if exit_code is not None:
            return exit_code, folders
        result = evaluate.read_json(folder / "result.json")
        overall, count = result["groups"]["overall"], result["passes"][-1]
        text = f"The model solved {overall['solved'][-1]} of {overall['puzzles']} random puzzles"
        report.message(f"{folder.name}: {text} at {count} passes.")
    names.unlink()
    return 0, folders


def worker(folder, args):
    """Do one score in this process, or continue it. A score of training puzzles uses its draw."""
    job = evaluate.read_json(folder / "job.json")
    if job["study_code_sha256"] != study_code_sha256():
        raise RuntimeError("The study code is different from the job. Start a new command.")
    if "draw" in job:
        evaluate.training_rows = lambda arrays: np.array(job["draw"])
    evaluate.work(folder, args)


def score_main(args, parser):
    """Do the test of the score code. If it gives the planned result, do the scores of the study."""
    small_data.use_study_folder()
    link_main_models()
    check_search_2()
    stops = small_data.stop_signals()
    with small_data.main_lock(parser), run_training.open_report(parser) as (report, lock):
        # A new command does not do a complete score again.
        jobs, code = code_test_jobs(), 0
        folder = complete_score(jobs[0])
        if folder is None:
            code, (folder,) = run_scores(jobs, args, report, lock, stops)
        problem = code_test_problem(folder) if code == 0 else None
        if problem is not None:
            report.message(problem, state="failed")
            code = run_training.FAILED
        elif code == 0:
            # The command gives all jobs to `run_scores`. Thus a new command uses the same folders.
            jobs = study_jobs()
            if any(complete_score(job) is None for job in jobs):
                code, _ = run_scores(jobs, args, report, lock, stops)
            if code == 0:
                report.message("All scores of the study are complete.", state="complete")
    raise SystemExit(code)


# ---- The report ----


def find_score(kind, model):
    """Return the folder of the last complete score of a model in the runs folder of the study."""
    name = "official" if model == evaluate.FROZEN_WEIGHTS else Path(model).parts[0]
    prefix = f"{kind}_{name}_"
    if name != "official":
        prefix += f"{checkpoint.number_of_updates(Path(model))}_"
    folders = run_training.RUNS.joinpath("scores").glob(f"{prefix}run*")
    complete = [folder for folder in folders if (folder / "result.json").exists()]
    if not complete:
        raise FileNotFoundError(f"There is no complete {kind} score of {model}.")
    return max(complete, key=lambda folder: int(folder.name.removeprefix(f"{prefix}run")))


def load_correct(folder, solutions):
    """Return the saved points and the correct answers (saved points, puzzles) of a complete score.

    The counts must be the counts of the result. If not, raise an error.
    """
    job, result = (evaluate.read_json(folder / name) for name in ("job.json", "result.json"))
    parts = []
    for first in range(0, len(solutions), job["batch_size"]):
        with np.load(folder / "batches" / f"{first:07d}.npz") as batch:
            answers = batch["answers"]
        parts.append(solved(answers, solutions[first : first + answers.shape[1]]))
    correct = np.concatenate(parts, axis=1)
    counts = correct[:, : evaluate.FIRST_PUZZLES].sum(axis=1).tolist()
    if counts != result["groups"]["first_10000"]["solved"]:
        raise ValueError(f"The answers of {folder.name} do not give the counts of its result.")
    return job["passes"], correct


def at_points(passes, correct, points):
    """Return the correct answers at these saved points."""
    return correct[[passes.index(count) for count in points]]


def scores(correct, grids, points):
    """Return the scores at the saved points of `correct`, with their 95% margins, in percent."""
    result = analysis.score(correct, grids)
    shares = [100 * count / result["puzzles"] for count in result["solved"]]
    margins = [[100 * end for end in ends] for ends in result["margins"]]
    return result | {"passes": list(points), "percent": shares, "margins": margins}


def difference(first, second, grids):
    """Return the first score minus the second score with its 95% margin, in percentage points."""
    result = analysis.difference(first, second, grids)
    return {"difference": 100 * result["difference"], "margin": [100 * x for x in result["margin"]]}


def statement(differences, text, no_agreement=NO_AGREEMENT):
    """Return the statement of the plan for the two differences, in percentage points."""
    signs = {int(np.sign(value)) for value in differences}
    if len(signs) != 1 or signs == {0}:
        return no_agreement
    direction = "lower" if signs == {-1} else "higher"
    size = "by 3 points or more"
    if min(abs(value) for value in differences) < POINTS:
        size = "by less than 3 points on at least one draw"
    return text.format(direction=direction, size=size)


def save_solved(folder, passes, correct, rows, grids):
    """Save the solved result of each puzzle of a score of the study, with its row and grid."""
    with open(folder / "solved.npz", "wb") as file:
        np.savez(file, passes=np.array(passes), correct=correct, rows=rows, grids=grids)


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def make_report(args):
    """Return the totals of the study. Save the solved result of each puzzle of its scores."""
    arrays, _, _ = split.load_split(args.split, split.PROJECT_SHA256)
    puzzles = data.load_train(args.train)
    finals = {name: f"{name}/{FINAL}" for name in RUN_NAMES}
    models = finals | {"search_2": SEARCH_2, "official": evaluate.FROZEN_WEIGHTS}
    main_scores = small_data.MAIN_RUNS / "scores"

    def all_answers(kind, name, puzzle_set, rows, grids):
        if name == "official":
            folder = main_scores / OFFICIAL_SCORES[kind]
        else:
            folder = find_score(kind, models[name])
        passes, correct = load_correct(folder, puzzle_set.solutions)
        if name != "official":
            save_solved(folder, passes, correct, rows, grids)
        return passes, correct

    # Comparison 1 and run 3: the confirmation set. The group "all" has all 41,704 puzzles.
    rows = arrays["confirmation"]
    grids = arrays["grids"][rows]
    held_out = evaluate.make_set(puzzles, arrays["grids"], rows, arrays["confirmation_random"])
    groups = {name: held_out.groups[name] for name in ("overall", "hardest_lists")}
    groups["all"] = np.ones(len(rows), bool)
    random = groups["overall"]
    confirmation, figure = {}, {}
    for name in models:
        passes, correct = all_answers("confirmation", name, held_out, rows, grids)
        confirmation[name] = at_points(passes, correct, REPORT_PASSES)
        figure[name] = {"passes": passes, "percent": (100 * correct[:, random].mean(1)).tolist()}
    last = len(REPORT_PASSES) - 1
    table_1 = {
        name: {
            group: scores(correct[:, mask], grids[mask], REPORT_PASSES)
            for group, mask in groups.items()
        }
        for name, correct in confirmation.items()
    }
    final = {name: correct[last] for name, correct in confirmation.items()}
    differences_1 = {
        name: difference(final[name][random], final["search_2"][random], grids[random])
        for name in ("run_1", "run_2")
    }
    run_3 = {
        group: difference(final["run_3"][mask], final["run_1"][mask], grids[mask])
        for group, mask in groups.items()
    }

    # The training puzzles of each run, against the random part of the confirmation set.
    training = {}
    for name in RUN_NAMES:
        draw = np.array(evaluate.read_json(run_training.RUNS / name / "draw.json")["rows"])
        draw_set = evaluate.make_set(puzzles, arrays["grids"], draw, np.ones(len(draw), bool))
        draw_grids = arrays["grids"][draw]
        passes, correct = all_answers("training", name, draw_set, draw, draw_grids)
        correct = at_points(passes, correct, REPORT_PASSES)
        gap, _ = analysis.share_gap(
            correct[last], draw_grids, confirmation[name][last][random], grids[random]
        )
        # The gap and its margin are in percentage points, as the other differences.
        gap["difference"] = None if gap["difference"] is None else 100 * gap["difference"]
        gap["margin"] = None if gap["margin"] is None else [100 * end for end in gap["margin"]]
        training[name] = {"scores": scores(correct, draw_grids, REPORT_PASSES), "gap_at_4096": gap}

    # Comparison 2: the test set.
    test_sha256 = evaluate.read_json(main_scores / OFFICIAL_SCORES["test"] / "result.json")
    test, _ = evaluate.load_set("test", args, test_sha256["test_sha256"])
    test_grids = grid_numbers(test.solutions)
    order = np.random.Generator(np.random.PCG64(evaluate.TEST_ORDER_SEED))
    test_rows = order.permutation(len(test.clues))
    table_2 = {}
    for name in models:
        if name == "official":
            passes, correct = load_correct(main_scores / OFFICIAL_SCORES["test"], test.solutions)
        else:
            folder = find_score("test", models[name])
            passes, correct = load_correct(folder, test.solutions)
            save_solved(folder, passes, correct, test_rows, test_grids)
        correct = at_points(passes, correct, TEST_REPORT_PASSES)
        table_2[name] = scores(correct, test_grids, TEST_REPORT_PASSES)
    differences_2 = {
        name: table_2[name]["percent"][0] - TRM_SCORE for name in ("run_1", "run_2")
    }

    curves = {name: read_lines(run_training.RUNS / name / "progress.jsonl") for name in RUN_NAMES}
    curves["search_2"] = read_lines(small_data.MAIN_RUNS / "search_2" / "progress.jsonl")
    return {
        "comparison_1": {
            "confirmation": table_1,
            "figure": figure,
            "differences_at_4096": differences_1,
            "statement": statement([d["difference"] for d in differences_1.values()], STATEMENT_1),
        },
        "comparison_2": {
            "test": table_2,
            "trm_score": TRM_SCORE,
            "differences_at_358": differences_2,
            "statement": statement(list(differences_2.values()), STATEMENT_2, NO_AGREEMENT_2),
        },
        "run_3_minus_run_1_at_4096": run_3,
        "training_puzzles": training,
        "curves": curves,
    }


# ---- The command ----


def main():
    parser = argparse.ArgumentParser(description="Do the scores and the report of the study.")
    parser.add_argument("command", choices=("score", "report", "worker"))
    parser.add_argument("folder", nargs="?", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--train", type=Path, default=REPO_DIR / "data" / "train.csv")
    parser.add_argument("--split", type=Path, default=REPO_DIR / "data" / "split")
    parser.add_argument("--test", type=Path, default=REPO_DIR / "data" / "test.csv")
    parser.add_argument("--runs", type=Path, default=small_data.RUNS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command == "worker":
        run_training.RUNS = args.runs.resolve()
        worker(args.folder, args)
    elif args.command == "score":
        score_main(args, parser)
    else:
        run_training.RUNS = small_data.RUNS
        report = make_report(args)
        write_json(small_data.RUNS / "report.json", report)
        for part in ("comparison_1", "comparison_2"):
            print(report[part]["statement"])


if __name__ == "__main__":
    main()
