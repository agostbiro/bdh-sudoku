"""This module makes the public results from the files of the scripts, and loads them.

This command reads the files of the training runs and the scores in `runs/`, and `train.csv` and
the split in `data/`. It uses only the central processing unit (CPU). It starts no training and no
score:

    python -m bdh_sudoku.results

It writes `results/results.json` and `results/checksums.json`. They have only totals and margins,
and no result of one puzzle. Notebook 2 (`notebooks/results.ipynb`) reads only these files. If
`results/decisions.json` exists, the results also have the decisions of the project owner. Each
decision has the keys `date`, `answer` ("yes" or "no"), `reason` and `evidence`:

- `search_end`: the search ended before all three search runs and their scores were complete.
- `final_run`: the final run of the winner starts.
- `extra_training`: there is extra training. This decision can also have the key `plan`, with the
  settings, the length and the rule to keep or drop the model of each run. If its rule selects an
  extra model as the official model, the key `official` has the name of its run.
- `official_test`: the official test starts.

The rules of the choice:

- The search model with the most solved random selection puzzles at 4,096 passes is the winner. If
  two models are equal, the model with fewer layers wins. A model is the last checkpoint of a
  complete run with a complete selection score.
- If the model of the final run solves at least as many random selection puzzles, it is the
  official model. If not, or if it has no complete selection score, the search model of the winner
  is the official model. The decision about extra training can select an extra model. The frozen
  model must be the model of these rules.

The results use the first complete score of each model on each set. The comparisons of the frozen
model use the selection score of the freeze. The order of the commands after the choice is:

1. `python -m bdh_sudoku.evaluate freeze NAME` freezes the official model.
2. `python -m bdh_sudoku.results --freeze` saves the checksums of the analysis code and the error
   analysis of the official model on the selection set. It needs the training score of this model.
   It also writes the results.
3. `python -m bdh_sudoku.evaluate repeat` and `python -m bdh_sudoku.evaluate confirmation`.

After step 2, the results command stops if the analysis code or this error analysis changed. A
confirmation score needs step 2.

The command writes the files in `results/` of the repo by default. A score job stops if the work
tree changes during its command. Thus do not write the results in a work tree where the evaluation
script is active.
"""

import argparse
import copy
import itertools
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

from bdh_sudoku import analysis, checkpoint, data, evaluate, run_training, split, train
from bdh_sudoku.model import LAYER_COUNTS
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.propagation import fill_cells
from bdh_sudoku.records import write_json
from bdh_sudoku.score import solved

RESULTS_FOLDER = REPO_DIR / "results"
RESULTS_FILE, CHECKSUMS = "results.json", "checksums.json"
DECISIONS = ("search_end", "final_run", "extra_training", "official_test")
SEARCH_RUNS = {layers: f"search_{layers}" for layers in LAYER_COUNTS}
FROZEN_ANALYSIS = "frozen_analysis.json"  # In `runs/`.

# The files that select the inputs of the analysis and calculate it. The freeze saves their
# checksums.
ANALYSIS_CODE = ("analysis.py", "propagation.py", "results.py")
LOSS_UPDATES = 500  # Each point of the loss curve is the mean of this number of updates.
LONGEST_GAP = 60  # A longer time in seconds between two GPU readings of a job is not work.


def read_json(path):
    return json.loads(path.read_text())


def read_lines(path):
    """Return the values of a file with one value in each line. Use only complete lines."""
    text = path.read_text() if path.exists() else ""
    return [json.loads(line) for line in text.split("\n")[:-1]]


def file_checksums(folder, names):
    """Return the checksum of each file. The keys are the paths in the repo."""
    return {f"src/bdh_sudoku/{name}": checkpoint.file_sha256(folder / name) for name in names}


def analysis_code():
    """Return the checksums of the files of the analysis definitions."""
    return file_checksums(REPO_DIR / "src" / "bdh_sudoku", ANALYSIS_CODE)


def current_code():
    """Return the checksums of the code that makes and shows the results, without the score code."""
    names = (*ANALYSIS_CODE, "report.py")
    return file_checksums(REPO_DIR / "src" / "bdh_sudoku", names)


def score_files_sha256(checksums):
    """Return one checksum for the files of the score code, without the locked packages."""
    files = {name: value for name, value in checksums.items() if name != "requirements.lock"}
    return data.sha256(json.dumps(files, sort_keys=True).encode())


def job_score_files(job):
    """Return the `score_files_sha256` of a score from the files of its commit.

    The checksum of the job also has `requirements.lock`. If it does not agree with the files of the
    commit, raise an error.
    """

    def git_file(name):
        command = ["git", "--no-optional-locks", "show", f"{job['versions']['commit']}:{name}"]
        return subprocess.run(command, cwd=REPO_DIR, stdout=subprocess.PIPE, check=True).stdout

    files = {name: data.sha256(git_file(name)) for name in evaluate.code_checksums()}
    if data.sha256(json.dumps(files, sort_keys=True).encode()) != job["score_code_sha256"]:
        raise ValueError("The score code of a job is not the code of its commit.")
    return score_files_sha256(files)


# ---- The training runs ----


def job_hours(readings):
    """Return the GPU hours of each job. The scripts read the GPU about each 15 seconds."""
    hours, last = {}, {}
    for reading in readings:
        name, time = reading["run"], datetime.fromisoformat(reading["time"])
        seconds = (time - last[name]).total_seconds() if name in last else LONGEST_GAP + 1
        hours[name] = hours.get(name, 0) + (seconds / 3600 if seconds <= LONGEST_GAP else 0)
        last[name] = time
    return hours


def training_run(name):
    """Return the settings, the state, the loss and the progress scores of a run, or None.

    A branch also has the log of the run that it continues. The results use only its own updates,
    and its progress score at the start.
    """
    folder = run_training.RUNS / name
    if not (folder / "settings.json").exists():
        return None
    saved = read_json(folder / "settings.json")
    settings, branch = saved["settings"], saved["branch"]
    start = 0 if branch is None else checkpoint.number_of_updates(Path(branch["start"]))
    lines = [line for line in read_lines(folder / "train.jsonl") if line["update"] > start]
    loss = []
    for _, group in itertools.groupby(lines, key=lambda line: (line["update"] - 1) // LOSS_UPDATES):
        group = list(group)
        loss.append(
            {
                "update": group[-1]["update"],
                "loss": sum(line["loss"] for line in group) / len(group),
                "rate": group[-1]["rate"],
            }
        )
    progress = [line for line in read_lines(folder / "progress.jsonl") if line["update"] >= start]
    return {
        "layers": settings["layers"],
        "start": start,
        "decay_start": settings["decay_start"],
        "updates": settings["updates"],
        "complete_updates": lines[-1]["update"] if lines else start,
        "loss": loss,
        "progress": progress,
    }


def last_checkpoint(name, run):
    """Return the path of the checkpoint at the end of a run."""
    return f"{name}/named/update_{run['updates']:08d}.pt"


# ---- The scores ----


def source_classes(names):
    """Return the score groups of each source, other than `overall` (see `bdh_sudoku.split`)."""
    classes = []
    for name in names:
        members = {
            "forum_hardest": "forum_hardest" in name,
            "hardest_lists": name in split.HARDEST_LISTS,
        }
        classes.append(tuple(group for group, member in members.items() if member))
    return classes


def complete_scores():
    """Return the job, the result and the folder of each complete score, from the first run."""
    folders = [path.parent for path in evaluate.scores_folder().glob("*/result.json")]
    folders.sort(key=lambda folder: int(folder.name.rpartition("_run")[2]))
    return [(read_json(f / "job.json"), read_json(f / "result.json"), f) for f in folders]


def first_score(scores, kind, **values):
    """Return the first complete score of this kind whose job has these values, or None."""
    for job, result, folder in scores:
        if job["kind"] == kind and all(job[key] == value for key, value in values.items()):
            return job, result, folder
    return None



def score_record(job, result, folder):
    """Return the public values of a score. The groups have no margins."""
    versions = {key: job["versions"][key] for key in ("commit", "gpu", "driver", "pytorch")}
    return {
        "score": folder.name,
        "set": job["kind"],
        "model": job["model"],
        "checkpoint_sha256": job["checkpoint_sha256"],
        "score_files_sha256": job_score_files(job),
        "versions": versions,
        "passes": result["passes"],
        "groups": copy.deepcopy(result.get("groups")),  # The caller can add margins.
    }


def read_score(found, puzzles, arrays):
    """Return the public record of a score, the solved puzzles and the random puzzles.

    The solved puzzles (saved points, n) are for all puzzles of the set. The random puzzles are a
    `Scored`. The groups of the public record have margins, but not `first_10000`.
    """
    job, result, folder = found
    kind, passes = job["kind"], result["passes"]
    if passes != job["passes"]:
        raise ValueError(f"The passes of {folder.name} are not the passes of its job.")
    rows = evaluate.training_rows(arrays) if kind == "training" else arrays[kind]
    random = arrays.get(f"{kind}_random", np.ones(len(rows), dtype=bool))
    puzzles_of_set = evaluate.make_set(puzzles, arrays["grids"], rows, random)
    answers = evaluate.load_answers(folder, passes, len(rows))
    if evaluate.group_counts(answers, puzzles_of_set) != result["groups"]:
        raise ValueError(f"The answers of {folder.name} do not agree with its result.")
    correct = solved(answers, puzzles_of_set.solutions)
    grids = arrays["grids"][rows]
    record = score_record(job, result, folder)
    for name, mask in puzzles_of_set.groups.items():
        if name != "first_10000":
            record["groups"][name] = analysis.score(correct[:, mask], grids[mask])

    confidences = np.concatenate(
        [
            np.load(folder / "batches" / f"{first:07d}.npz")["confidences"][-1]
            for first in range(0, len(rows), evaluate.BATCH_SIZE)
        ]
    )
    chosen = puzzles_of_set.groups["overall"]
    per_grid = np.bincount(arrays["grids"])
    scored = analysis.Scored(
        passes=passes,
        correct=correct[:, chosen],
        answers=answers[-1, chosen],
        before=answers[-2, chosen],
        confidences=confidences[chosen],
        clues=puzzles_of_set.clues[chosen],
        solutions=puzzles_of_set.solutions[chosen],
        rows=rows[chosen],
        grids=grids[chosen],
        grid_puzzles=per_grid[grids[chosen]],
        ratings=puzzles.ratings[rows[chosen]],
        sources=puzzles.sources[rows[chosen]],
        source_names=puzzles.source_names,
        source_classes=source_classes(puzzles.source_names),
    )
    return record, correct, scored


def progress_end(record, correct, arrays, run):
    """Return the selection score at the passes of the progress scores, on the progress puzzles."""
    settings = read_json(run_training.RUNS / Path(record["model"]).parts[0] / "settings.json")
    settings = settings["settings"]
    rows = arrays["selection"]
    progress = np.isin(rows, train.progress_rows(arrays, settings["progress_puzzles"]))
    point = record["passes"].index(settings["progress_passes"])
    return {
        "update": run["updates"],
        "passes": settings["progress_passes"],
        "solved": int(correct[point, progress].sum()),
        "puzzles": int(progress.sum()),
    }


# ---- The choice ----


def choose_winner(solved_puzzles):
    """Return the number of layers of the winner. `solved_puzzles` has a number for each layers."""
    return max(solved_puzzles, key=lambda layers: (solved_puzzles[layers], -layers))


def choose_official(winner_solved, final_solved):
    """Return "final" or "search" for the official model. `final_solved` can be None."""
    return "final" if final_solved is not None and final_solved >= winner_solved else "search"


def load_decisions(path):
    """Return the decisions of the project owner. If the file has a wrong form, raise an error."""
    decisions = read_json(path) if path.exists() else {}
    keys = {"date", "answer", "reason", "evidence"}
    for name, decision in decisions.items():
        extra = {"plan", "official"} if name == "extra_training" else set()
        if name not in DECISIONS or not keys <= decision.keys() <= keys | extra:
            raise ValueError(f"The decision {name} has a wrong name or wrong keys.")
        if decision["answer"] not in ("yes", "no"):
            raise ValueError(f"The answer of {name} must be yes or no.")
    return decisions


def freeze_analysis(puzzles, arrays, decisions):
    """Save the checksums of the analysis code and the selection analysis of the official model.

    Return the results. The frozen model needs its complete training score. If the confirmation
    score started or the analysis has a freeze, raise an error.
    """
    frozen = evaluate.load_frozen()
    path = run_training.RUNS / FROZEN_ANALYSIS
    if path.exists():
        raise FileExistsError(f"{path} exists. The analysis code has a freeze.")
    if list(evaluate.scores_folder().glob("confirmation_*")):
        raise ValueError("The confirmation score started. The freeze must come before it.")
    results = make_results(puzzles, arrays, decisions)
    selection = results["analyses"][-1]
    if selection["model"] != frozen["checkpoint"] or selection["training_score"] is None:
        raise ValueError("The frozen model needs its selection analysis with a training score.")
    record = {
        "time": run_training.utc_time(),
        "weights_sha256": frozen["weights_sha256"],
        "code": analysis_code(),
        "selection_analysis": selection,
    }
    write_json(path, record)
    return results | {"analysis_freeze": {key: record[key] for key in ("time", "code")}}


def check_frozen_analysis(analyses, confirmation):
    """Return the time and the code of the analysis freeze, or None.

    If the analysis code or the selection analysis of the official model changed after the freeze,
    raise an error. A confirmation score needs the freeze.
    """
    path = run_training.RUNS / FROZEN_ANALYSIS
    if not path.exists():
        if confirmation is not None:
            raise ValueError("The confirmation score needs a freeze of the analysis code first.")
        return None
    record = read_json(path)
    if record["code"] != analysis_code():
        raise ValueError("The analysis code changed after its freeze.")
    selection = [values for values in analyses if values["set"] == "selection"][-1]
    if json.loads(json.dumps(selection)) != record["selection_analysis"]:
        raise ValueError("The selection analysis of the official model changed after its freeze.")
    return {key: record[key] for key in ("time", "code")}


# ---- All results ----


def choose(models, decisions, frozen):
    """Return the winner, the final run, the official model and the differences of the models.

    The values are None until the search is complete, or until it ended early.
    """

    def solved_at_end(name):
        return models[name]["record"]["groups"]["overall"]["solved"][-1]

    complete = {layers: name for layers, name in SEARCH_RUNS.items() if name in models}
    search_end = decisions.get("search_end", {}).get("answer") == "yes"
    choice = {"complete": len(complete) == len(SEARCH_RUNS) or search_end}
    choice |= dict.fromkeys(("winner", "final", "official", "official_rule"))
    choice["differences"] = []
    if not (choice["complete"] and complete):
        return choice

    layers = choose_winner({layers: solved_at_end(name) for layers, name in complete.items()})
    winner, final = SEARCH_RUNS[layers], f"final_{layers}"
    final_solved = solved_at_end(final) if final in models else None
    rule = choose_official(solved_at_end(winner), final_solved)
    official = winner if rule == "search" else final
    extra = decisions.get("extra_training", {})
    if extra.get("answer") == "yes" and "official" in extra:
        official, rule = extra["official"], "extra"
        if official not in models:
            raise ValueError(f"The extra model {official} has no complete selection score.")
    if frozen is not None and Path(frozen["checkpoint"]).parts[0] != official:
        raise ValueError("The frozen model is not the model of the rule.")
    choice |= {"winner": winner, "final": final, "official": official, "official_rule": rule}

    pairs = list(itertools.combinations(complete.values(), 2))
    pairs += [(final, winner)] if final in models else []
    for first, second in pairs:
        scored = [models[name]["scored"] for name in (first, second)]
        values = analysis.difference(~scored[0].failures, ~scored[1].failures, scored[0].grids)
        choice["differences"].append({"first": first, "second": second} | values)
    return choice


def read_models(scores, puzzles, arrays, frozen):
    """Return the state of each training run, and the models with a complete selection score.

    A run counts only if the last checkpoint has all updates of the run and the last progress
    score. The selection score must be for this checkpoint file.
    """
    runs, models = {}, {}
    names = {path.parent.name for path in run_training.RUNS.glob("*/settings.json")}
    for name in sorted(names | set(SEARCH_RUNS.values())):
        runs[name] = run = training_run(name)
        path = run and run_training.RUNS / last_checkpoint(name, run)
        if run is None or not path.exists() or not run_training.is_complete(path):
            continue
        sha256 = checkpoint.file_sha256(path)
        found = first_score(scores, "selection", checkpoint_sha256=sha256)
        if found is not None:
            record, correct, scored = read_score(found, puzzles, arrays)
            record["progress_end"] = progress_end(record, correct, arrays, run)
            models[name] = {"record": record, "scored": scored}
    return runs, models


def frozen_record(scores, frozen):
    """Return the public values of the freeze, with the score files of its selection score.

    The comparisons of the frozen model use this score.
    """
    found = [score for score in scores if score[2].name == frozen["score"]]
    if not found:
        raise ValueError(f"The selection score {frozen['score']} of the freeze is not complete.")
    record = {key: frozen[key] for key in ("checkpoint", "weights_sha256", "score")}
    return record | {"score_files_sha256": job_score_files(found[0][0])}


def make_results(puzzles, arrays, decisions):
    """Return the public results. `puzzles` has all puzzles of `train.csv`."""
    scores = complete_scores()
    frozen = evaluate.load_frozen() if (run_training.RUNS / "frozen").exists() else None
    confirmation = None
    if frozen is not None:
        sha256 = frozen["checkpoint_sha256"]
        confirmation = first_score(scores, "confirmation", checkpoint_sha256=sha256)
    runs, models = read_models(scores, puzzles, arrays, frozen)
    choice = choose(models, decisions, frozen)

    random_rows = arrays["selection"][arrays["selection_random"]]
    filled = fill_cells(puzzles.clues[random_rows], locked_candidates=True)
    total = run_training.RUNS / "total_hours.json"
    results = {
        "made_up": False,
        "data": {
            "dataset": data.DATASET,
            "revision": data.REVISION,
            "train_sha256": data.TRAIN_SHA256,
        },
        "code": current_code(),
        "score_files_sha256": score_files_sha256(evaluate.code_checksums()),
        "decisions": decisions,
        "runs": runs,
        "models": {name: model["record"] for name, model in models.items()},
        "choice": choice,
        "frozen": frozen and frozen_record(scores, frozen),
        "simple_rules": {
            "puzzles": len(random_rows),
            "solved": int((filled > 0).all(axis=1).sum()),
        },
        "hours": {
            "jobs": job_hours(read_lines(run_training.RUNS / "monitor" / "gpu.jsonl")),
            "total": read_json(total)["hours"] if total.exists() else 0,
        },
    }
    results |= error_analyses(scores, models, choice, confirmation, puzzles, arrays)
    results["analysis_freeze"] = check_frozen_analysis(results["analyses"], confirmation)
    return results | official_scores(scores, frozen)


def table_rows(puzzles, arrays):
    """Return the public rows of the sources, and the rows of the source conclusion.

    The rows come from the random puzzles of both held-out sets and the fixed training sample (see
    `analysis.public_rows`). The source conclusion uses the rows with at least `SMALLEST_BIN`
    puzzles in both held-out sets. If a public row and a published group of a held-out set differ by
    one puzzle, raise an error.
    """
    sets = {}
    for name in ("selection", "confirmation"):
        rows, random = arrays[name], arrays[f"{name}_random"]
        groups = evaluate.make_set(puzzles, arrays["grids"], rows, random).groups
        sets[name] = (puzzles.sources[rows], random, groups)
    populations = [sources[random] for sources, random, _ in sets.values()]
    populations.append(puzzles.sources[evaluate.training_rows(arrays)])
    public = analysis.public_rows(populations, source_classes(puzzles.source_names))
    for name, (sources, random, groups) in sets.items():
        for row in public:
            in_row = random & np.isin(sources, row)
            for group, mask in groups.items():
                if (in_row ^ mask).sum() == 1:
                    raise ValueError(
                        f"In the {name} set, a row of sources and the group {group} differ by one "
                        "puzzle. The result of this puzzle must not be public."
                    )
    counts = [np.bincount(values, minlength=len(puzzles.source_names)) for values in populations]
    smallest = analysis.SMALLEST_BIN
    eligible = [row for row in public if min(c[row].sum() for c in counts[:2]) >= smallest]
    return public, eligible


def error_analyses(scores, models, choice, confirmation, puzzles, arrays):
    """Return the error analyses and their comparison (questions 1 to 10).

    The first analysis is for the winner. If the official model is different, the second analysis
    is for the official model. Both use the selection set. The final analysis uses the
    confirmation set.
    """

    def training_score(name):
        sha256 = models[name]["record"]["checkpoint_sha256"]
        found = first_score(scores, "training", checkpoint_sha256=sha256)
        if found is None:
            return None, None
        record, _, scored = read_score(found, puzzles, arrays)
        record["groups"] = {"overall": record["groups"]["overall"]}  # The other groups are small.
        return record, scored

    winner, official = choice["winner"], choice["official"]
    rows, conclusion_rows = table_rows(puzzles, arrays)
    analyses = []
    for kind, name in (("first", winner), ("official", official)):
        if name is None or (kind == "official" and name == winner):
            continue
        record, training = training_score(name)
        analyses.append(
            {"kind": kind, "set": "selection", "model": models[name]["record"]["model"]}
            | {"training_score": record}
            | analysis.error_analysis(models[name]["scored"], rows, training, conclusion_rows)
        )
    comparison = None
    if confirmation is not None:
        record, correct, scored = read_score(confirmation, puzzles, arrays)
        training_record, training = training_score(official)
        passes = record["passes"]
        changed = analysis.points_changed(
            scored.correct, passes.index(2_048), passes.index(4_096)
        )
        analyses.append(
            {"kind": "final", "set": "confirmation", "model": record["model"]}
            | {"training_score": training_record, "score": record, "more_passes": changed}
            | analysis.error_analysis(scored, rows, training, conclusion_rows)
        )
        comparison = analysis.compare_conclusions(
            analyses[-2]["conclusions"], analyses[-1]["conclusions"]
        )
    shared = None
    if winner and all(name in models for name in SEARCH_RUNS.values()):
        failures = {name: models[name]["scored"].failures for name in SEARCH_RUNS.values()}
        shared = analysis.shared_failures(failures)
    return {"analyses": analyses, "shared_failures": shared, "comparison": comparison}


def official_scores(scores, frozen):
    """Return the test score and the comparisons of the frozen model, or None for each."""
    result = dict.fromkeys(("test", "repeat", "symmetry", "more_passes"))
    if frozen is None:
        return result
    for kind in result:
        compare = {} if kind == "test" else {"compare": frozen["score"]}
        found = first_score(scores, kind, checkpoint_sha256=frozen["checkpoint_sha256"], **compare)
        if found is not None:
            job, values, folder = found
            if values["passes"] != job["passes"] or values.get("test_sha256") != job["test_sha256"]:
                raise ValueError(f"The result of {folder.name} does not agree with its job.")
            record = score_record(job, values, folder)
            # The test result also has the checksum of the test file and the shared grids.
            record |= {key: value for key, value in values.items() if key != "groups"}
            result[kind] = record
    return result


# ---- The public files ----


def save_results(folder, results):
    """Save the results and their checksum."""
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=1, allow_nan=False) + "\n"
    (folder / RESULTS_FILE).write_text(text)
    checksums = {RESULTS_FILE: data.sha256(text.encode())}
    (folder / CHECKSUMS).write_text(json.dumps(checksums, indent=1) + "\n")


def load_results(folder=RESULTS_FOLDER):
    """Return the public results. If a checksum or the code is not correct, raise an error."""
    content = (folder / RESULTS_FILE).read_bytes()
    if data.sha256(content) != read_json(folder / CHECKSUMS)[RESULTS_FILE]:
        raise ValueError(f"{RESULTS_FILE} does not have the checksum in {CHECKSUMS}.")
    results = json.loads(content)
    source = {"dataset": data.DATASET, "revision": data.REVISION, "train_sha256": data.TRAIN_SHA256}
    if results["data"] != source and not results["made_up"]:  # Made-up results use made-up data.
        raise ValueError("The results are not for the dataset of this code.")
    if results["code"] != current_code():
        raise ValueError("The code of the results is different. Make the results again.")
    expected = score_files_sha256(evaluate.code_checksums())
    records = [*results["models"].values()]
    records += [a.get(key) for a in results["analyses"] for key in ("training_score", "score")]
    records += [results[kind] for kind in ("test", "repeat", "symmetry", "more_passes")]
    records.append(results["frozen"])
    if any(record and record["score_files_sha256"] != expected for record in records):
        raise ValueError("A score used different score code. The notebook cannot show it.")
    return results


def main():
    parser = argparse.ArgumentParser(description="Make the public results from the saved files.")
    parser.add_argument("--train", type=Path, default=REPO_DIR / "data" / "train.csv")
    parser.add_argument("--split", type=Path, default=REPO_DIR / "data" / "split")
    parser.add_argument("--runs", type=Path, default=run_training.RUNS)
    parser.add_argument("--out", type=Path, default=RESULTS_FOLDER)
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="save the checksums of the analysis code and the analysis of the official model",
    )
    args = parser.parse_args()
    run_training.RUNS = args.runs.resolve()  # The functions of the scripts also use it.
    decisions = load_decisions(args.out / "decisions.json")
    arrays, _, _ = split.load_split(args.split, split.PROJECT_SHA256)
    puzzles = data.load_train(args.train)
    make = freeze_analysis if args.freeze else make_results
    save_results(args.out, make(puzzles, arrays, decisions))
    print(f"The results are in {args.out / RESULTS_FILE}.")


if __name__ == "__main__":
    main()
