"""The tables, the figures and the texts of notebook 2.

Each function gets the public results of `bdh_sudoku.results`. The function `show` shows Markdown
text and figures in the notebook. The other functions return text, or a figure with its caption.
The text uses only the values of the results. A share is a number of puzzles divided by a number of
puzzles. A difference of two shares is in points: one point is 1%.
"""

import io
import math
import platform
import re
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, StrMethodFormatter

from bdh_sudoku import analysis
from bdh_sudoku.model import NEURONS, D
from bdh_sudoku.results import LOSS_UPDATES, SEARCH_RUNS
from bdh_sudoku.score import TRM_MULTIPLY_ADDS, TRM_PASSES
from bdh_sudoku.train import LOSS_STEPS

MAIN_POINTS = (TRM_PASSES, 1_024, 2_048, 4_096)  # And the calculation match.
SETS = ("selection", "confirmation", "test")
COLORS = {"search_1": "#1b6ca8", "search_2": "#d1495b", "search_4": "#2a9d8f"}
SET_COLORS = {"selection": "#1b6ca8", "confirmation": "#d1495b", "test": "#3d3d3d"}
ANALYSIS_NAMES = {
    "first": "First error analysis",
    "official": "First error analysis of the official model",
    "final": "Final error analysis",
}
DECISION_QUESTIONS = {
    "search_end": "Did the search end before all three search runs were complete?",
    "final_run": "Does the final run of the winner start?",
    "extra_training": "Is there extra training?",
    "official_test": "Does the official test start?",
}
SOURCE_RULE = (
    "The conclusion about the sources uses only the rows with at least "
    f"{analysis.SMALLEST_BIN} random puzzles in each held-out set."
)
MADE_UP = (
    "**These results are made up.** They only test this notebook. They are not results of a "
    "trained model, and they do not use the dataset."
)


# ---- Numbers ----


def share(part, whole):
    """Return a share in percent. If the whole is zero, there is no value."""
    return f"{100 * part / whole:.1f}%" if whole else "no value"


def count(part, whole):
    """Return "part of whole (share)"."""
    return f"{part:,} of {whole:,} ({share(part, whole)})"


def ends(margin, points=False):
    """Return the text of a 95% margin of a share or of a difference."""
    if margin is None:
        return "no margin"
    if points:
        return f"95% margin: {100 * margin[0]:+.1f} to {100 * margin[1]:+.1f} points"
    return f"95% margin: {100 * margin[0]:.1f}% to {100 * margin[1]:.1f}%"


def model_name(path):
    """Return the name of a checkpoint, for example "search_2, update 62,500"."""
    run, _, file = Path(path).parts
    return f"{run}, update {int(Path(file).stem.removeprefix('update_')):,}"


def layers_text(results, name):
    run = results["runs"][name]
    return f"{run['layers']} layer" + ("s" if run["layers"] > 1 else "")


def end_score(record, group="overall"):
    """Return the solved puzzles and the puzzles of a group at the last saved point."""
    values = record["groups"][group]
    return values["solved"][-1], values["puzzles"]


def score_text(record, group="overall", margin=True):
    """Return the score of a group at the last saved point, with its margin."""
    solved, puzzles = end_score(record, group)
    margins = record["groups"][group].get("margins")
    if margin and margins:
        return f"{solved:,} of {puzzles:,} ({share(solved, puzzles)}, {ends(margins[-1])})"
    return count(solved, puzzles)


def hours(results, job):
    value = results["hours"]["jobs"].get(job)
    return "no value" if value is None else f"{value:.1f}"


def conclusion_value(name, value):
    """Return the text of the value of a conclusion."""
    if value is None:
        return "no value"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if name == "passes":
        return f"{value:,} passes"
    return str(value)


def table(header, rows):
    """Return a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def bullets(lines):
    return "\n".join(f"- {line}" for line in lines)


def last_analysis(results):
    """Return the title of the last error analysis, for a sentence, and its values."""
    title, values = analyses(results)[-1]
    return title[0].lower() + title[1:], values


# ---- The notebook output ----


def svg(figure):
    """Return a figure as Scalable Vector Graphics (SVG). The same figure gives the same text.

    Matplotlib gives some parts of the figure an identifier from a checksum of their values. Very
    small differences of these values can change it. Thus these identifiers get numbers in their
    order. A page can show the SVG text of all figures, so the identifiers of two figures must be
    different. Thus each identifier starts with the name of the figure, for example `q5-p1`.
    """
    buffer = io.StringIO()
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "bdh-sudoku"}):
        figure.savefig(buffer, format="svg", metadata={"Date": None})
    text = buffer.getvalue()
    prefix = figure.get_label() or "figure"
    new_names = {}
    for number, name in enumerate(dict.fromkeys(re.findall(r'id="([^"]+)"', text)), 1):
        hashed = re.fullmatch(r"[pm][0-9a-f]{10}", name)
        new_names[name] = f"{prefix}-{name[0]}{number}" if hashed else f"{prefix}-{name}"

    def rename(match):
        return match.group(1) + new_names.get(match.group(2), match.group(2)) + match.group(3)

    # An identifier is in id="...", and a reference is in url(#...) or href="#...".
    return re.sub(r'(id="|url\(#|href="#)([^")]+)([")])', rename, text)


def show(*parts):
    """Show Markdown texts and figures in the notebook. A figure is a pair (figure, caption)."""
    from IPython.display import SVG, Markdown, display

    for part in parts:
        if isinstance(part, str):
            if part:
                display(Markdown(part))
        else:
            figure, caption = part
            display(SVG(svg(figure)))
            display(Markdown(f"*{caption}*"))


def new_figure(results, name, columns=1, rows=1, width=9.0, height=3.6):
    """Return a figure and its axes. A figure of made-up results says so.

    `name` is unique for each figure of the notebook (see `svg`).
    """
    figure = Figure(figsize=(width, height * rows), layout="constrained")
    figure.set_label(name)
    axes = figure.subplots(rows, columns, squeeze=False).ravel()
    if results["made_up"]:
        figure.suptitle("Made-up results", color="#b00020", fontsize=10)
    return figure, axes


def ordered_runs(results):
    """Give the name and the values of each started run: the search runs first."""
    names = sorted(results["runs"], key=lambda name: (not name.startswith("search_"), name))
    for name in names:
        if results["runs"][name] is not None:
            yield name, results["runs"][name]


def update_axis(axes):
    """Show the numbers of updates with a comma for each thousand."""
    axes.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.set_xlabel("Update")


def passes_axis(axes):
    """Show the passes on a logarithmic axis with normal numbers."""
    axes.set_xscale("log", base=2)
    axes.xaxis.set_major_locator(FixedLocator([16, 64, 256, 1_024, 4_096]))
    axes.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.xaxis.set_minor_locator(FixedLocator([]))
    axes.set_xlabel("Layer passes")


def analyses(results):
    """Return the error analyses with their titles. A title gives the name of the checkpoint."""
    found = []
    for values in results["analyses"]:
        path = values["model"]
        if Path(path).parts[0] == "frozen":
            path = results["frozen"]["checkpoint"]
        title = f"{ANALYSIS_NAMES[values['kind']]}: {model_name(path)} ({values['set']} set)"
        found.append((title, values | {"label": f"{Path(path).parts[0]} ({values['set']})"}))
    return found


def multiply_adds(passes):
    """Return the counted multiply-adds of layer passes (see `docs/calculation_match.md`)."""
    cells = 81
    return passes * (3 * cells * D * NEURONS + cells**2 * NEURONS + 4 * cells**2 * D)


# ---- Setup ----


def setup_text(results):
    """Return the versions of the code, the data and the weights, and the state of the results."""
    lines = []
    if results["made_up"]:
        lines.append(MADE_UP)
    data = results["data"]
    dataset = (
        f"Dataset: `{data['dataset']}`, revision `{data['revision']}`. "
        f"The checksum of `train.csv` is `{data['train_sha256']}`."
    )
    if results["made_up"]:
        dataset = "The made-up results use made-up puzzles."
    versions = [
        f"Python {platform.python_version()}, NumPy {np.__version__} and Matplotlib "
        f"{matplotlib.__version__} show these results.",
        dataset,
        "The checksums of the score code, of the analysis code and of the results agree with "
        "this copy of the repo.",
    ]
    frozen = results["frozen"]
    if frozen:
        versions.append(
            f"Official weights: `{model_name(frozen['checkpoint'])}`. The checksum of "
            f"`official.safetensors` is `{frozen['weights_sha256']}`."
        )
    else:
        versions.append("There are no official weights yet.")
    commits = sorted({record["versions"]["commit"] for record in all_scores(results)})
    if commits:
        versions.append(f"The scores used the code of the commits {', '.join(commits)}.")
    return "\n\n".join(lines + [bullets(versions)])


def all_scores(results):
    """Return the public record of each score."""
    records = list(results["models"].values())
    for values in results["analyses"]:
        records += [values.get(key) for key in ("training_score", "score")]
    records += [results[kind] for kind in ("test", "repeat", "symmetry", "more_passes")]
    unique = {}
    for record in records:
        if record:
            unique[record["score"]] = record
    return list(unique.values())


# ---- Summary ----


def confirmation_record(results):
    final = [values for values in results["analyses"] if values["kind"] == "final"]
    return final[0]["score"] if final else None


def official_text(results):
    """Return the text about the official model and the reason for it."""
    choice = results["choice"]
    official, rule = choice["official"], choice["official_rule"]
    if official is None:
        return "There is no official model yet."
    frozen = "" if results["frozen"] else " The model has no freeze yet."
    if rule == "search" and choice["final"] in results["models"]:
        reason = (
            f"It is the search model of the winner. The model of the final run `{choice['final']}` "
            "solved fewer random selection puzzles."
        )
    elif rule == "search" and results["decisions"].get("final_run", {}).get("answer") == "no":
        reason = (
            "It is the search model of the winner. The project owner did not approve the final run."
        )
    elif rule == "search":
        reason = (
            f"It is the search model of the winner. The final run `{choice['final']}` has no "
            "complete selection score."
        )
    elif rule == "final":
        reason = (
            "It is the model of the final run. It solved at least as many random selection puzzles "
            f"as the search model `{choice['winner']}`."
        )
    else:
        reason = "It is an extra model. The recorded rule of the extra training selected it."
    return f"The official model is `{official}`. {reason}{frozen}"


def summary_text(results):
    """Return the summary: the official score, the official model, the winner and the limits."""
    lines = []
    test, confirmation = results["test"], confirmation_record(results)
    if test:
        solved, puzzles = end_score(test)
        lines.append(
            f"**The official model solved {count(solved, puzzles)} test puzzles** with one answer "
            f"at 4,096 passes. This is the exact score for the test file, with no margin. "
            f"{test['training_grids']:,} of its {test['grids']:,} solution grids are also in the "
            "training set."
        )
    if confirmation:
        bold = "" if test else "**"
        lines.append(
            f"{bold}On the confirmation set, the official model solved "
            f"{score_text(confirmation)} random puzzles{bold} at 4,096 passes. The margin "
            "shows the variation across similar grids for fixed weights."
        )
    else:
        lines.append("There is no score of the official model on new puzzles yet.")
    lines.append(official_text(results))
    lines.append(winner_text(results))
    if confirmation is None and results["choice"]["winner"]:
        lines.append(
            "The selection score of the winner can be too high, because the choices used the "
            "same puzzles. The confirmation score will use other puzzles."
        )
    lines.append(
        "Each result is only for the runs of this project. The section Conclusion gives the "
        "limits."
    )
    return "\n\n".join(lines)


def winner_text(results):
    """Return the text about the winner on the selection set."""
    choice = results["choice"]
    winner = choice["winner"]
    if winner is None:
        if choice["complete"]:
            return "The search ended early, and no search run was complete. There is no winner."
        return (
            "The search is not complete. Thus each selection score is preliminary, and there is "
            "no winner yet."
        )
    record = results["models"][winner]
    return (
        f"In this run, the search model with {layers_text(results, winner)} solved the most "
        f"random selection puzzles: {score_text(record)} at 4,096 passes."
    )


# ---- Search ----


def loss_table():
    """Return the settings of the loss for each number of layers."""
    rows = [(layers, *values) for layers, values in LOSS_STEPS.items()]
    return table(("Layers", "`p_max`", "`r_steps`", "`k_group`"), rows)


def search_answer(results):
    """Return the answer of the section about the search."""
    choice = results["choice"]
    if choice["winner"] is None:
        return f"**Answer.** {winner_text(results)}"
    text = f"**Answer.** {winner_text(results)}"
    final = choice["final"]
    if final in results["models"]:
        difference = [v for v in choice["differences"] if v["first"] == final][0]
        text += (
            f" In this run, the score of the final run minus the score of the search model is "
            f"{100 * difference['difference']:+.1f} points ({ends(difference['margin'], True)})."
        )
    else:
        text += " There is no complete selection score of the final run."
    return text


def training_figure(results):
    """Return the figure of the loss and the learning rate of each run."""
    figure, (loss, rate) = new_figure(results, "training", columns=2, width=10)
    for name, run in ordered_runs(results):
        if not run["loss"]:
            continue
        updates = [point["update"] for point in run["loss"]]
        style = {"color": run_color(name), "label": name, "linestyle": run_style(name)}
        loss.plot(updates, [point["loss"] for point in run["loss"]], **style)
        rate.plot(updates, [point["rate"] for point in run["loss"]], **style)
    loss.set(title="Loss", ylabel=f"Mean loss of {LOSS_UPDATES:,} updates")
    loss.set_yscale("log")
    rate.set(title="Learning rate", ylabel="Learning rate")
    for axes in (loss, rate):
        update_axis(axes)
        axes.legend()
        axes.grid(alpha=0.3)
    changes = [
        f"In {name}, the mean loss went from {run['loss'][0]['loss']:.3f} to "
        f"{run['loss'][-1]['loss']:.3f}."
        for name, run in ordered_runs(results)
        if run["loss"]
    ]
    caption = " ".join(["How does the training go?", *changes])
    return figure, caption


def run_color(name):
    layers = name.rpartition("_")[2]
    return COLORS.get(f"search_{layers}", "#6c757d")


def run_style(name):
    return "-" if name.startswith("search_") else "--"


def progress_figure(results):
    """Return the figure of the progress scores of each run."""
    figure, (axes,) = new_figure(results, "progress")
    lasts = []
    for name, run in ordered_runs(results):
        if not run["progress"]:
            continue
        points = [p for p in run["progress"] if p["update"] < run["updates"]]
        end = results["models"].get(name, {}).get("progress_end")
        if end is None and run["progress"][-1]["update"] == run["updates"]:
            end = run["progress"][-1]
        style = {"color": run_color(name), "linestyle": run_style(name)}
        axes.plot(
            [p["update"] for p in points],
            [100 * p["solved"] / p["puzzles"] for p in points],
            marker=".",
            label=name,
            **style,
        )
        if end:
            axes.plot([end["update"]], [100 * end["solved"] / end["puzzles"]], "*", ms=12,
                      color=style["color"])
        last = end or points[-1]
        lasts.append(
            f"In {name}, the last value is {share(last['solved'], last['puzzles'])} at update "
            f"{last['update']:,}."
        )
    axes.set(ylabel="Solved progress puzzles (%)")
    update_axis(axes)
    axes.set_title("Progress scores at 512 passes (preliminary)")
    axes.legend()
    axes.grid(alpha=0.3)
    caption = " ".join(
        [
            "How does the score change during the training?",
            *lasts,
            "Each point is a progress score at 512 passes. A star is the end of a run. Its value "
            "comes from the full selection score, but only for the progress puzzles. If there is "
            "no full selection score, the star is the last progress score. These scores are "
            "preliminary.",
        ]
    )
    return figure, caption


def run_state(run):
    if run is None:
        return "not started"
    if run["complete_updates"] == run["updates"]:
        return "complete"
    return f"update {run['complete_updates']:,} of {run['updates']:,}"


def search_table(results):
    """Return the search table: one row for each search run, and the final run."""
    choice = results["choice"]
    rows = []
    final = [choice["final"]] if results["runs"].get(choice["final"]) else []
    for name in (*SEARCH_RUNS.values(), *final):
        run, record = results["runs"].get(name), results["models"].get(name)
        solved = score_text(record) if record else "no complete score"
        if name == choice["winner"]:
            result = "winner"
        elif name == choice["final"]:
            result = "final run of the winner"
        elif record and choice["winner"]:
            result = "not the winner"
        else:
            result = "preliminary" if record else ""
        if name == choice["official"]:
            result += ", official model"
        score_hours = hours(results, record["score"]) if record else "no value"
        rows.append(
            (
                name,
                layers_text(results, name) if run else "",
                run_state(run),
                solved,
                hours(results, name),
                score_hours,
                result,
            )
        )
    header = (
        "Run",
        "Layers",
        "State",
        "Solved random selection puzzles at 4,096 passes",
        "GPU hours: training",
        "GPU hours: score",
        "Result",
    )
    return table(header, rows)


def results_search(results):
    """Give the names of the planned runs that started: the search runs and the final run."""
    final = results["choice"]["final"]
    for name in (*SEARCH_RUNS.values(), *([final] if final else [])):
        if results["runs"].get(name) is not None:
            yield name


def differences_text(results):
    """Return the difference between each pair of models, with its 95% margin."""
    lines = []
    for values in results["choice"]["differences"]:
        lines.append(
            f"`{values['first']}` minus `{values['second']}`: "
            f"{100 * values['difference']:+.1f} points ({ends(values['margin'], points=True)})"
        )
    if not lines:
        return "There are no differences yet, because the search is not complete."
    return (
        "The difference of two scores on the random selection puzzles at 4,096 passes. The "
        "margin covers only the choice of puzzles.\n\n" + bullets(lines)
    )


def stop_text(results):
    """Return the evidence for the decisions at the stop, and the decisions."""
    lines = []
    for name in results_search(results):
        run = results["runs"][name]
        progress = {p["update"]: p for p in run["progress"]}
        first, last = run["decay_start"] - 10_000, run["decay_start"]
        if first in progress and last in progress:
            change = (progress[last]["solved"] - progress[first]["solved"]) / progress[last][
                "puzzles"
            ]
            lines.append(
                f"`{name}`: the progress score changed by {100 * change:+.1f} points from update "
                f"{first:,} to update {last:,}, the start of the decay."
            )
        else:
            text = f"there are no progress scores at updates {first:,} and {last:,}"
            lines.append(f"`{name}`: {text}.")
    started = [f"`{name}`" for name in SEARCH_RUNS.values() if results["runs"].get(name) is None]
    if started:
        lines.append(f"These search runs did not start: {', '.join(started)}.")
    text = (
        "The change of the progress score in the last 10,000 updates before the decay:\n\n"
        + bullets(lines)
    )
    estimate = estimates_table(results)
    if estimate:
        text += (
            "\n\nThe estimated GPU hours of more training come from the measured hours of each "
            "search run and its selection score. The final run continues from update 50,000 to "
            "update 125,000. Each estimate includes one selection score.\n\n" + estimate
        )
    return text + "\n\n" + decisions_text(results)


def estimates_table(results):
    rows = []
    for layers, name in ((int(n.rpartition("_")[2]), n) for n in results_search(results)):
        record = results["models"].get(name)
        run_hours = results["hours"]["jobs"].get(name)
        if not name.startswith("search_") or record is None or run_hours is None:
            continue
        score_hours = results["hours"]["jobs"].get(record["score"])
        run = results["runs"][name]
        values = [
            estimated_hours(run_hours, run["updates"], updates, score_hours)
            for updates in (62_500, 75_000, 10_000)
        ]
        rows.append((f"{layers}", *values))
    header = (
        "Layers",
        "One more search run",
        "Final run (75,000 updates)",
        "10,000 more updates",
    )
    return table(header, rows) if rows else ""


def estimated_hours(run_hours, run_updates, updates, score_hours):
    """Return the text of the estimated GPU hours of more updates and one selection score."""
    if score_hours is None:
        return "no value"
    return f"{updates * run_hours / run_updates + score_hours:.1f}"


def decisions_text(results):
    """Return the decisions of the project owner, or the text that there are none."""
    decisions = results["decisions"]
    if not decisions:
        return "The project owner has made no decision yet."
    lines = []
    for name, question in DECISION_QUESTIONS.items():
        decision = decisions.get(name)
        if decision:
            text = (
                f"{question} **{decision['answer'].capitalize()}** ({decision['date']}). "
                f"Reason: {decision['reason']} Evidence: {decision['evidence']}"
            )
            if decision.get("plan"):
                text += f" Plan: {decision['plan']}"
            lines.append(text)
    return "The decisions of the project owner:\n\n" + bullets(lines)


def final_run_text(results):
    """Return the score of the final run and its difference from the search model, or its state."""
    choice = results["choice"]
    final = choice["final"]
    if final is None:
        return "There is no final run yet, because the search is not complete."
    record = results["models"].get(final)
    if record is None:
        decision = results["decisions"].get("final_run")
        if decision and decision["answer"] == "no":
            return "The project owner did not approve the final run."
        state = run_state(results["runs"].get(final))
        return f"The final run `{final}` has no complete selection score. Its state: {state}."
    difference = [
        values for values in choice["differences"] if values["first"] == final
    ][0]
    return (
        f"In this run, the model of the final run `{final}` solved {score_text(record)} random "
        f"selection puzzles at 4,096 passes. The difference from the search model "
        f"`{choice['winner']}` is {difference_text(difference)}."
    )


def extra_models_text(results):
    """Return the score of each extra model, or an empty text."""
    planned = set(results_search(results))
    lines = [
        f"`{name}`: {score_text(record)} random selection puzzles at 4,096 passes"
        for name, record in results["models"].items()
        if name not in planned
    ]
    return ("The extra models:\n\n" + bullets(lines)) if lines else ""


# ---- Scores ----


def official_records(results):
    """Return the scores of the official model on each set, or of the winner if there is none."""
    name = results["choice"]["official"] or results["choice"]["winner"]
    records = {}
    if name:
        records["selection"] = results["models"][name]
    confirmation = confirmation_record(results)
    if confirmation:
        records["confirmation"] = confirmation
    if results["test"]:
        records["test"] = results["test"]
    return name, records


def score_figure(results):
    """Return the score curve of the official model on each set."""
    name, records = official_records(results)
    if not records:
        return "There is no score of a winner yet."
    figure, (axes,) = new_figure(results, "scores", height=4)
    for set_name, record in records.items():
        values = record["groups"]["overall"]
        passes = record["passes"]
        shares = [100 * solved / values["puzzles"] for solved in values["solved"]]
        color = SET_COLORS[set_name]
        axes.plot(passes, shares, marker=".", color=color, label=f"{set_name} set")
        bands = [(p, *m) for p, m in zip(passes, values.get("margins") or [], strict=False) if m]
        if bands:
            band_passes, low, high = zip(*bands, strict=True)
            axes.fill_between(band_passes, np.multiply(low, 100), np.multiply(high, 100),
                              color=color, alpha=0.15)
    axes.set(ylabel="Solved random puzzles (%)")
    passes_axis(axes)
    axes.set_title(f"Score curve of {name}")
    axes.grid(alpha=0.3)
    axes.legend()
    record = list(records.values())[-1]
    values, passes = record["groups"]["overall"], record["passes"]
    first, last = (values["solved"][passes.index(p)] for p in (1_024, 4_096))
    kind = "" if list(records)[-1] == "test" else " random"
    caption = (
        f"How do more passes help? On the {list(records)[-1]} set, {name} solves "
        f"{share(first, values['puzzles'])} of the{kind} puzzles at 1,024 passes and "
        f"{share(last, values['puzzles'])} at 4,096 passes. Each point is one of the 37 saved "
        "points. The band is the 95% margin. The test score is exact for the test file and has "
        "no band."
    )
    return figure, caption


def pass_table(results):
    """Return the table of the main pass counts as multiples of the TRM-MLP calculation."""
    name, records = official_records(results)
    if not records:
        return "There is no score yet."
    layers = results["runs"][name]["layers"]
    match = layers * (TRM_MULTIPLY_ADDS // multiply_adds(layers))
    rows = []
    for count_of_passes in (match, *MAIN_POINTS):
        multiple = multiply_adds(count_of_passes) / TRM_MULTIPLY_ADDS
        label = f"{count_of_passes:,}"
        if count_of_passes == match:
            label += " (calculation match)"
        cells = []
        for set_name in SETS:
            record = records.get(set_name)
            if record is None:
                cells.append("no score")
                continue
            point = record["passes"].index(count_of_passes)
            values = record["groups"]["overall"]
            text = count(values["solved"][point], values["puzzles"])
            margins = values.get("margins")
            if margins and margins[point]:
                text += f"<br>{ends(margins[point])}"
            cells.append(text)
        rows.append((label, f"{multiple:.2f}", *cells))
    header = ("Layer passes", "Multiply-adds / TRM-MLP", *(f"{s.capitalize()} set" for s in SETS))
    return table(header, rows)


def groups_text(results):
    """Return the score of each group at 4,096 passes on each set."""
    name, records = official_records(results)
    lines = []
    for set_name, record in records.items():
        groups = [
            f"`{group}` {score_text(record, group)}"
            for group in ("overall", "forum_hardest", "forum_hardest_alone", "hardest_lists")
        ]
        lines.append(f"{set_name.capitalize()} set: {', '.join(groups)}.")
    if not lines:
        return ""
    return (
        f"The groups of `{name}` at 4,096 passes. Only `hardest_lists` also has the puzzles of the "
        "extra part of a held-out set:\n\n" + bullets(lines)
    )


def baselines_text(results):
    """Return the share that simple rules solve, and the model scores at 16, 32 and 64 passes."""
    rules = results["simple_rules"]
    text = (
        f"Singles and locked candidates solve {count(rules['solved'], rules['puzzles'])} random "
        "selection puzzles."
    )
    name, records = official_records(results)
    if "selection" in records:
        record = records["selection"]
        values = record["groups"]["overall"]
        parts = [
            f"{count(values['solved'][record['passes'].index(p)], values['puzzles'])} at {p} passes"
            for p in (16, 32, 64)
        ]
        text += f" The model `{name}` solves {', '.join(parts)}."
    return text


def official_test_text(results):
    """Return the state of the official test, the repeat test and the changes after 2,048 passes."""
    lines = []
    decision = results["decisions"].get("official_test")
    if results["test"]:
        lines.append(
            "The project owner knew the confirmation score at the decision about the official "
            "test. This score could not change the frozen model."
        )
    elif decision and decision["answer"] == "no":
        lines.append(
            "The project owner did not approve the official test. Thus there is no test result."
        )
    elif decision:
        lines.append("The project owner approved the official test. Its score is not complete.")
    else:
        lines.append("There is no decision about the official test yet.")
    final = [v for v in results["analyses"] if v["kind"] == "final"]
    if final:
        changed = final[0]["more_passes"]
        lines.append(
            f"From 2,048 to 4,096 passes, {changed['becomes_correct']:,} of the "
            f"{changed['puzzles']:,} random confirmation puzzles become correct, and "
            f"{changed['becomes_wrong']:,} become wrong."
        )
    repeat = results["repeat"]
    if repeat:
        lines.append(
            f"Repeat test: a new score of the first {repeat['puzzles']:,} selection puzzles with "
            f"the exported weights gave {sum(repeat['different_answers']):,} different answers "
            "over all saved points."
        )
    return bullets(lines)


def scores_answer(results):
    """Return the answer of the section about the scores."""
    name, records = official_records(results)
    if not records:
        return "**Answer.** There is no score yet."
    set_name = list(records)[-1]
    record = records[set_name]
    values = record["groups"]["overall"]
    first, last = (values["solved"][record["passes"].index(p)] for p in (1_024, 4_096))
    puzzles = values["puzzles"]
    kind = "" if set_name == "test" else " random"
    return (
        f"**Answer.** On the {set_name} set, `{name}` solves {count(last, puzzles)}{kind} "
        f"puzzles at 4,096 passes. At 1,024 passes, it solves {count(first, puzzles)}."
    )


# ---- Errors ----


def error_table(results):
    """Return the error table: the error rate and the share of all errors of each source."""
    found = analyses(results)
    if not found:
        return "There is no error analysis yet."
    rows = {}
    for _, values in found:
        failures = values["settled"]["failures"]
        for row in values["features"]["sources"]:
            key = " and ".join(f"`{name}`" for name in row["sources"])
            text = (
                f"{count(row['failures'], row['puzzles'])}<br>"
                f"{share(row['failures'], failures)} of all failures"
            )
            rows.setdefault(key, {})[values["label"]] = text
    header = ("Source", *(values["label"] for _, values in found))
    lines = [
        (key, *(cells[values["label"]] for _, values in found))
        for key, cells in rows.items()
    ]
    return (
        "The failures of each source in its random puzzles. The second line is its share of all "
        "failures.\n\n"
        + table(header, lines)
    )


def conclusions_text(values, names):
    """Return the conclusions of one error analysis."""
    lines = []
    for name in names:
        record = values["conclusions"][name]
        clear = "clear" if record["clear"] else "not clear"
        lines.append(
            f"{analysis.CONCLUSIONS[name][1]}: **{conclusion_value(name, record['value'])}** "
            f"({clear})"
        )
    return bullets(lines)


def question_names(number):
    return [name for name, (question, _) in analysis.CONCLUSIONS.items() if question == number]


def question_1(results):
    parts = []
    for title, values in analyses(results):
        counts = values["settled"]
        failures = counts["failures"]
        parts.append(
            f"**{title}.** Of {failures:,} failures, {count(counts['near_misses'], failures)} "
            f"are near misses, and {count(counts['not_settled'], failures)} are not settled. "
            f"{counts['both']:,} failures are in both groups.\n\n"
            + conclusions_text(values, question_names(1))
        )
    return parts


def question_2(results):
    parts = []
    found = analyses(results)
    figure, axes = new_figure(
        results, "q2", columns=max(len(found), 1), width=4.2 * max(len(found), 1)
    )
    for (title, values), ax in zip(found, axes, strict=False):
        changes, passes = values["changes"], score_passes(results, values)
        parts.append(
            f"**{title}.** {changes['lost_solves']:,} puzzles are lost solves, and "
            f"{changes['temporary_losses']:,} puzzles are temporary losses.\n\n"
            + conclusions_text(values, question_names(2))
        )
        positions = np.arange(len(passes))
        ax.bar(positions - 0.2, changes["first_correct"], width=0.4, label="First correct")
        ax.bar(positions + 0.2, changes["first_wrong"], width=0.4, label="First wrong after it")
        point_ticks(ax, passes)
        ax.set(title=short_title(title), ylabel="Puzzles")
        ax.legend()
    caption = ""
    if found:
        title, values = last_analysis(results)
        lost = values["changes"]["lost_solves"] + values["changes"]["temporary_losses"]
        caption = (
            f"When does the model lose a correct answer? In the {title}, {lost:,} of "
            f"{values['puzzles']:,} puzzles lose a correct answer at a later saved point. Each "
            "bar counts these puzzles at their first correct saved point, and at their first "
            "wrong saved point after it."
        )
    return [(figure, caption), *parts] if found else ["There is no error analysis yet."]


def score_passes(results, values):
    record = values.get("score") or results["models"][Path(values["model"]).parts[0]]
    return record["passes"]


def point_ticks(ax, passes):
    """Label some saved points on the horizontal axis."""
    shown = [i for i, p in enumerate(passes) if p in (16, 1_024, 2_048, 3_072, 4_096)]
    ax.set_xticks(shown, [f"{passes[i]:,}" for i in shown])
    ax.set_xlabel("Saved point (layer passes)")


def short_title(title):
    return title.split(": ", 1)[1]


def question_3(results):
    parts = []
    found = analyses(results)
    figure, (ax,) = new_figure(results, "q3")
    for title, values in found:
        counts, passes = values["passes"], score_passes(results, values)
        total = values["puzzles"]
        cumulative = 100 * np.cumsum(counts["first_correct"]) / total
        ax.plot(passes, cumulative, marker=".", label=short_title(title))
        parts.append(
            f"**{title}.** {counts['never_correct']:,} of {total:,} puzzles have no correct "
            "answer at a saved point.\n\n" + conclusions_text(values, question_names(3))
        )
    ax.set(ylabel="Puzzles with a first correct answer (%)")
    passes_axis(ax)
    ax.grid(alpha=0.3)
    if found:
        title, values = last_analysis(results)
        passes = values["conclusions"]["passes"]["value"]
        caption = (
            f"How many passes does the model need? In the {title}, half of the puzzles with a "
            f"correct answer have their first one at {conclusion_value('passes', passes)} or "
            "fewer. Each line shows the share of the random puzzles with a correct answer at "
            "this saved point or at an earlier one."
        )
        ax.legend()
        return [(figure, caption), *parts]
    return ["There is no error analysis yet."]


def question_4(results):
    parts = []
    for title, values in analyses(results):
        types, failures = values["types"], values["types"]["failures"]
        parts.append(
            f"**{title}.** Of {failures:,} failures, {count(types['breaks_a_rule'], failures)} "
            f"break a Sudoku rule, {count(types['changes_a_clue'], failures)} change a clue, and "
            f"{count(types['one_digit_pair'], failures)} have errors of only one digit pair. The "
            f"wrong cells are in {types['rows']:,} rows, {types['columns']:,} columns and "
            f"{types['boxes']:,} boxes. Simple rules can fill "
            f"{count(types['wrong_cells_that_rules_fill'], types['wrong_cells'])} wrong cells."
            "\n\n" + conclusions_text(values, question_names(4))
        )
    return parts or ["There is no error analysis yet."]


def bin_label(feature, row):
    """Return the label of a bin of a feature."""
    first, last = row["first"], row["last"]
    if feature != "clues":  # These bins start at 0, 1, 2, 4 and so on.
        last = 2 * last - 1 if last > 1 else last
    return f"{first}" if first == last else f"{first}–{last}"


def bin_positions(feature, row):
    """Return the first and the last place of a bin on the axis of its feature.

    The ratings and the numbers of puzzles on a grid use bins that start at 0, 1, 2, 4 and so on.
    Their axis has one place for each of these bins.
    """
    if feature == "clues":
        return row["first"], row["last"]
    return tuple(0 if v == 0 else int(np.log2(v)) + 1 for v in (row["first"], row["last"]))


def question_5(results):
    found = analyses(results)
    if not found:
        return ["There is no error analysis yet."]
    names = {
        "clues": "Clue count",
        "rating": "Rating",
        "grid_puzzles": "Puzzles on the grid in train.csv",
    }
    labels = []  # The rows of the sources of all analyses.
    for _, values in found:
        for row in values["features"]["sources"]:
            if " and ".join(row["sources"]) not in labels:
                labels.append(" and ".join(row["sources"]))
    figure = Figure(figsize=(11, 7 + 0.35 * len(labels)), layout="constrained")
    figure.set_label("q5")
    axes = figure.subplot_mosaic(
        [["sources"] * 2, ["clues"] * 2, ["rating", "grid_puzzles"]],
        height_ratios=[0.35 * len(labels) + 0.6, 3, 3],
    )
    if results["made_up"]:
        figure.suptitle("Made-up results", color="#b00020", fontsize=10)
    width = 0.8 / len(found)
    for number, (_, values) in enumerate(found):
        color, label = f"C{number}", values["label"]
        rows = values["features"]["sources"]
        places = [labels.index(" and ".join(row["sources"])) + number * width for row in rows]
        rates = [100 * r["failures"] / r["puzzles"] if r["puzzles"] else math.nan for r in rows]
        axes["sources"].barh(places, rates, height=width, label=label, color=color)
        for feature in names:
            for row in values["features"][feature]:
                first, last = bin_positions(feature, row)
                rate = 100 * row["failures"] / row["puzzles"]
                axes[feature].hlines(rate, first - 0.45, last + 0.45, color=color, linewidth=2.5)
    middle = np.arange(len(labels)) + width * (len(found) - 1) / 2
    axes["sources"].set_yticks(middle, labels, fontsize=8)
    axes["sources"].invert_yaxis()
    axes["sources"].set(xlabel="Error rate (%)")
    axes["sources"].grid(alpha=0.3, axis="x")
    axes["sources"].legend(loc="lower right", fontsize=8)
    for feature, label in names.items():
        ax = axes[feature]
        ax.set(xlabel=label, ylabel="Error rate (%)")
        ax.grid(alpha=0.3)
        if feature != "clues":
            ticks = range(int(ax.get_xlim()[1]) + 1)
            ax.set_xticks(ticks, [power_label(0 if t == 0 else 1 << (t - 1)) for t in ticks],
                          fontsize=8, rotation=30)
    title, values = last_analysis(results)
    source = values["conclusions"]["source"]["value"] or "no single row of sources"
    caption = (
        f"Which features have a relation to failure? {SOURCE_RULE} The figure shows the {title}. "
        f"The highest error rate of these rows is in {source}. Each bar or line is "
        "the error rate of the random puzzles in a bin. A line covers the values of its bin. A bin "
        f"of a number has at least {analysis.SMALLEST_BIN} puzzles, if there are enough puzzles. "
        "This is a relation, not a cause."
    )
    parts = [conclusion_block(title, values, 5) for title, values in found]
    return [(figure, caption), *parts]


def conclusion_block(title, values, number):
    return f"**{title}.**\n\n" + conclusions_text(values, question_names(number))


def question_6(results):
    found = analyses(results)
    if not found:
        return ["There is no error analysis yet."]
    parts = []
    figure, axes = new_figure(results, "q6", columns=len(found), width=4.2 * len(found))
    for (title, values), ax in zip(found, axes, strict=True):
        grids = values["grids"]
        parts.append(
            f"**{title}.** {grids['grids_with_failures']:,} of {grids['grids']:,} grids have a "
            f"failure. {grids['grids_with_two_or_more_failures']:,} grids have two or more "
            f"failures, with {grids['failures_on_these_grids']:,} failures together. One grid has "
            f"at most {grids['most_failures']:,} failures.\n\n"
            + conclusions_text(values, question_names(6))
        )
        rows = sorted({row["puzzles_from"] for row in grids["distribution"]})
        columns = sorted({row["failures_from"] for row in grids["distribution"]})
        cells = np.zeros((len(rows), len(columns)), dtype=int)
        for row in grids["distribution"]:
            place = rows.index(row["puzzles_from"]), columns.index(row["failures_from"])
            cells[place] = row["grids"]
        shade = np.log1p(cells)
        ax.pcolormesh(shade, cmap="Blues", vmin=0)
        ax.invert_yaxis()
        for (i, j), value in np.ndenumerate(cells):
            dark = shade[i, j] > 0.6 * shade.max()
            color = "white" if dark else "black"
            ax.text(j + 0.5, i + 0.5, f"{value:,}", ha="center", va="center", fontsize=8,
                    color=color)
        ax.set_xticks(np.arange(len(columns)) + 0.5, [power_label(v) for v in columns])
        ax.set_yticks(np.arange(len(rows)) + 0.5, [power_label(v) for v in rows])
        ax.set(xlabel="Failures on the grid", ylabel="Scored puzzles on the grid")
        ax.set_title(short_title(title))
    title, values = last_analysis(results)
    grids = values["grids"]
    caption = (
        f"Do some grids have many failures? In the {title}, "
        f"{grids['grids_with_two_or_more_failures']:,} of {grids['grids']:,} grids have two or "
        "more failures. Each cell is the number of grids with this number of scored puzzles and "
        "this number of failures."
    )
    return [(figure, caption), *parts]


def power_label(start):
    """Return the label of a bin that starts at 0, 1, 2, 4, 8 and so on."""
    return f"{start}" if start < 2 else f"{start}–{2 * start - 1}"


def question_7(results):
    shared = results["shared_failures"]
    if shared is None:
        return (
            "This question needs the complete scores of all three search models. There are not "
            "three complete models."
        )
    counts = shared["number_of_models"]
    lines = [
        f"{', '.join(f'`{m}`' for m in row['models'])}: {row['puzzles']:,}"
        for row in shared["combinations"]
        if row["models"]
    ]
    failed = shared["with_a_failure"]
    return (
        f"Of {shared['puzzles']:,} random selection puzzles, all three models solve "
        f"{counts[0]:,}. One model fails on {counts[1]:,}, two models fail on {counts[2]:,}, and "
        f"all three models fail on {counts[3]:,}. If all three models fail, the puzzle can be "
        "difficult for this type of model. If only one model fails, its layer count or its run "
        "can be the reason. The failures of each combination of models:\n\n" + bullets(lines)
        + f"\n\n**Conclusion.** Of the {failed:,} puzzles with a failure of a model, all three "
        f"models fail on {share(counts[3], failed)}."
    )


def gap_value(row):
    """Return the text of a gap with its margin, or "no value"."""
    if row["difference"] is None:
        return "no value"
    return f"{100 * row['difference']:+.1f} points ({ends(row['margin'], points=True)})"


def gap_line(label, row):
    """Return the text of the gap of one group of sources."""
    training, held_out = row["training"], row["held_out"]
    return (
        f"{label}: training {count(training['solved'], training['puzzles'])}, held-out "
        f"{count(held_out['solved'], held_out['puzzles'])}, gap {gap_value(row)}"
    )


def question_8(results):
    found = analyses(results)
    if not found:
        return ["There is no error analysis yet."]
    parts = []
    labels = []
    for _, values in found:
        for row in (values["gap"] or {}).get("sources", []):
            if " and ".join(row["sources"]) not in labels:
                labels.append(" and ".join(row["sources"]))
    labels = ["all sources", *labels]
    figure, (ax,) = new_figure(results, "q8", width=9, height=1.2 + 0.5 * len(labels))
    for number, (title, values) in enumerate(found):
        gap = values["gap"]
        if gap is None:
            parts.append(f"**{title}.** There is no complete training score of this model yet.")
            continue
        rows = [("all sources", gap["all"])]
        rows += [(" and ".join(row["sources"]), row) for row in gap["sources"]]
        color = f"C{number}"
        for position, (label, row) in enumerate(rows):
            if row["difference"] is None:
                continue
            value, y = 100 * row["difference"], labels.index(label) + 0.2 * number
            if row["margin"]:
                low, high = (100 * end for end in row["margin"])
                error = [[value - low], [high - value]]
                ax.errorbar(value, y, xerr=error, fmt="o", color=color, capsize=3,
                            label=values["label"] if position == 0 else None)
            else:
                ax.plot(value, y, "s", color=color, fillstyle="none",
                        label=values["label"] if position == 0 else None)
        parts.append(
            f"**{title}.** The generalization gap is {gap_value(gap['all'])}.\n\n"
            + bullets(gap_line(label, row) for label, row in rows)
            + "\n\n" + conclusions_text(values, question_names(8))
        )
    with_gap = [(t, v) for t, v in found if v["gap"]]
    if not with_gap:
        return parts
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(np.arange(len(labels)) + 0.1 * (len(found) - 1), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set(xlabel="Training share minus held-out share (points)")
    ax.grid(alpha=0.3, axis="x")
    ax.legend()
    title, values = with_gap[-1]
    title = title[0].lower() + title[1:]
    caption = (
        "Does the model solve training puzzles more often than held-out puzzles? In the "
        f"{title}, the gap of all sources is {gap_value(values['gap']['all'])}. Each point is "
        "the generalization gap with its 95% margin. An open square has no margin."
    )
    return [(figure, caption), *parts]


def question_9(results):
    found = analyses(results)
    if not found:
        return ["There is no error analysis yet."]
    parts = []
    figure, (puzzles_axes, solved_axes) = new_figure(results, "q9", columns=2, width=11)
    for number, (title, values) in enumerate(found):
        bins = values["confidence"]["bins"]
        color, label = f"C{number}", values["label"]
        for b in bins:
            if b["puzzles"]:
                puzzles_axes.hlines(b["puzzles"], b["first"], b["last"], color=color,
                                    linewidth=2.5)
                rate = 100 * b["solved"] / b["puzzles"]
                solved_axes.hlines(rate, b["first"], b["last"], color=color, linewidth=2.5)
        solved_axes.plot([], [], color=color, linewidth=2.5, label=label)
        lowest = values["confidence"]["lowest"]
        failures = values["confidence"]["failures"]
        rows = []
        for b in bins:
            text = f"{b['first']:.1f} to {b['last']:.1f}: {b['puzzles']:,} puzzles"
            if b["puzzles"]:
                text += (
                    f", mean confidence {b['mean_confidence']:.3f}, solved "
                    f"{share(b['solved'], b['puzzles'])}"
                )
            rows.append(text)
        found = f"{lowest['failures']:,} ({share(lowest['failures'], failures)})"
        parts.append(
            f"**{title}.** The {lowest['puzzles']:,} puzzles with the lowest confidence have "
            f"{found} of {failures:,} failures.\n\n"
            + bullets(rows) + "\n\n" + conclusions_text(values, question_names(9))
        )
    puzzles_axes.set_yscale("log")
    puzzles_axes.set(ylabel="Puzzles in the bin")
    solved_axes.set(ylabel="Solved puzzles in the bin (%)", ylim=(-3, 103))
    for ax in (puzzles_axes, solved_axes):
        ax.set(xlabel="Confidence", xlim=(0, 1))
        ax.set_xticks(np.linspace(0, 1, 11))
        ax.grid(alpha=0.3)
    solved_axes.legend(loc="center left")
    title, values = last_analysis(results)
    lowest, puzzles = values["confidence"]["lowest"], values["puzzles"]
    failures = values["confidence"]["failures"]
    rate = share(lowest["failures"], lowest["puzzles"])
    caption = (
        f"Does the confidence show which answers are wrong? In the {title}, {rate} of the 5% of "
        f"the puzzles with the lowest confidence fail. Of all puzzles, {share(failures, puzzles)} "
        "fail. Each line is one bin of the confidence: the number of its puzzles on the left, and "
        "their solved share on the right."
    )
    return [(figure, caption), *parts]


def question_10(results):
    comparison = results["comparison"]
    if comparison is None:
        return (
            "This comparison needs the final error analysis on the confirmation set. It is not "
            "complete yet."
        )
    first, final = (values["conclusions"] for values in results["analyses"][-2:])
    groups = {"the same": [], "different": [], "not clear": []}
    for name, (number, text) in analysis.CONCLUSIONS.items():
        values = [
            conclusion_value(name, record[name]["value"])
            + ("" if record[name]["clear"] else " (not clear)")
            for record in (first, final)
        ]
        groups[comparison[name]].append(
            f"Question {number}. {text}: selection set {values[0]}, confirmation set {values[1]}."
        )
    parts = [
        f"**{result.capitalize()}** ({len(lines)} of {len(comparison)}):\n\n" + bullets(lines)
        for result, lines in groups.items()
        if lines
    ]
    return "\n\n".join([*parts, SOURCE_RULE])


def extra_runs_text(results):
    """Return the results of the symmetry test and of the passes above 4,096."""
    lines = []
    symmetry, more, repeat = results["symmetry"], results["more_passes"], results["repeat"]
    differences = (
        f"The repeat test gave {sum(repeat['different_answers']):,} different answers."
        if repeat
        else "There is no repeat test yet."
    )
    if symmetry:
        changed = symmetry["becomes_solved"] + symmetry["becomes_unsolved"]
        lines.append(
            f"Symmetry test: of {symmetry['puzzles']:,} random selection puzzles with a new "
            f"symmetry, {symmetry['becomes_solved']:,} become solved and "
            f"{symmetry['becomes_unsolved']:,} become unsolved at 4,096 passes. {differences} "
            f"**Conclusion.** With the new symmetry, the solved state is different for "
            f"{count(changed, symmetry['puzzles'])} puzzles. The notebook does not name a cause."
        )
    else:
        lines.append("The symmetry test is not complete.")
    if more:
        correct = more["wrong_at_4096_and_correct_at_8192"]
        lines.append(
            f"Passes above 4,096: {more['puzzles']:,} random selection failures are not settled. "
            f"The new run gave {more['different_answers_at_4096']:,} different answers at 4,096 "
            f"passes. **Conclusion.** In the new run, {correct:,} of these {more['puzzles']:,} "
            "puzzles are wrong at 4,096 passes and correct at 8,192 passes. This count is not a "
            "score."
        )
    else:
        lines.append("The run with passes above 4,096 is not complete.")
    return bullets(lines)


def errors_answer(results):
    """Return the clear conclusions of the last error analysis."""
    found = analyses(results)
    if not found:
        return "**Answer.** There is no error analysis yet."
    title, values = found[-1]
    lines = [
        f"{analysis.CONCLUSIONS[name][1]}: {conclusion_value(name, record['value'])}"
        for name, record in values["conclusions"].items()
        if record["clear"]
    ]
    if not lines:
        return f"**Answer.** The {title.lower()} has no clear conclusion."
    answer = f"**Answer.** The clear conclusions of the {title.lower()}:\n\n" + bullets(lines)
    if values["conclusions"]["source"]["clear"]:
        answer += f"\n\n{SOURCE_RULE}"
    return answer


# ---- Conclusion ----


def direction(values):
    """Return "higher", "lower" or "not clear" for a difference and its 95% margin."""
    margin = values["margin"]
    if margin is None or margin[0] <= 0 <= margin[1]:
        return "not clear"
    return "higher" if margin[0] > 0 else "lower"


def difference_text(values):
    return f"{100 * values['difference']:+.1f} points ({ends(values['margin'], points=True)})"


def claims_table(results):
    """Return the table of the claims, their evidence and their limits."""
    choice = results["choice"]
    rows = []
    if choice["winner"]:
        winner = choice["winner"]
        evidence = [
            f"`{v['first']}` minus `{v['second']}`: {difference_text(v)}"
            for v in choice["differences"]
            if v["first"].startswith("search_") and v["second"].startswith("search_")
        ]
        rows.append(
            (
                f"In this run, the model with {layers_text(results, winner)} solved the most "
                "random selection puzzles.",
                "<br>".join(evidence) or score_text(results["models"][winner]),
                "One run for each layer count, with the same seed and 62,500 updates. With more "
                "updates, a different layer count can win. If a margin includes 0, the "
                "difference is not clear.",
            )
        )
    final = choice["final"]
    if final in results["models"]:
        values = [v for v in choice["differences"] if v["first"] == final][0]
        claims = {
            "higher": "In this run, the final model solved more random selection puzzles than the "
            "search model of the winner.",
            "lower": "In this run, the final model solved fewer random selection puzzles than the "
            "search model of the winner.",
            "not clear": "In this run, the difference between the final model and the search model "
            "of the winner on the random selection puzzles is not clear.",
        }
        rows.append(
            (
                claims[direction(values)],
                f"`{final}` minus `{choice['winner']}`: {difference_text(values)}",
                "The same selection puzzles also selected the winner. The final run had more "
                "updates and a different schedule of the learning rate. Thus the difference does "
                "not show the effect of more updates alone. Each layer count has one seed.",
            )
        )
    confirmation = confirmation_record(results)
    if confirmation:
        solved, puzzles = end_score(confirmation)
        claim = (
            f"The official model solves {share(solved, puzzles)} of the random confirmation "
            "puzzles"
        )
        evidence = f"Confirmation set: {score_text(confirmation)}"
        if results["test"]:
            solved, puzzles = end_score(results["test"])
            claim += f" and {share(solved, puzzles)} of the test puzzles"
            evidence += f"<br>Test file: {score_text(results['test'], margin=False)}"
        rows.append(
            (
                claim + ".",
                evidence,
                "The margin covers only the choice of puzzles, for fixed weights.",
            )
        )
    found = analyses(results)
    if found and found[-1][1]["gap"] and found[-1][1]["gap"]["all"]["difference"] is not None:
        gap = found[-1][1]["gap"]["all"]
        conclusion = found[-1][1]["conclusions"]["gap"]  # The same rule as in question 8.
        claim = "The generalization gap is not clear."
        if conclusion["clear"]:
            claim = (
                "In at least 95% of the samples, the model solved training puzzles more often "
                "than held-out puzzles."
            )
            if not conclusion["value"]:
                claim = (
                    "In at least 95% of the samples, the model did not solve training puzzles more "
                    "often than held-out puzzles."
                )
        rows.append(
            (
                claim,
                difference_text(gap),
                "The claim is clear if at least 95% of the samples agree (question 8). The "
                "gap does not show that the model remembers puzzles. The mix of sources and "
                "their difficulty also change it.",
            )
        )
    if not rows:
        return "There are no claims yet."
    return table(("Claim", "Evidence", "Limits"), rows)


# ---- Appendix ----


def hours_table(results):
    """Return the GPU hours of each job, the other GPU work and the total."""
    jobs = results["hours"]["jobs"]
    total = results["hours"]["total"]
    rows = [(f"`{name}`", f"{value:.2f}") for name, value in jobs.items()]
    rows.append(("Other GPU work", f"{total - sum(jobs.values()):.2f}"))
    rows.append(("**Total**", f"**{total:.2f}**"))
    return table(("Job", "GPU hours"), rows)


def versions_table(results):
    """Return the versions of each score."""
    rows = [
        (
            f"`{record['score']}`",
            f"`{record['versions']['commit']}`",
            record["versions"]["gpu"],
            record["versions"]["driver"],
            record["versions"]["pytorch"],
        )
        for record in all_scores(results)
    ]
    return table(("Score", "Commit", "GPU", "Driver", "PyTorch"), rows)
