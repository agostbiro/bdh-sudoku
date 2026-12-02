"""The texts, tables and figures of notebook 1: the data and the split.

Notebook 1 (`notebooks/data.ipynb`) reads `train.csv` and the saved split in `data/split/`. It
starts no training and no score. The totals of the data exploration come from `exploration.json`
(see `bdh_sudoku.explore`). The values of the rule and of the draw come from `settings.json` (see
`bdh_sudoku.split`). The notebook makes the split again from `train.csv` and compares it with the
saved split. It also does the data tests and the leak tests again. It shows three real puzzles of
the final training set. No public file has a result for each puzzle.
"""

import dataclasses
import json
import math
import platform

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from bdh_sudoku import data, split
from bdh_sudoku.canonical import grid_numbers
from bdh_sudoku.explore import rating_bins
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.propagation import fill_cells
from bdh_sudoku.report import bullets, share, table

MADE_UP = (
    "**This data is made up.** It only tests this notebook. It is not the Sudoku Extreme dataset."
)
GROUP_NAMES = {
    "overall": "All random puzzles",
    "forum_hardest": "`forum_hardest`",
    "forum_hardest_alone": "`forum_hardest`, alone on its grid",
    "hardest_lists": "Hardest lists",
    "pair": "Difference of two models",
}
BATCH = 10_000  # The puzzles of one test of the simple rules.


@dataclasses.dataclass(frozen=True)
class Found:
    """The puzzles of `train.csv`, the saved split and its totals."""

    puzzles: data.Puzzles
    arrays: dict  # The arrays of the split (see `bdh_sudoku.split.ARRAYS`).
    settings: dict  # The values of the rule, the options, the draw and the audit.
    exploration: dict  # The totals before and after the split.
    made_up: bool


def load(folder=REPO_DIR / "data", made_up=False):
    """Read `train.csv` and the split in `folder/split`. If a checksum is not correct, raise.

    The real data must be `train.csv` of the revision of this project, and the split must be the
    split of this project. Made-up data has no such tests.
    """
    if made_up:
        with open(folder / "train.csv", newline="", encoding="utf-8") as file:
            puzzles = data.read_puzzles(file)
        arrays, settings, exploration = split.load_split(folder / "split")
    else:
        puzzles = data.load_train(folder / "train.csv")
        arrays, settings, exploration = split.load_split(folder / "split", split.PROJECT_SHA256)
        source = settings["dataset"], settings["revision"], settings["train_sha256"]
        if source != (data.DATASET, data.REVISION, data.TRAIN_SHA256):
            raise ValueError("The split is not for train.csv of the revision of this project.")
    seeds = {"draw": split.DRAW_SEED, "selection_order": split.SELECTION_ORDER_SEED}
    rule = json.loads(json.dumps(split.rule_settings()))
    if settings["rule"] != rule or settings["seeds"] != seeds:
        raise ValueError("The rule or the seeds of the split are not those of the code.")
    return Found(puzzles, arrays, settings, exploration, made_up)


def new_figure(found, name, columns=1, rows=1, width=9.0, height=3.6):
    """Return a figure and its axes. A figure of made-up data says so.

    `name` is unique for each figure of the notebook (see `bdh_sudoku.report.svg`).
    """
    figure = Figure(figsize=(width, height * rows), layout="constrained")
    figure.set_label(name)
    axes = figure.subplots(rows, columns, squeeze=False).ravel()
    if found.made_up:
        figure.suptitle("Made-up data", color="#b00020", fontsize=10)
    return figure, axes


def histogram(values):
    """Return the keys and the numbers of a histogram of `bdh_sudoku.explore`, in key order."""
    keys = sorted(int(key) for key in values)
    return keys, [values[str(key)] for key in keys]


def rating_label(start):
    """Return the label of a rating bin. The bins start at 0, 1, 2, 4, 8 and so on."""
    return str(start) if start < 2 else f"{start}–{2 * start - 1}"


def percent(part, whole):
    return 100 * part / whole if whole else 0.0


# ---- Setup ----


def setup_text(found):
    """Return the versions of the software and the data, and the result of the checksums."""
    lines = [MADE_UP] if found.made_up else []
    versions = [
        f"Python {platform.python_version()}, NumPy {np.__version__} and Matplotlib "
        f"{matplotlib.__version__} show the data.",
    ]
    if found.made_up:
        versions.append("The made-up data has made-up puzzles and a split of these puzzles.")
    else:
        versions += [
            f"Dataset: [`{data.DATASET}`](https://huggingface.co/datasets/{data.DATASET}), "
            f"revision `{data.REVISION}`. The checksum (SHA-256) of `train.csv` is "
            f"`{data.TRAIN_SHA256}`.",
            "The notebook tested the checksum of `train.csv`, its number of puzzles and each "
            "solution. The checksums of the files in `data/split/` agree with the split of this "
            "project.",
        ]
    versions.append(
        "The notebook made the split again from `train.csv`. The new split is the same as the "
        "saved split."
    )
    return "\n\n".join(lines + [bullets(versions)])


def credits_text(found):
    """Return the credits of the dataset and of each source."""
    if found.made_up:
        return "The made-up data has no puzzle of the dataset."
    names = ", ".join(f"`{name}`" for name in found.puzzles.source_names)
    return (
        f"The puzzles come from the dataset `{data.DATASET}` on Hugging Face, revision "
        f"`{data.REVISION}`. The dataset collects puzzles from these sources: {names}. The names "
        "of the sources come from the dataset."
    )


def rules_table(found):
    """Return the values of the rule and the seeds, as a small reference table."""
    rule, seeds = found.settings["rule"], found.settings["seeds"]

    def percents(values):
        return ", ".join(f"{100 * value:g}%" for value in values)

    targets = rule["targets"]
    rows = [
        ("Base of each held-out set", percents(rule["bases"])),
        ("Extra part of each held-out set", f"{percents(rule['extras'][:1])} to "
         f"{percents(rule['extras'][-1:])}, in steps of {100 * rule['extras'][1]:g}%"),
        ("Hardest lists", ", ".join(f"`{name}`" for name in rule["hardest_lists"])),
        ("Most puzzles that leave the training set", f"{100 * rule['most_removed']:g}%"),
        ("Most puzzles of a reported group that leave it",
         f"{100 * rule['most_removed_from_group']:g}%"),
        ("Target: 95% margin of each reported group",
         f"±{max(v for k, v in targets.items() if k != 'pair'):g} point"),
        ("Target: 95% margin of the difference of two models", f"±{targets['pair']:g} points"),
        ("Assumed accuracy and disagreement of two models",
         f"{rule['accuracy']:g} and {rule['disagreement']:g}"),
        ("Assumed same-grid correlations (one score, pair)",
         f"{rule['score_correlation']:g} and {rule['pair_correlation']:g}"),
        ("Seed of the draw", str(seeds["draw"])),
        ("Seed of the order of the selection set", str(seeds["selection_order"])),
    ]
    return table(("Setting", "Value"), rows)


# ---- Data ----


def sources_figure(found):
    """Figure: the puzzles and the distinct solution grids of each source."""
    before = found.exploration["before_split"]
    names = list(before["sources"])
    figure, (puzzles_axes, grids_axes) = new_figure(found, "d1", columns=2, height=3.4)
    for ax, key, title in (
        (puzzles_axes, "puzzles", "Puzzles"),
        (grids_axes, "grids", "Distinct solution grids"),
    ):
        values = [before["sources"][name][key] for name in names]
        bars = ax.barh(range(len(names)), values, color="#1b6ca8")
        ax.bar_label(bars, labels=[f"{value:,}" for value in values], fontsize=8, padding=2)
        ax.set_xscale("log")
        ax.set_xlim(1, max(values) * 20)
        ax.set(title=title, xlabel=f"{title} (log scale)")
        ax.set_yticks(range(len(names)), names if ax is puzzles_axes else [""] * len(names))
        ax.invert_yaxis()
    caption = (
        f"Which sources does `train.csv` have? It has {before['puzzles']:,} puzzles on "
        f"{before['grids']:,} distinct solution grids from {len(names)} sources. "
        f"{before['grids_in_more_than_one_source']:,} grids have puzzles of more than one source. "
        "The split uses the grid as its unit. The reported groups of the score use the sources."
    )
    return figure, caption


def checks_text(found):
    """Return the data tests as a small reference table, and why they are important."""
    before = found.exploration["before_split"]
    rows = [
        ("Puzzles", f"{before['puzzles']:,}"),
        ("Distinct solution grids", f"{before['grids']:,}"),
        ("Grids with puzzles of more than one source",
         f"{before['grids_in_more_than_one_source']:,}"),
        ("Puzzles with the same clues as an earlier puzzle", f"{before['duplicate_puzzles']:,}"),
        ("Invalid solutions", f"{before['invalid_solutions']:,}"),
        ("Puzzles with a clue that is not the digit of the solution", f"{before['wrong_clues']:,}"),
    ]
    reasons = [
        f"`train.csv` has {before['duplicate_puzzles']:,} puzzles with the same clues as an "
        "earlier puzzle. The leak tests also compare the clues of the puzzles of each pair of "
        "sets. Thus no copy of a held-out puzzle can be in the training set.",
    ]
    if before["grids_in_more_than_one_source"]:
        reasons.append(
            f"{before['grids_in_more_than_one_source']:,} grids have puzzles of more than one "
            "source. A split by source could put the puzzles of such a grid in two sets. The draw "
            "uses the grids, so this cannot happen."
        )
    else:
        reasons.append("No grid has puzzles of more than one source.")
    if before["invalid_solutions"] == 0 and before["wrong_clues"] == 0:
        reasons.append(
            "Each solution is valid and agrees with its clues. Thus the score can compare each "
            "answer with the solution."
        )
    else:
        reasons.append("Some solutions are not correct. The score needs correct solutions.")
    return table(("Data test", "Number"), rows) + "\n\n" + bullets(reasons)


def grid_sizes_figure(found):
    """Figure: the number of grids and of puzzles for the number of puzzles on a grid.

    The bins of the number of puzzles start at 1, 2, 4, 8 and so on.
    """
    before = found.exploration["before_split"]
    sizes, numbers = histogram(before["puzzles_on_each_grid"])
    starts = rating_bins(np.array(sizes))
    bins = sorted(set(starts.tolist()))
    grids = [sum(n for s, n in zip(starts, numbers, strict=True) if s == b) for b in bins]
    puzzles = [
        sum(size * n for size, s, n in zip(sizes, starts, numbers, strict=True) if s == b)
        for b in bins
    ]
    figure, (grids_axes, puzzles_axes) = new_figure(found, "d2", columns=2, height=3.2)
    for ax, values, label in (
        (grids_axes, grids, "Grids (log scale)"),
        (puzzles_axes, puzzles, "Puzzles on these grids (log scale)"),
    ):
        ax.bar(range(len(bins)), values, color="#1b6ca8")
        ax.set_yscale("log")
        ax.set(xlabel="Puzzles on one grid", ylabel=label)
        ax.set_xticks(range(len(bins)), [rating_label(b) for b in bins], rotation=30)
        ax.grid(axis="y", alpha=0.3)
    alone = dict(zip(sizes, numbers, strict=True)).get(1, 0)
    caption = (
        f"How many puzzles share a solution grid? {alone:,} grids have one puzzle, and the largest "
        f"grid has {sizes[-1]:,} puzzles. {share(before['puzzles'] - alone, before['puzzles'])} of "
        "the puzzles share their grid with a different puzzle. No grid is in two sets, and each "
        "puzzle on a held-out grid leaves the training set. The margins of the rule use the number "
        "of puzzles on each grid."
    )
    return figure, caption


def clues_ratings_figure(found):
    """Figure: the clue counts and the ratings of all puzzles of `train.csv`."""
    before = found.exploration["before_split"]
    figure, (clues_axes, ratings_axes) = new_figure(found, "d3", columns=2, height=3.2)
    clues, numbers = histogram(before["clue_counts"])
    clues_axes.bar(clues, numbers, color="#1b6ca8")
    clues_axes.set(xlabel="Clues", ylabel="Puzzles (log scale)", yscale="log")
    starts, rated = histogram(before["rating_bins"])
    ratings_axes.bar(range(len(starts)), rated, color="#1b6ca8")
    ratings_axes.set_xticks(range(len(starts)), [rating_label(s) for s in starts], rotation=30)
    ratings_axes.set(xlabel="Rating (backtracks of one solver)", ylabel="Puzzles (log scale)")
    ratings_axes.set_yscale("log")
    for ax in (clues_axes, ratings_axes):
        ax.grid(axis="y", alpha=0.3)
    zero = dict(zip(starts, rated, strict=True)).get(0, 0)
    caption = (
        f"How hard are the puzzles? The clue counts go from {clues[0]} to {clues[-1]}. The rating "
        f"is the number of backtracks of one solver. {share(zero, before['puzzles'])} of the "
        "puzzles have the rating 0. The clue counts and the ratings do not change the draw. Thus "
        "their shares can be different in the sets. The figures after the split show these values "
        "for each source."
    )
    return figure, caption


def data_answer(found):
    """Return the answer of the section Data."""
    before = found.exploration["before_split"]
    shared = before["puzzles"] - int(before["puzzles_on_each_grid"].get("1", 0))
    sources = before["grids_in_more_than_one_source"]
    return (
        f"**Answer.** `train.csv` has {before['puzzles']:,} puzzles on {before['grids']:,} "
        f"solution grids. {share(shared, before['puzzles'])} of the puzzles share their grid with "
        f"a different puzzle, and {sources:,} grids have puzzles of more than one source. Thus the "
        "split puts each grid in one set, and its margins include the puzzles on the same grid."
    )


# ---- Splits ----


def rule_text(found):
    """Return the result of the rule: the selected option and its estimates."""
    settings = found.settings
    options = settings["options"]
    inside = [option for option in options if option["inside_limits"]]
    meets = [option for option in inside if option["meets_targets"]]
    selected = settings["selected"]
    lines = [
        f"The rule has {len(options)} options. {len(inside)} are inside the limits, and "
        f"{len(meets)} of these meet each target.",
        f"The rule selects a base of {100 * selected['base']:g}% and an extra part of "
        f"{100 * selected['extra']:g}%. The estimate removes "
        f"{share_of(selected['shares']['overall'])} of the training puzzles.",
    ]
    if settings["rejected_draws"]:
        lines.append(
            f"{len(settings['rejected_draws'])} draws broke a limit. The rule removed their "
            "options."
        )
    return bullets(lines)


def share_of(value):
    return f"{100 * value:.2f}%"


def ratio_text(value):
    """Return the text of a ratio of a margin to its target. None has no limit (no puzzles)."""
    return "without a limit" if value is None else f"{value:.3f}"


def draw_table(found):
    """Return the real numbers of puzzles with a score and the margins of the draw."""
    draw, targets = found.settings["draw"], found.settings["rule"]["targets"]
    rows = []
    for name in ("overall", "forum_hardest", "forum_hardest_alone", "hardest_lists", "pair"):
        cells = []
        for set_name in ("selection", "confirmation"):
            margin = draw["margins"][set_name].get(name, "none")
            number = draw["numbers"][set_name]["overall" if name == "pair" else name]
            if margin == "none":  # The confirmation set has no margin for a pair of models.
                cells.append("no margin")
            elif margin is None:  # A group with no puzzle has a margin without a limit.
                cells.append(f"{number:,} puzzles, margin without a limit")
            else:
                cells.append(f"{number:,} puzzles, ±{margin:.2f} points")
        target = f"±{targets[name]:g}" if name in targets else "no target"
        rows.append((GROUP_NAMES[name], *cells, target))
    labels = GROUP_NAMES | {"overall": "All puzzles of `train.csv`"}
    removed = [f"{labels[name]}: {share_of(value)}" for name, value in draw["shares"].items()]
    miss = ratio_text(draw["worst_miss"])
    result = f"The largest ratio of a margin to its target is {miss}. " + (
        "Thus the draw meets each target."
        if draw["meets_targets"]
        else "Thus the draw misses a target. The rule keeps the draw, because it is inside the "
        "limits."
    )
    return (
        table(("Group", "Selection set", "Confirmation set", "Target"), rows)
        + "\n\nThese shares leave the training set:\n\n"
        + bullets(removed)
        + f"\n\n{result}"
    )


def same(first, second):
    """Return True if two values of the split are the same. Floats can differ in the last digits."""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(same(first[k], second[k]) for k in first)
    if isinstance(first, list | tuple) and isinstance(second, list | tuple):
        return len(first) == len(second) and all(map(same, first, second))
    if isinstance(first, float) or isinstance(second, float):
        numbers = all(isinstance(value, int | float) for value in (first, second))
        return numbers and math.isclose(first, second, rel_tol=1e-9)
    return first == second


def repeat_split(found):
    """Make the split again from `train.csv` and compare it with the saved split. Return the grids.

    The new split uses new grid numbers from the solutions. Its arrays must be the same as the
    saved arrays. Its options, selected option and draw must be the same as in `settings.json`.
    If one is different, raise an error.
    """
    grids = grid_numbers(found.puzzles.solutions)
    arrays, settings = split.make_split(found.puzzles, grids)
    for name, array in arrays.items():
        saved = found.arrays[name]
        if saved.dtype != array.dtype or not np.array_equal(saved, array):
            raise ValueError(f"The array {name} is not the same as in the new split.")
    for key, value in json.loads(json.dumps(settings)).items():
        if not same(found.settings[key], value):
            raise ValueError(f"The value {key} of settings.json is not the same in the new split.")
    return grids


def leak_tests(found, grids):
    """Do the data tests and the leak tests of `bdh_sudoku.split.check_split` again.

    `grids` must be new grid numbers from the solutions (see `repeat_split`), not the saved numbers.
    If a test fails, raise an error. Return the audit table.
    """
    return split.check_split(found.puzzles, grids, found.arrays, found.settings)


def audit_table(found, audit):
    """Return the split audit: the puzzles and grids of each set, and what two sets share."""
    rows = [
        (name, f"{values['puzzles']:,}", f"{values['grids']:,}",
         f"{values['random_puzzles']:,}" if name != "training" else "")
        for name, values in audit["sets"].items()
    ]
    shared = [
        (pair, f"{values['grids']:,}", f"{values['puzzles']:,}")
        for pair, values in audit["shared"].items()
    ]
    outside = len(found.puzzles.clues) - sum(values["puzzles"] for values in audit["sets"].values())
    return (
        table(("Set", "Puzzles", "Grids", "Random puzzles"), rows)
        + "\n\n"
        + table(("Sets", "Shared grids", "Shared puzzles"), shared)
        + f"\n\n{outside:,} puzzles are on the extra grids and not in a hardest list. They are in "
        "no set."
    )


def by_source_figure(found, key, name, xlabel, labels=str):
    """Figure: the share of the training puzzles of each source for each value of `key`."""
    after = found.exploration["after_split"]["sources"]
    keys = sorted({int(k) for values in after.values() for k in values[key]})
    figure, (ax,) = new_figure(found, name, height=3.8)
    for source, values in after.items():
        if not values["puzzles"]:
            continue
        shares = [percent(values[key].get(str(k), 0), values["puzzles"]) for k in keys]
        ax.plot(range(len(keys)), shares, marker="o", markersize=3, label=source)
    ax.set_xticks(range(len(keys)), [labels(k) for k in keys], rotation=30)
    ax.set(xlabel=xlabel, ylabel="Training puzzles of the source (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncols=2)
    return figure


def means_by_source(found, key):
    """Return the mean value of `key` for each source of the training set, from its histogram."""
    result = {}
    for source, values in found.exploration["after_split"]["sources"].items():
        if values["puzzles"]:
            total = sum(int(k) * n for k, n in values[key].items())
            result[source] = total / values["puzzles"]
    return result


def clues_by_source_figure(found):
    figure = by_source_figure(found, "clue_counts", "s1", "Clues")
    means = means_by_source(found, "clue_counts")
    low, high = min(means, key=means.get), max(means, key=means.get)
    caption = (
        "How do the clue counts change with the source? In the final training set, "
        f"`{low}` has the lowest mean clue count ({means[low]:.1f}), and `{high}` has the highest "
        f"({means[high]:.1f}). The error analysis in notebook 2 compares the clue counts of the "
        "failures and of the solved puzzles."
    )
    return figure, caption


def median_bins(found):
    """Return the first bin of each source of the training set that reaches half of its puzzles.

    The bins come from the histogram of the ratings in `exploration.json`. At least half of the
    puzzles of the source are in this bin or in a lower bin. More than half of them are in this bin
    or in a higher bin.
    """
    result = {}
    for source, values in found.exploration["after_split"]["sources"].items():
        if values["puzzles"]:
            starts, numbers = histogram(values["rating_bins"])
            half = np.searchsorted(np.cumsum(numbers), values["puzzles"] / 2)
            result[source] = starts[half]
    return result


def ratings_by_source_figure(found):
    figure = by_source_figure(found, "rating_bins", "s2", "Rating bin", rating_label)
    medians = median_bins(found)
    low, high = min(medians, key=medians.get), max(medians, key=medians.get)
    end = "the rating 0" if medians[low] == 0 else f"a rating of at most {2 * medians[low] - 1}"
    caption = (
        "How do the ratings change with the source? In the final training set, at least half of "
        f"the puzzles of `{low}` have {end}. More than half of the puzzles of "
        f"`{high}` have a rating of at least {medians[high]}. The error analysis in notebook 2 "
        "compares the ratings of the failures and of the solved puzzles."
    )
    return figure, caption


def simple_rules_figure(found):
    """Figure: the share of the training puzzles of each source that simple rules solve."""
    after = found.exploration["after_split"]
    names = [name for name, values in after["sources"].items() if values["puzzles"]]
    figure, (ax,) = new_figure(found, "s3", height=3.4)
    rows = [*names, "all sources"]
    totals = [after["sources"][name] for name in names] + [after["all"]]
    width = 0.4
    for offset, key, label, color in (
        (-width / 2, "solved_by_singles", "Singles", "#1b6ca8"),
        (width / 2, "solved_by_singles_and_locked_candidates", "Singles and locked candidates",
         "#d1495b"),
    ):
        values = [percent(t[key], t["puzzles"]) for t in totals]
        positions = np.arange(len(rows)) + offset
        bars = ax.barh(positions, values, height=width, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], fontsize=7, padding=2)
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.set(xlabel="Training puzzles that the rules solve (%)", xlim=(0, 115))
    ax.legend(fontsize=8, loc="lower right")
    whole = after["all"]
    caption = (
        "Which share of the training puzzles do simple rules solve? Singles and locked candidates "
        f"solve {share(whole['solved_by_singles_and_locked_candidates'], whole['puzzles'])} of "
        "all training puzzles. Singles alone solve "
        f"{share(whole['solved_by_singles'], whole['puzzles'])}. Notebook 2 compares the model "
        "with these rules."
    )
    return figure, caption


# ---- Real puzzles ----


def first_solved_by_singles(found, rows):
    """Return the first row of `rows` that singles solve, or None."""
    for start in range(0, len(rows), BATCH):
        part = rows[start : start + BATCH]
        solved = (fill_cells(found.puzzles.clues[part], False) > 0).all(axis=1)
        if solved.any():
            return int(part[np.argmax(solved)])
    return None


def real_puzzles(found):
    """Return the rows of three real puzzles of the final training set, with their kind.

    The kinds are an easy puzzle that singles solve, a `forum_hardest` puzzle that is alone on its
    grid and not in a hardest list, and a puzzle of the hardest lists. Each is the first puzzle of
    its kind in the order of `train.csv`. The easy puzzle is not a puzzle of the other two kinds.
    """
    puzzles, rows = found.puzzles, np.sort(found.arrays["training"])
    names = puzzles.source_names
    forum = np.array(["forum_hardest" in name for name in names])[puzzles.sources[rows]]
    hardest = np.array([name in split.HARDEST_LISTS for name in names])[puzzles.sources[rows]]
    grids = found.arrays["grids"]
    alone = np.bincount(grids)[grids[rows]] == 1
    kinds = {
        "A `forum_hardest` puzzle that is alone on its grid": forum & ~hardest & alone,
        "A puzzle of the hardest lists": hardest,
    }
    easy = first_solved_by_singles(found, rows[~(hardest | (forum & alone))])
    chosen = {} if easy is None else {"An easy puzzle": easy}
    for kind, mask in kinds.items():
        if mask.any():
            chosen[kind] = int(rows[np.argmax(mask)])
    return chosen


def grid_text(digits):
    """Return a Sudoku grid as 11 lines of text. An empty cell is a dot."""
    lines = []
    for row in range(9):
        if row in (3, 6):
            lines.append("------+-------+------")
        cells = ["." if d == 0 else str(d) for d in digits[row * 9 : row * 9 + 9]]
        lines.append(" | ".join(" ".join(cells[i : i + 3]) for i in (0, 3, 6)))
    return lines


def puzzles_text(found, chosen):
    """Return the clues, the solution, the source and the rating of each chosen puzzle."""
    puzzles = found.puzzles
    parts = []
    for kind, row in chosen.items():
        clues, solution = puzzles.clues[row], puzzles.solutions[row]
        pairs = zip(grid_text(clues), grid_text(solution), strict=True)
        grids = "\n".join(f"{left}     {right}" for left, right in pairs)
        parts.append(
            f"**{kind}.** Row {row:,} of `train.csv`, source "
            f"`{puzzles.source_names[puzzles.sources[row]]}`, rating {puzzles.ratings[row]:,}, "
            f"{int((clues > 0).sum())} clues. The clues are on the left, and the solution is on "
            f"the right.\n\n```\n{grids}\n```"
        )
    return "\n\n".join(parts)


def splits_answer(found, audit):
    """Return the answer of the section Splits."""
    draw = found.settings["draw"]
    shared = sum(number for pair in audit["shared"].values() for number in pair.values())
    numbers = draw["numbers"]
    return (
        f"**Answer.** The three sets share {'no grid and no puzzle' if not shared else 'data'}. "
        f"The selection set has {numbers['selection']['overall']:,} random puzzles, and the "
        f"confirmation set has {numbers['confirmation']['overall']:,}. "
        + (
            "The margins of the formulas meet each target for these numbers."
            if draw["meets_targets"]
            else "The margins of the formulas miss a target for these numbers."
        )
        + " The real margins come from the scores in notebook 2."
    )


# ---- Appendix ----


def options_figure(found):
    """Figure: the worst miss of each option of the rule, and the selected option."""
    settings = found.settings
    bases, extras = settings["rule"]["bases"], settings["rule"]["extras"]
    values = np.full((len(bases), len(extras)), np.nan)
    marks = {"outside": [], "meets": []}
    for option in settings["options"]:
        i, j = bases.index(option["base"]), extras.index(option["extra"])
        miss = option["worst_miss"]
        values[i, j] = np.nan if miss is None else miss
        if not option["inside_limits"]:
            marks["outside"].append((j, i))
        elif option["meets_targets"]:
            marks["meets"].append((j, i))
    figure, (ax,) = new_figure(found, "a1", height=3.6)
    image = ax.imshow(values, aspect="auto", cmap="viridis_r", origin="lower")
    figure.colorbar(image, ax=ax, label="Worst ratio of a margin to its target")
    for (key, marker, label) in (("outside", "x", "Outside the limits"),
                                 ("meets", "o", "Meets each target")):
        if marks[key]:
            x, y = zip(*marks[key], strict=True)
            ax.scatter(x, y, marker=marker, s=14, color="white" if key == "outside" else "black",
                       facecolors="none" if key == "meets" else None, label=label)
    selected = settings["selected"]
    ax.scatter([extras.index(selected["extra"])], [bases.index(selected["base"])], marker="*",
               s=120, color="#d1495b", label="Selected")
    ax.set_xticks(range(0, len(extras), 2), [f"{100 * e:g}" for e in extras[::2]])
    ax.set_yticks(range(len(bases)), [f"{100 * b:g}" for b in bases])
    ax.set(xlabel="Extra part (%)", ylabel="Base (%)")
    # The markers of the options outside the limits are white. Thus the legend has a gray color.
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3,
              facecolor="#999999", framealpha=1)
    base, extra = 100 * selected["base"], 100 * selected["extra"]
    rejected = len(settings["rejected_draws"])
    lines = []
    if rejected == 1:
        lines.append("The draw of one option broke a limit. The rule removed this option.")
    elif rejected:
        lines.append(
            f"The draws of {rejected} options broke a limit. The rule removed these options."
        )
    if selected["meets_targets"]:
        lines.append(
            "From the remaining options inside the limits that meet each target, the rule selects "
            "the option that removes the fewest training puzzles."
        )
    else:
        lines += [
            "No remaining option inside the limits meets each target.",
            "Thus the rule selects the option with the smallest estimate of the worst ratio.",
            f"The estimate of this option is {ratio_text(selected['worst_miss'])}.",
        ]
    lines.append(f"The selected option has a base of {base:g}% and an extra part of {extra:g}%.")
    caption = (
        "Which option does the rule select? Each cell is one option, with the estimate of the "
        "largest ratio of a margin to its target. A ratio of at most 1 meets each target. "
        + " ".join(lines)
    )
    return figure, caption
