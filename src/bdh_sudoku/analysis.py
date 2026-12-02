"""The calculations of the results and of the error analysis.

All functions return only totals, and no result of one puzzle. If all 81 cells of its answer at the
last saved point are correct, the model solves a puzzle. If not, the puzzle is a failure. The error
analysis uses only random puzzles.

Margins
    All 95% margins come from 2,000 samples. Each sample draws the solution grids of the scored
    puzzles with replacement. It draws the same number of grids, and it uses all scored puzzles on
    them. A margin goes from the 2.5% value to the 97.5% value of the samples. It shows the
    variation across similar grids for fixed weights. Two models on the same puzzles use the same
    samples. Training puzzles and held-out puzzles use independent samples. The generalization gap
    has no margin if one group has fewer than two grids, or if all samples give the same value.

Conclusions
    Each conclusion has a fixed form, for example "more than half of the failures are near misses"
    (yes or no). `CONCLUSIONS` has all of them. If at least 95% of the samples give the same
    conclusion as the real puzzles, the conclusion is clear. Two error analyses agree on a
    conclusion only if it is clear in both and has the same value. If it is not clear in one of
    them, the result of the comparison is "not clear".

Small groups
    The result of a group with one puzzle is the result of this puzzle. Thus no table has such a
    group, also not as the difference of two groups. All tables by source use the same rows. They
    come from the numbers of puzzles of each source in the two held-out sets and in the fixed
    training sample, so they do not change with the scores (see `public_rows`). A source with one
    puzzle joins a source of the same score groups, or else a source that shares a score group. A
    bin of a different feature has at least `SMALLEST_BIN` puzzles, if there are enough puzzles. A
    bin of the confidence with one puzzle joins the next bin with puzzles. An edge of a bin does
    not separate one puzzle from the 5% with the lowest confidence.
"""

import dataclasses

import numpy as np

from bdh_sudoku.grid import UNITS, is_valid_solution
from bdh_sudoku.propagation import fill_cells

SAMPLES = 2_000
SAMPLES_SEED = 71007
CLEAR = 0.95  # The smallest share of the samples that give a clear conclusion.
HALF = 0.5  # The limit of each conclusion with "more than half".

NEAR_MISS = 2  # A near miss has at most this number of wrong cells.
CONFIDENCE_BINS = 10
LOWEST = 20  # The puzzles with the lowest confidence are 1/20 (5%) of all puzzles.
SMALLEST_BIN = 20

# The question and the text of each conclusion. The value of a conclusion is True, False, a number
# of passes, a direction ("higher", "lower" or "equal") or the name of a source.
CONCLUSIONS = {
    "near_misses": (1, "More than half of the failures are near misses"),
    "not_settled": (1, "More than half of the failures are not settled"),
    "changes": (2, "The model changes a correct answer to a wrong answer"),
    "passes": (
        3,
        "The first saved point where at least half of the puzzles with a correct answer had one",
    ),
    "breaks_a_rule": (4, "More than half of the failures break a Sudoku rule"),
    "source": (5, "The source with the highest error rate"),
    "clues": (5, "The mean clue count of the failures, compared with the solved puzzles"),
    "rating": (5, "The mean rating of the failures, compared with the solved puzzles"),
    "grid_puzzles": (
        5,
        "The mean number of puzzles on the grid of the failures, compared with the solved puzzles",
    ),
    "grids": (
        6,
        "Failures share a grid more often than a random spread of the same failures gives",
    ),
    "gap": (8, "The solved share of the training puzzles is higher"),
    "confidence": (
        9,
        "The 5% of the puzzles with the lowest confidence fail more often than all puzzles",
    ),
}


# ---- Margins ----


def new_generator():
    """Return the generator of the samples at its start."""
    return np.random.Generator(np.random.PCG64(SAMPLES_SEED))


def sample_weights(grids, generator):
    """Give the weight of each puzzle in each sample.

    `grids` has the number of the solution grid of each puzzle. A weight is the number of times that
    the sample draws the grid of the puzzle.
    """
    keys, positions = np.unique(grids, return_inverse=True)
    for _ in range(SAMPLES):
        draws = generator.integers(0, len(keys), len(keys))
        yield np.bincount(draws, minlength=len(keys))[positions]


def sample_shares(values, grids, generator):
    """Return the mean of the values (..., n) of the puzzles in each sample (SAMPLES, ...)."""
    # The sum for each grid is sufficient. Thus each sample needs less work.
    keys, positions = np.unique(grids, return_inverse=True)
    columns = np.vstack([np.atleast_2d(values), np.ones(len(grids))])
    sums = np.stack(
        [np.bincount(positions, weights=column, minlength=len(keys)) for column in columns]
    )
    totals = np.stack([sums @ w for w in sample_weights(np.arange(len(keys)), generator)])
    return (totals[:, :-1] / totals[:, -1:]).reshape(SAMPLES, *np.shape(values)[:-1])


def margin(samples):
    """Return the two ends of the 95% margin of the samples."""
    return np.quantile(samples, [0.025, 0.975]).tolist()


def score(correct, grids):
    """Return the score of each saved point with its margin.

    `correct` (saved points, n) is True for each correct answer. `grids` has the number of the
    solution grid of each puzzle.
    """
    result = {"puzzles": len(grids), "solved": correct.sum(axis=1).tolist()}
    if len(grids) == 0:
        return result | {"margins": [None] * len(correct)}
    samples = sample_shares(correct, grids, new_generator())
    return result | {"margins": [margin(values) for values in samples.T]}


def difference(first, second, grids):
    """Return the first score minus the second score, for two models on the same puzzles.

    `first` and `second` (n) are True for each solved puzzle.
    """
    changes = first.astype(int) - second.astype(int)
    samples = sample_shares(changes, grids, new_generator())
    return {"difference": float(changes.mean()), "margin": margin(samples)}


# ---- The puzzles of an error analysis ----


@dataclasses.dataclass(frozen=True)
class Scored:
    """The random puzzles of a set, and the answers of one model.

    `correct` (saved points, n) is True for each correct answer. `answers` (n, 81) and `confidences`
    (n) are from the last saved point. `before` (n, 81) has the answers at the saved point before
    it. `rows` has the row numbers of the puzzles in `train.csv`. `grid_puzzles` is the number of
    puzzles on the solution grid of each puzzle in `train.csv`. `source_classes` has the score
    groups of each source, for example `("forum_hardest",)`.
    """

    passes: list[int]
    correct: np.ndarray
    answers: np.ndarray
    before: np.ndarray
    confidences: np.ndarray
    clues: np.ndarray
    solutions: np.ndarray
    rows: np.ndarray
    grids: np.ndarray
    grid_puzzles: np.ndarray
    ratings: np.ndarray
    sources: np.ndarray
    source_names: list[str]
    source_classes: list[tuple]

    @property
    def failures(self):
        return ~self.correct[-1]


def first_point(points):
    """Return the first saved point (n) where `points` (saved points, n) is True.

    If there is none, the value is the number of saved points.
    """
    return np.where(points.any(axis=0), points.argmax(axis=0), len(points))


def later_wrong(correct):
    """Return True (saved points, n) for each wrong answer after a correct answer."""
    return np.logical_or.accumulate(correct) & ~correct


def power_bins(values):
    """Return the first value of the bin of each value. The bins start at 0, 1, 2, 4 and so on."""
    starts = np.concatenate([[0], 1 << np.arange(63)])
    return starts[np.searchsorted(starts, values, side="right") - 1]


def count_points(first, points):
    """Return the number of puzzles for each first saved point. The others are not in the list."""
    return np.bincount(first, minlength=points + 1)[:points].tolist()


# ---- Questions 1 to 4 ----


def near_miss_masks(scored):
    """Return a mask of the near misses and a mask of the failures that are not settled."""
    wrong = (scored.answers != scored.solutions).sum(axis=1)
    changed = (scored.answers != scored.before).any(axis=1)
    return scored.failures & (wrong <= NEAR_MISS), scored.failures & changed


def settled_failures(scored):
    """Question 1: count the near misses and the failures that are not settled."""
    near, not_settled = near_miss_masks(scored)
    return {
        "failures": int(scored.failures.sum()),
        "near_misses": int(near.sum()),
        "not_settled": int(not_settled.sum()),
        "both": int((near & not_settled).sum()),
    }


def changed_answers(scored):
    """Question 2: count the lost solves and the temporary losses.

    The two lists have the puzzles of both groups. They give the number of puzzles for each first
    correct saved point, and for each first wrong saved point after it.
    """
    wrong = later_wrong(scored.correct)
    changed = wrong.any(axis=0)
    points = len(scored.passes)
    return {
        "lost_solves": int((changed & scored.failures).sum()),
        "temporary_losses": int((changed & ~scored.failures).sum()),
        "first_correct": count_points(first_point(scored.correct[:, changed]), points),
        "first_wrong": count_points(first_point(wrong[:, changed]), points),
    }


def needed_passes(scored):
    """Question 3: count the puzzles for each first correct saved point."""
    first = first_point(scored.correct)
    points = len(scored.passes)
    return {
        "first_correct": count_points(first, points),
        "never_correct": int((first == points).sum()),
    }


def wrong_answers(scored):
    """Question 4: count the types of the failures, and their wrong cells."""
    failures = scored.failures
    clues, answers, solutions = (
        values[failures] for values in (scored.clues, scored.answers, scored.solutions)
    )
    wrong = answers != solutions
    # The number of a pair does not depend on the order of its two digits.
    pairs = 10 * np.minimum(answers, solutions) + np.maximum(answers, solutions)
    smallest, largest = np.where(wrong, pairs, 255).min(1), np.where(wrong, pairs, 0).max(1)
    units = wrong[:, UNITS].any(axis=2).sum(axis=0).reshape(3, 9).sum(axis=1)
    filled = fill_cells(clues, locked_candidates=True) > 0
    return {
        "failures": len(wrong),
        "breaks_a_rule": int((~is_valid_solution(answers)).sum()),
        "changes_a_clue": int(((clues > 0) & wrong).any(axis=1).sum()),
        "one_digit_pair": int((smallest == largest).sum()),
        **dict(zip(("rows", "columns", "boxes"), units.tolist(), strict=True)),
        "wrong_cells": int(wrong.sum()),
        "wrong_cells_that_rules_fill": int((wrong & (clues == 0) & filled).sum()),
    }


# ---- Questions 5 to 7 ----


def source_rows(*counts, classes=None, smallest=2):
    """Return the sources in each row of a table.

    Each array of `counts` has the number of puzzles of each source in one group. Each source has
    its own row. But if a row has puzzles, and fewer than `smallest` in a group, it joins the next
    smallest row with puzzles in this group. If `classes` gives the score groups of each source,
    such a row first tries the rows of the same score groups, and then the rows that share a score
    group.
    """
    classes = classes or [()] * len(counts[0])
    rows = [[source] for source in range(len(counts[0]))]

    def groups(row):
        return {classes[source] for source in row}

    for group in counts:

        def puzzles(row, group=group):
            return sum(int(group[source]) for source in row)

        while small := [row for row in rows if 0 < puzzles(row) < smallest]:
            row = small[0]
            others = [other for other in rows if other is not row and puzzles(other) > 0]
            same = [other for other in others if groups(other) == groups(row)]
            shared = [
                other
                for other in others
                if set().union(*groups(other)) & set().union(*groups(row))
            ]
            if not others:
                break  # The group has too few puzzles.
            other = min(same or shared or others, key=puzzles)
            rows = [r for r in rows if r is not row and r is not other] + [sorted(row + other)]
    return sorted(rows)


def feature_bins(values, failures):
    """Return the puzzles and the failures of each bin of a feature, from low to high values.

    A bin has the next values until it has at least `SMALLEST_BIN` puzzles. If the last bin is
    smaller, the bin before it gets its puzzles.
    """
    values, positions = np.unique(values, return_inverse=True)
    puzzles = np.bincount(positions, minlength=len(values))
    failed = np.bincount(positions[failures], minlength=len(values))
    bins, start = [], 0
    for end in range(1, len(values) + 1):
        if puzzles[start:end].sum() >= SMALLEST_BIN or end == len(values):
            bins.append((start, end))
            start = end
    if len(bins) > 1 and puzzles[slice(*bins[-1])].sum() < SMALLEST_BIN:
        bins[-2:] = [(bins[-2][0], bins[-1][1])]
    return [
        {
            "first": int(values[start]),
            "last": int(values[end - 1]),
            "puzzles": int(puzzles[start:end].sum()),
            "failures": int(failed[start:end].sum()),
        }
        for start, end in bins
    ]


def public_rows(populations, classes):
    """Return the rows of all tables by source (see "Small groups").

    Each array of `populations` has the source of each puzzle of one population: the random puzzles
    of each held-out set and the fixed training sample. `classes` has the score groups of each
    source.
    """
    counts = [np.bincount(sources, minlength=len(classes)) for sources in populations]
    return source_rows(*counts, classes=classes)


def features(scored, rows):
    """Question 5: count the puzzles and the failures for the values of each feature.

    `rows` gives the sources of each row (see `public_rows`). The ratings and the numbers of puzzles
    on a grid use the bins that start at 0, 1, 2, 4, 8 and so on. The function can join small bins.
    """
    names, failures = scored.source_names, scored.failures
    puzzles = np.bincount(scored.sources, minlength=len(names))
    failed = np.bincount(scored.sources[failures], minlength=len(names))
    return {
        "sources": [
            {
                "sources": [names[source] for source in row],
                "puzzles": int(puzzles[row].sum()),
                "failures": int(failed[row].sum()),
            }
            for row in rows
        ],
        "clues": feature_bins((scored.clues > 0).sum(axis=1), failures),
        "rating": feature_bins(power_bins(scored.ratings), failures),
        "grid_puzzles": feature_bins(power_bins(scored.grid_puzzles), failures),
    }


def failures_on_grids(scored):
    """Question 6: count the grids for their number of scored puzzles and their failures.

    The two numbers use the bins that start at 0, 1, 2, 4, 8 and so on.
    """
    _, positions = np.unique(scored.grids, return_inverse=True)
    puzzles = np.bincount(positions)
    failures = np.bincount(positions[scored.failures], minlength=len(puzzles))
    pairs = np.stack([power_bins(puzzles), power_bins(failures)], axis=1)
    values, counts = np.unique(pairs, axis=0, return_counts=True)
    distribution = [
        {"puzzles_from": first, "failures_from": second, "grids": count}
        for (first, second), count in zip(values.tolist(), counts.tolist(), strict=True)
    ]
    return {
        "grids": len(puzzles),
        "grids_with_failures": int((failures > 0).sum()),
        "grids_with_two_or_more_failures": int((failures > 1).sum()),
        "failures_on_these_grids": int(failures[failures > 1].sum()),
        "most_failures": int(failures.max(initial=0)),
        "distribution": distribution,
    }


def shared_failures(failures):
    """Question 7: count the puzzles for each number of models that fail.

    `failures` has a mask of the same puzzles for each model. The function also counts the puzzles
    for each combination of models that fail, and the puzzles on which a model fails.
    """
    names = list(failures)
    masks = np.stack([failures[name] for name in names])
    codes = (1 << np.arange(len(names))) @ masks
    counts = np.bincount(codes, minlength=1 << len(names))
    return {
        "puzzles": masks.shape[1],
        "with_a_failure": int(masks.any(axis=0).sum()),
        "number_of_models": np.bincount(masks.sum(axis=0), minlength=len(names) + 1).tolist(),
        "combinations": [
            {
                "models": [name for i, name in enumerate(names) if code >> i & 1],
                "puzzles": int(count),
            }
            for code, count in enumerate(counts)
        ],
    }


# ---- Questions 8 and 9 ----


def is_clear(value, samples):
    """Return the record of a conclusion. `samples` has the conclusion of each sample."""
    agree = sum(sample == value for sample in samples)
    return {"value": value, "clear": value is not None and agree >= CLEAR * SAMPLES}


def share_gap(training, training_grids, held_out, held_out_grids):
    """Return the two scores, the training share minus the held-out share, and the conclusion.

    `training` and `held_out` are True for each solved puzzle. The two groups use independent
    samples.
    """
    groups = {"training": training, "held_out": held_out}
    result = {
        name: {"puzzles": len(values), "solved": int(values.sum())}
        for name, values in groups.items()
    }
    result |= {"difference": None, "margin": None}
    conclusion = {"value": None, "clear": False}
    if len(training) and len(held_out):
        result["difference"] = float(training.mean() - held_out.mean())
        conclusion["value"] = result["difference"] > 0
        if min(len(np.unique(training_grids)), len(np.unique(held_out_grids))) > 1:
            generator = new_generator()
            samples = sample_shares(held_out, held_out_grids, generator)
            samples = sample_shares(training, training_grids, generator) - samples
            conclusion = is_clear(conclusion["value"], (samples > 0).tolist())
            if samples.min() < samples.max():
                result["margin"] = margin(samples)
    return result, conclusion


def generalization_gap(training, held_out, rows):
    """Question 8: compare the solved shares of the training puzzles and the held-out puzzles.

    Both values are `Scored`. `rows` gives the sources of each row (see `public_rows`). Return the
    comparison, and the conclusion for all sources together.
    """

    def compare(*masks):
        (first, second), (a, b) = masks, (training, held_out)
        return share_gap(
            ~a.failures[first], a.grids[first], ~b.failures[second], b.grids[second]
        )

    names = held_out.source_names
    everything, conclusion = compare(slice(None), slice(None))
    sources = []
    for row in rows:
        values, _ = compare(np.isin(training.sources, row), np.isin(held_out.sources, row))
        sources.append({"sources": [names[source] for source in row]} | values)
    return {"all": everything, "sources": sources}, conclusion


def lowest_confidence(scored):
    """Return the positions of the puzzles from low to high confidence.

    If the confidence is the same, the lower row number is first.
    """
    return np.lexsort((scored.rows, scored.confidences))


def failures_in_lowest(failures, weights):
    """Return the number of failures in the first `ceil(0.05 · N)` puzzles, and this number.

    `failures` and `weights` have the order of `lowest_confidence`. A weight is the number of times
    that a puzzle counts. `N` is the sum of the weights.
    """
    ends = np.cumsum(weights)
    count = -(-int(ends[-1]) // LOWEST)
    used = np.clip(count - (ends - weights), 0, weights)  # The last puzzle can count in part.
    return int(used[failures].sum()), count


def confidence(scored):
    """Question 9: compare the confidence with the solved puzzles.

    The 10 bins have equal widths from 0 to 1, and the last bin includes 1. A bin with one puzzle
    joins the next bin with puzzles, and the empty bins between them. If the edge between two bins
    is one puzzle from the end of the 5% with the lowest confidence, the two bins join. `first` and
    `last` give the ends of each bin. If the 5% are one puzzle, their failures are not public.
    """
    solved = ~scored.failures
    failures = scored.failures[lowest_confidence(scored)]
    found, count = failures_in_lowest(failures, np.ones(len(failures), dtype=int))
    # A confidence has the type float32. Thus this product is exact.
    numbers = (scored.confidences.astype(np.float64) * CONFIDENCE_BINS).astype(int)
    numbers = np.minimum(numbers, CONFIDENCE_BINS - 1)  # The last bin includes 1.
    counts = np.bincount(numbers, minlength=CONFIDENCE_BINS)
    bins = [[number] for number in range(CONFIDENCE_BINS)]
    while True:
        sizes = [int(counts[b].sum()) for b in bins]
        edges = np.cumsum(sizes)[:-1]  # The puzzles before each edge.
        near = [i for i, edge in enumerate(edges) if abs(edge - count) == 1]
        single = [i for i, size in enumerate(sizes) if size == 1]
        with_puzzles = [i for i, size in enumerate(sizes) if size and single and i != single[0]]
        if near:
            first, last = near[0], near[0] + 1
        elif single and with_puzzles:
            later = [i for i in with_puzzles if i > single[0]]
            first, last = sorted((single[0], later[0] if later else with_puzzles[-1]))
        else:
            break
        bins[first : last + 1] = [sum(bins[first : last + 1], [])]
    rows = []
    for numbers_of_bin in bins:
        in_bin = np.isin(numbers, numbers_of_bin)
        mean = None
        if in_bin.any():
            mean = float(scored.confidences[in_bin].mean(dtype=np.float64))
        rows.append(
            {
                "first": numbers_of_bin[0] / CONFIDENCE_BINS,
                "last": (numbers_of_bin[-1] + 1) / CONFIDENCE_BINS,
                "puzzles": int(in_bin.sum()),
                "mean_confidence": mean,
                "solved": int(solved[in_bin].sum()),
            }
        )
    lowest = {"puzzles": count, "failures": found if count > 1 else None}
    return {"bins": rows, "lowest": lowest, "failures": int(failures.sum())}


# ---- Conclusions ----


class Conclusions:
    """This class finds the conclusions of one error analysis, but not the conclusion `gap`.

    `rows` gives the sources of each public row (see `public_rows`). By default, each source has its
    own row. The conclusion about the source uses only the rows with at least `SMALLEST_BIN` puzzles
    in this set.
    """

    def __init__(self, scored, rows=None):
        self.scored = scored
        failures = scored.failures
        near, not_settled = near_miss_masks(scored)
        breaks_a_rule = np.zeros(len(failures), dtype=bool)
        breaks_a_rule[failures] = ~is_valid_solution(scored.answers[failures])
        self.groups = {  # Some failures are in each group.
            "near_misses": near,
            "not_settled": not_settled,
            "breaks_a_rule": breaks_a_rule,
        }
        # The scored puzzles and the failures of each grid, and one puzzle of each grid.
        _, self.first_of_grid, positions = np.unique(
            scored.grids, return_index=True, return_inverse=True
        )
        self.grid_puzzles = np.bincount(positions)
        self.grid_failures = np.bincount(positions[failures], minlength=len(self.grid_puzzles))
        self.features = {
            "clues": (scored.clues > 0).sum(axis=1),
            "rating": scored.ratings,
            "grid_puzzles": scored.grid_puzzles,
        }
        self.changed = later_wrong(scored.correct).any(axis=0)
        self.first = first_point(scored.correct)
        # The row number puts puzzles with the same confidence in order. The reverse order shows if
        # a conclusion depends on this order.
        self.orders = [lowest_confidence(scored), np.lexsort((-scored.rows, scored.confidences))]
        names = scored.source_names
        counts = np.bincount(scored.sources, minlength=len(names))
        rows = rows or [[source] for source in range(len(names))]
        rows = [row for row in rows if counts[row].sum() >= SMALLEST_BIN]
        self.row_names = [" and ".join(names[source] for source in row) for row in rows]
        # The puzzles of the smaller rows are in no row of this conclusion (the number -1).
        row_of_source = {source: number for number, row in enumerate(rows) for source in row}
        self.source_row = np.array([row_of_source.get(s, -1) for s in scored.sources.tolist()])

    def find(self, weights):
        """Return each conclusion. `weights` is the number of times that each puzzle counts."""
        scored, failures = self.scored, self.scored.failures
        failed, solved = weights * failures, weights * ~failures
        failure_count, solved_count = int(failed.sum()), int(solved.sum())

        def more_than_half(number):
            return bool(number > HALF * failure_count) if failure_count else None

        result = {name: more_than_half(weights[mask].sum()) for name, mask in self.groups.items()}
        result["changes"] = bool(weights[self.changed].any())

        points = np.bincount(self.first, weights=weights, minlength=len(scored.passes) + 1)
        points = np.cumsum(points[:-1])  # The last number has the puzzles with no correct answer.
        half = np.argmax(points >= HALF * points[-1])
        result["passes"] = scored.passes[half] if points[-1] else None

        used = self.source_row >= 0
        sources = [
            np.bincount(self.source_row[used], weights=w[used], minlength=len(self.row_names))
            for w in (failed, weights)
        ]
        # A row with no puzzles in this sample has no rate. It cannot be the highest row.
        rates = np.where(sources[1] > 0, sources[0] / np.maximum(sources[1], 1), -1)
        highest = np.flatnonzero(rates == rates.max()) if (rates >= 0).any() else []
        unique = failure_count and len(highest) == 1  # A tie has no value.
        result["source"] = self.row_names[highest[0]] if unique else None

        result["grids"] = self.failures_share_grids(weights) if failure_count else None

        for name, values in self.features.items():
            result[name] = None
            if failure_count and solved_count:
                # These products are whole numbers. Thus the comparison has no round-off.
                first = int(values @ failed) * solved_count
                second = int(values @ solved) * failure_count
                result[name] = (
                    "higher" if first > second else "lower" if first < second else "equal"
                )

        answers = set()
        for order in self.orders:
            lowest, count = failures_in_lowest(failures[order], weights[order])
            # Compare the failure rates: lowest / count and failure_count / N. They are exact.
            answers.add(bool(lowest * int(weights.sum()) > failure_count * count))
        # If the order of equal confidences changes the answer, there is no value. If the 5% are
        # one puzzle, the answer is the result of this puzzle. Then there is also no value.
        single = -(-int(weights.sum()) // LOWEST) < 2
        result["confidence"] = (
            answers.pop() if failure_count and len(answers) == 1 and not single else None
        )
        return result

    def failures_share_grids(self, weights):
        """Return True if more pairs of failures share a grid than in a random spread.

        A grid with `f` failures has `f · (f - 1)` ordered pairs of failures. In the random spread,
        the same `F` failures go to `F` of the same `N` puzzles. Then the mean number of pairs of
        failures on a grid with `n` puzzles is `F · (F - 1) · n · (n - 1) / (N · (N - 1))`.
        """
        grid_weights = weights[self.first_of_grid]  # The number of times each grid counts.
        n, f = self.grid_puzzles, self.grid_failures
        puzzles, failures = grid_weights @ n, grid_weights @ f
        if puzzles < 2:
            return None
        # Both sides are whole numbers. Thus the comparison has no round-off.
        pairs = int(grid_weights @ (f * (f - 1))) * puzzles * (puzzles - 1)
        random = failures * (failures - 1) * int(grid_weights @ (n * (n - 1)))
        return bool(pairs > random)

    def all(self):
        """Return the record of each conclusion (see `is_clear`)."""
        main = self.find(np.ones(len(self.scored.rows), dtype=int))
        weights = sample_weights(self.scored.grids, new_generator())
        samples = [self.find(values) for values in weights]
        return {
            name: is_clear(value, [sample[name] for sample in samples])
            for name, value in main.items()
        }


def error_analysis(scored, rows, training=None, conclusion_rows=None):
    """Return the results and the conclusions of the questions 1 to 6, 8 and 9.

    `scored` has the held-out puzzles. `rows` gives the sources of each public row (see
    `public_rows`). `training` has the training puzzles of the same model. If it is None, there is
    no result for question 8. `conclusion_rows` are the rows of the source conclusion. Both sets
    of puzzles use the same rows. By default, they are `rows`.
    """
    gap, gap_conclusion = None, {"value": None, "clear": False}
    if training is not None:
        gap, gap_conclusion = generalization_gap(training, scored, rows)
    conclusions = Conclusions(scored, conclusion_rows or rows).all() | {"gap": gap_conclusion}
    return {
        "puzzles": len(scored.rows),
        "settled": settled_failures(scored),
        "changes": changed_answers(scored),
        "passes": needed_passes(scored),
        "types": wrong_answers(scored),
        "features": features(scored, rows),
        "grids": failures_on_grids(scored),
        "gap": gap,
        "confidence": confidence(scored),
        "conclusions": {name: conclusions[name] for name in CONCLUSIONS},
    }


def shared_source(first, second):
    """Return True if two rows of sources share a source."""
    return bool(set(first.split(" and ")) & set(second.split(" and ")))


def compare_conclusions(first, second):
    """Question 10: compare the conclusions of two error analyses.

    Return "the same", "different" or "not clear" for each conclusion.
    """
    result = {}
    for name in CONCLUSIONS:
        one, two = first[name], second[name]
        if not (one["clear"] and two["clear"]):
            result[name] = "not clear"
        elif one["value"] == two["value"]:
            result[name] = "the same"
        elif name == "source" and shared_source(one["value"], two["value"]):
            result[name] = "not clear"  # The two sets joined the sources in different rows.
        else:
            result[name] = "different"
    return result


def points_changed(correct, first, second):
    """Count the answers that become correct and wrong between two saved points."""
    before, after = correct[first], correct[second]
    return {
        "puzzles": len(before),
        "becomes_correct": int((after & ~before).sum()),
        "becomes_wrong": int((before & ~after).sum()),
    }

