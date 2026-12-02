"""Tests of the error analysis and the margins.

Six made-up puzzles with known answers give exact counts for each question. The samples of the
margins draw the grids with replacement and use all puzzles on the drawn grids. Two models on the
same puzzles use the same samples. No table has a group with one puzzle. The conclusions and their
comparison follow their fixed rules.
"""

import dataclasses

import numpy as np
import pytest
from made_up import random_solutions

from bdh_sudoku import analysis

PASSES = [16, 32, 3_968, 4_096]
SOLUTIONS = random_solutions(6, seed=500)


def wrong(solution, cells, digits=None):
    """Return the solution with new digits in some cells. By default, each digit is one larger."""
    answer = solution.copy()
    for i, cell in enumerate(cells):
        answer[cell] = digits[i] if digits else answer[cell] % 9 + 1
    return answer


def swap_in_row(solution):
    """Return the solution with two digits of row 0 in the place of each other (columns 0 and 3)."""
    answer = solution.copy()
    answer[[0, 3]] = answer[[3, 0]]
    return answer


def made_up_scored():
    """Return six puzzles with these answers at the four saved points (C is the solution):

    0: C C C C  (solved)
    1: W C W W  (a lost solve: one wrong cell, settled)
    2: C W C C  (a temporary loss)
    3: W W W V  (never correct: five wrong cells, one is a clue, not settled)
    4: W W W V  (never correct: two digits change places in a row, not settled)
    5: C W W C  (a temporary loss)
    """
    s = SOLUTIONS
    one = wrong(s[1], [40])
    five = wrong(s[3], [0, 1, 10, 40, 80])
    other_five = wrong(s[3], [0, 1, 10, 40, 79])
    pair, other_pair = swap_in_row(s[4]), wrong(s[4], [5])
    w5 = wrong(s[5], [7])
    answers = np.stack(
        [
            [s[0], one, s[2], five, other_pair, s[5]],
            [s[0], s[1], wrong(s[2], [3]), five, other_pair, w5],
            [s[0], one, s[2], five, other_pair, w5],
            [s[0], one, s[2], other_five, pair, s[5]],
        ]
    )
    clues = s.copy()
    clues[1, 40] = 0  # The rules fill this wrong cell.
    clues[3, [1, 10, 40, 79]] = 0  # Cell 0 stays a clue. The rules fill the other cells.
    clues[4] = 0  # With no clues, the rules fill no cell.
    return analysis.Scored(
        passes=PASSES,
        correct=(answers == s).all(axis=-1),
        answers=answers[-1],
        before=answers[-2],
        confidences=np.array([0.95, 0.31, 1.0, 0.1, 0.35, 0.95], dtype=np.float32),
        clues=clues,
        solutions=s,
        rows=np.array([5, 4, 3, 2, 1, 0]),
        grids=np.array([0, 1, 1, 1, 2, 3]),
        grid_puzzles=np.array([1, 3, 3, 3, 1, 2]),
        ratings=np.array([0, 10, 3, 50, 40, 1]),
        sources=np.array([0, 0, 1, 1, 2, 2]),
        source_names=["a", "b", "c"],
        source_classes=[(), ("forum_hardest",), ("forum_hardest", "hardest_lists")],
    )


SCORED = made_up_scored()
TRAINING_SOURCES = np.array([0, 0, 1, 1, 2, 2])  # The sources of a made-up training sample.
ROWS = analysis.public_rows([SCORED.sources, TRAINING_SOURCES], SCORED.source_classes)


def made_up_scored_of(n):
    """Return n made-up puzzles with the first answers of SCORED. The tests use only some values."""
    positions = np.arange(n) % 6
    return analysis.Scored(
        passes=PASSES,
        correct=SCORED.correct[:, positions],
        answers=SCORED.answers[positions],
        before=SCORED.before[positions],
        confidences=SCORED.confidences[positions],
        clues=SCORED.clues[positions],
        solutions=SCORED.solutions[positions],
        rows=np.arange(n),
        grids=np.arange(n),
        grid_puzzles=np.ones(n, dtype=int),
        ratings=SCORED.ratings[positions],
        sources=SCORED.sources[positions],
        source_names=SCORED.source_names,
        source_classes=SCORED.source_classes,
    )


def test_failures_close_to_correct_and_not_settled():
    assert analysis.settled_failures(SCORED) == {
        "failures": 3,
        "near_misses": 2,
        "not_settled": 2,
        "both": 1,
    }


def test_lost_solves_and_temporary_losses():
    assert analysis.changed_answers(SCORED) == {
        "lost_solves": 1,
        "temporary_losses": 2,
        "first_correct": [2, 1, 0, 0],
        "first_wrong": [0, 2, 1, 0],
    }


def test_first_correct_saved_points():
    assert analysis.needed_passes(SCORED) == {"first_correct": [3, 1, 0, 0], "never_correct": 2}


def test_types_of_the_wrong_answers():
    assert analysis.wrong_answers(SCORED) == {
        "failures": 3,
        "breaks_a_rule": 3,
        "changes_a_clue": 1,
        "one_digit_pair": 2,
        "rows": 1 + 4 + 1,
        "columns": 1 + 4 + 2,
        "boxes": 1 + 3 + 2,
        "wrong_cells": 1 + 5 + 2,
        "wrong_cells_that_rules_fill": 1 + 4 + 0,
    }


def test_wrong_answer_with_valid_units_breaks_no_rule():
    answers = SCORED.answers.copy()
    answers[1] = SOLUTIONS[0]  # A different valid solution is the wrong answer of puzzle 1.
    correct = SCORED.correct.copy()
    correct[-1] = (answers == SOLUTIONS).all(axis=1)
    scored = dataclasses.replace(SCORED, correct=correct, answers=answers)
    found = analysis.wrong_answers(scored)
    assert found["failures"] == 3 and found["breaks_a_rule"] == 2


def test_wrong_answers_with_no_failure():
    solved = dataclasses.replace(SCORED, correct=SCORED.correct | True, answers=SOLUTIONS)
    assert analysis.wrong_answers(solved)["failures"] == 0
    assert analysis.settled_failures(solved)["near_misses"] == 0


def test_features(monkeypatch):
    monkeypatch.setattr(analysis, "SMALLEST_BIN", 2)
    clues = (SCORED.clues > 0).sum(axis=1)
    assert clues.tolist() == [81, 80, 81, 77, 0, 81]
    found = analysis.features(SCORED, ROWS)
    assert found["sources"] == [
        {"sources": ["a"], "puzzles": 2, "failures": 1},
        {"sources": ["b"], "puzzles": 2, "failures": 1},
        {"sources": ["c"], "puzzles": 2, "failures": 1},
    ]
    # The values 0, 77 and 80 have one puzzle each. Thus each of them shares a bin.
    assert found["clues"] == [
        {"first": 0, "last": 77, "puzzles": 2, "failures": 2},
        {"first": 80, "last": 81, "puzzles": 4, "failures": 1},
    ]
    # The rating bins start at 0, 1, 2, 4, 8, 16 and 32.
    assert found["rating"] == [
        {"first": 0, "last": 1, "puzzles": 2, "failures": 0},
        {"first": 2, "last": 8, "puzzles": 2, "failures": 1},
        {"first": 32, "last": 32, "puzzles": 2, "failures": 2},
    ]
    # The bin that starts at 2 has the grids with 2 and 3 puzzles.
    assert found["grid_puzzles"] == [
        {"first": 1, "last": 1, "puzzles": 2, "failures": 1},
        {"first": 2, "last": 2, "puzzles": 4, "failures": 2},
    ]


def test_bins_join_small_values_and_the_last_bin():
    values, failures = np.array([1, 1, 2, 3, 3, 3, 4]), np.array([1, 0, 1, 0, 0, 1, 1], bool)
    assert analysis.feature_bins(values, failures) == [
        {"first": 1, "last": 4, "puzzles": 7, "failures": 4}
    ]
    values = np.repeat(np.arange(5), [20, 3, 17, 25, 1])
    bins = analysis.feature_bins(values, np.zeros(len(values), dtype=bool))
    expected = [(0, 0, 20), (1, 2, 20), (3, 4, 26)]
    assert [(b["first"], b["last"], b["puzzles"]) for b in bins] == expected


def test_source_with_one_puzzle_joins_the_next_smallest_row():
    assert analysis.source_rows(np.array([5, 1, 3, 0, 9])) == [[0], [1, 2], [3], [4]]
    assert analysis.source_rows(np.array([1, 1, 4])) == [[0, 1], [2]]
    # A row can also have one puzzle in the second group.
    assert analysis.source_rows(np.array([4, 4, 4]), np.array([2, 1, 0])) == [[0, 1], [2]]
    assert analysis.source_rows(np.array([1, 0])) == [[0], [1]]  # There is no other puzzle.


def test_small_source_first_joins_a_source_of_the_same_score_groups():
    classes = [(), ("hardest",), (), ("hardest",)]
    counts = np.array([3, 1, 2, 9])
    assert analysis.source_rows(counts) == [[0], [1, 2], [3]]
    assert analysis.source_rows(counts, classes=classes) == [[0], [1, 3], [2]]
    # With a limit of 10 puzzles, the rows join until each row has 10 puzzles.
    assert analysis.source_rows(counts, classes=classes, smallest=10) == [[0, 1, 2, 3]]
    assert analysis.source_rows(np.array([9, 12, 1]), smallest=10) == [[0, 2], [1]]
    # With no source of the same score groups, the next choice is a source that shares a group.
    classes = [(), ("forum",), ("forum", "hardest"), ("forum", "hardest")]
    assert analysis.source_rows(np.array([5, 1, 40, 30]), classes=classes) == [[0], [1, 3], [2]]


def test_one_set_of_rows_for_all_populations():
    # A has one puzzle in the second held-out set. Thus it is in the same row in all tables.
    counts = ([5, 9, 9], [1, 9, 9], [5, 5, 9])
    selection, confirmation, training = (np.repeat(np.arange(3), n) for n in counts)
    rows = analysis.public_rows([selection, confirmation, training], [(), (), ()])
    assert rows == [[0, 1], [2]]


def test_failures_on_grids():
    assert analysis.failures_on_grids(SCORED) == {
        "grids": 4,
        "grids_with_failures": 2,
        "grids_with_two_or_more_failures": 1,
        "failures_on_these_grids": 2,
        "most_failures": 2,
        "distribution": [
            {"puzzles_from": 1, "failures_from": 0, "grids": 2},
            {"puzzles_from": 1, "failures_from": 1, "grids": 1},
            {"puzzles_from": 2, "failures_from": 2, "grids": 1},
        ],
    }


def test_shared_failures_of_three_models():
    failures = {
        "search_1": np.array([1, 1, 0, 1, 0], bool),
        "search_2": np.array([1, 0, 0, 1, 1], bool),
        "search_4": np.array([1, 0, 0, 0, 0], bool),
    }
    found = analysis.shared_failures(failures)
    assert found["puzzles"] == 5 and found["number_of_models"] == [1, 2, 1, 1]
    combinations = {tuple(row["models"]): row["puzzles"] for row in found["combinations"]}
    assert combinations == {
        (): 1,
        ("search_1",): 1,
        ("search_2",): 1,
        ("search_1", "search_2"): 1,
        ("search_4",): 0,
        ("search_1", "search_4"): 0,
        ("search_2", "search_4"): 0,
        ("search_1", "search_2", "search_4"): 1,
    }


def test_confidence_bins_and_lowest_confidence():
    found = analysis.confidence(SCORED)
    bins = found["bins"]
    # The 5% with the lowest confidence are ceil(0.05 · 6) = 1 puzzle. The edge after the empty bin
    # 0 is one puzzle from it. Thus bins 0 and 1 join. Bin 1 has one puzzle. Thus it joins bin 3.
    assert [(b["first"], b["last"], b["puzzles"]) for b in bins] == [
        (0.0, 0.4, 3),
        *((n / 10, (n + 1) / 10, 0) for n in range(4, 9)),
        (0.9, 1.0, 3),
    ]
    assert bins[1] == {
        "first": 0.4,
        "last": 0.5,
        "puzzles": 0,
        "mean_confidence": None,
        "solved": 0,
    }
    assert bins[0]["solved"] == 0 and bins[-1]["solved"] == 3
    assert bins[0]["mean_confidence"] == pytest.approx((0.1 + 0.31 + 0.35) / 3)
    assert bins[-1]["mean_confidence"] == pytest.approx((0.95 + 1.0 + 0.95) / 3)
    # The 5% are one puzzle. Thus their failures are not public.
    assert found["lowest"] == {"puzzles": 1, "failures": None} and found["failures"] == 3


def test_no_edge_of_a_bin_is_one_puzzle_from_the_lowest_puzzles():
    scored = made_up_scored_of(40)
    confidences = np.repeat(np.array([0.15, 0.55, 0.95], dtype=np.float32), [3, 10, 27])
    found = analysis.confidence(dataclasses.replace(scored, confidences=confidences))
    # The 5% are 2 puzzles. The edge after bin 1 has 3 puzzles before it. Thus bin 1 joins the next
    # bins up to bin 5. The edge after them has 13 puzzles before it.
    assert [(b["first"], b["last"], b["puzzles"]) for b in found["bins"]] == [
        (0.0, 0.1, 0),
        (0.1, 0.6, 13),
        (0.6, 0.7, 0),
        (0.7, 0.8, 0),
        (0.8, 0.9, 0),
        (0.9, 1.0, 27),
    ]
    assert found["lowest"]["puzzles"] == 2 and found["lowest"]["failures"] is not None


def test_lower_row_number_is_first_if_the_confidence_is_the_same():
    confidences = SCORED.confidences.copy()
    confidences[0] = confidences[3] = 0.1  # Puzzle 0 is solved, and puzzle 3 is a failure.

    def lowest(scored):
        failures = scored.failures[analysis.lowest_confidence(scored)]
        return analysis.failures_in_lowest(failures, np.ones(6, dtype=int))[0]

    scored = dataclasses.replace(SCORED, confidences=confidences)
    assert lowest(scored) == 1  # Rows 5 and 2
    scored = dataclasses.replace(scored, rows=np.array([0, 4, 3, 2, 1, 5]))
    assert lowest(scored) == 0  # Rows 0 and 2
    # The answer depends on the order of the equal confidences. Thus the conclusion has no value.
    assert analysis.Conclusions(scored).find(np.ones(6, dtype=int))["confidence"] is None


def test_count_of_the_lowest_puzzles_is_exact():
    assert [-(-n // analysis.LOWEST) for n in (1, 20, 21, 40, 41)] == [1, 1, 2, 2, 3]
    failures = np.array([True, False, True])
    # Weights 10, 10 and 21: 41 puzzles, thus the first 3. All 3 are copies of the first puzzle.
    assert analysis.failures_in_lowest(failures, np.array([10, 10, 21])) == (3, 3)
    assert analysis.failures_in_lowest(failures, np.array([1, 39, 1])) == (1, 3)


def test_conclusions_of_the_made_up_puzzles():
    found = analysis.Conclusions(SCORED).find(np.ones(6, dtype=int))
    assert found == {
        "near_misses": True,  # 2 of 3
        "not_settled": True,  # 2 of 3
        "breaks_a_rule": True,
        # Grid 1 has 2 failures: 2 · 1 = 2 pairs. A random spread of the 3 failures over the 6
        # puzzles gives 3 · 2 · (3 · 2) / (6 · 5) = 1.2 pairs.
        "grids": True,
        "changes": True,
        "passes": 16,  # 3 of 4 puzzles with a correct answer are correct at 16 passes.
        "source": None,  # No row has 20 puzzles.
        "clues": "lower",  # The failures have 0, 77 and 80 clues. The others have 81.
        "rating": "higher",
        "grid_puzzles": "higher",
        "confidence": None,  # The 5% are one puzzle. Thus its result has no value.
    }
    # Puzzle 4 counts three times. It is a failure, and the only failure on its grid.
    weights = np.array([1, 1, 1, 1, 3, 1])
    found = analysis.Conclusions(SCORED).find(weights)
    # 8 puzzles and 5 failures. 2 pairs, and 5 · 4 · (3 · 2) / (8 · 7) = 2.14 pairs at random.
    assert found["grids"] is False and found["near_misses"] is True


def test_source_conclusion_uses_only_public_rows_with_20_puzzles():
    scored = made_up_scored_of(45)  # The sources a, b and c have 16, 15 and 14 puzzles.
    weights = np.ones(45, dtype=int)
    assert analysis.Conclusions(scored).find(weights)["source"] is None
    found = analysis.Conclusions(scored, [[0], [1, 2]]).find(weights)
    assert found["source"] == "b and c"  # The row of a has fewer than 20 puzzles.


def test_sample_with_no_puzzle_in_the_rows_has_no_source():
    scored = made_up_scored_of(45)  # The sources a, b and c have 16, 15 and 14 puzzles.
    conclusions = analysis.Conclusions(scored, [[0], [1, 2]])
    # This sample has only the puzzles of source a. Its row has fewer than 20 puzzles.
    weights = (scored.sources == 0).astype(int)
    assert weights @ scored.failures > 0
    assert conclusions.find(weights)["source"] is None


def test_confidence_conclusion_compares_two_failure_rates():
    scored = made_up_scored_of(40)
    assert scored.failures.sum() == 20  # 50% of all puzzles fail.
    weights = np.ones(40, dtype=int)
    # The 5% with the lowest confidence are 2 puzzles.
    for low, expected in (([1, 3], True), ([0, 2], False), ([0, 1], False)):
        confidences = np.full(40, 0.9, dtype=np.float32)
        confidences[low] = 0.1
        changed = dataclasses.replace(scored, confidences=confidences)
        # Puzzles 1 and 3 fail (100%), 0 and 2 do not (0%), and 0 and 1 have 50%.
        assert analysis.Conclusions(changed).find(weights)["confidence"] is expected


def test_tie_of_the_highest_error_rate_has_no_value(monkeypatch):
    monkeypatch.setattr(analysis, "SMALLEST_BIN", 2)
    found = analysis.Conclusions(SCORED).find(np.ones(6, dtype=int))
    assert found["source"] is None  # Each source has 1 failure of 2 puzzles.
    weights = np.array([1, 1, 1, 1, 3, 1])
    assert analysis.Conclusions(SCORED).find(weights)["source"] == "c"


def test_spread_of_the_failures_over_the_grids():
    # Grid 0: 4 puzzles and 2 failures. Grids 1 to 4: 1 puzzle and no failure each.
    grids = np.array([0, 0, 0, 0, 1, 2, 3, 4])
    failures = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    scored = dataclasses.replace(
        made_up_scored_of(len(grids)), grids=grids, correct=np.stack([~failures] * 4)
    )
    # 2 pairs. At random: 2 · 1 · (4 · 3) / (8 · 7) = 0.43 pairs. Thus the answer is yes.
    assert analysis.Conclusions(scored).failures_share_grids(np.ones(8, dtype=int)) is True
    # The two failures on two grids of 4 puzzles: 0 pairs, and 0.86 pairs at random.
    grids = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    failures = np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
    scored = dataclasses.replace(scored, grids=grids, correct=np.stack([~failures] * 4))
    assert analysis.Conclusions(scored).failures_share_grids(np.ones(8, dtype=int)) is False


def test_conclusions_with_no_failure_have_no_value():
    solved = dataclasses.replace(SCORED, correct=SCORED.correct | True, answers=SOLUTIONS)
    found = analysis.Conclusions(solved).find(np.ones(6, dtype=int))
    assert found["near_misses"] is None and found["source"] is None and found["clues"] is None
    assert found["grids"] is None and found["confidence"] is None
    assert found["changes"] is False and found["passes"] == 16


def test_conclusion_is_clear_if_95_percent_of_the_samples_agree():
    samples = [True] * 1_900 + [False] * 100
    assert analysis.is_clear(True, samples) == {"value": True, "clear": True}
    assert analysis.is_clear(True, samples[1:] + [False]) == {"value": True, "clear": False}
    assert analysis.is_clear(None, [None] * 2_000)["clear"] is False


def test_comparison_of_two_analyses():
    names = list(analysis.CONCLUSIONS)

    def record(value, clear):
        return {"value": value, "clear": clear}

    first = {name: record(True, True) for name in names}
    second = dict(first)
    second[names[0]] = record(False, True)
    second[names[1]] = record(True, False)
    found = analysis.compare_conclusions(first, second)
    assert found[names[0]] == "different" and found[names[1]] == "not clear"
    assert all(found[name] == "the same" for name in names[2:])
    # Rows that share a source are not a clear difference.
    for value, expected in (("a and b", "not clear"), ("c", "different")):
        one, two = (dict(first, source=record(v, True)) for v in ("a", value))
        assert analysis.compare_conclusions(one, two)["source"] == expected


def test_conclusions_of_the_samples_use_the_rule(monkeypatch):
    conclusions = analysis.Conclusions(SCORED)
    main = conclusions.find(np.ones(6, dtype=int))
    found = conclusions.all()
    assert set(found) == set(analysis.CONCLUSIONS) - {"gap"}
    assert {name: record["value"] for name, record in found.items()} == main
    # 6.25% of the samples have no failure, because they draw only grids 0 and 3.
    assert found["breaks_a_rule"]["clear"] is False
    monkeypatch.setattr(analysis, "CLEAR", 0.9)
    assert conclusions.all()["breaks_a_rule"]["clear"] is True


# ---- Margins ----


def test_samples_draw_grids_with_replacement_and_use_all_their_puzzles():
    solved = np.array([1, 0, 1, 1, 0, 0, 1])
    grids = np.array([7, 7, 3, 9, 9, 9, 5])
    found = analysis.sample_shares(solved, grids, analysis.new_generator())
    generator = analysis.new_generator()
    keys = np.unique(grids)
    for sample in found[:50]:
        drawn = keys[generator.integers(0, len(keys), len(keys))]
        chosen = np.concatenate([np.flatnonzero(grids == grid) for grid in drawn])
        assert sample == pytest.approx(solved[chosen].mean())
    assert found.shape == (analysis.SAMPLES,)


def test_score_has_a_margin_for_each_saved_point():
    correct = np.array([[1, 0, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=bool)
    grids = np.array([0, 1, 2, 3, 4, 5])
    found = analysis.score(correct, grids)
    assert found["puzzles"] == 6 and found["solved"] == [3, 5]
    samples = analysis.sample_shares(correct, grids, analysis.new_generator())
    for point in range(2):
        assert found["margins"][point] == np.quantile(samples[:, point], [0.025, 0.975]).tolist()
    # With one grid, all samples are the same. The margin has the same two ends.
    assert analysis.score(correct[:, :1], grids[:1])["margins"] == [[1.0, 1.0], [1.0, 1.0]]
    assert analysis.score(correct[:, :0], grids[:0])["margins"] == [None, None]


def test_difference_uses_the_same_samples_for_two_models():
    first = np.array([1, 0, 1, 1, 0, 1], dtype=bool)
    second = np.array([0, 0, 1, 1, 1, 0], dtype=bool)
    grids = np.array([0, 0, 1, 2, 2, 3])
    found = analysis.difference(first, second, grids)
    samples = [analysis.sample_shares(m, grids, analysis.new_generator()) for m in (first, second)]
    expected = np.quantile(samples[0] - samples[1], [0.025, 0.975])
    assert found["difference"] == pytest.approx(1 / 6)
    assert found["margin"] == pytest.approx(expected.tolist())


def test_generalization_gap_uses_independent_samples():
    training = dataclasses.replace(SCORED, sources=np.array([0, 0, 0, 1, 1, 2]))
    rows = analysis.public_rows([SCORED.sources, training.sources], SCORED.source_classes)
    assert rows == [[0], [1, 2]]  # The error table of this set has the same rows.
    gap, conclusion = analysis.generalization_gap(training, SCORED, rows)
    assert gap["all"]["training"] == {"puzzles": 6, "solved": 3}
    assert gap["all"]["held_out"] == {"puzzles": 6, "solved": 3}
    assert gap["all"]["difference"] == 0
    generator = analysis.new_generator()
    held_out = analysis.sample_shares(~SCORED.failures, SCORED.grids, generator)
    samples = analysis.sample_shares(~training.failures, training.grids, generator) - held_out
    assert gap["all"]["margin"] == np.quantile(samples, [0.025, 0.975]).tolist()
    assert conclusion["value"] is False
    sources = {tuple(row["sources"]): row for row in gap["sources"]}
    # Source c has one training puzzle. Thus it is in a row with source b.
    assert set(sources) == {("a",), ("b", "c")}
    assert sources["b", "c"]["training"] == {"puzzles": 3, "solved": 1}


def test_gap_with_samples_that_all_agree_is_clear_with_no_margin():
    training, held_out = np.ones(4, dtype=bool), np.array([True, False, True, False])
    found, _ = analysis.share_gap(training, np.arange(4), held_out, np.array([0, 1, 0, 1]))
    assert found["difference"] == 0.5 and found["margin"] is not None
    found, conclusion = analysis.share_gap(training, np.arange(4), held_out, np.array([0, 0, 1, 1]))
    # Each grid has one solved and one wrong puzzle. Thus all samples give 0.5.
    assert found["margin"] is None and conclusion == {"value": True, "clear": True}


def test_gap_with_one_grid_has_no_margin():
    found, conclusion = analysis.share_gap(
        np.array([True, False]), np.array([4, 4]), np.array([True, True, False]), np.arange(3)
    )
    assert found["difference"] == pytest.approx(1 / 2 - 2 / 3)
    assert found["margin"] is None and conclusion == {"value": False, "clear": False}
    found, _ = analysis.share_gap(np.array([], bool), np.array([]), np.array([True]), np.array([1]))
    assert found["difference"] is None


def test_points_changed():
    correct = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=bool)
    assert analysis.points_changed(correct, 0, 1) == {
        "puzzles": 4,
        "becomes_correct": 1,
        "becomes_wrong": 1,
    }


def test_planned_numbers():
    assert (analysis.SAMPLES, analysis.SAMPLES_SEED, analysis.CLEAR) == (2_000, 71_007, 0.95)
    assert (analysis.NEAR_MISS, analysis.CONFIDENCE_BINS, analysis.LOWEST) == (2, 10, 20)
