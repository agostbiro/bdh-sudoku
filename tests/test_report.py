"""Tests of the tables, figures and texts of notebook 2, and of the notebook itself.

Two made-up puzzles, one with one wrong cell, go through the score and report functions. The score
is exactly 1/2. The texts give the numbers of the results. The figures show the values of the
results at the correct places. Notebook 2 runs from top to bottom in a new kernel with the made-up
results of each stage, and with the public results in `results/`. It needs no graphics processing
unit (GPU) and no long job.
"""

import json
import re

import numpy as np
import pytest

pytest.importorskip("matplotlib")
nbclient = pytest.importorskip("nbclient")
nbformat = pytest.importorskip("nbformat")

from bdh_sudoku import analysis, report, results  # noqa: E402
from bdh_sudoku.paths import REPO_DIR  # noqa: E402
from bdh_sudoku.score import TRM_MULTIPLY_ADDS, saved_passes, solved  # noqa: E402

NOTEBOOK = REPO_DIR / "notebooks" / "results.ipynb"


def load(stages, stage):
    return json.loads((stages / stage / "results" / "results.json").read_text())


def test_numbers_with_no_denominator_have_no_value():
    assert report.share(1, 3) == "33.3%" and report.share(0, 0) == "no value"
    assert report.count(1_234, 5_000) == "1,234 of 5,000 (24.7%)"
    assert report.ends(None) == "no margin"
    assert report.ends([0.0123, -0.004], points=True) == "95% margin: +1.2 to -0.4 points"
    assert report.model_name("search_2/named/update_00062500.pt") == "search_2, update 62,500"


def test_one_wrong_cell_gives_a_score_of_exactly_one_half():
    from made_up import random_solutions

    solutions = random_solutions(2, seed=700)
    answers = np.stack([solutions, solutions])  # Two saved points: 16 and 4,096 passes.
    answers[1, 1, 5] = answers[1, 1, 5] % 9 + 1
    correct = solved(answers, solutions)
    record = {"groups": {"overall": analysis.score(correct, np.array([0, 1]))}}
    assert report.end_score(record) == (1, 2)
    assert report.score_text(record).startswith("1 of 2 (50.0%, 95% margin: ")
    assert record["groups"]["overall"]["solved"] == [2, 1]


def test_multiply_adds_give_the_calculation_match():
    assert report.multiply_adds(1) == 570_074_112
    assert TRM_MULTIPLY_ADDS == 672 * 305_135_616
    for layers, match in ((1, 359), (2, 358), (4, 356)):
        assert match in saved_passes(layers)
        assert report.multiply_adds(match) <= TRM_MULTIPLY_ADDS
        assert report.multiply_adds(match + layers) > TRM_MULTIPLY_ADDS
    assert round(report.multiply_adds(4_096) / TRM_MULTIPLY_ADDS, 1) == 11.4


def test_summary_gives_the_official_score_first(stages):
    complete = load(stages, "complete")
    solved, puzzles = report.end_score(complete["test"])
    summary = report.summary_text(complete)
    assert summary.startswith(f"**The official model solved {report.count(solved, puzzles)} test")
    assert "exact score for the test file, with no margin" in summary
    confirmation = complete["analyses"][-1]["score"]
    assert report.score_text(confirmation) in summary
    assert "`final_2`" in summary and "the model of the final run" in summary

    no_test = report.summary_text(load(stages, "no_test"))
    assert no_test.startswith("**On the confirmation set, the official model solved")
    search = report.summary_text(load(stages, "search"))
    assert "There is no score of the official model on new puzzles yet." in search
    assert "can be too high" in search
    running = report.summary_text(load(stages, "running"))
    assert "each selection score is preliminary" in running


def test_search_table_and_differences(stages):
    found = load(stages, "final")
    table = report.search_table(found)
    lines = table.splitlines()
    assert len(lines) == 2 + 4 and lines[2].startswith("| search_1 | 1 layer | complete |")
    assert "| winner |" in lines[3] and "final run of the winner, official model" in lines[5]
    record = found["models"]["final_2"]
    assert report.score_text(record) in lines[5]
    differences = report.differences_text(found)
    assert differences.count("\n- ") == 4 and "`final_2` minus `search_2`" in differences
    assert "preliminary" in report.search_table(load(stages, "running"))


def test_pass_table_gives_the_multiples_of_the_trm_mlp_count(stages):
    found = load(stages, "complete")
    rows = report.pass_table(found).splitlines()[2:]
    assert [row.split(" | ")[0] for row in rows] == [
        "| 358 (calculation match)",
        "| 672",
        "| 1,024",
        "| 2,048",
        "| 4,096",
    ]
    assert [row.split(" | ")[1] for row in rows] == ["1.00", "1.87", "2.85", "5.69", "11.39"]
    assert 358 * 570_074_112 <= TRM_MULTIPLY_ADDS
    test = found["test"]["groups"]["overall"]
    assert rows[-1].endswith(f"| {report.count(test['solved'][-1], test['puzzles'])} |")


def test_titles_give_the_checkpoint(stages):
    titles = [title for title, _ in report.analyses(load(stages, "complete"))]
    assert titles == [
        "First error analysis: search_2, update 62,500 (selection set)",
        "First error analysis of the official model: final_2, update 125,000 (selection set)",
        "Final error analysis: final_2, update 125,000 (confirmation set)",
    ]


def test_search_run_that_did_not_start(stages):
    found = load(stages, "running")
    found["runs"]["search_4"] = None
    text = report.stop_text(found)
    assert "These search runs did not start: `search_4`." in text
    assert "| search_4 |  | not started | no complete score |" in report.search_table(found)
    assert report.summary_text(found)


def test_bins_of_two_analyses_are_at_their_own_values(stages):
    found = load(stages, "complete")
    first = found["analyses"][0]["features"]
    first["clues"] = [{"first": 0, "last": 40, "puzzles": 10, "failures": 5}]
    first["rating"] = [{"first": 2, "last": 4, "puzzles": 10, "failures": 1}]
    figure, _ = report.question_5(found)[0]
    axes = {ax.get_xlabel(): ax for ax in figure.axes}
    segments = axes["Clue count"].collections[0].get_segments()
    assert [list(point) for point in segments[0]] == [[-0.45, 50.0], [40.45, 50.0]]
    assert report.bin_positions("rating", {"first": 2, "last": 4}) == (2, 3)
    assert report.bin_positions("rating", {"first": 0, "last": 1}) == (0, 1)


def test_claims_follow_the_margins():
    values = {"difference": 0.01, "margin": [0.002, 0.03]}
    assert report.direction(values) == "higher"
    assert report.direction(values | {"margin": [-0.03, -0.002]}) == "lower"
    assert report.direction(values | {"margin": [-0.01, 0.03]}) == "not clear"
    assert report.direction(values | {"margin": None}) == "not clear"


def test_figures_show_the_curves_of_the_results(stages):
    found = load(stages, "complete")
    figure, caption = report.training_figure(found)
    loss, rate = figure.axes
    labels = [line.get_label() for line in loss.lines]
    assert labels == ["search_1", "search_2", "search_4", "final_2"]
    run = found["runs"]["final_2"]
    assert list(rate.lines[3].get_ydata()) == [point["rate"] for point in run["loss"]]
    assert caption.startswith("How does the training go?")

    figure, _ = report.score_figure(found)
    (axes,) = figure.axes
    assert [line.get_label() for line in axes.lines] == [
        "selection set",
        "confirmation set",
        "test set",
    ]
    test = found["test"]["groups"]["overall"]
    expected = [100 * solved / test["puzzles"] for solved in test["solved"]]
    assert list(axes.lines[2].get_ydata()) == pytest.approx(expected)
    assert report.score_figure(load(stages, "running")) == "There is no score of a winner yet."
    assert figure.get_suptitle() == "Made-up results"


def test_same_figure_gives_the_same_svg_with_no_image_data(stages):
    found = load(stages, "complete")
    first, second = (report.svg(report.question_6(found)[0][0]) for _ in range(2))
    assert first == second and "<image" not in first and "base64" not in first
    # The identifiers have the name of the figure and numbers in their order, and no checksum.
    assert re.search(r'id="q6-p\d+"', first) and not re.search(r'id="[pm][0-9a-f]{10}"', first)
    other = report.svg(report.question_5(found)[0][0])
    ids = [set(re.findall(r'id="([^"]+)"', text)) for text in (first, other)]
    assert not ids[0] & ids[1]  # Two figures have different identifiers.
    references = set(re.findall(r'(?:url\(#|href="#)([^")]+)', first))
    assert references and references <= ids[0]  # Each reference has its identifier.


def test_question_10_compares_the_conclusions(stages):
    found = load(stages, "complete")
    text = report.question_10(found)
    results_of = list(found["comparison"].values())
    for result in ("the same", "different", "not clear"):
        number = results_of.count(result)
        if number:
            assert f"**{result.capitalize()}** ({number} of {len(results_of)})" in text
    assert text.count("\n- Question") == len(results_of)
    assert "is not complete yet" in report.question_10(load(stages, "search"))


def test_errors_answer_gives_the_rule_of_a_clear_source_conclusion(stages):
    found = load(stages, "complete")
    conclusions = found["analyses"][-1]["conclusions"]
    assert report.SOURCE_RULE not in report.errors_answer(found)  # It is not clear here.
    conclusions["source"]["clear"] = True
    text = report.errors_answer(found)
    assert "The row of sources with the highest error rate: " in text
    assert text.endswith(report.SOURCE_RULE)


def test_public_results_of_the_repo_agree_with_the_code():
    found = results.load_results()
    assert report.summary_text(found) and report.claims_table(found)
    # The results command reads the decisions of the project owner in this folder. Made-up
    # decisions must not be there.
    assert not (found["made_up"] and (REPO_DIR / "results" / "decisions.json").exists())


@pytest.mark.parametrize("stage", ["running", "search", "final", "no_test", "complete", "refusal"])
def test_notebook_runs_from_top_to_bottom(stage, stages, refusal, monkeypatch):
    folder = refusal / "no_test" if stage == "refusal" else stages / stage
    monkeypatch.setenv("BDH_SUDOKU_RESULTS", str(folder / "results"))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = nbclient.NotebookClient(
        notebook, timeout=300, kernel_name="python3", resources={"metadata": {"path": REPO_DIR}}
    )
    client.execute()
    outputs = [output for cell in notebook.cells for output in cell.get("outputs", [])]
    assert all(output["output_type"] == "display_data" for output in outputs)
    first = notebook.cells[1]["outputs"][0]["data"]["text/markdown"]
    assert first.startswith(report.MADE_UP)
    figures = sum("image/svg+xml" in output["data"] for output in outputs)
    assert figures == (2 if stage == "running" else 9)
