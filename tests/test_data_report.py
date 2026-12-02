"""Tests of the texts, tables and figures of notebook 1, and of the notebook itself.

A made-up `train.csv` goes through the real split command. The texts and the figures give the
numbers of its saved totals. The notebook loads the real data only if the checksums of `train.csv`
and of the split are correct. The new split of the notebook finds a changed array or value. The
leak tests use new grid numbers and find a leak. The three real puzzles follow their rule. Notebook
1 runs from top to bottom in a new kernel with the made-up data. It needs no graphics processing
unit (GPU) and no long job.
"""

import dataclasses
import json
import re
import shutil
from unittest import mock

import numpy as np
import pytest
from made_up import made_up_puzzles, write_csv

pytest.importorskip("matplotlib")
nbclient = pytest.importorskip("nbclient")
nbformat = pytest.importorskip("nbformat")

from bdh_sudoku import data, data_report, split  # noqa: E402
from bdh_sudoku.paths import REPO_DIR  # noqa: E402
from bdh_sudoku.propagation import fill_cells  # noqa: E402

NOTEBOOK = REPO_DIR / "notebooks" / "data.ipynb"


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    """Return a folder with a made-up `train.csv` and its split from the real split command."""
    folder = tmp_path_factory.mktemp("made_up_data")
    puzzles, _ = made_up_puzzles(1_500, seed=300)
    write_csv(folder / "train.csv", puzzles)
    checksum = data.sha256((folder / "train.csv").read_bytes())
    command = ["split", "--train", str(folder / "train.csv"), "--out", str(folder / "split")]
    with (
        mock.patch.object(data, "TRAIN_SHA256", checksum),
        mock.patch.object(data, "TRAIN_PUZZLES", len(puzzles.clues)),
        mock.patch("sys.argv", command),
    ):
        split.main()
    return folder


@pytest.fixture(scope="session")
def found(folder):
    return data_report.load(folder, made_up=True)


def test_real_data_needs_the_checksums_of_the_project(folder, monkeypatch):
    with pytest.raises(ValueError, match="not train.csv of the revision"):
        data_report.load(folder)
    checksum = data.sha256((folder / "train.csv").read_bytes())
    monkeypatch.setattr(data, "TRAIN_SHA256", checksum)
    monkeypatch.setattr(data, "TRAIN_PUZZLES", 1)
    with pytest.raises(ValueError, match="puzzles, not 1"):
        data_report.load(folder)
    puzzles = data_report.load(folder, made_up=True).puzzles
    monkeypatch.setattr(data, "TRAIN_PUZZLES", len(puzzles.clues))
    with pytest.raises(ValueError, match="not the expected checksum"):
        data_report.load(folder)  # The split is not the split of this project.
    saved = split.load_split(folder / "split")[0]
    checksums = {f"{name}.npy": data.sha256((folder / "split" / f"{name}.npy").read_bytes())
                 for name in saved}
    exploration = data.sha256((folder / "split" / "exploration.json").read_bytes())
    monkeypatch.setattr(split, "PROJECT_SHA256", checksums | {"exploration.json": exploration})
    found = data_report.load(folder)
    assert not found.made_up and len(found.puzzles.clues) == len(puzzles.clues)
    monkeypatch.setattr(data, "REVISION", "a different revision")
    with pytest.raises(ValueError, match="not for train.csv of the revision"):
        data_report.load(folder)
    # The rule and the seeds of the split must be those of the code, also for made-up data.
    monkeypatch.setattr(split, "DRAW_SEED", 1)
    with pytest.raises(ValueError, match="rule or the seeds"):
        data_report.load(folder, made_up=True)


def test_texts_give_the_saved_totals(found):
    before = found.exploration["before_split"]
    _, caption = data_report.sources_figure(found)
    assert f"It has {before['puzzles']:,} puzzles on {before['grids']:,} distinct" in caption
    checks = data_report.checks_text(found)
    for key in ("duplicate_puzzles", "invalid_solutions", "wrong_clues"):
        assert f"| {before[key]:,} |" in checks
    assert "Each solution is valid and agrees with its clues." in checks
    duplicates = before["duplicate_puzzles"]
    assert f"`train.csv` has {duplicates:,} puzzles with the same clues as an earlier" in checks
    options = found.settings["options"]
    inside = sum(option["inside_limits"] for option in options)
    meets = sum(option["inside_limits"] and option["meets_targets"] for option in options)
    assert f"{len(options)} options. {inside} are inside the limits, and {meets}" in (
        data_report.rule_text(found)
    )
    table = data_report.draw_table(found)
    draw = found.settings["draw"]
    for name in ("overall", "forum_hardest", "forum_hardest_alone", "hardest_lists"):
        cells = [
            f"{draw['numbers'][set_name][name]:,} puzzles, "
            f"±{draw['margins'][set_name][name]:.2f} points"
            for set_name in ("selection", "confirmation")
        ]
        assert f"| {data_report.GROUP_NAMES[name]} | {cells[0]} | {cells[1]} |" in table
    assert "no margin" in table  # The confirmation set has no margin for a pair of models.
    share = data_report.share_of(draw["shares"]["overall"])
    assert f"- All puzzles of `train.csv`: {share}" in table
    one = int(before["puzzles_on_each_grid"]["1"])
    shared = data_report.share(before["puzzles"] - one, before["puzzles"])
    assert f"{shared} of the puzzles share their grid" in data_report.data_answer(found)
    # Each puzzle that is not in a set is on an extra grid and not in a hardest list.
    audit = found.settings["audit"]
    names = ("training", "selection", "confirmation")
    rows = np.concatenate([found.arrays[name] for name in names])
    outside = np.setdiff1d(np.arange(len(found.puzzles.clues)), rows)
    assert f"{len(outside):,} puzzles are on the extra grids" in (
        data_report.audit_table(found, audit)
    )
    hardest = [found.puzzles.source_names.index(name) for name in split.HARDEST_LISTS]
    assert not np.isin(found.puzzles.sources[outside], hardest).any()


def test_texts_of_other_cases():
    exploration = {
        "before_split": {
            "puzzles": 4, "grids": 3, "grids_in_more_than_one_source": 0, "duplicate_puzzles": 0,
            "invalid_solutions": 0, "wrong_clues": 0, "puzzles_on_each_grid": {"1": 2, "2": 1},
        },
        "after_split": {"sources": {
            "a": {"puzzles": 2, "rating_bins": {"0": 1, "32": 1}},
            "b": {"puzzles": 3, "rating_bins": {"4": 1, "32": 2}},
        }},
    }
    found = data_report.Found(None, {}, {}, exploration, True)
    assert "No grid has puzzles of more than one source." in data_report.checks_text(found)
    assert "and 0 grids have puzzles of more than one source" in data_report.data_answer(found)
    # One of two puzzles of `a` has the rating 0. Two of three puzzles of `b` have 32 or more.
    assert data_report.median_bins(found) == {"a": 0, "b": 32}
    _, caption = data_report.ratings_by_source_figure(found)
    assert "at least half of the puzzles of `a` have the rating 0" in caption
    assert "More than half of the puzzles of `b` have a rating of at least 32" in caption
    # Two of the four puzzles of `c` have a rating of at most 3.
    exploration["after_split"]["sources"] = {
        "c": {"puzzles": 4, "rating_bins": {"1": 1, "2": 1, "4": 2}},
        "b": {"puzzles": 3, "rating_bins": {"4": 1, "32": 2}},
    }
    _, caption = data_report.ratings_by_source_figure(found)
    assert "at least half of the puzzles of `c` have a rating of at most 3" in caption
    # A float and None are not the same, in both orders.
    assert not data_report.same(0.9, None) and not data_report.same(None, 0.9)


def test_texts_with_no_limit_and_no_option_on_target(found):
    draw = found.settings["draw"] | {"worst_miss": None, "meets_targets": False}
    numbers = {name: dict(values) for name, values in draw["numbers"].items()}
    margins = {name: dict(values) for name, values in draw["margins"].items()}
    numbers["selection"]["forum_hardest_alone"] = 0
    margins["selection"]["forum_hardest_alone"] = None
    draw |= {"numbers": numbers, "margins": margins}
    changed = dataclasses.replace(found, settings=found.settings | {"draw": draw})
    table = data_report.draw_table(changed)
    assert "The largest ratio of a margin to its target is without a limit" in table
    assert "| `forum_hardest`, alone on its grid | 0 puzzles, margin without a limit |" in table
    assert table.count("no margin") == 1  # Only for the pair of models in the confirmation set.
    selected = found.settings["selected"]
    assert not selected["meets_targets"]  # The made-up data is too small for the targets.
    _, caption = data_report.options_figure(found)
    assert "No remaining option inside the limits meets each target." in caption
    assert f"The estimate of this option is {data_report.ratio_text(selected['worst_miss'])}." in (
        caption
    )
    selected = selected | {"meets_targets": True}
    changed = dataclasses.replace(found, settings=found.settings | {"selected": selected})
    _, caption = data_report.options_figure(changed)
    assert "From the remaining options inside the limits that meet each target" in caption
    settings = found.settings | {"rejected_draws": found.settings["options"][:2]}
    _, caption = data_report.options_figure(dataclasses.replace(found, settings=settings))
    assert "The draws of 2 options broke a limit. The rule removed these options." in caption


def test_figures_show_the_saved_totals(found):
    figure, _ = data_report.sources_figure(found)
    names = list(found.exploration["before_split"]["sources"])
    for ax, key in zip(figure.axes, ("puzzles", "grids"), strict=True):
        widths = [patch.get_width() for patch in ax.patches]
        sources = found.exploration["before_split"]["sources"]
        assert widths == [sources[name][key] for name in names]
    figure, _ = data_report.simple_rules_figure(found)
    after = found.exploration["after_split"]["all"]
    widths = [patch.get_width() for patch in figure.axes[0].patches]
    assert widths[len(widths) // 2 - 1] == pytest.approx(
        100 * after["solved_by_singles"] / after["puzzles"]
    )
    before, after = found.exploration["before_split"], found.exploration["after_split"]
    # The bins of the grid sizes start at 1, 2, 4, 8 and so on.
    figure, _ = data_report.grid_sizes_figure(found)
    sizes = {int(k): n for k, n in before["puzzles_on_each_grid"].items()}
    def start(size):
        return 1 << (size.bit_length() - 1)

    starts = sorted({start(size) for size in sizes})
    grids = [sum(n for s, n in sizes.items() if start(s) == b) for b in starts]
    puzzles = [sum(s * n for s, n in sizes.items() if start(s) == b) for b in starts]
    for ax, values in zip(figure.axes, (grids, puzzles), strict=True):
        assert [patch.get_height() for patch in ax.patches] == values
    figure, _ = data_report.clues_ratings_figure(found)
    for ax, key in zip(figure.axes, ("clue_counts", "rating_bins"), strict=True):
        values = [before[key][k] for k in sorted(before[key], key=int)]
        assert [patch.get_height() for patch in ax.patches] == values
    for function, key in (
        (data_report.clues_by_source_figure, "clue_counts"),
        (data_report.ratings_by_source_figure, "rating_bins"),
    ):
        figure, _ = function(found)
        keys = sorted({int(k) for v in after["sources"].values() for k in v[key]})
        lines = {line.get_label(): line.get_ydata() for line in figure.axes[0].get_lines()}
        for source, values in after["sources"].items():
            shares = [100 * values[key].get(str(k), 0) / values["puzzles"] for k in keys]
            np.testing.assert_allclose(lines[source], shares)
    figure, _ = data_report.options_figure(found)
    image = figure.axes[0].get_images()[0].get_array()
    rule = found.settings["rule"]
    for option in found.settings["options"]:
        i, j = rule["bases"].index(option["base"]), rule["extras"].index(option["extra"])
        if option["worst_miss"] is None:  # A ratio with no limit has no color.
            assert np.ma.is_masked(image[i, j]) or np.isnan(image[i, j])
        else:
            assert image[i, j] == pytest.approx(option["worst_miss"])
    labels = [
        function(found)[0].get_label()
        for function in (
            data_report.sources_figure,
            data_report.grid_sizes_figure,
            data_report.clues_ratings_figure,
            data_report.clues_by_source_figure,
            data_report.ratings_by_source_figure,
            data_report.simple_rules_figure,
            data_report.options_figure,
        )
    ]
    assert len(set(labels)) == len(labels)


def test_new_split_finds_a_changed_array_or_value(found):
    grids = data_report.repeat_split(found)
    assert data_report.leak_tests(found, grids) == found.settings["audit"]
    draw = found.settings["draw"] | {"worst_miss": 7.77}
    changed = dataclasses.replace(found, settings=found.settings | {"draw": draw})
    with pytest.raises(ValueError, match="value draw of settings.json"):
        data_report.repeat_split(changed)
    arrays = found.arrays | {"selection": found.arrays["selection"][::-1].copy()}
    with pytest.raises(ValueError, match="array selection is not the same"):
        data_report.repeat_split(dataclasses.replace(found, arrays=arrays))
    # The last digits of a float can be different.
    assert data_report.same({"a": [0.1 + 0.2]}, {"a": [0.3]})
    assert not data_report.same({"a": 0.3}, {"a": 0.31}) and not data_report.same(1, "1")


def test_leak_tests_use_new_grid_numbers_and_find_a_leak(found):
    grids = data_report.repeat_split(found)
    arrays = dict(found.arrays)
    arrays["training"] = np.sort(np.append(arrays["training"], arrays["selection"][0]))
    with pytest.raises(RuntimeError, match="leak test failed"):
        data_report.leak_tests(dataclasses.replace(found, arrays=arrays), grids)
    # A split of wrong grid numbers: each puzzle has its own number. Two sets share a true grid.
    wrong = np.arange(len(found.puzzles.clues))
    arrays, settings = split.make_split(found.puzzles, wrong)
    changed = dataclasses.replace(found, arrays=arrays, settings=found.settings | settings)
    with pytest.raises(RuntimeError, match="leak test failed"):
        data_report.leak_tests(changed, grids)
    with pytest.raises(ValueError, match="not the same"):
        data_report.repeat_split(changed)


def test_real_puzzles_follow_their_rule(found):
    chosen = data_report.real_puzzles(found)
    puzzles, rows = found.puzzles, np.sort(found.arrays["training"])
    names = [puzzles.source_names[source] for source in puzzles.sources[rows]]
    per_grid = np.bincount(found.arrays["grids"])
    singles = (fill_cells(puzzles.clues[rows], False) > 0).all(axis=1)
    kinds = {
        "An easy puzzle": singles,
        "A `forum_hardest` puzzle that is alone on its grid": np.array(
            [
                "forum_hardest" in name and name not in split.HARDEST_LISTS and per_grid[grid] == 1
                for name, grid in zip(names, found.arrays["grids"][rows], strict=True)
            ]
        ),
        "A puzzle of the hardest lists": np.isin(names, split.HARDEST_LISTS),
    }
    # The easy puzzle is not a puzzle of the other two kinds.
    others = [int(rows[np.argmax(mask)]) for mask in list(kinds.values())[1:]]
    easy = kinds["An easy puzzle"] & ~np.logical_or(*list(kinds.values())[1:])
    expected = dict(zip(kinds, [int(rows[np.argmax(easy)]), *others], strict=True))
    assert chosen == expected and list(chosen) == list(kinds) and len(set(chosen.values())) == 3


def test_each_kind_of_real_puzzle_needs_its_own_rule(found):
    puzzles, grids = found.puzzles, found.arrays["grids"]
    rows = np.arange(len(grids))
    singles = (fill_cells(puzzles.clues, False) > 0).all(axis=1)
    locked = (fill_cells(puzzles.clues, True) > 0).all(axis=1)
    names = np.array(puzzles.source_names)[puzzles.sources]
    hardest = np.isin(names, split.HARDEST_LISTS)
    forum = np.array(["forum_hardest" in name for name in names])
    alone = np.bincount(grids)[grids] == 1
    # The first puzzle needs locked candidates. Thus it is not the easy puzzle.
    only_locked = np.flatnonzero(locked & ~singles)[0]
    easy = np.flatnonzero(singles & ~hardest & ~forum & (rows > only_locked))[0]
    # The first puzzle that is alone on its grid is in a hardest list. It is not the second kind.
    first = np.flatnonzero(hardest & alone)[0]
    other = np.flatnonzero(forum & ~hardest & alone & (rows > first))[0]
    training = np.array([only_locked, easy, first, other], dtype=np.int32)
    chosen = data_report.real_puzzles(
        dataclasses.replace(found, arrays=found.arrays | {"training": training})
    )
    assert chosen["An easy puzzle"] == easy
    assert chosen["A `forum_hardest` puzzle that is alone on its grid"] == other
    assert hardest[chosen["A puzzle of the hardest lists"]]
    # The first puzzle that singles solve is in a hardest list. Thus it is not the easy puzzle,
    # also if a different puzzle of the hardest lists comes before it.
    both = np.flatnonzero(singles & hardest)[0]
    before = np.flatnonzero(hardest & ~singles & (rows < both))
    training = np.array([*before[:1], both, easy], dtype=np.int32)
    chosen = data_report.real_puzzles(
        dataclasses.replace(found, arrays=found.arrays | {"training": training})
    )
    assert chosen == {"An easy puzzle": easy, "A puzzle of the hardest lists": training[0]}
    # A `forum_hardest` puzzle that is alone on its grid and that singles solve is not easy.
    alone_easy = np.flatnonzero(singles & forum & ~hardest & alone)[0]
    training = np.array([alone_easy, easy], dtype=np.int32)
    chosen = data_report.real_puzzles(
        dataclasses.replace(found, arrays=found.arrays | {"training": training})
    )
    assert chosen["An easy puzzle"] == easy


def test_text_of_a_puzzle_has_its_clues_and_solution(found):
    chosen = data_report.real_puzzles(found)
    text = data_report.puzzles_text(found, chosen)
    blocks = re.findall(r"```\n(.*?)\n```", text, flags=re.DOTALL)
    assert len(blocks) == len(chosen)
    for block, row in zip(blocks, chosen.values(), strict=True):
        left, right = [], []
        for line in block.splitlines():
            if "+" in line:
                continue
            first, second = line.split("     ")
            left += [c for c in first if c.isdigit() or c == "."]
            right += [c for c in second if c.isdigit()]
        clues = [0 if c == "." else int(c) for c in left]
        assert clues == found.puzzles.clues[row].tolist()
        assert [int(c) for c in right] == found.puzzles.solutions[row].tolist()


def test_made_up_data_says_so(found):
    assert data_report.setup_text(found).startswith(data_report.MADE_UP)
    figure, _ = data_report.grid_sizes_figure(found)
    assert figure.get_suptitle() == "Made-up data"
    assert data.DATASET not in data_report.credits_text(found)
    real = dataclasses.replace(found, made_up=False)
    assert data.REVISION in data_report.credits_text(real)


def test_notebook_runs_from_top_to_bottom(folder, monkeypatch):
    monkeypatch.setenv("BDH_SUDOKU_MADE_UP_DATA", str(folder))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = nbclient.NotebookClient(
        notebook, timeout=300, kernel_name="python3", resources={"metadata": {"path": REPO_DIR}}
    )
    client.execute()
    outputs = [output for cell in notebook.cells for output in cell.get("outputs", [])]
    assert all(output["output_type"] == "display_data" for output in outputs)
    first = notebook.cells[1]["outputs"][0]["data"]["text/markdown"]
    assert first.startswith(data_report.MADE_UP)
    assert sum("image/svg+xml" in output["data"] for output in outputs) == 7


def test_first_cell_stops_before_it_shows_a_changed_value(folder, tmp_path, monkeypatch):
    changed = tmp_path / "changed"
    shutil.copytree(folder, changed)
    settings = json.loads((changed / "split" / "settings.json").read_text())
    settings["draw"]["numbers"]["selection"]["overall"] += 1
    (changed / "split" / "settings.json").write_text(json.dumps(settings))
    names = json.loads((changed / "split" / "checksums.json").read_text())
    checksums = {name: data.sha256((changed / "split" / name).read_bytes()) for name in names}
    (changed / "split" / "checksums.json").write_text(json.dumps(checksums))
    monkeypatch.setenv("BDH_SUDOKU_MADE_UP_DATA", str(changed))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    for cell in notebook.cells:
        cell.pop("outputs", None)  # The saved outputs are not part of this test.
    client = nbclient.NotebookClient(
        notebook, timeout=300, kernel_name="python3", resources={"metadata": {"path": REPO_DIR}}
    )
    with pytest.raises(nbclient.exceptions.CellExecutionError, match="value draw of settings.json"):
        client.execute()
    outputs = [output for cell in notebook.cells for output in cell.get("outputs", [])]
    assert [output["output_type"] for output in outputs] == ["error"]


def test_saved_notebook_shows_the_real_data():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    outputs = [output for cell in notebook.cells for output in cell.get("outputs", [])]
    assert all(output["output_type"] == "display_data" for output in outputs)
    first = notebook.cells[1]["outputs"][0]["data"]["text/markdown"]
    assert data.REVISION in first and data.TRAIN_SHA256 in first
    assert "The notebook made the split again from `train.csv`." in first
    assert not any("Made-up" in str(output["data"]) for output in outputs)
    assert sum("image/svg+xml" in output["data"] for output in outputs) == 7
