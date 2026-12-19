"""Tests of the options `--part` and `--write-part-times` of `tests/conftest.py`, and of the
workflow that runs the tests in parts, side by side."""

import json
import os
import random
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import conftest
import pytest

from bdh_sudoku.paths import REPO_DIR

WORKFLOW = (REPO_DIR / ".github" / "workflows" / "tests.yml").read_text()
# Made-up tests: three files of 40 functions. Each function is there alone and in two forms.
NAMES = [
    f"tests/test_{file}.py::test_{test}{form}"
    for file in ("a", "b", "c")
    for test in range(40)
    for form in ("", "[0]", "[1-x]")
]


def names_of(counts):
    """Return made-up names of tests: `counts` gives the number of functions of each file."""
    return [f"{file}::test_{number}" for file, count in counts.items() for number in range(count)]


def by_part(part):
    """Return the functions of each part, in the order of their names."""
    out = {}
    for (file, function), number in part.items():
        out.setdefault(number, []).append(f"{file}::{function}")
    return {number: sorted(out[number]) for number in sorted(out)}


def of_files(part, files):
    """Return the part of the first function of each of the files."""
    return {file: part[file, "test_0"] for file in files}


def items_of(names):
    """Return made-up tests for the hook of the collection. The line of a function in its
    file is the place of its first test in `NAMES`."""
    return [
        SimpleNamespace(nodeid=name, location=(name.split("::")[0], NAMES.index(name), name))
        for name in names
    ]


def split(names, text):
    """Return the names that the option keeps, and those that it gives to pytest as
    deselected."""
    items = items_of(names)
    left = []
    hook = SimpleNamespace(pytest_deselected=lambda items: left.extend(items))
    config = SimpleNamespace(getoption=lambda name: {"--part": text}[name], hook=hook)
    conftest.pytest_collection_modifyitems(config, items)
    return [item.nodeid for item in items], [item.nodeid for item in left]


@pytest.fixture
def table(tmp_path, monkeypatch):
    """Put a table of made-up times in the place of the table of the repo: the first file
    takes most of the time."""
    path = tmp_path / "part_times.json"
    path.write_text(json.dumps({"tests/test_a.py": 60.0, "tests/test_b.py": 6.0}))
    monkeypatch.setattr(conftest, "TIMES", path)
    return path


def test_each_test_is_in_one_part(table):
    """The parts of a split have each test once, in the order of the tests, and the forms of
    a function with other parameters are in one part."""
    for count in (1, 2, 7, 10):
        parts = [split(NAMES, f"{number}/{count}") for number in range(1, count + 1)]
        kept = [name for part, _ in parts for name in part]
        assert sorted(kept) == sorted(NAMES) and len(set(kept)) == len(NAMES)
        for part, left in parts:
            assert part == [name for name in NAMES if name in set(part)]
            assert left == [name for name in NAMES if name not in set(part)]
            assert part
            assert {name.split("[")[0] for name in part}.isdisjoint(
                name.split("[")[0] for name in left
            )
    # The table of the times is read: the file with 60 seconds is cut into three pieces for
    # 4 parts, and the file with 6 seconds is whole. The third file has no line: it gets the
    # mean, 33 seconds, and its two pieces go to the last part.
    files = [
        {name.split("::")[0][11:12] for name in split(NAMES, f"{number}/4")[0]}
        for number in (1, 2, 3, 4)
    ]
    assert files == [{"a"}, {"a", "b"}, {"a"}, {"c"}]
    # With no table, each file has the same time, and each test is in one part as before.
    table.unlink()
    parts = [split(NAMES, f"{number}/3")[0] for number in (1, 2, 3)]
    assert sorted(name for part in parts for name in part) == sorted(NAMES)
    assert [{name.split("::")[0] for name in part} for part in parts] == [
        {"tests/test_a.py"},
        {"tests/test_b.py"},
        {"tests/test_c.py"},
    ]


def test_the_order_of_the_collection_changes_no_part(table):
    """Two jobs that collect the tests in another order make the same split: the functions of
    a file that is cut are in the order of their lines, and not of the collection."""
    parts = [set(split(NAMES, f"{number}/4")[0]) for number in (1, 2, 3, 4)]
    # The first piece of the file that is cut has the first functions of the file.
    assert {name for name in parts[1] if "test_a" in name} == {
        name for name in NAMES[:120] if int(re.findall(r"test_(\d+)", name)[0]) < 13
    }
    for seed in range(4):
        other = random.Random(seed).sample(NAMES, len(NAMES))
        for number in (1, 2, 3, 4):
            kept, left = split(other, f"{number}/4")
            assert set(kept) == parts[number - 1]
            # The tests that stay keep the order of this collection.
            assert kept == [name for name in other if name in parts[number - 1]]
            assert left == [name for name in other if name not in parts[number - 1]]
    # Two functions of one line go in the order of their names, and a test with no line is
    # the first of its file.
    items = [
        SimpleNamespace(nodeid=f"f.py::test_{name}", location=("f.py", line, name))
        for name, line in (("d", 7), ("b", 7), ("a", 9), ("c", None))
    ]
    table.write_text(json.dumps({"f.py": 4.0}))
    kept = []
    for number in (1, 2, 3, 4):
        some = list(items)
        config = SimpleNamespace(
            getoption=lambda name, number=number: f"{number}/4",
            hook=SimpleNamespace(pytest_deselected=lambda items: None),
        )
        conftest.pytest_collection_modifyitems(config, some)
        kept.append([item.nodeid for item in some])
    assert kept == [["f.py::test_c"], ["f.py::test_b"], ["f.py::test_d"], ["f.py::test_a"]]


def test_no_option_keeps_each_test(table):
    kept, left = split(NAMES, None)
    assert kept == NAMES and left == []


def test_the_seconds_of_the_functions_of_a_file():
    """The table of the times: a function with a line has its seconds, and the other
    functions of the file have the same share of the line of the file."""
    functions = {"f": ["x", "y", "z"], "g": ["x"], "h": ["x", "y"]}
    table = {"f": 4.0, "f::x": 10.0, "g": 6.0, "g::gone": 50.0, "other": 500.0, "other::x": 9.0}
    assert conftest.seconds_of(functions, table) == {
        "f": {"x": 10.0, "y": 2.0, "z": 2.0},
        "g": {"x": 6.0},
        # No line: the mean of the two files with a line (14 and 6), in the same shares.
        "h": {"x": 5.0, "y": 5.0},
    }
    assert list(conftest.seconds_of(functions, table)) == ["f", "g", "h"]
    # Only functions have a line: the others have no time, but for a little.
    assert conftest.seconds_of({"f": ["x", "y"]}, {"f::x": 3.0}) == {"f": {"x": 3.0, "y": 0.001}}
    # Each function has a line: the line of the file is for no function.
    table = {"f": 4.0, "f::x": 1.0, "f::y": 2.0}
    assert conftest.seconds_of({"f": ["x", "y"]}, table) == {"f": {"x": 1.0, "y": 2.0}}
    # No file has a line: each file has one second.
    for table in ({}, {"other": 3.0, "other::x": 2.0}):
        assert conftest.seconds_of({"f": ["x", "y"], "g": ["x"]}, table) == {
            "f": {"x": 0.5, "y": 0.5},
            "g": {"x": 1.0},
        }
    assert conftest.seconds_of({"f": ["x"]}, {"f": 0.0}) == {"f": {"x": 0.001}}
    # The mean is of the times that the split uses: a time below 0 counts as the little
    # time, also in the mean of the files.
    functions = {"f": ["x"], "g": ["x"], "h": ["x", "y"]}
    assert conftest.seconds_of(functions, {"f": -20.0, "g": 20.0}) == {
        "f": {"x": 0.001},
        "g": {"x": 20.0},
        "h": {"x": pytest.approx(5.00025), "y": pytest.approx(5.00025)},
    }
    # A file with no line and many functions: no function has less than the little time.
    functions = {"f": ["x"], "h": ["x", "y", "z", "w"]}
    assert conftest.seconds_of(functions, {"f": 0.002})["h"] == dict.fromkeys("xyzw", 0.001)


def test_the_tests_of_a_file_stay_in_one_part():
    """Files with less time than the mean of a part are whole. They go to the parts from the
    longest to the shortest, each to the part with the least time until then."""
    files = {"e": 3, "b": 2, "a": 4, "d": 1, "c": 2}
    names = names_of(files)
    table = {"a": 9.0, "b": 8.0, "c": 5.0, "d": 4.0, "e": 2.0}
    part = conftest.parts_of(names, table, 2)
    assert set(part) == {tuple(name.split("::")) for name in names}
    # a (9) to part 1, b (8) to part 2, c (5) to part 2, d (4) to part 1, e (2) to part 1.
    assert {file: {part[file, f"test_{n}"] for n in range(files[file])} for file in files} == {
        "a": {1},
        "b": {2},
        "c": {2},
        "d": {1},
        "e": {1},
    }
    # Files with the same time go in the order of their names.
    same = conftest.parts_of(names_of(dict.fromkeys("dcbaef", 2)), dict.fromkeys("abcdef", 3.0), 3)
    assert of_files(same, "abcdef") == {"a": 1, "b": 2, "c": 3, "d": 1, "e": 2, "f": 3}
    # The order of the files in the names changes nothing.
    for seed in range(5):
        order = random.Random(seed).sample(sorted(files), len(files))
        other = names_of({file: files[file] for file in order})
        assert conftest.parts_of(other, table, 2) == part
    # A file at the mean of a part is whole: only a file above it is cut.
    part = conftest.parts_of(names_of({"a": 4, "b": 4}), {"a": 5.0, "b": 5.0}, 2)
    assert by_part(part) == {
        1: [f"a::test_{number}" for number in range(4)],
        2: [f"b::test_{number}" for number in range(4)],
    }
    # Also when the mean is a little below the time of each file, by the rounding of a sum:
    # this sum of three times 0.7 is a little less than 2.1.
    assert (0.7 + 0.7 + 0.7) / 3 < 0.7
    part = conftest.parts_of(names_of({"a": 2, "b": 2, "c": 2}), dict.fromkeys("abc", 0.7), 3)
    assert by_part(part) == {
        1: ["a::test_0", "a::test_1"],
        2: ["b::test_0", "b::test_1"],
        3: ["c::test_0", "c::test_1"],
    }
    # A file with almost no time next to a very long one is one piece.
    part = conftest.parts_of(names_of({"a": 2, "b": 1}), {"a": 0.0, "b": 1e8}, 2)
    assert by_part(part) == {1: ["b::test_0"], 2: ["a::test_0", "a::test_1"]}


def test_a_long_file_is_cut_into_pieces():
    """A file with more time than the mean of a part is cut into pieces of functions that
    are next to each other. The pieces take about the same time."""
    names = names_of({"long": 9, "s": 1, "t": 1})
    part = conftest.parts_of(names, {"long": 90.0, "s": 20.0, "t": 10.0}, 3)
    # The mean of a part is 40: three pieces of 30. Then s to part 1 and t to part 2.
    assert by_part(part) == {
        1: ["long::test_0", "long::test_1", "long::test_2", "s::test_0"],
        2: ["long::test_3", "long::test_4", "long::test_5", "t::test_0"],
        3: ["long::test_6", "long::test_7", "long::test_8"],
    }
    # The cut is by the time and not by the number of the functions: the first function
    # has 60 of the 90 seconds, and it is a piece. The rest is cut into two pieces of 15.
    table = {"long": 30.0, "long::test_0": 60.0, "s": 20.0, "t": 10.0}
    part = conftest.parts_of(names, table, 4)
    assert by_part(part) == {
        1: ["long::test_0"],
        2: ["s::test_0"],
        3: ["long::test_1", "long::test_2", "long::test_3", "long::test_4", "t::test_0"],
        4: ["long::test_5", "long::test_6", "long::test_7", "long::test_8"],
    }
    # A long function in the middle is a piece of its own: the piece before it ends at 20
    # seconds, because its share of 30 ends in the first half of the long function.
    table = {"long": 40.0, "long::test_4": 50.0, "s": 20.0, "t": 10.0}
    part = conftest.parts_of(names, table, 3)
    assert by_part(part) == {
        1: ["long::test_4"],
        2: ["long::test_0", "long::test_1", "long::test_2", "long::test_3", "s::test_0"],
        3: ["long::test_5", "long::test_6", "long::test_7", "long::test_8", "t::test_0"],
    }
    # The long function is the last: the piece before it ends, and no part is empty.
    table = {"long::test_0": 19.4, "long::test_1": 34.7}
    part = conftest.parts_of(names_of({"long": 2}), table, 2)
    assert by_part(part) == {1: ["long::test_1"], 2: ["long::test_0"]}
    # A share that ends in the second half of a function: the function is in the piece.
    # The share is 25 seconds, and the second function is from 8 to 38.
    table = {"long::test_0": 8.0, "long::test_1": 30.0, "long::test_2": 12.0}
    part = conftest.parts_of(names_of({"long": 3}), table, 2)
    assert by_part(part) == {1: ["long::test_0", "long::test_1"], 2: ["long::test_2"]}
    # In the first half (the function is from 12 to 42, the share is 26): the piece ends.
    table = {"long::test_0": 12.0, "long::test_1": 30.0, "long::test_2": 10.0}
    part = conftest.parts_of(names_of({"long": 3}), table, 2)
    assert by_part(part) == {1: ["long::test_1", "long::test_2"], 2: ["long::test_0"]}
    # A time so long that the short ones are lost in the sums: the file still has its two
    # pieces and no more.
    table = {"long::test_0": 1e17, "long::test_1": 1.0, "long::test_2": 1.0, "m": 1e17}
    part = conftest.parts_of([*names_of({"long": 3}), "m::test_0"], table, 4)
    assert by_part(part) == {
        1: ["long::test_0"],
        2: ["m::test_0"],
        3: ["long::test_1", "long::test_2"],
    }
    # A file of two functions has at most two pieces, and a file of one function is whole.
    table = {"long": 90.0, "s": 20.0, "t": 10.0}
    part = conftest.parts_of(names_of({"long": 2, "s": 1, "t": 1}), table, 3)
    assert by_part(part) == {
        1: ["long::test_0"],
        2: ["long::test_1"],
        3: ["s::test_0", "t::test_0"],
    }
    part = conftest.parts_of(names_of({"long": 1, "s": 1}), {"long": 90.0, "s": 1.0}, 2)
    assert by_part(part) == {1: ["long::test_0"], 2: ["s::test_0"]}
    # A piece has its own time and not that of the file: m (40) is longer than a piece of
    # long (30), so it is the first, and both pieces go to the other part.
    part = conftest.parts_of(names_of({"long": 4, "m": 1}), {"long": 60.0, "m": 40.0}, 2)
    assert by_part(part) == {1: ["m::test_0"], 2: [f"long::test_{number}" for number in range(4)]}
    # The forms of a function are in one piece, and a function of a class has its own name.
    functions = ("test_0", "K::test_0", "test_1", "K::test_1")
    names = [f"long::{function}{form}" for function in functions for form in ("[0]", "[x-y]")]
    part = conftest.parts_of(names, {"long": 8.0}, 2)
    assert by_part(part) == {
        1: ["long::K::test_0", "long::test_0"],
        2: ["long::K::test_1", "long::test_1"],
    }
    # The order of the functions in the names says which are next to each other.
    part = conftest.parts_of(names[::-1], {"long": 8.0}, 2)
    assert by_part(part) == {
        1: ["long::K::test_1", "long::test_1"],
        2: ["long::K::test_0", "long::test_0"],
    }
    # More parts than files: the files are cut, and no part is empty.
    part = conftest.parts_of(names_of({"a": 4, "b": 4}), {}, 4)
    assert by_part(part) == {
        1: ["a::test_0", "a::test_1"],
        2: ["a::test_2", "a::test_3"],
        3: ["b::test_0", "b::test_1"],
        4: ["b::test_2", "b::test_3"],
    }
    # More parts than functions: a part has no test.
    part = conftest.parts_of(names_of({"a": 2}), {}, 3)
    assert by_part(part) == {1: ["a::test_0"], 2: ["a::test_1"]}


def test_a_file_with_no_time_gets_the_mean():
    names = names_of(dict.fromkeys("abcd", 1))
    # c has no time: it gets 18, the mean of 30, 10 and 14. a to part 1, c and d to part 2,
    # b to part 1. With a small time, c were the last, and b in part 2.
    part = conftest.parts_of(names, {"a": 30.0, "b": 10.0, "d": 14.0, "other": 500.0}, 2)
    assert of_files(part, "abcd") == {"a": 1, "b": 1, "c": 2, "d": 2}
    # No file has a time: each file has the same time.
    for table in ({}, {"other": 3.0}):
        part = conftest.parts_of(names, table, 2)
        assert of_files(part, "abcd") == {"a": 1, "b": 2, "c": 1, "d": 2}
    # Files with the time 0 do not all go to the first part.
    part = conftest.parts_of(names, dict.fromkeys("abcd", 0.0), 2)
    assert of_files(part, "abcd") == {"a": 1, "b": 2, "c": 1, "d": 2}


def test_the_file_and_the_function_of_a_test():
    assert conftest.function_of("tests/test_a.py::test_b") == ("tests/test_a.py", "test_b")
    assert conftest.function_of("tests/test_a.py::test_b[1-x]") == ("tests/test_a.py", "test_b")
    assert conftest.function_of("tests/test_a.py::K::test_b[a::b]") == (
        "tests/test_a.py",
        "K::test_b",
    )
    assert conftest.function_of("tests/test_a.py::test_b[[0]]") == ("tests/test_a.py", "test_b")


@pytest.mark.parametrize("text", ["0/3", "4/3", "3", "a/b", "1/2/3", "1.5/3", "/", "-1/3", "1/0"])
def test_a_wrong_part_stops_pytest(text, table):
    with pytest.raises(pytest.UsageError, match="--part is K/N"):
        conftest.numbers_of(text)
    with pytest.raises(pytest.UsageError):
        split(NAMES, text)


def test_the_numbers_of_a_part():
    assert conftest.numbers_of("1/1") == (1, 1) and conftest.numbers_of("3/10") == (3, 10)
    assert conftest.numbers_of("10/10") == (10, 10)


def test_the_times_of_a_run(tmp_path):
    """`--write-part-times`: a line for each function of one second or more, with the sum of
    the stages of its tests, and a line for each file with the sum of its other functions.
    The lines of a file with no test in the run stay."""
    path = tmp_path / "times.json"
    times = conftest.Times(path)
    for name, seconds in (
        ("tests/test_b.py::test_x", 0.26),
        ("tests/test_a.py::test_x[1]", 1.0),
        ("tests/test_b.py::test_x", 2.0),
        ("tests/test_a.py::test_y", 0.04),
        ("tests/test_b.py::test_z", 0.4),
        ("tests/test_a.py::test_x[2]", 0.3),
        ("tests/test_b.py::test_w[0]", 0.3),
        ("tests/test_b.py::test_w[1]", 0.69),
        ("tests/test_c.py::test_one", 1.0),
    ):
        times.pytest_runtest_logreport(SimpleNamespace(nodeid=name, duration=seconds))
    assert not path.exists()
    times.pytest_sessionfinish()
    # A function of exactly one second has a line: test_one of the file c.
    assert conftest.LONG == 1.0
    assert path.read_text() == (
        '{\n  "tests/test_a.py": 0.0,\n  "tests/test_a.py::test_x": 1.3,\n'
        '  "tests/test_b.py": 1.4,\n  "tests/test_b.py::test_x": 2.3,\n'
        '  "tests/test_c.py": 0,\n  "tests/test_c.py::test_one": 1.0\n}\n'
    )
    again = conftest.Times(path)
    again.pytest_runtest_logreport(SimpleNamespace(nodeid="tests/test_0.py::test_x", duration=7))
    again.pytest_runtest_logreport(SimpleNamespace(nodeid="tests/test_b.py::test_z", duration=0.3))
    again.pytest_sessionfinish()
    # The file b was in the run: the line of its function x is not in the table any more.
    assert list(json.loads(path.read_text()).items()) == [
        ("tests/test_0.py", 0),
        ("tests/test_0.py::test_x", 7),
        ("tests/test_a.py", 0.0),
        ("tests/test_a.py::test_x", 1.3),
        ("tests/test_b.py", 0.3),
        ("tests/test_c.py", 0),
        ("tests/test_c.py::test_one", 1.0),
    ]
    # The split reads what the option writes.
    functions = {"tests/test_a.py": ["test_x", "test_y"], "tests/test_b.py": ["test_z"]}
    assert conftest.seconds_of(functions, json.loads(path.read_text())) == {
        "tests/test_a.py": {"test_x": 1.3, "test_y": 0.001},
        "tests/test_b.py": {"test_z": 0.3},
    }
    # An empty file is a table with no line. A file with another content stops pytest at
    # the start, before a test runs.
    path.write_text("\n")
    empty = conftest.Times(path)
    empty.pytest_runtest_logreport(SimpleNamespace(nodeid="tests/test_a.py::test_x", duration=0.2))
    empty.pytest_sessionfinish()
    assert json.loads(path.read_text()) == {"tests/test_a.py": 0.2}
    for text in ("{", "[1, 2]", "text", "3"):
        path.write_text(text)
        with pytest.raises(pytest.UsageError, match="has no table of times"):
            conftest.Times(path)
        assert path.read_text() == text


def test_pytest_takes_the_options(tmp_path):
    """Pytest itself with the options, in a folder with a copy of `conftest.py` and six
    made-up tests of one file."""
    shutil.copy(conftest.__file__, tmp_path / "conftest.py")
    tests = [f"test_some.py::test_{name}" for name in ("a0", "a1", "b0", "b1", "b2", "c0")]
    text = "".join(f"def {name.split('::')[1]}():\n    pass\n\n\n" for name in tests)
    (tmp_path / "test_some.py").write_text(text)
    # The runs do not get the options of the run of this test, and no settings of a folder
    # above this one.
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    environment = {key: one for key, one in os.environ.items() if key != "PYTEST_ADDOPTS"}

    def run(*options, cache=("-p", "no:cacheprovider")):
        # With no cache, a run writes no file but the one that this test asks for.
        command = [sys.executable, "-m", "pytest", *cache, "-q", *options]
        done = subprocess.run(
            command, capture_output=True, text=True, cwd=tmp_path, env=environment, check=False
        )
        return done.returncode, [line for line in done.stdout.splitlines() if "::" in line]

    assert run("--collect-only") == (0, tests)
    # With no table, the file is cut into two pieces of three functions.
    assert run("--collect-only", "--part=1/2") == (0, tests[:3])
    assert run("--collect-only", "--part=2/2") == (0, tests[3:])
    code, _ = run("--collect-only", "--part=3/2")
    assert code == pytest.ExitCode.USAGE_ERROR
    # A part with no test: pytest ends with the code for no test.
    assert run("--collect-only", "--part=7/7") == (pytest.ExitCode.NO_TESTS_COLLECTED, [])
    # The split is of the tests that the other options keep: two tests of the second piece
    # are one in each part of 2.
    chosen = ("-k", "test_b1 or test_b2")
    assert run("--collect-only", *chosen, "--part=1/2") == (0, tests[3:4])
    assert run("--collect-only", *chosen, "--part=2/2") == (0, tests[4:5])
    # A run of one test writes the time of its file.
    path = tmp_path / "times.json"
    code, _ = run("-k", "test_a0", f"--write-part-times={path}")
    assert code == 0 and path.exists()
    written = json.loads(path.read_text())
    # The test has a line of its own only if the machine took a second for it.
    assert "test_some.py" in written and set(written) <= {"test_some.py", tests[0]}
    assert all(0 <= seconds < 60 for seconds in written.values())
    # An empty file is a table with no line.
    path.write_text("")
    code, _ = run("-k", "test_a0", f"--write-part-times={path}")
    assert code == 0 and set(json.loads(path.read_text())) == set(written)
    # A file that is no table stops the run, and the file stays as it is.
    path.write_text("{")
    code, _ = run("-k", "test_a0", f"--write-part-times={path}")
    assert code == pytest.ExitCode.USAGE_ERROR and path.read_text() == "{"
    # The table next to `conftest.py` is read: the first test has 5 of 6 seconds.
    table = {"test_some.py": 1.0, tests[0]: 5.0}
    (tmp_path / "part_times.json").write_text(json.dumps(table))
    assert run("--collect-only", "--part=1/2") == (0, tests[:1])
    assert run("--collect-only", "--part=2/2") == (0, tests[1:])
    # `--lf` keeps the tests that failed in the run before, and it drops the others after
    # the split: a test that failed is still in exactly one part.
    more = "def test_d0():\n    assert False\n\n\ndef test_d1():\n    assert False\n"
    (tmp_path / "test_some.py").write_text(text + more)
    failed = ["test_some.py::test_d0", "test_some.py::test_d1"]
    code, _ = run(cache=())
    assert code == pytest.ExitCode.TESTS_FAILED
    assert run("--collect-only", "--lf", cache=()) == (0, failed)
    kept = [run("--collect-only", "--lf", f"--part={number}/2", cache=())[1] for number in (1, 2)]
    assert sorted(kept[0] + kept[1]) == failed


def test_the_table_of_the_times():
    """The table of the repo: the seconds of test files and of their long functions, in the
    order of the names. It can name a file that this branch does not have."""
    assert conftest.TIMES == REPO_DIR / "tests" / "part_times.json"
    table = json.loads(conftest.TIMES.read_text())
    assert list(table) == sorted(table) and len(table) > 10
    assert all(re.fullmatch(r"tests/[\w/]+\.py(::\w+)*", key) for key in table)
    assert all(isinstance(seconds, (int, float)) and seconds >= 0 for seconds in table.values())
    assert conftest.TIMES.read_text() == json.dumps(table, indent=2) + "\n"
    # A function with a line is long, and its file has a line too.
    functions = {key: seconds for key, seconds in table.items() if "::" in key}
    assert functions and all(seconds >= conftest.LONG for seconds in functions.values())
    assert all(key.partition("::")[0] in table for key in functions)


def lines_of(text):
    """Return the lines of a part of the workflow with no comment and no empty line."""
    lines = [line.strip() for line in text.splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def test_the_workflow_runs_each_part():
    """The jobs of the workflow: one for each number from 1 to `PARTS`, each with its part of
    the tests, and one check `tests` that is right only if each part is."""
    (count,) = re.findall(r"^  PARTS: (\d+)$", WORKFLOW, flags=re.MULTILINE)
    (numbers,) = re.findall(r"^        part: \[([\d, ]+)\]$", WORKFLOW, flags=re.MULTILINE)
    assert [int(number) for number in numbers.split(",")] == list(range(1, int(count) + 1))
    assert int(count) > 1
    head, jobs = WORKFLOW.split("\njobs:\n")
    assert lines_of(head)[-2:] == ["env:", f"PARTS: {count}"]
    parts, last = jobs.split("\n  tests:\n")
    # Each line of the two jobs that is no comment: a line with a mark of a comment before
    # it, or with more text after it, is another line.
    assert lines_of(parts)[:8] == [
        "parts:",
        "name: part ${{ matrix.part }}",
        "runs-on: ubuntu-24.04",
        "timeout-minutes: 15",
        "strategy:",
        "fail-fast: false",
        "matrix:",
        f"part: [{numbers}]",
    ]
    assert lines_of(parts)[-4:] == [
        "- run: bash .devcontainer/install.sh",
        '- run: python -m pytest --part="$PART/$PARTS"',
        "env:",
        "PART: ${{ matrix.part }}",
    ]
    assert sum("pytest" in line for line in lines_of(WORKFLOW)) == 1
    # A part that fails does not stop the others, and the check of all tests runs after
    # each of them, also after a part that failed.
    assert lines_of(last) == [
        "needs: parts",
        "if: always()",
        "runs-on: ubuntu-24.04",
        "timeout-minutes: 5",
        "steps:",
        '- run: test "$RESULT" = "success"',
        "env:",
        "RESULT: ${{ needs.parts.result }}",
    ]
    # No value of an expression is in the text of a command: each comes as a variable.
    assert [line for line in lines_of(WORKFLOW) if "${{" in line] == [
        "name: part ${{ matrix.part }}",
        "PART: ${{ matrix.part }}",
        "RESULT: ${{ needs.parts.result }}",
    ]


def test_the_readme_and_the_makefile():
    """The README has the count of the parts of the workflow, and the command that measures
    the times writes the table that `--part` reads."""
    (count,) = re.findall(r"^  PARTS: (\d+)$", WORKFLOW, flags=re.MULTILINE)
    text = " ".join((REPO_DIR / "README.md").read_text().split())
    assert f"It runs them in {count} parts, side by side" in text
    assert f"`--part=3/{count}` is the third of {count} parts" in text
    assert "long test functions in `tests/part_times.json`." in text
    assert "This command measures the seconds again: ```bash make part-times ```" in text
    # The rule of the target: its own command writes the table, and no other command does.
    makefile = (REPO_DIR / "Makefile").read_text()
    (rule,) = re.findall(r"^part-times:[^\n]*\n((?:\t[^\n]*\n)+)", makefile, flags=re.MULTILINE)
    assert rule == "\t$(DC) python -m pytest --write-part-times=tests/part_times.json\n"
    assert makefile.count("--write-part-times") == 1
    assert makefile.count("\n.PHONY: part-times\npart-times: ## ") == 1
