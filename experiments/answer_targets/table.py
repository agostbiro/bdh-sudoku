"""Print one line for each log of `rate.py` in `logs/`: the counts of its trainings.

    python table.py            # each log
    python table.py small_     # the logs whose names start with these letters
    python table.py small_ rows     # the cells of a table of the README for each log

The counts: the trainings that ran (`trainings`), those that are solved (`solved`: right in
each normal example of their own, and they fit the places of the model), the solved ones of
each seed (`by_seed`), those with the rule of the teacher in each example of the teacher
(`same`), the solved ones with an alarm (`alarms`: a conflict in an example of the teacher
with none, or in a state of another puzzle that fits its answer), and the mean number of
the conflicts of the teacher that a solved training misses in the examples of the teacher
(`missed_mean`). `stopped` says where the other trainings stopped: the stage of a block, the
search for whole numbers, `too many neurons` (the whole numbers are right, with more inner
neurons in use than the model has places), or `wrong examples`.
"""

import collections
import json
import pathlib
import sys


def lines_of(path):
    """Return the result lines of a log of `rate.py`: one dictionary for each training. A
    log of another script has no such line."""
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith('{"seed"') and '"training"' in line:
            line = json.loads(line)
            # A line of `repeats.py` has `training` too: the counts of the states of a
            # training. It is no result of a training, and it has no `solved`.
            if "solved" in line:
                lines.append(line)
    return lines


def where(line):
    """Return where a training that is not solved stopped."""
    if line["stopped"] is not None:
        return line["stopped"]
    return "wrong examples" if line["fits"] else "too many neurons"


def counts(lines):
    """Return the counts of the trainings of a log."""
    solved = [line for line in lines if line["solved"]]
    same = [line for line in solved if line["teacher"]["same"]]
    alarms = [line for line in solved if line["fresh"]["alarms"] or line["teacher"]["alarms"]]
    missed = [line["teacher"]["missed"] for line in solved]
    seeds = sorted({line["seed"] for line in lines})
    stopped = collections.Counter(where(line) for line in lines if not line["solved"])
    return {
        "trainings": len(lines),
        "solved": len(solved),
        "by_seed": [sum(line["seed"] == seed for line in solved) for seed in seeds],
        "same": len(same),
        "alarms": len(alarms),
        "missed_mean": round(sum(missed) / len(missed), 1) if missed else None,
        "stopped": dict(sorted(stopped.items())),
    }


def cells(count):
    """Return the three cells that a table of the README has for a log, from its counts:
    the solved trainings ("17 of 18"), those with the rule of the teacher, and where the
    others stopped."""
    parts = []
    for name, number in count["stopped"].items():
        if name.startswith("the stage of "):
            parts.append(f"{number} in the stage of `{name[len('the stage of '):]}`")
        elif name == "the search":
            parts.append(f"{number} in the search")
        else:
            parts.append(f"{number} with {name}")
    return f"{count['solved']} of {count['trainings']}", str(count["same"]), ", ".join(parts)


def main():
    start = sys.argv[1] if len(sys.argv) > 1 else ""
    rows = "rows" in sys.argv[2:]
    folder = pathlib.Path(__file__).resolve().parent / "logs"
    for path in sorted(folder.glob(f"{start}*.log")):
        lines = lines_of(path)
        if lines and rows:
            print(f"| {' | '.join(cells(counts(lines)))} | `{path.stem}` |")
        elif lines:
            print(f"{path.stem}: {json.dumps(counts(lines))}")


if __name__ == "__main__":
    main()
