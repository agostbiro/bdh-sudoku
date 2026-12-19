"""Count how often the answers of some made-up formulas give the causes of the formulas.

    python causes.py size=full counts=5,10,20,50,100 draws=40

The arguments are key=value: `size` (small or full: small), `counts` (the numbers of the
formulas of a lesson: 5,10,20,50), and `draws` (the number of the lessons of each count,
with the seeds 0, 1, and so on: 40). A count and `draws` are 1 or more.

A cause is a set of literals of which each answer has exactly one true literal. A search
finds the causes in the answers (`answers.causes_of`), and it is not told what a variable
is. With answers enough, the causes are the two literals of each variable. With too few,
the search has no result or returns other sets, and the lesson of a training then fails
with a reason before a training starts (`inner.formula_causes`). No training runs here.

A line has the counts for one number of formulas, over the draws:

- `known`: the lessons with the two literals of each variable as the causes.
- `too_few`: the lessons with a literal that is true in no answer. The search has no
  result then.
- `misfits`: the lessons with a cause that an answer of the formulas of the test does not
  fit. The test has a fifth as many formulas, and one or more.
- `other_form`: the lessons with sets that the targets cannot use: a literal in no cause
  or in more than one, or fewer causes than variables.
- `other`: the lessons that passed each check with other causes than the two literals of
  each variable. A training would start with them.
"""

import json
import sys
import time

from bdh_sudoku.backtracking import inner, shared


def kind_of(found):
    """Return the name of the count of a lesson (`inner.formula_causes`)."""
    if "failed" not in found:
        return "known" if found["facts"]["known"] else "other"
    if "A candidate is in no answer" in found["failed"]:
        return "too_few"
    return "misfits" if "do not fit" in found["failed"] else "other_form"


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    counts = [int(count) for count in options.pop("counts", "5,10,20,50").split(",")]
    draws = int(options.pop("draws", "40"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    for name, number in {"counts": min(counts), "draws": draws}.items():
        if number < 1:
            raise SystemExit(f"The argument `{name}` is 1 or more.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    print(f"{size_name} size, {size.variables} variables, draws {draws}", flush=True)
    for count in counts:
        start = time.perf_counter()
        line = {"answers": count, "draws": draws}
        line |= {name: 0 for name in ("known", "too_few", "misfits", "other_form", "other")}
        for seed in range(draws):
            line[kind_of(inner.formula_causes(size, count, seed))] += 1
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
