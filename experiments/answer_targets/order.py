"""Train the chain `guess` with the source "answers", with an order of its two classes of
cells that is given by hand.

    python order.py first=pair trainings=24 seeds=0,1,2,3,4,5

The count of the cost of a first guess gives the order of the two classes of cells of the
chain `guess`: a cell with 2 candidates ("pair"), and a cell with more ("more")
(`answers.guess_costs`, `classes.py`). `module.py` trains the chain with the order of the
count. This script is the control of its runs: it trains the same chain, with the same
states and the same first weights, and it puts the order `first` in the place of the order
of the count, for the puzzles of the training and for those of its test. So a lesson of this
script has its training also where the two counts differ, or where one gives no order.
`module.py` does the rest, and its keys and its lines are those of this script. The key
`chains` is not one of them.

In a line, `guess` of `answers` has the order by hand as `first`, and `counted` is the order
that the count gave. With `first=pair`, the targets are those of the rule of the search
program: a hand-written rule again, with no function of the teacher.
"""

import sys

import module

from bdh_sudoku.backtracking import answers


def by_hand(first, count):
    """Return a function in the place of the count `count` (`answers.guess_costs`): it makes
    the count, and returns the order `first` in the place of the counted one."""

    def costs(*given, **named):
        counted, facts = count(*given, **named)
        return first, facts | {"first": first, "counted": counted}

    return costs


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    first = options.pop("first", None)
    if first not in answers.CLASSES:
        raise SystemExit(f"The key `first` must be one of: {', '.join(answers.CLASSES)}.")
    if "chains" in options:
        raise SystemExit("There is no key `chains`: the script is for the chain `guess`.")
    kept = (answers.guess_costs, sys.argv)
    answers.guess_costs = by_hand(first, answers.guess_costs)
    sys.argv = ["module.py", "chains=guess", *(f"{key}={value}" for key, value in options.items())]
    print(f"first={first}: an order by hand in the place of the order of the count", flush=True)
    try:
        module.main()
    finally:
        answers.guess_costs, sys.argv = kept


if __name__ == "__main__":
    main()
