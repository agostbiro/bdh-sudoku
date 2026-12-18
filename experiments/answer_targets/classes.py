"""Count the cost of a first guess in the two classes of cells of the chain `guess`, run a
plain search with each order of the two classes, and count the whole numbers that the blocks
of the chain have for each order.

    python classes.py seeds=0,1,2
    python classes.py size=full seeds=0,1,2

The chain `guess` of the module tells two classes of cells apart: a cell with 2 candidates
("pair"), and a cell with more ("more"). With the source "answers", a count says in which
class a first guess costs less (`answers.guess_costs`), and the target of the chain is the
smallest candidate of the first cell of this class, or of the first cell of the other class
if there is none (`answers.guess_roles`). This script makes the count of a lesson of the
module for each seed, with no training and no model, and it checks the order in a whole
search.

For each seed:

- `cost` is the count for the puzzles of a training (`answers.puzzles_of`), with the causes
  that their answers give, and `check` the count for a fifth as many other puzzles, with the
  seed 5 more. These are the two counts of `inner._answer_lesson` for this seed.
  `answers.guess_costs` has each fact: `first` is the class in which a first guess costs
  less, `gap` is the mean of the logarithm of the cost in a cell with 2 candidates less
  that in a cell with more, and `error` is the error of this mean.
- `search` has a plain search of each puzzle of the check, one time with each order of the
  two classes: the search takes candidates away with the causes (`answers.settle`), and its
  guess is the one of `answers.guess_roles` for the order. With `few_clues`, the puzzles
  are puzzles with few clues made from the answers of the check, as in the count: a puzzle
  of 16 cells with one answer needs no guess. For each order: `guesses` (the guesses of the
  searches), `back` (those that a search took back), `with_guess` (the puzzles whose search
  makes a guess) and `stopped` (the searches that ended at 200,000 guesses).
  `fewer` is the order with fewer guesses.

The count has random later guesses, and the search has the rule of the order in each guess:
the search is a check of the count, with other puzzles. The order "pair" is the rule of the
search of the program.

After the seeds, four lines `settings` say which order two counters and two kinds of a
cell can hold (`settings`): with whole numbers up to 4 and up to 12, first for counters
whose weight for the candidates is not below 0, as in the training of the chain, and then
for counters whose weight can be below 0 too. They need no puzzle and no seed.

With too few puzzles the search for the causes can fail, or give a cause with another
number of candidates than a cell has digits: a plain search then has no rules, and the
script stops with the reason. Causes of the right size that are not the rules of a Sudoku
do not stop it: the line of the seed then has `known` false.

The arguments are key=value: `size` (small or full), `seeds`, `puzzles` (the puzzles of a
training: 2000).
"""

import itertools
import json
import sys

import numpy as np

from bdh_sudoku.backtracking import answers

LIMIT = 200_000
# The largest whole numbers of the counts of `settings`.
LARGEST = (4, 12)


def ordered_search(state, tables, order, first, limit=LIMIT):
    """Run a plain search whose guess is the one of `answers.guess_roles` for the order
    `first`. Return the number of its guesses, and of the guesses that it took back."""
    side = order * order
    flat = np.array(state, dtype=bool)
    stack, guesses, back, fine = [], 0, 0, answers.settle(flat, tables)
    while True:
        if not fine:
            if not stack:
                return guesses, back
            flat, guess = stack.pop()
            flat[guess] = False
            back += 1
        else:
            if flat.sum() == side * side or guesses >= limit:
                return guesses, back
            guess = int(np.flatnonzero(answers.guess_roles(flat[None], order, first)["branch"])[0])
            guesses += 1
            stack.append((flat.copy(), guess))
            cell = guess // side
            flat[cell * side : (cell + 1) * side] = False
            flat[guess] = True
        fine = answers.settle(flat, tables)


def searches(quiz, tables, order):
    """Return the counts of the plain searches of some puzzles for each order of the two
    classes, and the order with fewer guesses (None if both have the same number)."""
    side, result = order * order, {}
    for first in answers.CLASSES:
        states = [answers.clue_state(clues, side) for clues in quiz]
        runs = [ordered_search(state, tables, order, first) for state in states]
        result[first] = {
            "guesses": sum(guesses for guesses, _ in runs),
            "back": sum(back for _, back in runs),
            "with_guess": sum(guesses > 0 for guesses, _ in runs),
            "stopped": sum(guesses >= LIMIT for guesses, _ in runs),
        }
    pair, more = (result[name]["guesses"] for name in answers.CLASSES)
    fewer = None if pair == more else answers.CLASSES[int(more < pair)]
    return result | {"fewer": fewer}


def settings(side, most, down=True):
    """Count the pairs of counters of a cell that have the two kinds of an order of the two
    classes, with whole numbers from -`most` to `most`.

    The chain `guess` has two counters and two kinds for a cell. A counter has one weight for
    the candidates of its cell and a bias: it is relu(w * n + b) for a cell with n
    candidates. With a weight of 0 it is the same number for each cell. A kind reads the two
    counters, with no bias: relu(a * c1 + b * c2). The first pick block reads one kind of
    each cell, and the second reads both kinds. So an order needs two kinds of this form:

    - a kind of the first class alone, for the first pick block: 1 for a cell of this
      class, and 0 for each other cell;
    - a kind for the second pick block, which picks where no cell has the first kind: 1 for
      a cell of the other class, and 0 for a cell with fewer than 2 candidates.

    The hand-written rule has them for "pair": `pair` and `open`. With `down`, the weight
    of a counter can be below 0: such a counter is not larger for a cell with more
    candidates, and it is 0 from some number of them on. Without it, no weight of a
    counter for the candidates is below 0. This is the form of the training of the chain:
    its counters are a block of `alike` (`inner.Chain`), and the training keeps such a
    weight at 0 or above. The bias of a counter and the weights of a kind can be below 0
    in both forms.

    Return `counters` (the counters with different outputs, without the one that is 0 for
    each cell), and for each order the number of pairs of counters that have both kinds,
    and the first such pair with the weights of the two kinds (`first`). The count is for
    this form of the kinds and for these numbers: it is no proof that no other weights give
    an order. The training has no largest weight: `most` is a limit of the count only.
    """
    counts = np.arange(side + 1)
    hinges = {}
    for weight in range(-most if down else 0, most + 1):
        for bias in range(-most, most + 1):
            outputs = tuple(np.maximum(weight * counts + bias, 0).tolist())
            if any(outputs):
                hinges.setdefault(outputs, (weight, bias))
    outputs = np.array(list(hinges))
    places = list(hinges.values())
    grid = np.array(list(itertools.product(range(-most, most + 1), repeat=2)))
    classes = {"pair": counts == 2, "more": counts > 2}
    found, first = {name: 0 for name in answers.CLASSES}, {}
    for one, two in itertools.combinations(range(len(outputs)), 2):
        kinds = np.maximum(grid @ outputs[[one, two]], 0)
        closed = (kinds[:, :2] == 0).all(axis=1)
        for name, other in (answers.CLASSES, answers.CLASSES[::-1]):
            lead = (kinds == classes[name]).all(axis=1)
            last = closed & (kinds[:, classes[other]] == 1).all(axis=1)
            if lead.any() and last.any():
                found[name] += 1
                weights = [grid[int(rows.argmax())].tolist() for rows in (lead, last)]
                mine = [list(places[one]), list(places[two])]
                first.setdefault(name, {"counters": mine, "kinds": weights})
    facts = {"most": most, "down": down, "counters": len(outputs)}
    return facts | found | {"first": first}


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    order = 3 if options.pop("size", "small") == "full" else 2
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    count = int(options.pop("puzzles", "2000"))
    if options:
        raise SystemExit(f"There is no key `{sorted(options)[0]}`.")
    print(f"{'full' if order == 3 else 'small'} size, {count} puzzles, {answers.GUESS}", flush=True)
    for seed in seeds:
        quiz, grids = answers.puzzles_of(order, count, seed)
        try:
            found, _ = answers.causes(grids, order)
            tables = answers.search_tables(found, order)
        except (answers.TooFew, ValueError) as error:
            raise SystemExit(f"The seed {seed} has no count: {error}") from None
        line = {"seed": seed, "known": found == answers.known_causes(order)}
        line["first"], line["cost"] = answers.guess_costs(quiz, grids, found, order, seed)
        other, others = answers.puzzles_of(order, max(1, count // 5), seed, fresh=True)
        _, line["check"] = answers.guess_costs(other, others, found, order, seed + 5)
        few = line["check"]["few_clues"]
        if few:
            rng = np.random.default_rng([seed, 17])
            other = answers.few_clues(others, rng, *answers.GUESS["clues"])
        line["search"] = {"puzzles": len(other), "few_clues": few} | searches(other, tables, order)
        print(json.dumps(line), flush=True)
    for down in (False, True):
        for most in LARGEST:
            print(f"settings {json.dumps(settings(order * order, most, down))}", flush=True)


if __name__ == "__main__":
    main()
