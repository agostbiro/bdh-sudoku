"""Tests of the classes of a guess from a count in turns (`patterns.py`).

The tests compare the patterns with a slow form of their text, the search of a rule with the
normal search program, guess by guess, and the classes of a turn with made-up means.
"""

import numpy as np
import pytest

from bdh_sudoku.backtracking import answers, choice, circuit, patterns, trained
from bdh_sudoku.backtracking.search import search

# A limit of guesses for the searches of the tests.
LIMIT = 100_000
# Small numbers for a count of the tests.
FEW = {"puzzles": 60, "states": 120, "tried": 3, "least": 10, "turns": 3}


def random_states(count, order, seed):
    """Return random states (count, candidates): each candidate is alive with a chance that
    is random for a state."""
    rng = np.random.default_rng(seed)
    side = order * order
    return rng.random((count, side**3)) < rng.uniform(0.15, 0.95, size=(count, 1))


def slow_name(state, candidate, order, cap):
    """Return the name of the pattern of a candidate, from the text of `patterns.py` and a
    table of the rows, the columns and the boxes. Return None for a candidate with none."""
    side = order * order
    alive = np.asarray(state).reshape(-1, side)
    cell, digit = divmod(candidate, side)
    if not alive[cell, digit] or alive[cell].sum() < 2:
        return None
    places = [int(alive[unit, digit].sum()) for unit in circuit.units(order) if cell in unit]
    # A cause in which the candidate is the last one is left out.
    others = sorted(min(count, cap) for count in places if count >= 2)
    return f"{min(int(alive[cell].sum()), cap)}:{''.join(str(one) for one in others)}"


def made_up(count, order, seed, least=0.1, most=0.45):
    """Return made-up puzzles with few clues (count, cells): most have more than one answer."""
    return trained.sudoku_puzzles(count, order, seed, least=least, most=most)[0]


def test_the_names_and_the_codes_of_the_patterns():
    for order, cap, count in ((2, 4, 30), (2, 3, 8), (2, 2, 1), (3, 4, 30), (3, 9, 960)):
        form = patterns.Form(answers.known_causes(order), order * order, cap)
        names = form.names()
        assert form.most == 3 and len(names) == len(set(names)) == count
        codes = [form.code(name) for name in names]
        assert len(set(codes)) == count and all(0 <= code < form.size for code in codes)
        assert [form.name(code) for code in codes] == names
    form = patterns.Form(answers.known_causes(2), 4, 4)
    assert form.names()[:4] == ["2:222", "2:223", "2:224", "2:233"]
    # A name is a cell, a colon and the other causes in rising order, each from 2 to the cap.
    for wrong in ("5:234", "1:234", "2:432", "2:2345", "2:134", "2234", "x:234", "2:2x4", ""):
        with pytest.raises(ValueError, match="is no pattern with the cap 4"):
            form.code(wrong)
    for cap in (1, 5):
        with pytest.raises(ValueError, match="The cap of a pattern is from 2 to 4"):
            patterns.Form(answers.known_causes(2), 4, cap)
    # A name has one sign for a number: with 256 cells the cap is 9 at most, and not 16.
    wide = answers.known_causes(4)
    assert patterns.Form(wide, 16, 9).name(patterns.Form(wide, 16, 9).code("9:999")) == "9:999"
    with pytest.raises(ValueError, match="The cap of a pattern is from 2 to 9"):
        patterns.Form(wide, 16, 10)


def test_the_patterns_of_a_state_are_those_of_the_text():
    for order, cap, seed in ((2, 4, 0), (2, 3, 1), (2, 2, 2), (3, 4, 3), (3, 6, 4), (3, 9, 5)):
        side = order * order
        form = patterns.Form(answers.known_causes(order), side, cap)
        with_pattern = 0
        for state in random_states(12, order, seed):
            codes = form.codes(state)
            table = form.table(state)
            for candidate in range(side**3):
                name = slow_name(state, candidate, order, cap)
                if name is None:
                    assert codes[candidate] == -1 and (table[candidate] == -1).all()
                else:
                    assert form.name(codes[candidate]) == name
                    with_pattern += 1
        assert with_pattern > 100


def test_the_patterns_come_from_the_causes_and_not_from_a_table_of_the_rules():
    order, side = 2, 4
    known = answers.known_causes(order)
    # A cause that is no row, no column and no box: the digit 1 in four cells of a diagonal.
    diagonal = tuple(cell * side for cell in (0, 5, 10, 15))
    assert diagonal not in known
    form = patterns.Form([*known, diagonal], side, 4)
    assert form.most == 4 and len(form.names()) == 3 * 15
    state = np.ones(side**3, dtype=bool)
    state[5 * side] = False  # The digit 1 has 3 places in the diagonal.
    codes = form.codes(state)
    # The cell 0 shares the diagonal and a box with the cell 5, and the cell 10 the diagonal
    # only. The cell 1 shares a column and a box with it, and is not in the diagonal.
    assert form.name(codes[0]) == "4:3344" and form.name(codes[10 * side]) == "4:3444"
    assert form.name(codes[side]) == "4:334" and form.name(codes[1]) == "4:444"
    assert codes[5 * side] == -1
    # With the causes of the cells alone, a pattern is the number of the candidates of a cell.
    cells = [cause for cause in known if len({candidate // side for candidate in cause}) == 1]
    alone = patterns.Form(cells, side, 4)
    assert alone.most == 0 and alone.names() == ["2:", "3:", "4:"]
    assert alone.name(alone.codes(state)[0]) == "4:" and alone.name(alone.code("3:")) == "3:"


def test_the_ranks_of_a_rule():
    form = patterns.Form(answers.known_causes(2), 4, 4)
    ranks = form.ranks([["2:234", "3:444"], ["2:222"], ["4:444"]])
    assert ranks.shape == (form.size,) and ranks[form.code("2:234")] == 0
    assert ranks[form.code("3:444")] == 0 and ranks[form.code("2:222")] == 1
    # A pattern in no class is in the last one.
    assert ranks[form.code("4:444")] == 2 and ranks[form.code("3:333")] == 2
    assert set(np.unique(ranks).tolist()) == {0, 1, 2}
    with pytest.raises(ValueError, match="A pattern is in two classes"):
        form.ranks([["2:234"], ["2:234"]])
    with pytest.raises(ValueError, match="A rule has one class or more"):
        form.ranks([])
    with pytest.raises(ValueError, match="is no pattern"):
        form.ranks([["9:999"]])
    # A pattern has one name: `02:234` is no second name of `2:234`.
    for name in ("02:234", "+2:234", " 2:234", "2:234 "):
        with pytest.raises(ValueError, match="is no pattern"):
            form.ranks([["2:234"], [name]])


def test_the_rules_of_the_present_model_and_of_the_four_classes():
    for order, cap in ((2, 4), (2, 3), (3, 4), (3, 7)):
        side = order * order
        form = patterns.Form(answers.known_causes(order), side, cap)
        hand, present = patterns.hand_classes(form), patterns.present_classes(form)
        for rule in (hand, present):
            named = sorted(name for group in rule for name in group)
            assert named == sorted(form.names(fewer=True)) and set(form.names()) < set(named)
        ranks, two = form.ranks(hand), form.ranks(present)
        for state in random_states(10, order, order + cap):
            codes = form.codes(state)
            can = codes >= 0
            # The classes of `choice.py`, from a table of the rows, the columns and the boxes.
            mine = choice.classes_of(state.reshape(-1, side), order).ravel()
            assert ((mine >= 0) == can).all()
            assert (ranks[codes[can]] == mine[can]).all()
            counts = np.repeat(state.reshape(-1, side).sum(axis=1), side)
            assert (two[codes[can]] == (counts[can] > 2)).all()
    # With the cap 2 each candidate of a state at rest has one pattern: the two rules need
    # patterns that say if a cause has 2 candidates or more than 2.
    narrow = patterns.Form(answers.known_causes(2), 4, 2)
    for rule in (patterns.hand_classes, patterns.present_classes):
        with pytest.raises(ValueError, match="needs patterns with numbers up to 3"):
            rule(narrow)


@pytest.mark.parametrize("order", [2, 3])
def test_the_search_of_a_rule_makes_the_guesses_of_the_search_program(order):
    side = order * order
    found = answers.known_causes(order)
    tables = answers.search_tables(found, order)
    puzzles = made_up(40, 2, 3) if order == 2 else made_up(6, 3, 4, least=0.3, most=0.5)
    # One more puzzle, with no answer: the last cell of the first row can only have the last
    # digit, and the cell below it has this digit.
    none = np.zeros(side * side, dtype=puzzles.dtype)
    none[: side - 1] = np.arange(1, side)
    none[2 * side - 1] = side
    puzzles = np.concatenate([puzzles, none[None]])
    guesses = 0
    for cap in (side, 3):
        form = patterns.Form(found, side, cap)
        hand = dict(zip(choice.CLASSES, patterns.hand_classes(form), strict=True))
        rules = [(None, patterns.present_classes(form))]
        some = choice.orders() if order == 2 else choice.orders()[::7]
        rules += [(names, [hand[name] for name in names]) for names in some]
        for names, classes in rules:
            ranks = form.ranks(classes)
            for number, clues in enumerate(puzzles):
                mine, theirs = [], []
                state = answers.clue_state(clues, side)
                result = patterns.rule_search(state, tables, form, ranks, LIMIT, events=mine)
                answer, pushed, popped = search(clues, order, theirs, classes=names)
                assert mine == [tuple(event) for event in theirs]
                kinds = [kind for kind, _, _ in mine]
                assert result[:2] == (kinds.count("guess"), kinds.count("back"))
                assert result[:2] == (pushed, popped)
                # Each puzzle but the last one has an answer.
                assert result[2] == (answer is not None) == (number < len(puzzles) - 1)
                guesses += result[0]
    assert guesses > 100


def test_the_first_guess_the_states_and_the_limit_of_a_search():
    order, side = 2, 4
    found = answers.known_causes(order)
    tables, form = answers.search_tables(found, order), patterns.Form(found, side, 4)
    ranks = form.ranks(patterns.present_classes(form))
    state = answers.clue_state(np.zeros(side * side, dtype=np.int64), side)
    seen, events = [], []
    result = patterns.rule_search(state, tables, form, ranks, LIMIT, seen=seen, events=events)
    assert result[2] and result[0] == len(seen) and events[0] == ("guess", 0, 0)
    assert state.all() and seen[0].all()
    for one in seen:
        # A kept state is a state at rest with a cell that has 2 candidates or more.
        again = one.copy()
        assert answers.settle(again, tables) and (again == one).all()
        assert (one.reshape(-1, side).sum(axis=1) > 1).any()
    # The first guess is given: the digit 3 in the cell 5.
    events = []
    first = 5 * side + 2
    patterns.rule_search(state, tables, form, ranks, LIMIT, first=first, events=events)
    assert events[0] == ("guess", 5, 2) and events[1] == ("guess", 0, 0)
    # The limit ends a search: it makes no guess after `limit` guesses.
    for limit in (0, 1, 2):
        assert patterns.rule_search(state, tables, form, ranks, limit) == (limit, 0, False)


def test_a_search_with_no_answer_takes_each_guess_back():
    # 81 cells, and the first three cells have the digits 1 and 2 only: three cells of a
    # row with two digits. No cell and no place of a digit says so alone, so the state is
    # at rest, and the search must guess. It has no answer: each guess is taken back.
    found = answers.known_causes(3)
    tables, form = answers.search_tables(found, 3), patterns.Form(found, 9, 4)
    state = np.ones(729, dtype=bool)
    for cell in range(3):
        state[cell * 9 + 2 : cell * 9 + 9] = False
    rest = state.copy()
    assert answers.settle(rest, tables) and (rest == state).all()
    for rule in (patterns.present_classes(form), patterns.hand_classes(form)):
        events = []
        result = patterns.rule_search(state, tables, form, form.ranks(rule), LIMIT, events=events)
        assert result == (1, 1, False)
        assert events == [("guess", 0, 0), ("back", 0, 0)]
    # A first guess in another cell: it is taken back after the guess in the first cell,
    # and the search then goes on without it, to the same end.
    ranks, events = form.ranks(patterns.present_classes(form)), []
    first = 40 * 9 + 4
    result = patterns.rule_search(state, tables, form, ranks, LIMIT, first=first, events=events)
    assert result == (3, 3, False)
    steps = [("guess", 40, 4), ("guess", 0, 0), ("back", 0, 0), ("back", 40, 4)]
    assert events == [*steps, ("guess", 0, 0), ("back", 0, 0)]
    # The searches of puzzles count such a search as not solved.
    clues = np.zeros((1, 81), dtype=np.int64)
    clues[0, :8] = np.arange(1, 9)
    clues[0, 17] = 9
    facts = patterns.searches(clues, found, 3, patterns.present_classes(form), 4)
    assert facts == {"puzzles": 1, "guesses": 0, "backs": 0, "solved": 0, "capped": 0}


def test_the_values_of_the_patterns_are_the_least_squares_answer():
    rng = np.random.default_rng(0)
    states, value = rng.normal(size=(200, 1)), np.array([0.5, -1.0, 0.25, 2.0, -0.75])
    means = states + value
    means[rng.random(means.shape) < 0.4] = np.nan
    means = means[(~np.isnan(means)).sum(axis=1) >= 2]
    assert np.abs(patterns._fit(means) - (value - value.mean())).max() < 1e-9
    # With noise, the values are those of a direct least squares solution.
    noisy = means + rng.normal(scale=0.3, size=means.shape)
    there = ~np.isnan(noisy)
    rows, columns = np.nonzero(there)
    design = np.zeros((len(rows), len(noisy) + 5))
    design[np.arange(len(rows)), rows] = 1
    design[np.arange(len(rows)), len(noisy) + columns] = 1
    answer = np.linalg.lstsq(design, noisy[there], rcond=None)[0][len(noisy) :]
    assert np.abs(patterns._fit(noisy) - (answer - answer.mean())).max() < 1e-7
    # Two pairs of patterns that one state of 7,999 joins: the steps of the fit come to
    # rest too slowly, and the values are then the answer of the equations themselves.
    # Each group of states has a number of its own, so the mean of a column is not the
    # value of its pattern.
    exact = np.log([1.0, 8.0, 9.0, 72.0])
    sparse = np.full((7999, 4), np.nan)
    sparse[:3999, :2] = exact[:2] + 0.7
    sparse[3999:7998, 2:] = exact[2:] - 1.3
    sparse[7998] = exact + 0.4
    assert np.abs(patterns._fit(sparse) - (exact - exact.mean())).max() < 1e-9
    columns = np.nanmean(sparse, axis=0)
    assert np.abs(columns - columns.mean() - (exact - exact.mean())).max() > 0.5


def made_up_means(values, noise, states=480):
    """Return means (states, patterns): the value of a pattern, a number of the state, and
    a noise of the pattern with a sign that changes each 1, 2, 4, 8 or 16 states. With 480
    states the mean of a gap of two patterns is the difference of their values, and its
    error is the root of the sum of their squared noises over 479."""
    rng = np.random.default_rng(0)
    noise = np.broadcast_to(np.asarray(noise, dtype=float), (len(values),))
    signs = np.stack([(-1.0) ** (np.arange(states) // 2**k) for k in range(len(values))], axis=1)
    return rng.normal(size=(states, 1)) + np.asarray(values, dtype=float) + noise * signs


def test_the_classes_of_a_turn_from_made_up_means():
    names = ["a", "b", "c", "d"]
    # The error of a gap is 0.065 with a noise of 1: `b` costs 0.1 more than `a`, which is
    # not sure. `c` costs 1 more, and `d` costs as much as `c`.
    means = made_up_means([0.0, 0.1, 1.0, 1.0], 1.0)
    classes, facts = patterns.classes_of(means, names, 30, 3.0)
    assert classes == [["a", "b"], ["c", "d"]]
    assert [facts[name]["class"] for name in names] == [0, 0, 1, 1]
    assert all(fact["states"] == 480 for fact in facts.values())
    assert [facts[name]["value"] for name in names] == [-0.525, -0.425, 0.475, 0.475]
    error = round(float(np.sqrt(2 / 479)), 4)
    assert "gap" not in facts["a"]
    assert facts["b"] == facts["b"] | {"with": "a", "gap": -0.1, "error": error, "both": 480}
    # `c` is compared with `a` and with `b`: the count is surer of the first.
    assert facts["c"] == facts["c"] | {"with": "a", "gap": -1.0, "error": error}
    assert facts["d"] == facts["d"] | {"with": "c", "gap": 0.0, "error": error}
    # With no noise each difference is sure, and equal patterns are one class.
    classes, facts = patterns.classes_of(made_up_means([0, 0.1, 1, 1], 0.0), names, 30, 3.0)
    assert classes == [["a"], ["b"], ["c", "d"]]
    assert facts["d"]["gap"] == 0 and facts["d"]["class"] == 2
    # The order of the names does not change the classes.
    again, _ = patterns.classes_of(made_up_means([1, 1, 0.1, 0], 0.0), names, 30, 3.0)
    assert again == [["d"], ["c"], ["a", "b"]]
    # `clear` is the number of errors of a gap that is sure: 0.1 is 1.5 errors.
    assert patterns.classes_of(means, names, 30, 1.4)[0] == [["a"], ["b"], ["c", "d"]]
    assert patterns.classes_of(means, names, 30, 1.6)[0] == [["a", "b"], ["c", "d"]]
    assert patterns.classes_of(means, names, 30, 16.0)[0] == [names]


def test_a_pattern_is_compared_with_each_pattern_of_the_last_class():
    # Each pattern costs 0.15 more than the one before: with an error of 0.065 a gap of 0.15
    # is not sure, and a gap of 0.3 is.
    names = ["a", "b", "c", "d", "e"]
    means = made_up_means([0.0, 0.15, 0.3, 0.45, 0.6], 1.0)
    classes, facts = patterns.classes_of(means, names, 30, 3.0)
    # `c` is not surely above `b`, the pattern before it. It is surely above `a`.
    assert classes == [["a", "b"], ["c", "d"], ["e"]]
    assert facts["c"]["with"] == "a" and facts["c"]["gap"] == -0.3
    assert facts["d"]["with"] == "c" and facts["e"]["with"] == "c"
    # A pattern with a large noise does not decide alone where its class ends: `b` costs
    # nearly as much as `a`, and `c` is surely above `b`, and not surely above `a`.
    means = made_up_means([0.0, 0.05, 0.5], [5.0, 0.1, 0.1])
    classes, facts = patterns.classes_of(means, ["a", "b", "c"], 30, 3.0)
    assert classes == [["a", "b"], ["c"]]
    assert facts["c"] == facts["c"] | {"with": "b", "gap": -0.45}
    assert 3 * float(np.sqrt(25.01 / 479)) > 0.5 > 0.45 > 3 * facts["c"]["error"]
    # A comparison counts with `least` states with both or more.
    means[40:, 1] = np.nan
    assert patterns.classes_of(means, ["a", "b", "c"], 30, 3.0)[0] == [["a", "b"], ["c"]]
    assert patterns.classes_of(means, ["a", "b", "c"], 41, 3.0)[0] == [["a", "c"]]
    # This holds for two patterns that many states have: `b` is in 240 states and `c` in
    # 269, and 29 states have both. `c` is not surely above `a`, whose noise is large, and
    # its comparison with `b` does not count: one class. With one more state with both, the
    # count is sure that `c` costs more than `b`.
    whole = made_up_means([0.01, 0.0, 0.5], [5.0, 0.1, 0.1])
    means = whole.copy()
    means[240:, 1] = np.nan
    means[:211, 2] = np.nan
    assert (~np.isnan(means)).sum(axis=0).tolist() == [480, 240, 269]
    assert (~np.isnan(means[:, 1:])).all(axis=1).sum() == 29
    classes, facts = patterns.classes_of(means, ["a", "b", "c"], 30, 3.0)
    assert [sorted(group) for group in classes] == [["a", "b", "c"]] and facts["c"]["with"] == "a"
    means[210, 2] = whole[210, 2]
    classes, facts = patterns.classes_of(means, ["a", "b", "c"], 30, 3.0)
    assert [sorted(group) for group in classes] == [["a", "b"], ["c"]]
    assert facts["c"] == facts["c"] | {"with": "b", "both": 30}


def test_a_comparison_against_the_order_of_the_values_ends_no_class():
    # 200 states have `a` and `c`, and `a` costs 1 more. 200 states have `b` and `c`, and `b`
    # costs 1.6 more. So the values say that `b` costs more than `a`. The 40 states with `a`
    # and `b` say the other way, and surely: there `b` costs 0.5 less. A class ends where the
    # count is sure that the next pattern costs MORE than a pattern of the class. A sure
    # comparison the other way ends no class.
    rng = np.random.default_rng(1)
    means = np.full((440, 3), np.nan)
    state = rng.normal(size=440)
    wave = 0.05 * (-1.0) ** np.arange(440)
    means[:200, 2], means[:200, 0] = state[:200], state[:200] + 1 + wave[:200]
    means[200:400, 2], means[200:400, 1] = state[200:400], state[200:400] + 1.6 + wave[200:400]
    means[400:, 0], means[400:, 1] = state[400:] + 0.5 + wave[400:], state[400:] - wave[400:]
    classes, facts = patterns.classes_of(means, ["a", "b", "c"], 30, 3.0)
    assert facts["c"]["value"] < facts["a"]["value"] < facts["b"]["value"]
    assert classes == [["c"], ["a", "b"]]
    assert facts["b"] == facts["b"] | {"with": "a", "gap": 0.5, "both": 40}
    assert facts["b"]["gap"] > 3 * facts["b"]["error"] + answers.TIE
    # With the gap of these 40 states the other way, the count is sure, and `b` is a class.
    means[400:, 0], means[400:, 1] = state[400:] - wave[400:], state[400:] + 0.5 + wave[400:]
    classes, facts = patterns.classes_of(means, ["a", "b", "c"], 30, 3.0)
    assert classes == [["c"], ["a"], ["b"]] and facts["b"]["gap"] == -0.5


def test_a_rare_pattern_and_a_count_that_says_nothing():
    names = ["a", "b", "c"]
    means = made_up_means([0.0, 1.0, 2.0], 0.1)
    means[20:, 2] = np.nan  # `c` is in 20 states only.
    classes, facts = patterns.classes_of(means, names, 30, 3.0)
    assert classes == [["a"], ["b"]]
    assert facts["c"] == {"states": 20, "value": None, "class": None}
    # With a smaller least number of states, `c` has a class.
    assert patterns.classes_of(means, names, 10, 3.0)[0] == [["a"], ["b"], ["c"]]
    # One pattern alone is no order, and so are two patterns that no state has both.
    assert patterns.classes_of(means[:, :1], ["a"], 30, 3.0)[0] is None
    apart = means[:, :2].copy()
    apart[:200, 0] = np.nan
    apart[200:, 1] = np.nan
    assert patterns.classes_of(apart, ["a", "b"], 30, 3.0)[0] is None
    # Two groups of patterns that no state joins say nothing either.
    two = np.full((480, 4), np.nan)
    two[:200, :2] = means[:200, :2]
    two[200:, 2:] = means[200:, :2]
    classes, facts = patterns.classes_of(two, ["a", "b", "c", "d"], 30, 3.0)
    assert classes is None and all(fact["class"] is None for fact in facts.values())
    # A state with one pattern that is not rare counts no more: `b` and `c` are in 25
    # states, so they are rare, and then no state has 2 patterns.
    few = made_up_means([0.0, 1.0, 2.0], 0.1)
    few[25:, 1:] = np.nan
    assert patterns.classes_of(few, names, 30, 3.0)[0] is None
    assert patterns.classes_of(few, names, 20, 3.0)[0] == [["a"], ["b"], ["c"]]


def test_the_costs_of_the_first_guesses_of_a_state(monkeypatch):
    order, side = 2, 4
    found = answers.known_causes(order)
    tables, form = answers.search_tables(found, order), patterns.Form(found, side, 4)
    clues = np.zeros(side * side, dtype=np.int64)
    clues[[0, 5]] = [1, 2]
    state = answers.clue_state(clues, side)
    assert answers.settle(state, tables)
    rest = state.copy()
    codes = form.codes(state)
    rule = patterns.present_classes(form)
    real, firsts = answers.random_search, []

    def noted(state, tables, side, rng, limit, first=None, seen=None):
        firsts.append((first, real(state, tables, side, rng, limit, first=first, seen=seen)))
        return firsts[-1][1]

    monkeypatch.setattr(answers, "random_search", noted)
    for classes in (rule, None):
        patterns._begin(tables, form, LIMIT, classes)
        # With many tries, each candidate of a pattern is a first guess.
        result = patterns._costs((state, 100, [0, 1]))
        assert [code for code, _ in result] == np.unique(codes[codes >= 0]).tolist()
        if classes is None:
            # Each random search starts with a candidate of its pattern, and each candidate
            # of the state starts one search: the costs are those of these searches.
            assert sorted(one for one, _ in firsts) == np.flatnonzero(codes >= 0).tolist()
            assert [codes[one] for one, _ in firsts] == sorted(codes[one] for one, _ in firsts)
            assert [cost for _, cost in firsts] == [cost for _, costs in result for cost in costs]
        else:
            assert not firsts
        assert (state == rest).all()
        for code, costs in result:
            mine = np.flatnonzero(codes == code).tolist()
            assert len(costs) == len(mine) and min(costs) >= 1
            if classes is not None:
                ranks = form.ranks(classes)
                wanted = [
                    patterns.rule_search(state, tables, form, ranks, LIMIT, first=one)[0]
                    for one in mine
                ]
                assert sorted(costs) == sorted(wanted)
        # With 2 tries, a pattern has 2 costs at most, and the seeds choose the candidates.
        short = patterns._costs((state, 2, [0, 1]))
        assert all(len(costs) == min(2, int((codes == code).sum())) for code, costs in short)
        assert short == patterns._costs((state, 2, [0, 1]))
        # No search of a first guess changes the state of the job.
        assert (state == rest).all()
    # Which candidates are the first guesses: 2 of each pattern, drawn with the random
    # numbers of the seeds. With a rule, only these draws take random numbers.
    monkeypatch.setattr(answers, "random_search", real)
    search, chosen = patterns.rule_search, []

    def followed(state, tables, form, ranks, limit, first=None, **more):
        chosen.append(first)
        return search(state, tables, form, ranks, limit, first=first, **more)

    monkeypatch.setattr(patterns, "rule_search", followed)
    patterns._begin(tables, form, LIMIT, rule)
    kinds = np.unique(codes[codes >= 0]).tolist()
    assert max(int((codes == code).sum()) for code in kinds) > 3
    picks = set()
    for seed in range(12):
        chosen.clear()
        patterns._costs((state, 2, [seed, 7]))
        rng, wanted = np.random.default_rng([seed, 7]), []
        for code in kinds:
            wanted += rng.permutation(np.flatnonzero(codes == code))[:2].tolist()
        assert chosen == wanted
        picks.add(tuple(chosen))
    # They are not the first candidates of a pattern each time: the seeds give other ones.
    lowest = tuple(one for code in kinds for one in np.flatnonzero(codes == code)[:2].tolist())
    assert len(picks) > 6 and picks != {lowest}


def test_the_states_the_costs_and_the_means_of_a_turn():
    order, side = 2, 4
    found = answers.known_causes(order)
    tables, form = answers.search_tables(found, order), patterns.Form(found, side, 4)
    puzzles = made_up(30, order, 4)
    numbers = {"tried": 2, "states": 25}
    for classes in (None, patterns.hand_classes(form)):
        start = (tables, form, LIMIT, classes)
        fact, kept = patterns.states_of(puzzles, start, [5, 1])
        # The states of the search of each puzzle, in the order of the puzzles: each state
        # in which the search makes a guess, if it has candidates of 2 or more patterns. A
        # puzzle has the random numbers of the seeds and of its place.
        guesses, flat, left = 0, [], 0
        for place, clues in enumerate(puzzles):
            first, seen = answers.clue_state(clues, side), []
            if classes is None:
                rng = np.random.default_rng([5, 1, place])
                guesses += answers.random_search(first, tables, side, rng, LIMIT, seen=seen)
            else:
                ranks = form.ranks(classes)
                guesses += patterns.rule_search(first, tables, form, ranks, LIMIT, seen=seen)[0]
            for state in seen:
                codes = form.codes(state)
                many = len(set(codes[codes >= 0].tolist())) > 1
                flat += [state] if many else []
                left += not many
        assert fact == {"puzzles": 30, "guesses": guesses, "capped_puzzles": 0}
        assert 25 < len(kept) == len(flat) == guesses - left
        assert all((one == other).all() for one, other in zip(kept, flat, strict=True))
        assert patterns.states_of(puzzles, start, [5, 1], workers=2)[0] == fact
        if classes is None:
            assert patterns.states_of(puzzles, start, [5, 2])[0] != fact
        else:
            # The searches of a rule need no random number.
            assert patterns.states_of(puzzles, start, [5, 2])[0] == fact
        # The costs of the first guesses of 25 of the kept states, chosen with the seeds.
        costs = patterns.costs_of(kept, start, [5, 2], numbers)
        assert len(costs) == 25 and costs == patterns.costs_of(kept, start, [5, 2], numbers, 2)
        assert costs != patterns.costs_of(kept, start, [5, 3], numbers)
        some = [state for state in kept if len(patterns._costs((state, 2, [0]))) > 2][:7]
        few = patterns.costs_of(some, start, [5, 2], numbers)
        drawn = np.random.default_rng([5, 2, 0]).permutation(len(some)).tolist()
        assert len(some) == 7 and few == [
            patterns._costs((some[number], 2, [5, 2, 1, place]))
            for place, number in enumerate(drawn)
        ]
        # The means: a column for each pattern, and no number where a state has none.
        codes, means, firsts = patterns.means_of(costs)
        assert codes == sorted({code for state in costs for code, _ in state})
        assert means.shape == (25, len(codes)) and len(codes) > 2
        for place, state in enumerate(costs):
            mine = dict(state)
            assert 2 <= len(mine) == (~np.isnan(means[place])).sum()
            for code, tried in mine.items():
                assert 1 <= len(tried) <= 2
                assert means[place, codes.index(code)] == pytest.approx(np.log(tried).mean())
        assert firsts.tolist() == [
            sum(len(dict(state).get(code, [])) for state in costs) for code in codes
        ]
    # A search that ends at the limit of the guesses is counted.
    fact, _ = patterns.states_of(puzzles, (tables, form, 1, None), [5, 1])
    assert fact["capped_puzzles"] == fact["guesses"] > 20
    # With the limit 2 and a rule, some searches end before the limit and some at it: the
    # searches at the limit are counted, and not their guesses.
    rule = patterns.hand_classes(form)
    ranks = form.ranks(rule)
    full = [
        patterns.rule_search(answers.clue_state(clues, side), tables, form, ranks, LIMIT)[0]
        for clues in puzzles
    ]
    fact, kept = patterns.states_of(puzzles, (tables, form, 2, rule), [5, 1])
    at_limit = sum(count >= 2 for count in full)
    assert 0 < at_limit < 30 and fact["capped_puzzles"] == at_limit
    assert fact["guesses"] == sum(min(count, 2) for count in full) > at_limit
    # The same for the searches of the first guesses: a cost is 2 at most.
    start = (tables, form, LIMIT, rule)
    _, states = patterns.states_of(puzzles, start, [5, 1])
    long = patterns.costs_of(states, start, [5, 2], numbers)
    short = patterns.costs_of(states, (tables, form, 2, rule), [5, 2], numbers)
    pairs = [
        (one, other)
        for mine, theirs in zip(long, short, strict=True)
        for (_, tried), (_, capped) in zip(mine, theirs, strict=True)
        for one, other in zip(tried, capped, strict=True)
    ]
    assert all(other == min(one, 2) for one, other in pairs)
    assert 0 < sum(other >= 2 for _, other in pairs) < len(pairs)


def test_the_count_in_turns_at_16_cells(monkeypatch):
    order = 2
    quiz, grids = answers.puzzles_of(order, 200, 0)
    found, _ = answers.causes(grids, order)
    assert sorted(found) == answers.known_causes(order)
    form = patterns.Form(found, order * order, 4)
    real, starts, counts = patterns._mapped, [], []

    searched = []

    def noted(function, jobs, start, workers):
        starts.append((function.__name__, start[3], len(jobs)))
        results = real(function, jobs, start, workers)
        if function.__name__ == "_states":
            counts.append(sum(guesses for guesses, _ in results))
            searched.append(np.stack([clues for clues, _ in jobs]))
        return results

    monkeypatch.setattr(patterns, "_mapped", noted)
    classes, facts = patterns.counted_classes(quiz, grids, found, order, 0, **FEW)
    turns = facts["turns"]
    assert facts["cap"] == 4 and len(turns) == 3 and classes == turns[-1]["classes"]
    # A made-up puzzle with one answer needs no guess: the count runs for puzzles with few
    # clues, and the first turn runs its searches two times.
    assert facts["few_clues"] is True
    calls = ["_states"] * 2 + ["_costs"] + ["_states", "_costs"] * 2
    assert [name for name, _, _ in starts] == calls
    # The first searches are those of 60 puzzles, drawn with the seed. Each later search
    # is of the puzzles with few clues that are made from the answers of these 60 puzzles:
    # the same puzzles in each turn.
    rng = np.random.default_rng([0, 19])
    drawn = rng.permutation(len(quiz))[:60]
    assert (searched[0] == np.asarray(quiz)[drawn]).all() and len(set(drawn.tolist())) == 60
    few = answers.few_clues(np.asarray(grids)[drawn], rng, *answers.CHOICE["clues"])
    assert len(searched) == 4 and all((one == few).all() for one in searched[1:])
    assert ((few == 0) | (few == np.asarray(grids)[drawn])).all()
    assert (few != 0).sum() < (searched[0] != 0).sum() / 2
    assert not ((few == 0) | (few == np.asarray(grids)[:60])).all()
    # The first turn keeps the numbers of the searches of the puzzles themselves too.
    assert (turns[0]["guesses_before"], turns[0]["capped_before"]) == (counts[0], 0)
    assert [turn["guesses"] for turn in turns] == counts[1:] and counts[0] < counts[1]
    assert all("guesses_before" not in turn for turn in turns[1:])
    # The rule of a turn is that of the turn before, and the first turn has none.
    assert [rule for _, rule, _ in starts] == [None] * 3 + [turns[0]["classes"]] * 2 + [
        turns[1]["classes"]
    ] * 2
    for turn in turns:
        assert turn["puzzles"] == 60 and turn["capped_puzzles"] == 0 and turn["capped"] == 0
        assert turn["states"] == min(turn["kept"], 120) and turn["guesses"] >= turn["kept"]
        named = [name for group in turn["classes"] for name in group]
        assert len(set(named)) == len(named) and set(named) <= set(form.names())
        mine = turn["patterns"]
        assert sum(fact["first_guesses"] for fact in mine.values()) == turn["first_guesses"]
        assert {name for name, fact in mine.items() if fact["class"] is not None} == set(named)
        for place, group in enumerate(turn["classes"]):
            assert all(mine[name]["class"] == place for name in group)
            values = [mine[name]["value"] for name in group]
            assert values == sorted(values)
        assert all(fact["states"] < 10 for fact in mine.values() if fact["class"] is None)
    # The count is the same with processes, and another seed gives other numbers.
    monkeypatch.setattr(patterns, "_mapped", real)
    again = patterns.counted_classes(quiz, grids, found, order, 0, workers=2, **FEW)
    assert again == (classes, facts)
    other = patterns.counted_classes(quiz, grids, found, order, 1, **FEW)
    assert other[1]["turns"][0]["guesses"] != turns[0]["guesses"]
    # One turn is the first turn alone.
    one = patterns.counted_classes(quiz, grids, found, order, 0, **(FEW | {"turns": 1}))
    assert one[1]["turns"] == turns[:1] and one[0] == turns[0]["classes"]
    with pytest.raises(ValueError, match="has no number `turn`"):
        patterns.counted_classes(quiz, grids, found, order, 0, turn=2)
    with pytest.raises(ValueError, match="needs a `least` of 2 or more"):
        patterns.counted_classes(quiz, grids, found, order, 0, least=1)


def test_a_count_with_too_few_states_says_nothing(monkeypatch):
    order = 2
    quiz, grids = answers.puzzles_of(order, 40, 0)
    found, _ = answers.causes(grids, order)
    numbers = FEW | {"puzzles": 3, "least": 500}
    classes, facts = patterns.counted_classes(quiz, grids, found, order, 0, **numbers)
    assert classes is None and len(facts["turns"]) == 1
    assert facts["turns"][0]["classes"] is None and facts["few_clues"] is True
    # Empty puzzles and a limit of 1 guess: each search of a puzzle ends at the limit with
    # no kept state, and the count makes puzzles with few clues. Here each cell of them is
    # a clue, so their searches need no guess. The facts keep the first searches.
    numbers = FEW | {"puzzles": 12, "limit": 1, "clues": (1.0, 1.0)}
    empty = np.zeros_like(np.asarray(grids))
    classes, facts = patterns.counted_classes(empty, grids, found, order, 0, **numbers)
    turn = facts["turns"][0]
    assert classes is None and facts["few_clues"] is True and len(facts["turns"]) == 1
    assert (turn["guesses_before"], turn["capped_before"]) == (12, 12)
    assert (turn["guesses"], turn["capped_puzzles"], turn["kept"]) == (0, 0, 0)
    # A limit of 2 guesses, and a `least` that no turn reaches: the first turn searches the
    # puzzles and then puzzles with few clues. Some searches of each part end at the limit
    # and some before it. The facts have the numbers of each part, and those of the
    # searches of the first guesses.
    real, parts = patterns._mapped, []

    def noted(function, jobs, start, workers):
        parts.append((function.__name__, real(function, jobs, start, workers)))
        return parts[-1][1]

    monkeypatch.setattr(patterns, "_mapped", noted)
    numbers = FEW | {"puzzles": 40, "limit": 2, "least": 10**6}
    some = made_up(40, order, 2)
    classes, facts = patterns.counted_classes(some, grids, found, order, 0, **numbers)
    monkeypatch.setattr(patterns, "_mapped", real)
    assert classes is None and facts["few_clues"] is True and len(facts["turns"]) == 1
    assert [name for name, _ in parts] == ["_states", "_states", "_costs"]
    before, after = ([guesses for guesses, _ in results] for _, results in parts[:2])
    turn = facts["turns"][0]
    assert turn["guesses_before"] == sum(before) and turn["guesses"] == sum(after)
    assert turn["capped_before"] == sum(one >= 2 for one in before)
    assert turn["capped_puzzles"] == sum(one >= 2 for one in after)
    assert 0 < turn["capped_before"] < 40 and 0 < turn["capped_puzzles"] < 40
    assert turn["capped_before"] != turn["capped_puzzles"]
    assert len({turn["guesses_before"], turn["capped_before"], turn["guesses"]}) == 3
    costs = [cost for state in parts[2][1] for _, mine in state for cost in mine]
    assert turn["first_guesses"] == len(costs) and max(costs) == 2
    assert 0 < turn["capped"] == sum(cost >= 2 for cost in costs) < len(costs)
    # Puzzles that need guesses: no puzzles with few clues, and no numbers of them.
    _, facts = patterns.counted_classes(some, grids, found, order, 0, **(FEW | {"turns": 1}))
    assert facts["few_clues"] is False and "guesses_before" not in facts["turns"][0]


def test_the_searches_of_the_puzzles_of_a_check():
    order, side = 2, 4
    found = answers.known_causes(order)
    tables, form = answers.search_tables(found, order), patterns.Form(found, side, 3)
    puzzles = made_up(50, order, 9)
    classes = [["2:223", "3:233"], ["2:222"], ["3:333"]]
    ranks = form.ranks(classes)
    results = [
        patterns.rule_search(answers.clue_state(clues, side), tables, form, ranks, LIMIT)
        for clues in puzzles
    ]
    wanted = {"puzzles": 50, "guesses": sum(one[0] for one in results)}
    wanted |= {"backs": sum(one[1] for one in results), "solved": sum(one[2] for one in results)}
    assert wanted["guesses"] > 50 and 0 < wanted["solved"] <= 50
    for workers in (1, 2):
        facts = patterns.searches(puzzles, found, order, classes, 3, LIMIT, workers)
        assert facts == wanted | {"capped": 0}
    short = patterns.searches(puzzles, found, order, classes, 3, 1)
    assert short["guesses"] <= 50 and short["capped"] == short["guesses"] > 0
    # With the limit 2, the searches at the limit are counted, and not their guesses.
    two = patterns.searches(puzzles, found, order, classes, 3, 2)
    at_limit = sum(one[0] >= 2 for one in results)
    assert 0 < at_limit < 50 and two["capped"] == at_limit
    assert two["guesses"] == sum(min(one[0], 2) for one in results) > at_limit
    # A rule that is no rule is an error before a process starts, with each number of the
    # processes.
    for workers in (1, 2):
        with pytest.raises(ValueError, match="A rule has one class or more"):
            patterns.searches(puzzles, found, order, [], 3, LIMIT, workers)
