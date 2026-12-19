"""Tests of `sat_answers.py`: formulas and their answers as the source of a training."""

import numpy as np
import pytest

from bdh_sudoku.backtracking import answers, inner, sat, sat_answers, shared, trained

SIZE = inner.SMALL_SIZES
FULL = shared.Sizes(3, **shared.BASE)


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


@pytest.mark.parametrize("size", [SIZE, FULL])
def test_a_planted_formula_has_its_answer(size):
    formulas, values = sat_answers.planted(300, size, 4)
    assert len(formulas) == 300 and values.shape == (300, size.variables)
    assert values.dtype == bool and 0.4 < values.mean() < 0.6
    # The answer of each formula is an answer: each clause has a true literal.
    for formula, answer in zip(formulas, values, strict=True):
        assert sat.satisfied(formula, answer.tolist())
        assert len(formula) <= size.clauses
        assert all(1 <= abs(k) <= size.variables for clause in formula for k in clause)
    # No clause is empty, and each second formula has clauses of 3 different variables if
    # it has 3 variables or more: fewer than a half of the formulas of the small model.
    # Such a formula has 2 clauses for each of its variables or more, if the model has so
    # many.
    widths = {len(clause) for formula in formulas for clause in formula}
    assert widths == {1, 2, 3, 4}
    used = [max((abs(k) for clause in f for k in clause), default=0) for f in formulas]
    three = [
        all(len({abs(k) for k in clause}) == 3 == len(clause) for clause in formula)
        for formula in formulas
    ]
    assert all(three[n] or used[n] <= 2 for n in range(1, 300, 2)) and sum(three[1::2]) > 60
    assert sum(three[0::2]) < 50
    share = sum(three) / 300
    assert 0.2 < share < 0.4 if size == SIZE else 0.45 < share < 0.55
    if size == SIZE:
        # 5 variables need 10 clauses, and the small model has 8.
        short = [n for n in range(1, 300, 2) if three[n] and used[n] == 5]
        assert short and all(len(formulas[n]) == 8 for n in short)
    for number in range(1, 300, 2):
        if three[number]:
            assert len(formulas[number]) >= min(size.clauses, 2 * used[number])
    # A formula has 6 clauses for each of its variables at most, and some have none.
    assert max(map(len, formulas)) > 0.9 * size.clauses and min(map(len, formulas)) == 0
    # Some formulas have each variable of the model, and some have one variable.
    assert max(used) == size.variables and min(used) <= 1
    # The formulas are random: another seed gives others, and the same seed the same ones.
    again, same = sat_answers.planted(300, size, 4)
    assert again == formulas and (same == values).all()
    other, others = sat_answers.planted(300, size, 5)
    assert other != formulas and (others != values).any()
    # No formula and no answer.
    none, empty = sat_answers.planted(0, size, 4)
    assert none == [] and empty.shape == (0, size.variables)


def test_a_planted_formula_is_made_with_no_search(monkeypatch):
    """No program solves a formula: the answer comes first."""
    monkeypatch.setattr(sat, "dpll", no_teacher)
    monkeypatch.setattr(trained, "sat_steps", no_teacher)
    monkeypatch.setattr(trained, "sat_roles", no_teacher)
    formulas, values = sat_answers.planted(50, SIZE, 0)
    monkeypatch.undo()
    # A formula can have more answers than its own one.
    counts = []
    for formula, answer in zip(formulas, values, strict=True):
        every = [[bool(n >> v & 1) for v in range(SIZE.variables)] for n in range(32)]
        fits = [sat.satisfied(formula, one) for one in every]
        assert fits[sum(int(bit) << v for v, bit in enumerate(answer))]
        counts.append(sum(fits))
    assert min(counts) < 16 and max(counts) == 32


def test_the_true_literals_of_an_answer():
    values = np.array([[True, False, True], [False, False, True]])
    table = sat_answers.true_literals(values)
    assert table.tolist() == [
        [True, False, False, True, True, False],
        [False, True, False, True, True, False],
    ]
    assert sat_answers.true_literals(np.zeros((0, 4), dtype=bool)).shape == (0, 8)
    # The literal numbers are those of the model: 2 * v for the variable, and 1 more for
    # its opposite.
    assert sat.literals_of([[1, -2, 3]], 3) == [(0, 3, 4)]
    assert table[0, list(sat.literals_of([[1, -2, 3]], 3)[0])].all()


@pytest.mark.parametrize("size", [SIZE, FULL])
def test_the_answers_give_the_two_literals_of_each_variable(size, monkeypatch):
    """The search for the causes reads the answers only, and it is the search of the
    answers of Sudoku: it is not told what a variable is."""
    monkeypatch.setattr(trained, "sat_roles", no_teacher)
    _, values = sat_answers.planted(300, size, 1)
    found, facts = sat_answers.causes(values)
    known = sat_answers.known_causes(size.variables)
    assert found == known == [[2 * v, 2 * v + 1] for v in range(size.variables)]
    assert facts["answers"] == 300 and facts["causes"] == size.variables
    assert facts["sizes"] == [2] and facts["pairs_apart"] == size.variables
    assert facts["distinct"] == len(np.unique(values, axis=0))
    # It is the function of `answers.py`, with the table of the true literals.
    used = sat_answers.true_literals(values)
    assert answers.causes_of(used) == (found, facts)
    # No answer of other formulas misfits a cause.
    other = sat_answers.planted(60, size, 6)[1]
    assert sat_answers.misfits(other, found) == 0
    # A set that is no cause: the first variable and the second one. An answer misfits it
    # if both are true, or none.
    wrong = [[0, 2]]
    both = other[:, 0] == other[:, 1]
    assert sat_answers.misfits(other, wrong) == int(both.sum()) > 0
    assert sat_answers.misfits(other, found + wrong) == int(both.sum())


def test_too_few_answers_give_no_causes_or_other_sets():
    # One answer: a literal that is false in it is in no answer.
    _, values = sat_answers.planted(1, SIZE, 0)
    with pytest.raises(answers.TooFew, match="A candidate is in no answer"):
        sat_answers.causes(values)
    # An answer and its opposite: each pair of a true literal of the one and a true
    # literal of the other has one literal in each. These are no causes of the formulas.
    values = np.array([[True] * 5, [False] * 5])
    found, facts = sat_answers.causes(values)
    assert facts["causes"] == 25 and facts["sizes"] == [2]
    assert found != sat_answers.known_causes(5)
    assert set(map(tuple, sat_answers.known_causes(5))) < set(map(tuple, found))
    text = "A literal is in no cause or in more than one cause."
    assert sat_answers.cause_form(found, 10) == text
    # The form of the causes of the formulas, and of other sets.
    known = sat_answers.known_causes(5)
    assert sat_answers.cause_form(known, 10) is None
    assert sat_answers.cause_form(known[:-1], 10) == text
    assert sat_answers.cause_form(known[:-1] + [[8], [9]], 10) == "A cause has one literal."
    assert sat_answers.cause_form([list(range(10))], 10) is None
    # A literal that is no whole number from 0 to 9. A table would read -1 as the literal
    # 9, and each literal would then be in one cause.
    text = "A literal of a cause is no whole number of a literal of the model."

    def form(found):
        # The check gives the reason: an error of a table is no reason.
        try:
            return sat_answers.cause_form(found, 10)
        except (IndexError, TypeError, ValueError) as error:
            raise AssertionError(f"The check of the form has an error: {error!r}") from None

    for literal in (-1, 10, 9.0, 8.5, True, "9", None):
        assert form(known[:-1] + [[8, literal]]) == text
    # The whole numbers of numpy and of the search are literals.
    assert sat_answers.cause_form([[np.int64(a), np.int32(b)] for a, b in known], 10) is None
    found, _ = sat_answers.causes(sat_answers.planted(300, SIZE, 0)[1])
    assert found == known and sat_answers.cause_form(found, 10) is None


def test_the_counts_of_the_literals_of_a_formula():
    counts = sat_answers.counts_of([[1, -2], [3, 3, -3], []], 3)
    assert counts.tolist() == [[1, 0, 0, 1, 0, 0], [0, 0, 0, 0, 2, 1], [0, 0, 0, 0, 0, 0]]
    assert sat_answers.counts_of([], 3).shape == (0, 6)
    with pytest.raises(ValueError, match="A literal must be from 1 to 3"):
        sat_answers.counts_of([[4]], 3)


@pytest.mark.parametrize("size", [SIZE, FULL])
def test_the_states_of_formulas_and_their_answers(size, monkeypatch):
    """Two kinds of states. The answer says if a state is sound, and no rule of a search:
    the function of the teacher does not run."""
    monkeypatch.setattr(trained, "sat_roles", no_teacher)
    formulas, values = sat_answers.planted(200, size, 3)
    count = 200 * 30 + 7
    made, sound = sat_answers.states(formulas, values, size, count, 5)
    monkeypatch.undo()
    assert list(made) == ["alive", "tight", "force", "decide", "undecide"]
    assert all(len(table) == count for table in made.values()) and sound.shape == (count,)
    assert made["alive"].shape == (count, 2 * size.variables) and made["alive"].dtype == bool
    assert made["tight"].shape == (count, size.clauses)
    assert made["force"].shape == (count, 2 * size.variables)
    assert made["decide"].shape == made["undecide"].shape == (count, size.variables)
    # A formula has 30 states, and the first 7 have one more.
    owner = np.repeat(np.arange(200), 30 + (np.arange(200) < 7))
    assert len(owner) == count
    true = sat_answers.true_literals(values)[owner]
    place = np.concatenate([np.arange(30 + (number < 7)) for number in range(200)])
    # The kinds take turns. A formula with 31 states has one state more of one kind: of the
    # first kind for the formulas 0, 1, 4 and 5, and of the second kind for 2, 3 and 6.
    kind = (place + np.where(owner < 7, owner // 2, 0)) % 2
    inside, whole = kind == 0, kind == 1
    assert [int(kind[owner == number][0]) for number in range(8)] == [0, 0, 1, 1, 0, 0, 1, 0]
    assert [int(inside[owner == number].sum()) for number in range(8)] == [16, 16, 15, 15] * 2
    # The first kind: each true literal of the answer is alive. Such a state is sound.
    assert (made["alive"][inside] >= true[inside]).all() and sound[inside].all()
    more = (made["alive"][inside] & ~true[inside]).sum(axis=1) / size.variables
    assert more.min() == 0 and more.max() == 1 and 0.4 < more.mean() < 0.6
    # Each formula has random numbers of its own: the share of the other alive literals of
    # the first state differs from formula to formula, from none to all.
    first = np.flatnonzero(inside & (place < 2))
    assert len(first) == 200 and (owner[first] == np.arange(200)).all()
    share = (made["alive"][first] & ~true[first]).sum(axis=1) / size.variables
    assert share.std() > 0.2 and len(np.unique(share)) >= min(size.variables, 20)
    # The second kind: one literal of each variable is alive.
    pairs = made["alive"].reshape(count, size.variables, 2)
    assert (pairs[whole].sum(axis=2) == 1).all()
    # It is sound if its values are an answer of the formula, and only then.
    for state in np.flatnonzero(whole)[::5]:
        formula = formulas[owner[state]]
        is_answer = sat.satisfied(formula, pairs[state, :, 0].tolist())
        assert bool(sound[state]) == is_answer
    assert 0 < sound[whole].mean() < 1
    # Most of these states are near the answer: 1 to 5 variables of the formula have the
    # other value, and no other variable.
    changed = (pairs[whole, :, 0] != values[owner[whole]]).sum(axis=1)
    used = np.array([max((abs(k) for c in f for k in c), default=1) for f in formulas])
    assert set(np.unique(changed).tolist()) >= {1, 2, 3} and (changed <= used[owner[whole]]).all()
    assert 0.55 < (changed <= 5).mean() and (changed[used[owner[whole]] <= 5] <= 5).all()
    assert (sat_answers.NEAR, sat_answers.FLIPS) == (0.7, (1, 1, 1, 2, 2, 3, 5))
    if size == FULL:
        assert changed.max() > 5
        # In a formula with 20 variables or more, a state with random values has 5 other
        # values or fewer with a chance below 3 in 100. So the shares of the numbers of the
        # changed variables are those of the states near the answer: 3, 2, 1 and 1 of 10.
        long = changed[used[owner[whole]] >= 20]
        assert len(long) > 1000
        for number, share in ((1, 0.3), (2, 0.2), (3, 0.1), (5, 0.1), (4, 0.0)):
            assert abs((long == number).mean() - share) < 0.04
    # A state that is not sound near an answer mostly has few clauses with no true literal.
    none = (made["tight"] == 2).sum(axis=1)
    assert (none[sound] == 0).all() and (none[~sound] > 0).all()
    assert (none[~sound] == 1).mean() > 0.15
    # `tight` and `force` are those of the attention of the model, for each state.
    for state in range(0, count, 11):
        counts = sat_answers.counts_of(formulas[owner[state]], size.variables)
        tight, force = trained.sat_state(counts, made["alive"][state])
        assert (made["tight"][state, : len(counts)] == tight).all()
        assert not made["tight"][state, len(counts) :].any()
        assert (made["force"][state] == force).all()
    assert made["force"].max() >= 2 and set(np.unique(made["tight"]).tolist()) == {0, 1, 2}
    # The marks of a guess: one random variable, with the share of the module.
    assert sat_answers.MARKS == 0.3
    for name in ("decide", "undecide"):
        marks = made[name].sum(axis=1)
        assert set(marks.tolist()) == {0, 1}
        assert abs(marks.mean() - 0.3) < 0.03
        assert made[name].any(axis=0).all()
    assert (made["decide"] != made["undecide"]).any()
    # The teacher says the same of each state: `sound` is its role, for these two kinds.
    told = trained.sat_roles(**made)
    assert (told["sound"][:, 0] == sound).all()
    # The same seed gives the same states, and another seed others.
    again, same = sat_answers.states(formulas, values, size, count, 5)
    assert all((again[name] == made[name]).all() for name in made) and (same == sound).all()
    other, _ = sat_answers.states(formulas, values, size, count, 6)
    assert (other["alive"] != made["alive"]).any()


def test_the_numbers_of_the_states_of_formulas():
    formulas, values = sat_answers.planted(20, SIZE, 0)
    for count in (0, -3):
        made, sound = sat_answers.states(formulas, values, SIZE, count, 0)
        assert sound.shape == (0,) and made["alive"].shape == (0, 10)
        assert made["tight"].shape == (0, 8) and made["decide"].shape == (0, 5)
    made, sound = sat_answers.states([], values[:0], SIZE, 9, 0)
    assert sound.shape == (0,) and all(len(table) == 0 for table in made.values())
    # Fewer states than formulas: the first formulas have one each. The kinds take turns
    # in pairs of formulas: the answer inside for the formulas 0, 1, 4 and 5, and a value
    # for each variable for 2 and 3.
    made, sound = sat_answers.states(formulas, values, SIZE, 6, 0)
    assert len(sound) == 6 and sound[[0, 1, 4, 5]].all()
    true = sat_answers.true_literals(values[:6])
    assert (made["alive"][[0, 1, 4, 5]] >= true[[0, 1, 4, 5]]).all()
    assert (made["alive"][[2, 3]].reshape(2, 5, 2).sum(axis=2) == 1).all()
    # One state for each formula: a half of the states of each kind, and so states that are
    # not sound too. With the same kind first for each formula, each of them would be
    # sound, and a rule that says "sound" of each state would fit the lesson.
    formulas, values = sat_answers.planted(400, SIZE, 1)
    for count in (400, 300):
        made, sound = sat_answers.states(formulas, values, SIZE, count, 0)
        whole = made["alive"].reshape(count, 5, 2).sum(axis=2) == 1
        expected = np.arange(count) // 2 % 2 == 1
        assert (whole.all(axis=1) >= expected).all() and expected.sum() == count // 2
        assert sound[~expected].all() and 0.1 < (~sound[expected]).mean() < 0.9
    # An odd number of states for each formula: the two kinds have the same number of
    # states in all, to one state for each pair of formulas.
    made, sound = sat_answers.states(formulas, values, SIZE, 400 * 3, 0)
    whole = (made["alive"].reshape(1200, 5, 2).sum(axis=2) == 1).all(axis=1)
    assert (~whole).sum() <= 600 and (~sound).sum() > 100
    formulas, values = sat_answers.planted(20, SIZE, 0)
    # A formula with no clause: each state is sound, and no clause counts. It counts as a
    # formula with the variable 1: only this variable has another value than the answer.
    made, sound = sat_answers.states([[]], values[:1], SIZE, 40, 0)
    assert sound.all() and not made["tight"].any() and not made["force"].any()
    pairs = made["alive"][1::2].reshape(20, 5, 2)
    assert (pairs.sum(axis=2) == 1).all() and (pairs[:, 1:, 0] == values[0, 1:]).all()
    assert (pairs[:, 0, 0] != values[0, 0]).any()


def test_the_states_of_a_formula_with_a_gap_in_its_variables():
    """The formula has the variable 5 only. A state with a value for each variable can
    have another value than the answer for each variable up to 5: the variables 1 to 4 are
    in no clause, and their values change no clause. The state is sound if the variable 5
    is true, and only then."""
    size, answer = shared.Sizes(2, 3, 4, 8, 8), np.array([[1, 0, 1, 0, 1, 0, 1, 0]], dtype=bool)
    made, sound = sat_answers.states([[[5]]], answer, size, 4000, 3)
    pairs = made["alive"][1::2].reshape(2000, 8, 2)
    assert (pairs.sum(axis=2) == 1).all()
    values = pairs[:, :, 0]
    assert (sound[1::2] == values[:, 4]).all() and 0.1 < (~sound[1::2]).mean() < 0.9
    assert sat.satisfied([[5]], values[0].tolist()) == bool(values[0, 4])
    changed = values != answer
    # No variable above the largest one of the formula has another value, and each one up
    # to it has one in some states.
    assert not changed[:, 5:].any() and changed[:, :5].any(axis=0).all()
    # A state with other values for variables that are in no clause is sound.
    assert (changed[:, :4].any(axis=1) & ~changed[:, 4] & sound[1::2]).sum() > 100
    assert sound[0::2].all()


def test_the_causes_say_which_literals_of_a_state_can_be_forced():
    """`force` of a literal is the number of the tight clauses with it, and only if its
    cause is open: each literal of the cause is alive. The causes say which literals belong
    to a cause. With None they are the two literals of each variable."""
    formulas, values = sat_answers.planted(60, SIZE, 2)
    known = sat_answers.known_causes(5)
    plain, sound = sat_answers.states(formulas, values, SIZE, 1800, 4)
    same, again = sat_answers.states(formulas, values, SIZE, 1800, 4, known)
    turned, _ = sat_answers.states(formulas, values, SIZE, 1800, 4, known[::-1])
    for other in (same, turned):
        assert all((other[name] == plain[name]).all() for name in plain)
        assert other["force"].dtype == plain["force"].dtype == np.int64
    assert (again == sound).all()
    # Other causes: the literals 0 and 3 share one, and 1 and 2. Each other part of a
    # state stays, and `force` has the clauses of a literal if its partner is alive too.
    mixed = [[4, 5], [3, 0], [6, 7], [1, 2], [8, 9]]
    partner = np.array([3, 2, 1, 0, 5, 4, 7, 6, 9, 8])
    made, marks = sat_answers.states(formulas, values, SIZE, 1800, 4, mixed)
    assert (marks == sound).all()
    assert all((made[name] == plain[name]).all() for name in plain if name != "force")
    assert (made["force"] != plain["force"]).any()
    owner = np.repeat(np.arange(60), 30)
    for state in range(0, 1800, 7):
        counts = sat_answers.counts_of(formulas[owner[state]], 5)
        alive, tight = made["alive"][state], made["tight"][state]
        expected = [
            int(alive[k] and alive[partner[k]])
            * sum(int(tight[clause]) * int(counts[clause, k]) for clause in range(len(counts)))
            for k in range(10)
        ]
        assert made["force"][state].tolist() == expected
    assert made["force"].max() >= 2


@pytest.mark.parametrize("size", [SIZE, FULL])
def test_the_causes_give_the_roles_of_the_teacher(size):
    """`cause_roles` has no variable: the causes of the answers say which literals belong
    together. With the causes of the formulas, its roles are those of the teacher."""
    formulas, values = sat_answers.planted(100, size, 2)
    found, _ = sat_answers.causes(values)
    sets = [
        sat_answers.states(formulas, values, size, 3000, 1)[0],
        trained.sat_random(3000, size.variables, size.clauses, 1),
        inner.sat_few(3000, size.variables, size.clauses, 2),
    ]
    names = ("alive", "force", "decide", "undecide")
    for states in sets:
        roles = sat_answers.cause_roles(*(states[name] for name in names), found)
        told = trained.sat_roles(**states)
        assert list(roles) == ["force_input", "pick", "can_branch", "falsify"]
        for name, table in roles.items():
            assert table.shape == told[name].shape and (table == told[name]).all()
        assert roles["pick"].any() and roles["falsify"].max() >= 2
    # The order of the causes in the list changes nothing: the smallest literal of a cause
    # says which neuron of a guess it has.
    states = sets[0]
    mixed = [cause[::-1] for cause in found[::-1]]
    other = sat_answers.cause_roles(*(states[name] for name in names), mixed)
    roles = sat_answers.cause_roles(*(states[name] for name in names), found)
    assert all((other[name] == roles[name]).all() for name in roles)
    # Other causes give other roles: the first two variables as one cause of 4 literals.
    wide = [[0, 1, 2, 3], *found[2:]]
    with pytest.raises(ValueError, match="There are not as many causes as neurons of a guess"):
        sat_answers.cause_roles(*(states[name] for name in names), wide)
    fewer = [states["alive"], states["force"], states["decide"][:, 1:], states["undecide"][:, 1:]]
    merged = sat_answers.cause_roles(*fewer, wide)
    assert (merged["force_input"][:, :4] != roles["force_input"][:, :4]).any()
    assert (merged["force_input"][:, 4:] == roles["force_input"][:, 4:]).all()
    # Sets that are no causes of this form are an error.
    with pytest.raises(ValueError, match="A literal is in no cause or in more than one cause"):
        sat_answers.cause_roles(*(states[name] for name in names), found[1:])
    with pytest.raises(ValueError, match="A literal is in no cause or in more than one cause"):
        sat_answers.cause_roles(*(states[name] for name in names), found + [[0, 2]])


def test_the_roles_of_the_causes_in_a_small_state():
    """Three variables, by hand."""
    found = sat_answers.known_causes(3)
    alive = np.array([[1, 1, 1, 0, 1, 1], [1, 0, 0, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=bool)
    force = np.array([[2, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0], [0, 3, 0, 0, 0, 0]])
    decide = np.array([[0, 0, 1], [0, 0, 0], [0, 0, 0]], dtype=bool)
    undecide = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0]], dtype=bool)
    roles = sat_answers.cause_roles(alive, force, decide, undecide, found)
    # The first and the third variable have no value in the first state.
    assert roles["force_input"].tolist() == [[1, 1, 0, 0, 1, 1], [0] * 6, [1] * 6]
    assert roles["pick"].tolist() == [[1, 0, 0], [0, 0, 0], [1, 0, 0]]
    assert roles["can_branch"].tolist() == [[1], [0], [1]]
    # A clause that forces a literal makes the other literal of its variable false. A guess
    # makes the opposite of its variable false, and a guess that is taken back the variable.
    assert roles["falsify"].tolist() == [[0, 2, 1, 0, 1, 1], [0] * 6, [4, 0, 0, 0, 0, 0]]
