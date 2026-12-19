"""Train the chain `conflict` of Sudoku with targets from puzzles and their answers, and count
the trainings that give the rule of the teacher.

    python rate.py chain.sites=digits chain.plain=empty_cell chain.cost=1e-4 \
        chain.steps=30000 rate=0.003 again=1000 inhibit=True per_weight=True seeds=0,1,2
    python rate.py labels=teacher ...      # the same trainings with the targets of the teacher

The script is `experiments/shared_weights/rate.py` with other examples. That script trains
with the states and the targets of the teacher. Here a training gets the examples of
`answers.py`: random states made from puzzles and their answers, the states of the searches of
these puzzles, and targets that the answer gives. The teacher gives no target. With
`searches=1`, the normal search program gives states: it runs the searches of the puzzles
with its rules of Sudoku (`trained.sudoku_steps`). With `searches=0` and
`sites_from=answers`, it gives nothing to a training. With `searches=0` alone it still
does, in a chain with the causes as its sites: the search for the sites then asks the
teacher about states, and states of searches are among them. The teacher is also there for
the checks of each result.

The arguments are key=value. Those of the other script: `size` (small or full), `seeds`,
`trainings` (the number of trainings of a seed: 6), `first`, `show`, `spare`, `chain`
(`conflict`), `bare` (1: the chain runs as a try with no numbers of its own, and it needs
`chain.sites`; this is so with no `bare` too if the keys have `chain.sites`), the keys with
`chain.`, and the options of `inner.learn`. Those of this script:

- `labels`: where the targets come from. `answers` (the default): the answer of the puzzle
  of a state (`answers.examples`). `causes`: the causes that the answers give
  (`answers.causes`): the target of `sound` is 0 if a cause is 0 in the state
  (`answers.cause_examples`). `teacher`: the examples of `inner.train`, as in the other
  script.
- `sites_from`: where the sites of a chain with the causes as its sites come from.
  `teacher` (the default): the search of `inner._cause_sites`, which asks the teacher.
  `answers`: the causes of `answers.causes`, with no question to the teacher.
- `soft`: the weight of the squared error of a soft example (0.1). With 0, the training has
  no soft example.
- `puzzles`: the number of puzzles with one answer (2000).
- `random`: the number of random states (300000).
- `searches`: 1 (the default) adds the states of the searches of the puzzles, 0 does not.
- `ends`: 1 (the default) keeps the dead ends as normal examples, 0 makes them soft too.
- `save`: a folder for the tables of each training that is `solved`: a file
  `seed<seed>_training<number>.npz` with the table of each block, in the form of the model.
- `crowd`: the least share of the random candidates in the random dead states (0): with a
  larger share, fewer of these states show that they are dead (`answers.random_states`).
- `teacher_searches`, `teacher_random`, `teacher_few`: with `labels=teacher`, the numbers of
  the three kinds of states of the examples of the teacher (`inner.states_of`), if a
  training shall have other numbers than the module has. The checks of a result still use
  the examples with the numbers of the module.

The first lines say how many states of each kind a seed has, and what the rule of the
teacher says of them. They count the states before the options: with `soft=0` the soft
states are no examples, with `ends=0` the ends are soft examples, with `labels=causes` no
example is soft and the states with one cause alone come on top, and with `labels=teacher`
the training does not get these states. This is a check of the targets: the teacher must
find no conflict in a state that fits the answer, and it must find one in each dead end.

A line `causes` has the facts of the search for the causes (`answers.causes`) and its
checks. `fresh_misfits`: the pairs of a cause and an answer of a puzzle of the check in which
the answer does not have exactly one candidate of the cause. At 81 cells these are answers
of other lines of `data/train.csv`, and `causes.py` counts how many of them the search got
too (`fresh_same`). At 16 cells the made-up answers are few grids, and with 2,000 answers
the search got each of them. `known`: the causes are those that the rules of Sudoku give
(`answers.known_causes`). In how many states of the seed a
cause is 0 (`cause_off`), the teacher has a conflict (`teacher_conflict`), and the two
differ (`differ`). In how many states that fit the answer a cause is 0 (`alive_off`), and
how many dead ends have no cause at 0 (`ends_on`): both must be 0.

A line has the result of one training:

- `solved`: the whole numbers are right in each normal example of the training and fit the
  places of the model.
- `teacher`: the check with the examples that `inner.train` hands to a training: the states
  and the targets of the teacher. If the search of the module for the causes ran
  (`sites_from=teacher` in a chain with the causes as its sites), they have the states with
  one cause alone that this search adds (320 in the small model), and else they do not.
  `missed`: the teacher has a conflict and the result has none. `alarms`: the result has a
  conflict and the teacher has none. `wrong`: the examples in which the output of `sound`
  is not its target (`inner.wrong`: the output must be exactly 1 in a state with no
  conflict). `same` says that `wrong` is 0: then `missed` and `alarms` are 0 too, and the
  result is the rule of the teacher in each of these states.
- `fresh`: states of the puzzles of the check (`answers.puzzles_of` with `fresh`), with the
  targets of the answer. With `labels=answers` or `labels=causes`, they are no draws of
  their own: `states_of` makes them with the seeds of the states of the training, for the
  other puzzles (the random states, and the choice of the states of a long search), and
  one of them can be a state of the training. With `labels=teacher`, the states of the
  training are those of the module, with other seeds. `alarms`: states that fit the answer
  in which the result has a conflict (a wrong rule). `ends_missed`: dead ends with no
  conflict. `found` and `teacher_found`: the number of the dead states that are no ends in
  which the result has a conflict, and the number of those in which the teacher has one.
  The two are counted apart: the line does not say in how many states both have a
  conflict.

A training that gives no tables has no checks. The last line of a seed counts the trainings
that are `solved`, and those that are `solved` and `same`.
"""

import dataclasses
import json
import pathlib
import sys
import time

import numpy as np

import answers
from bdh_sudoku.backtracking import inner, shared

# The numbers of a chain that are names of blocks, with a plus between them.
BLOCKS = ("loose", "tight", "wide", "alike", "late", "plain")


def value_of(text):
    """Return the value of an option: True, False, None, a whole number, a number, or the
    text."""
    if text in ("True", "False", "None"):
        return {"True": True, "False": False, "None": None}[text]
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def sound_sums(layout, tables, cand, device=None, part=50_000):
    """Return the sum of `sound` in each state, for tables of whole numbers in the form of the
    model. The sums are exact (float64)."""
    import torch

    from bdh_sudoku.backtracking import trained

    device = trained._device(device)
    used = {
        name: torch.as_tensor(np.asarray(table), dtype=torch.float64, device=device)
        for name, table in tables.items()
    }
    sums = []
    with torch.no_grad():
        for begin in range(0, len(cand), part):
            piece = torch.as_tensor(cand[begin : begin + part], dtype=torch.float64, device=device)
            ones = piece.new_ones((len(piece), 1))
            total = inner._sums(layout, used, {"cand": piece}, ones)["sound"][:, 0]
            sums.append(total.cpu().numpy())
    return np.concatenate(sums) if sums else np.zeros(0)


def judge(layout, tables, given, targets, fresh):
    """Return the checks of a result (see the module text). `given` and `targets` are the
    examples of the teacher, and `fresh` has the states of other puzzles with their kinds
    and with what the teacher says of them."""
    says_sound = sound_sums(layout, tables, np.asarray(given["cand"])) > 0.5
    sound = np.asarray(targets["sound"])[:, 0] > 0
    teacher = {"examples": len(sound), "missed": int((says_sound & ~sound).sum())}
    teacher |= {"alarms": int((~says_sound & sound).sum())}
    teacher["wrong"] = inner.wrong(layout, tables, given, targets)
    teacher["same"] = teacher["wrong"] == 0
    says_sound = sound_sums(layout, tables, fresh["cand"]) > 0.5
    kind, taught = fresh["kind"], fresh["teacher"]
    soft = kind == "soft"
    check = {"alive": int((kind == "alive").sum())}
    check |= {"alarms": int((~says_sound & (kind == "alive")).sum())}
    check |= {"ends": int((kind == "end").sum())}
    check |= {"ends_missed": int((says_sound & (kind == "end")).sum())}
    check |= {"soft": int(soft.sum()), "found": int((~says_sound & soft).sum())}
    check |= {"teacher_found": int((~taught & soft).sum())}
    return teacher, check


def teacher_roles(size, searches, random, few, seed):
    """Return the roles of Sudoku in the states of a training of the module, as
    `inner.states_of` gives them. A kind of states with the number 0 is not there: the
    function of the module needs one search or more."""
    from bdh_sudoku.backtracking import trained

    states = []
    if searches:
        states.append(trained.search_states("sudoku", size, searches, seed))
    if random:
        states.append(trained.random_states("sudoku", size, random, seed + 2))
    if few:
        states.append(inner.sudoku_few(few, size.order, seed + 3))
    return trained.roles_of("sudoku", trained.joined(*states), trained._sizes("sudoku", size))


def states_of(order, puzzles, random, searches, seed, fresh=False, crowd=0.0):
    """Return the states of a seed with the targets of the answer: the states, what the
    answer says of each (`answers.labels`), and what the teacher says (for the checks)."""
    quiz, grids = answers.puzzles_of(order, puzzles, seed, fresh)
    states, owners = answers.random_states(quiz, grids, order, random, seed + 1, crowd)
    if searches:
        more, their = answers.search_states(quiz, grids, order, seed + 2)
        states, owners = np.concatenate([states, more]), np.concatenate([owners, their])
    if not len(states):
        raise SystemExit("A seed has no state: `random` or `searches` must be above 0.")
    facts = answers.labels(states, owners, quiz, grids, order)
    return states, facts, answers.teacher_sound(states, order)


def counts(states, facts, taught):
    """Return the number of states of each kind, and in how many of them the teacher has a
    conflict."""
    kind = answers.kinds(facts)
    return {
        name: {
            "states": int((kind == name).sum()),
            "teacher_conflict": int((~taught & (kind == name)).sum()),
        }
        for name in ("alive", "end", "soft", "none")
    }


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    count, first = int(options.pop("trainings", "6")), int(options.pop("first", "0"))
    show = options.pop("show", "0") == "1"
    labels, sites_from = options.pop("labels", "answers"), options.pop("sites_from", "teacher")
    if labels not in ("answers", "causes", "teacher"):
        raise SystemExit("`labels` is `answers`, `causes` or `teacher`.")
    if sites_from not in ("answers", "teacher"):
        raise SystemExit("`sites_from` is `answers` or `teacher`.")
    soft, crowd = float(options.pop("soft", "0.1")), float(options.pop("crowd", "0"))
    save = options.pop("save", None)
    defaults = (("puzzles", 2000), ("random", 300_000), ("searches", 1), ("ends", 1))
    numbers = {name: int(options.pop(name, default)) for name, default in defaults}
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    training.pop("seed", None)
    training["spare"] = int(options.pop("spare", training["spare"]))
    kinds = ("searches", "random", "few")
    lesson = [int(options.pop(f"teacher_{kind}", training[kind])) for kind in kinds]
    reduced = lesson != [training[kind] for kind in kinds]
    if reduced and labels != "teacher":
        raise SystemExit("The keys with `teacher_` need `labels=teacher`.")
    name, bare = options.pop("chain", "conflict"), options.pop("bare", "0") == "1"
    bare = bare or "chain.sites" in options
    chains = {chain.name: chain for chain in inner.SHARED_CHAINS["sudoku"]}
    if name in chains and not bare:
        chain = chains[name]
    else:
        base = next(one for one in inner.CHAINS["sudoku"] if one.name == name)
        chain = inner.Chain(base.name, base.inner, base.taught, method="shared")
    changes = {
        key[len("chain.") :]: value_of(value)
        for key, value in options.items()
        if key.startswith("chain.")
    }
    for key in BLOCKS:
        if key in changes:
            changes[key] = () if changes[key] == "none" else tuple(changes[key].split("+"))
    chain = dataclasses.replace(chain, **changes)
    if chain.source != "teacher":
        # With another source, `inner.train` would give the examples of the answers to
        # this script as those of the teacher, and its check with the teacher would be none.
        text = "`chain.source` is no key here: the script puts its own examples in the place"
        raise SystemExit(f"{text} of those of the module. `module.py` trains with the source.")
    more = {key: value_of(value) for key, value in options.items() if not key.startswith("chain.")}
    if "narrow" in more:
        raise SystemExit("`narrow` is no option here: `solved` needs the check of the places.")
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    learn = inner.learn
    state = {"seed": 0, "solved": 0, "same": 0, "ran": 0, "mine": None, "fresh": None}
    state |= {"causes": None, "more": 0}
    search = inner._cause_sites

    def sites_of_answers(layout, given, targets, ask, *rest, **named):
        """Return the sites of the causes of the answers, in the place of the search with
        the teacher (`inner._cause_sites`): the teacher gets no question."""
        source = layout.given[0]
        sites = answers.cause_sites(source, state["causes"], layout.width[source])
        return sites, given, targets, {"sites": len(state["causes"]), "asked": 0, "made": 0}

    def sites_of_causes(layout, given, targets, *rest, **named):
        """Run the search for the causes, and keep the number of the examples that it adds
        at the end of the examples of the teacher."""
        find = sites_of_answers if sites_from == "answers" else search
        result = find(layout, given, targets, *rest, **named)
        state["more"] = len(result[1][layout.given[0]]) - len(given[layout.given[0]])
        return result

    def fewer(layout, given, targets):
        """Return the examples of the teacher with the numbers of the keys `teacher_`, and
        the examples that the search for the causes added to those of the module."""
        if state["mine"] is None:
            state["mine"] = inner.examples(layout, teacher_roles(size, *lesson, state["seed"]))
        begin = len(given[layout.given[0]]) - state["more"]
        return tuple(
            {name: np.concatenate([own[name], np.asarray(table[name])[begin:]]) for name in own}
            for own, table in zip(state["mine"], (given, targets))
        )

    def progress(fact):
        if show:
            print(f"      {fact}", flush=True)

    def one(layout, given, targets, *, seed, **named):
        """Run one training, print its result, and return no tables: `inner.train` then
        goes on with the next training."""
        number = (seed - state["seed"]) // 1000
        if number < first:
            return None, {"rounds": [], "in_use": {}, "stopped": "not run"}
        start = time.monotonic()
        if labels != "teacher":
            mine = state["mine"]
        else:
            mine = fewer(layout, given, targets) if reduced else (given, targets)
        tables, facts = learn(layout, *mine, seed=seed, **(named | more))
        wrong = (facts.get("rounds") or [None])[-1]
        solved = tables is not None and wrong == 0
        line = {"seed": state["seed"], "training": number, "solved": solved}
        line |= {"fits": tables is not None, "wrong": wrong, "stopped": facts.get("stopped")}
        line |= {"in_use": facts.get("in_use")}
        if tables is not None:
            line["teacher"], line["fresh"] = judge(
                layout.narrow(), tables, given, targets, state["fresh"]
            )
            state["same"] += solved and line["teacher"]["same"]
            if save and solved:
                folder = pathlib.Path(save)
                folder.mkdir(parents=True, exist_ok=True)
                split = layout.narrow().split(tables)
                file = folder / f"seed{state['seed']}_training{number}.npz"
                np.savez(file, **{key: np.asarray(table) for key, table in split.items()})
        state["solved"] += solved
        state["ran"] += 1
        line["seconds"] = round(time.monotonic() - start, 1)
        print(json.dumps(line), flush=True)
        return None, facts

    inner.learn = one
    inner._cause_sites = sites_of_causes
    text = f"{'full' if full else 'small'} size, labels={labels}, sites_from={sites_from}"
    text = f"{text}, soft={soft}, crowd={crowd}, {numbers}"
    text = f"{text}, {chain}, {training}, {more}"
    print(f"{text}, teacher examples {dict(zip(kinds, lesson))}" if reduced else text, flush=True)
    for seed in seeds:
        state.update(seed=seed, solved=0, same=0, ran=0, mine=None, more=0)
        order = size.order
        if labels != "teacher" or sites_from == "answers":
            states, facts, taught = states_of(
                order, numbers["puzzles"], numbers["random"], numbers["searches"],
                100 * seed + 7, False, crowd,
            )
            print(f"seed {seed}: examples {json.dumps(counts(states, facts, taught))}", flush=True)
            # Without `ends`, a dead end is a soft example as each other dead state.
            used = facts if numbers["ends"] else facts | {"end": np.zeros_like(facts["end"])}
            if labels == "answers":
                state["mine"] = answers.examples(states, used, soft)
        if labels == "causes" or sites_from == "answers":
            _, grids = answers.puzzles_of(order, numbers["puzzles"], 100 * seed + 7)
            found, told = answers.causes(grids, order)
            _, other = answers.puzzles_of(
                order, max(1, numbers["puzzles"] // 5), 100 * seed + 7, True
            )
            told |= {"fresh_answers": len(other)}
            told |= {"fresh_misfits": answers.misfits(other, found, order)}
            told |= {"known": found == answers.known_causes(order)}
            off = answers.cause_off(states, found)
            kind = answers.kinds(facts)
            told |= {"cause_off": int(off.sum()), "teacher_conflict": int((~taught).sum())}
            told |= {"differ": int((off == taught).sum())}
            told |= {"alive_off": int((off & (kind == "alive")).sum())}
            told |= {"ends_on": int((~off & (kind == "end")).sum())}
            print(f"seed {seed}: causes {json.dumps(told)}", flush=True)
            state["causes"] = found
            if labels == "causes":
                state["mine"] = answers.cause_examples(states, found, order)
        states, facts, taught = states_of(
            order, max(1, numbers["puzzles"] // 5), numbers["random"] // 5, 1,
            100 * seed + 7, True, crowd,
        )
        print(f"seed {seed}: fresh {json.dumps(counts(states, facts, taught))}", flush=True)
        kind = answers.kinds(facts)
        keep = kind != "none"
        state["fresh"] = {
            "cand": states[keep].reshape(int(keep.sum()), -1).astype(np.float32),
            "kind": kind[keep],
            "teacher": taught[keep],
        }
        _, (fact,) = inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": (chain,)},
            seed=seed,
            tries=first + count,
            progress=progress,
            **training,
        )
        if state["ran"]:
            text = f"{state['solved']} of {state['ran']} trainings solved the chain"
            text = f"{text}, {state['same']} gave the rule of the teacher"
        else:
            text = f"no training ran: {fact.get('failed')}"
        print(f"seed {seed}: {text}", flush=True)


if __name__ == "__main__":
    main()
