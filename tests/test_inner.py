"""Tests of the rule neurons that learn with no role of their own: the inner neurons.

The tests use a small model: a Sudoku of 16 cells, a maze of 3 rows and 4 columns, and formulas
with 5 variables. Most tests need no training: they put the hand-written weights into the
tables of a training, with the inner neurons in other places, and check what the code makes of
them. Some tests train chains of SAT and the chain `conflict` of Sudoku on the CPU.
"""

import ast
import collections
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import re
import sys
import types
import weakref

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions
from test_choice import small_puzzles
from test_relayed import made_up_rule, plain_events

from bdh_sudoku.backtracking import answers, circuit, costed, graph, inner, maze
from bdh_sudoku.backtracking import maze_answers, relayed, sat, sat_answers, shared, trained
from bdh_sudoku.backtracking import trained_report
from bdh_sudoku.backtracking import inner_report as report
from bdh_sudoku.backtracking.fast import FastKernel
from bdh_sudoku.backtracking.search import search
from bdh_sudoku.paths import REPO_DIR

# A limit of rounds for the runs of the tests: an endless run fails a test and does not block it.
LIMIT = 5_000_000

# The sizes of the small model.
SIZE = shared.Sizes(2, 3, 4, 5, 8)


def build(size):
    return shared.build(size.rows, size.columns, size.variables, size.clauses, order=size.order)


@pytest.fixture(scope="module")
def written():
    """The small model with the hand-written weights."""
    return build(SIZE)


@pytest.fixture(scope="module")
def roles():
    """The roles of each task in some states of the small model."""
    return {task: inner.states_of(task, SIZE, 60, 3000, 1000, seed=3) for task in trained.TASKS}


def chain_of(task, name):
    return next(chain for chain in inner.CHAINS[task] if chain.name == name)


def block_of(task, name):
    return next(block for block in trained.BLOCKS[task] if block.name == name)


def by_hand(model, task, chain):
    """Return the hand-written tables of the blocks of a chain."""
    layout = inner.Layout(task, chain, inner.sizes_of(model, task))
    return {block.name: trained.hand(model, task, block) for block in layout.blocks}


def spread(layout, hand, seed, twice=0, idle=0):
    """Return hand-written tables in the form of a training with spare neurons, as tensors, and
    the lines of the idle neurons of each inner block.

    Each inner neuron goes to a random place of its pool and gets a random unit: its input
    weights are multiplied by a factor, and its output weights are divided by it. `twice`
    neurons of each pool are there two times, each with a half of the output weights. `idle`
    more neurons of each pool have random input weights and no output weight.
    """
    rng = np.random.default_rng(seed)
    narrow = layout.narrow()
    # The table of a block is `rows @ hand @ columns`: the place of each hand-written line
    # and of each hand-written column in the tables of the training.
    rows, columns, resting = {}, {}, {}
    for block in layout.blocks:
        rows[block.name] = np.zeros((layout.shape(block)[0], narrow.shape(block)[0]))
        columns[block.name] = np.zeros((narrow.shape(block)[1], layout.shape(block)[1]))
        if block.name not in layout.inner:
            rows[block.name] = np.eye(layout.shape(block)[0])
        for name, (first, last) in narrow.columns(block).items():
            if name not in layout.made:
                place = layout.columns(block)[name][0] + np.arange(last - first)
                columns[block.name][np.arange(first, last), place] = 1
        if block.bias:
            columns[block.name][-1, -1] = 1
    for block in layout.blocks:
        if block.name not in layout.inner:
            continue
        resting[block.name] = []
        for pool in layout.pools[block.name]:
            here, there = narrow.lines_of(block, pool), layout.lines_of(block, pool)
            places = rng.permutation(len(there))
            copies = [[int(places[number])] for number in range(len(here))]
            for more, number in enumerate(rng.choice(len(here), size=twice, replace=False)):
                copies[number].append(int(places[len(here) + more]))
            factor = rng.uniform(0.4, 3.0, size=len(here))
            for number, spots in enumerate(copies):
                for spot in spots:
                    rows[block.name][there[spot], here[number]] = factor[number]
                    for reader in layout.blocks:
                        if narrow.columns_of(reader, pool) is not None:
                            old = narrow.columns_of(reader, pool)[number]
                            new = layout.columns_of(reader, pool)[spot]
                            columns[reader.name][old, new] = 1 / factor[number] / len(spots)
            first = len(here) + twice
            resting[block.name] += there[places[first : first + idle]].tolist()
    wide = {name: rows[name] @ hand[name] @ columns[name] for name in hand}
    for block in layout.blocks:
        for line in resting.get(block.name, ()):
            wide[block.name][line] = rng.normal(size=wide[block.name].shape[1])
    wide = {name: torch.tensor(table, dtype=torch.float32) for name, table in wide.items()}
    return wide, resting


def edges(model):
    """Return the edges of gx of a model as a set of (target, source, weight)."""
    return set(zip(model.gx_target.tolist(), model.gx_source.tolist(), model.gx_weight.tolist()))


def lines(table):
    return sorted(map(tuple, np.asarray(table).tolist()))


def test_the_chains_have_each_block_that_only_learned_neurons_read(written):
    for task in trained.TASKS:
        learned = np.zeros(written.count, dtype=bool)
        for block in trained.BLOCKS[task]:
            learned[trained.neurons(written, task, block)[0]] = True
        free = set()
        for block in trained.BLOCKS[task]:
            mine = np.zeros(written.count, dtype=bool)
            mine[trained.neurons(written, task, block)[0]] = True
            read = mine[written.gx_source] & ~learned[written.gx_target]
            read = read.any() or mine[written.gy_value].any()
            read = read or mine[written.gs_key].any() or mine[written.gs_value].any()
            if not read:
                free.add(block.name)
        inside = {name for chain in inner.CHAINS[task] for name in chain.inner}
        # Each `force` neuron of SAT has a gate of its own, and it keeps its target.
        assert inside == free - {"force"}, task
        for chain in inner.CHAINS[task]:
            assert inner.obstacles(written, task, chain) == []
            assert not set(chain.inner) & set(chain.taught)
        names = [name for chain in inner.CHAINS[task] for name in (*chain.inner, *chain.taught)]
        assert len(names) == len(set(names))


def test_a_block_that_a_hand_written_part_reads_cannot_be_inner(written):
    # The answer neurons read `naked`.
    chain = inner.Chain("bad", ("naked",), ("writes",))
    assert inner.obstacles(written, "sudoku", chain) == [
        "A neuron outside the chain reads the block naked."
    ]
    with pytest.raises(ValueError, match="The chain bad of sudoku cannot be inner"):
        inner.train(SIZE, written, ("sudoku",), {"sudoku": (chain,)}, searches=1, random=0, few=0)
    # `sound` tells the search of a conflict, and `branch` gives the guess through a gate.
    chain = inner.Chain("bad", ("sound",), ())
    assert "A neuron outside the chain reads the block sound." in inner.obstacles(
        written, "sudoku", chain
    )
    # `hidden` with no reader in the chain: the `writes` neurons are outside.
    chain = inner.Chain("bad", ("hidden",), ())
    assert inner.obstacles(written, "sudoku", chain)[0].startswith("A neuron outside the chain")
    # Each `force` neuron of SAT has a gate of its own: these neurons cannot swap places.
    chain = inner.Chain("bad", ("free", "force"), ("pick", "writes"))
    assert inner.obstacles(written, "sat", chain) == [
        "The neurons of force do not have the gate of a plain neuron of the task."
    ]
    # An edge from an inner neuron to a neuron of the chain that does not read its group: the
    # training does not learn it, and a neuron in another place would keep it.
    chain = chain_of("maze", "moves")
    option, can_move = written.groups["maze.option"].ravel(), written.groups["maze.can_move"]
    more = dataclasses.replace(
        written,
        gx_target=np.append(written.gx_target, can_move.ravel()[0]),
        gx_source=np.append(written.gx_source, option[0]),
        gx_weight=np.append(written.gx_weight, 1),
    )
    assert inner.obstacles(more, "maze", chain) == [
        "A neuron of the chain reads the group option with an edge that the training does not"
        " learn."
    ]
    # An input from the text.
    encoder = written.encoder.copy()
    encoder[0, option[0]] = 1
    assert inner.obstacles(dataclasses.replace(written, encoder=encoder), "maze", chain) == [
        "The block option has an input from the text."
    ]
    # Each neuron of the pool with the same gate, which is not the gate of a plain neuron: the
    # output of such a neuron is not its input in each round.
    weight = written.gy_weight.copy()
    weight[np.isin(written.gy_target, option)] = 2
    assert inner.obstacles(dataclasses.replace(written, gy_weight=weight), "maze", chain) == [
        "The neurons of option do not have the gate of a plain neuron of the task."
    ]
    # A gate reads an `option` neuron, and nothing else is new. Then a synapse has it as its
    # key, and then as its value: the hand-written memory would read an inner neuron.
    other = written.groups["sat.free"].ravel()[0]
    gate = dataclasses.replace(
        written,
        gy_target=np.append(written.gy_target, other),
        gy_value=np.append(written.gy_value, option[0]),
        gy_weight=np.append(written.gy_weight, 1),
    )
    key = dataclasses.replace(
        written,
        gs_key=np.append(written.gs_key, option[0]),
        gs_value=np.append(written.gs_value, other),
    )
    value = dataclasses.replace(
        written,
        gs_key=np.append(written.gs_key, other),
        gs_value=np.append(written.gs_value, option[0]),
    )
    for model in (gate, key, value):
        assert inner.obstacles(model, "maze", chain) == [
            "A gate or a synapse reads the block option."
        ]
    # A block cannot read an inner block of a later round.
    with pytest.raises(ValueError, match="The block kinds reads two_up before its round."):
        sizes = inner.sizes_of(written, "sudoku")
        inner.Layout("sudoku", inner.Chain("bad", ("kinds", "counters"), ()), sizes)


def test_the_layout_of_a_chain(written):
    sizes = inner.sizes_of(written, "sudoku")
    assert sizes["cand"] == 64 and sizes["hidden_row"] == 64 and sizes["sound"] == 1
    layout = inner.Layout("sudoku", chain_of("sudoku", "writes"), sizes, spare=3)
    hidden, writes = layout.blocks
    assert (hidden.name, writes.name) == ("hidden", "writes")
    assert layout.given == ("cand", "naked", "recall", "decide")
    assert layout.made == {"hidden_row", "hidden_column", "hidden_box"}
    # One pool: the `writes` neurons read each of the three groups.
    assert layout.pools == {"hidden": [("hidden_row", "hidden_column", "hidden_box")]}
    assert layout.places(layout.pools["hidden"][0]) == 192
    assert layout.shape(hidden) == (576, 64) and layout.shape(writes) == (128, 64 + 576 + 128)
    assert layout.rows(hidden)["hidden_column"] == (192, 384)
    assert layout.columns(writes)["hidden_row"] == (64, 256)
    assert layout.columns(writes)["recall"] == (640, 704)
    pool = layout.pools["hidden"][0]
    assert (layout.lines_of(hidden, pool) == np.arange(576)).all()
    assert (layout.columns_of(writes, pool) == np.arange(64, 640)).all()
    assert layout.columns_of(hidden, pool) is None
    narrow = layout.narrow()
    assert narrow.shape(hidden) == (192, 64) and narrow.shape(writes) == (128, 384)
    assert narrow.shape(writes) == trained.hand(written, "sudoku", writes).shape

    # Two pools: `pick_pair` reads `pair`, and `pick_open` reads `pair` and `open`.
    layout = inner.Layout("sudoku", chain_of("sudoku", "guess"), sizes, spare=2)
    assert layout.pools["counters"] == [("two_up", "three_up")]
    assert layout.pools["kinds"] == [("pair",), ("open",)]
    assert layout.given == ("cand",)
    kinds = layout.blocks[1]
    assert layout.shape(kinds) == (64, 64) and layout.shape(layout.blocks[0]) == (64, 65)
    # The threshold is the last column of a block with `bias`.
    layout = inner.Layout("maze", chain_of("maze", "moves"), inner.sizes_of(written, "maze"), 2)
    assert layout.shape(layout.blocks[0]) == (96, 12 + 12 + 1)
    assert layout.shape(layout.blocks[1]) == (96, 96)
    assert [block.name for block in layout.blocks] == ["option", "move", "can_move", "enters"]


def test_inner_blocks_with_the_same_wires_learn_as_one(written):
    """`empty_cell` and `no_place` read the candidates, and `sound` reads both: a neuron that
    learns can have a place in each of them."""
    sizes, chain = inner.sizes_of(written, "sudoku"), chain_of("sudoku", "conflict")
    layout = inner.Layout("sudoku", chain, sizes, spare=2)
    both, sound = layout.blocks
    assert (both.name, sound.name) == ("empty_cell+no_place", "sound")
    assert both.targets == ("empty_cell", "no_place") and both.sources == ("cand",)
    assert layout.inner == {"empty_cell+no_place"}
    assert [block.name for block in layout.parts[both.name]] == ["empty_cell", "no_place"]
    assert layout.pools == {both.name: [("empty_cell", "no_place")]}
    assert layout.places(("empty_cell", "no_place")) == 16 + 48
    assert layout.shape(both) == (2 * 64, 64 + 1) and layout.shape(sound) == (1, 2 * 64 + 1)

    # The tables of the layout and the tables of the blocks of the model.
    narrow = layout.narrow()
    hand = by_hand(written, "sudoku", chain)
    parts = narrow.split(hand)
    assert set(parts) == {"empty_cell", "no_place", "sound"}
    for name in parts:
        assert (parts[name] == trained.hand(written, "sudoku", block_of("sudoku", name))).all()
    assert parts["empty_cell"].shape == (16, 65) and parts["no_place"].shape == (48, 65)
    again = narrow.join(parts)
    assert set(again) == set(hand) and all((again[name] == hand[name]).all() for name in hand)

    # Blocks with other sources, or with other readers, stay apart.
    for task in trained.TASKS:
        for other in inner.CHAINS[task]:
            layout = inner.Layout(task, other, inner.sizes_of(written, task))
            joined = (task, other.name) == ("sudoku", "conflict")
            assert bool(layout.parts) == joined
            assert len(layout.inner) == len(other.inner) - joined


def test_the_examples_of_a_chain_have_no_role_of_an_inner_neuron(written, roles):
    for task in trained.TASKS:
        for chain in inner.CHAINS[task]:
            layout = inner.Layout(task, chain, inner.sizes_of(written, task))
            given, targets = inner.examples(layout, roles[task])
            assert set(given) == set(layout.given) and not set(given) & layout.made
            assert set(targets) == set(chain.taught)
            for block in layout.blocks:
                if block.name in layout.inner:
                    continue
                rows, _ = layout.shape(block)
                count = len(next(iter(given.values())))
                assert count > 1000 and targets[block.name].shape == (count, rows)
    layout = inner.Layout("sudoku", chain_of("sudoku", "writes"), inner.sizes_of(written, "sudoku"))
    given, targets = inner.examples(layout, roles["sudoku"])
    causes = roles["sudoku"]["causes"]
    assert (targets["writes"] == np.concatenate([causes, causes], axis=1)).all()
    assert (given["cand"] == roles["sudoku"]["cand"]).all()


def test_the_states_with_few_candidates():
    states = inner.sudoku_few(4000, 2, seed=1)
    assert set(states) == {"alive", "recall", "decide"}
    assert all(value.shape == (4000, 16, 4) for value in states.values())
    share = states["alive"].mean(axis=(1, 2))
    # Each size of the share comes up: few candidates in most states, and no share above 30%
    # but for the chance of a small grid.
    assert (share == 0).mean() < 0.35 and 0.05 < (share < 0.05).mean() < 0.75
    assert share.max() < 0.6 and 0.2 < share.max() and share.mean() < 0.15
    assert 0.2 < states["decide"].any(axis=(1, 2)).mean() < 0.4
    assert (states["decide"].sum(axis=(1, 2)) <= 1).all()
    assert 0.05 < states["recall"].any(axis=(1, 2)).mean() < 0.15
    assert (states["recall"].sum(axis=2) <= 1).all()
    again = inner.sudoku_few(4000, 2, seed=1)
    assert all((states[name] == again[name]).all() for name in states)
    other = inner.sudoku_few(4000, 2, seed=2)
    assert (states["alive"] != other["alive"]).any()
    # A hidden single comes up more often than in the random states of the other training.
    few = trained.roles_of("sudoku", inner.sudoku_few(3000, 3, seed=1), {"order": 3})
    usual = trained.roles_of("sudoku", trained.sudoku_random(3000, 3, seed=1), {"order": 3})
    assert few["cand"].mean() < 0.5 * usual["cand"].mean()
    hidden = [roles["hidden_row"].sum() / roles["cand"].sum() for roles in (few, usual)]
    assert hidden[0] > 3 * hidden[1]
    assert few["causes"].mean() < usual["causes"].mean()
    # The states of a training: the searches, the random states and, for Sudoku, these states.
    count = len(inner.states_of("sudoku", SIZE, 5, 100, 0, seed=1)["cand"])
    assert len(inner.states_of("sudoku", SIZE, 5, 100, 70, seed=1)["cand"]) == count + 70
    count = len(inner.states_of("maze", SIZE, 5, 100, 0, seed=1)["here"])
    assert len(inner.states_of("maze", SIZE, 5, 100, 70, seed=1)["here"]) == count
    assert len(inner.states_of("maze", SIZE, 5, 0, 0, seed=1)["here"]) == count - 100
    count = len(inner.states_of("sat", SIZE, 5, 100, 0, seed=1)["alive"])
    assert len(inner.states_of("sat", SIZE, 5, 100, 70, seed=1)["alive"]) == count + 70


def test_the_states_of_sat_with_few_causes():
    states = inner.sat_few(6000, 50, 240, seed=1)
    usual = trained.sat_random(6000, 50, 240, seed=1)
    assert set(states) == set(usual)
    assert all(states[name].shape == usual[name].shape for name in states)
    assert all((states[name] == usual[name]).all() for name in ("force", "decide", "undecide"))
    assert set(np.unique(states["tight"]).tolist()) == {0, 1, 2}
    roles = trained.roles_of("sat", states, {})
    free, empty = roles["free"].sum(axis=1), (roles["empty"] > 0).sum(axis=1)
    # A variable with a value has a false literal. Few variables have no value, and few
    # clauses have no alive literal: one of them, or two, in many states.
    pairs = states["alive"].reshape(6000, 50, 2)
    assert (pairs.all(axis=2) == (roles["free"] > 0)).all() and pairs.any(axis=2).mean() > 0.5
    for count in (free, empty):
        assert all(0.04 < (count == number).mean() < 0.2 for number in (0, 1, 2, 3))
    assert free.max() <= 0.6 * 50 and empty.max() <= 0.5 * 240
    again = inner.sat_few(6000, 50, 240, seed=1)
    assert all((states[name] == again[name]).all() for name in states)
    assert (inner.sat_few(6000, 50, 240, seed=2)["alive"] != states["alive"]).any()
    # With 3 variables or clauses or fewer, one of them is more than the largest share.
    for variables, clauses in ((1, 1), (2, 3), (3, 2)):
        states = inner.sat_few(500, variables, clauses, seed=1)
        assert states["alive"].shape == (500, 2 * variables)
        assert states["tight"].shape == (500, clauses)
        assert 0.1 < states["alive"].reshape(500, variables, 2).all(axis=2).mean() < 0.5
        assert 0.1 < (states["tight"] == 2).mean() < 0.5


def needed(narrow, hand, block, pool):
    """Return which hand-written neurons of a pool are in use: with an input weight, and with
    an output weight."""
    here = narrow.lines_of(block, pool)
    read = np.zeros(len(here), dtype=bool)
    for reader in narrow.blocks:
        columns = narrow.columns_of(reader, pool)
        if columns is not None:
            read |= np.abs(hand[reader.name][:, columns]).sum(axis=0) > 0
    return read & (np.abs(hand[block.name][here]).sum(axis=1) > 0)


@pytest.mark.parametrize(
    ("task", "name"),
    [(task, chain.name) for task in trained.TASKS for chain in inner.CHAINS[task]],
)
def test_the_hand_written_weights_come_back_from_the_tables_of_a_training(
    written, roles, task, name
):
    chain = chain_of(task, name)
    layout = inner.Layout(task, chain, inner.sizes_of(written, task), spare=3)
    narrow = layout.narrow()
    hand = by_hand(written, task, chain)
    given, targets = inner.examples(narrow, roles[task])
    # The hand-written weights give each example exactly.
    assert inner.wrong(narrow, hand, given, targets, "cpu") == 0

    # With fractions, with other units and with neurons that share a weight, the tables of a
    # training are still right.
    tables, idle = spread(layout, hand, seed=7, twice=2, idle=3)
    assert inner.wrong(layout, tables, given, targets, "cpu") == 0
    inner._units(layout, tables)
    for block in layout.blocks:
        if block.name in layout.inner:
            largest = tables[block.name].abs().amax(dim=1)
            assert ((largest - largest.round()).abs() < 1e-4).all()
            assert largest.max() < inner.MOST + 1e-4
    assert inner.wrong(layout, tables, given, targets, "cpu") == 0

    # The largest input weight of a neuron is 1 unit in most chains. A hand-written neuron of
    # the chain `guess` has a threshold of 2 units or a weight of 4 units: `_unit` finds
    # these units too.
    most = max(np.abs(hand[name]).max() for name in layout.inner)
    assert most == (4 if name == "guess" else 1)
    # An idle neuron has no weight now, and a neuron that never fires has no output weight.
    # Each other neuron is near whole numbers.
    flawed = inner._flawed(layout, tables)
    for block in layout.blocks:
        if block.name in layout.inner:
            assert not tables[block.name][idle[block.name]].any()
            silent = tables[block.name].amax(dim=1) <= 0
            assert not inner._use(layout, tables, block)[silent].any()
    assert not any(marked.any().item() for marked in flawed.values())
    pools = sum(len(pools) for pools in layout.pools.values())
    assert inner._settle(layout, tables) >= 2 * pools
    wide = {name: table.numpy().astype(np.int64) for name, table in tables.items()}
    assert all((table.numpy() == wide[name]).all() for name, table in tables.items())
    assert inner.wrong(layout, wide, given, targets, "cpu") == 0
    result, in_use = inner._narrow(layout, wide)
    assert inner.wrong(narrow, result, given, targets, "cpu") == 0
    for block in layout.blocks:
        assert result[block.name].shape == hand[block.name].shape
        assert result[block.name].dtype == np.int64
        if block.name not in layout.inner:
            continue
        # Each pool has its hand-written neurons in use, each in another place. An idle neuron
        # and a neuron with no weight are not in use.
        for pool in layout.pools[block.name]:
            here = narrow.lines_of(block, pool)
            used = needed(narrow, hand, block, pool)
            assert in_use["+".join(pool)] <= len(set(lines(hand[block.name][here][used])))
            if not set(block.sources) & layout.made:
                got = {line for line in lines(result[block.name][here]) if any(line)}
                assert got == set(lines(hand[block.name][here][used]))
                assert in_use["+".join(pool)] == len(got)
                assert (result[block.name][here] != hand[block.name][here]).any()
    if task == "maze":
        # The grid has 34 moves from a cell to a cell. A hand-written `move` neuron for a move
        # into the wall around the grid never fires: it is not in use.
        assert in_use == {"option": 34, "move": 34}
        assert len(lines(hand["move"])) == 48 and all(map(any, lines(hand["move"])))


def test_the_weights_of_a_training_become_whole_numbers(written, roles):
    chain = chain_of("sat", "conflict")
    layout = inner.Layout("sat", chain, inner.sizes_of(written, "sat"), spare=2)
    narrow = layout.narrow()
    hand = by_hand(written, "sat", chain)
    given, targets = inner.examples(narrow, roles["sat"])
    empty, sound = layout.blocks
    assert (hand["empty"][:, :8] == np.eye(8)).all() and (hand["empty"][:, 8] == -1).all()
    assert (hand["sound"] == [[-1] * 8 + [1]]).all()

    def tables(more=()):
        result = {"empty": torch.zeros(16, 9), "sound": torch.zeros(1, 17)}
        result["empty"][:8] = torch.tensor(hand["empty"], dtype=torch.float32)
        result["sound"][0, :8] = -1
        result["sound"][0, 16] = 1
        for line, weights, output in more:
            result["empty"][line] = torch.tensor(weights, dtype=torch.float32)
            result["sound"][0, line] = output
        return result

    # A neuron with a threshold weight and no other input weight has the same output in each
    # state. Its output weight goes to the threshold of its reader, and it is not in use.
    same = tables([(9, [0] * 8 + [2], 0.5)])
    same["sound"][0, 16] = 0
    assert inner.wrong(layout, same, given, targets, "cpu") == 0
    inner._settle(layout, same)
    assert same["sound"][0, 16] == 1 and same["sound"][0, 9] == 0
    result, in_use = inner._narrow(layout, {n: t.numpy() for n, t in same.items()})
    assert in_use == {"empty": 8}
    assert lines(result["empty"]) == lines(hand["empty"])
    assert (result["sound"] == hand["sound"]).all()

    # Two neurons with the same input weights share an output weight: they become one neuron.
    halves = tables([(12, hand["empty"][3], -0.5)])
    halves["sound"][0, 3] = -0.5
    # The seven other neurons with no weight count as one neuron too.
    assert inner._settle(layout, halves) == 7
    assert sorted(halves["sound"][0].tolist()) == [-1.0] * 8 + [0.0] * 8 + [1.0]
    assert inner._narrow(layout, {n: t.numpy() for n, t in halves.items()})[1] == {"empty": 8}
    # With no step before it, the rounding makes each half 0, and a conflict is lost.
    halves = tables([(12, hand["empty"][3], -0.5)])
    halves["sound"][0, 3] = -0.5
    alone = {name: table.round() for name, table in halves.items()}
    assert inner.wrong(layout, alone, given, targets, "cpu") > 0
    # Before the pull to whole numbers, neurons near the same whole numbers become one.
    near = tables([(12, hand["empty"][3] * 0.93, -0.5)])
    near["sound"][0, 3] = -0.5
    inner._join_near(layout, near, empty)
    assert near["sound"][0, 3] == -1 and near["sound"][0, 12] == 0
    assert not near["empty"][12].any() and near["empty"][3].tolist() == hand["empty"][3].tolist()
    # A neuron that is not near whole numbers stays alone.
    far = tables([(12, hand["empty"][3] * 0.6, -0.5)])
    far["sound"][0, 3] = -0.5
    inner._join_near(layout, far, empty)
    assert far["sound"][0, 3] == -0.5 and far["sound"][0, 12] == -0.5

    # A weight far from a whole number marks its neuron: an input weight or an output weight.
    first, second = [0.5, 0, 0, 0, 0, 0, 0, 0, -1], [1, 0, 0, 0, 0, 0, 0, 0, -1]
    marked = tables([(10, first, 0), (11, second, 0.4)])
    flawed = inner._flawed(layout, marked)
    assert flawed["empty"].tolist() == [False] * 10 + [True, True] + [False] * 4
    # New random weights for the marked neurons and for the neurons with no output weight.
    generator = torch.Generator().manual_seed(0)
    before = {name: table.clone() for name, table in marked.items()}
    assert inner._revive(layout, marked, 2.5, generator, flawed) == 8
    assert (marked["empty"][:8] == before["empty"][:8]).all()
    assert (marked["empty"][8:] != before["empty"][8:]).all()
    assert (marked["sound"][0, :8] == -1).all() and marked["sound"][0, 16] == 1
    assert (marked["sound"][0, 8:16].abs() < 0.2).all() and marked["sound"][0, 8:16].all()

    # More neurons in use than places: no tables.
    many = tables([(8 + number, np.roll(hand["empty"][0], number), -1) for number in range(3)])
    many["sound"][0, 0] = 0
    result, in_use = inner._narrow(layout, {n: t.numpy() for n, t in many.items()})
    assert result is None and in_use == {"empty": 10}
    # A neuron with no input weight above 0 cannot fire: it is not in use and takes no place.
    silent = tables([(8 + number, [-1] * 8 + [0], -1) for number in range(3)])
    result, in_use = inner._narrow(layout, {n: t.numpy() for n, t in silent.items()})
    assert in_use == {"empty": 8}
    assert lines(result["empty"]) == lines(hand["empty"])
    assert (result["sound"] == hand["sound"]).all()
    # Numbers that are too large for an exact check. The bound goes through the chain: a sum
    # of `sound` can be as large as its weight times a sum of `empty`.
    large = tables()
    large["sound"][0, 0] = -(2**30)
    assert inner.wrong(layout, large, given, targets, "cpu") == 0
    large["empty"][0, 0] = 2**30
    with pytest.raises(ValueError, match="too large for an exact check"):
        inner.wrong(layout, large, given, targets, "cpu")
    # A weight that is no number: each example is a mistake, and the exact check refuses.
    broken = tables()
    broken["sound"][0, 0] = float("nan")
    tensors = [{n: torch.as_tensor(v) for n, v in part.items()} for part in (given, targets)]
    assert inner._mistakes(layout, broken, *tensors, 0.5, torch.float32, 1000).all()
    assert not inner._mistakes(layout, tables(), *tensors, 0.5, torch.float32, 1000).any()
    with pytest.raises(ValueError, match="A weight of the tables is no number"):
        inner.wrong(layout, broken, given, targets, "cpu")


def test_the_unit_of_a_neuron():
    """The largest weight of a neuron is 1, 2, 3 or 4 units: the smallest of them with which
    each weight is near a whole number of units."""
    table = torch.tensor(
        [
            [0.6, 0.6, 0.6, -1.2],  # relu(a + b + c - 2) times 0.6.
            [0.5, 0.0, -2.0, 0.01],  # 1 and -4, times 0.5.
            [0.9, 0.31, -0.5, 0.0],  # No whole numbers up to 4: the largest weight is the unit.
            [0.3, 0.3, -0.3, 0.0],
            [0.0, 0.7, -2.1, 1.4],  # 1, -3 and 2, times 0.7.
        ]
    )
    assert torch.allclose(inner._unit(table), torch.tensor([0.6, 0.5, 0.9, 0.3, 0.7]))

    # `_scale` gives each neuron its unit: no sum of a reader changes.
    chain = chain_of("sat", "conflict")
    layout = inner.Layout("sat", chain, {"tight": 3, "empty": 5, "sound": 1})
    tables = {"empty": table.clone(), "sound": torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 0.5]])}
    inner._scale(layout, tables, layout.blocks[0])
    assert torch.allclose(tables["empty"][0], torch.tensor([1.0, 1.0, 1.0, -2.0]))
    assert torch.allclose(tables["empty"][1], torch.tensor([1.0, 0.0, -4.0, 0.02]))
    assert torch.allclose(tables["empty"][4], torch.tensor([0.0, 1.0, -3.0, 2.0]))
    assert torch.allclose(tables["sound"], torch.tensor([[0.6, 1.0, 2.7, 1.2, 3.5, 0.5]]))


def test_resting_neurons_change_the_sums(written, roles):
    chain = chain_of("sat", "conflict")
    layout = inner.Layout("sat", chain, inner.sizes_of(written, "sat"))
    hand = by_hand(written, "sat", chain)
    hand = {name: torch.tensor(table, dtype=torch.float32) for name, table in hand.items()}
    given, targets = inner.examples(layout, roles["sat"])
    given = {name: torch.as_tensor(value) for name, value in given.items()}
    targets = {name: torch.as_tensor(value) for name, value in targets.items()}
    values, goals, ones = inner._batch(given, targets, slice(0, 2000), torch.float32)
    sums = inner._sums(layout, hand, values, ones)
    assert set(sums) == {"sound"} and sums["sound"].shape == (2000, 1)
    assert (inner._errors(layout, sums, goals) == 0).all()
    # A sum above 0 is an error for a target of 0, and a sum below 0 is none.
    lower = {"sound": sums["sound"] - 1}
    errors = inner._errors(layout, lower, goals)
    assert ((errors == -1) == (goals["sound"] > 0)).all() and (errors <= 0).all()
    generator = torch.Generator().manual_seed(0)
    rested = inner._sums(layout, hand, values, ones, 0.5, generator)["sound"]
    # A resting `empty` neuron does not tell of its clause: the sum is larger in some states.
    assert (rested >= sums["sound"]).all() and (rested > sums["sound"]).any()
    conflict = goals["sound"] == 0
    assert (rested[~conflict] == sums["sound"][~conflict]).all()
    assert (inner._sums(layout, hand, values, ones, 1.0, generator)["sound"] == 1).all()


@pytest.fixture(scope="module")
def lesson(written):
    """The chains of SAT of the small model, trained on the CPU."""
    return inner.train(
        SIZE,
        written,
        ("sat",),
        searches=300,
        random=20_000,
        few=0,
        steps=3000,
        calm=500,
        harden=1500,
        mend=1500,
        batch=1024,
        device="cpu",
    )


def test_the_training_solves_the_chains_of_sat(lesson, written):
    learned, facts = lesson
    assert [fact["task"] for fact in facts] == ["sat", "sat"]
    assert [fact["chain"] for fact in facts] == ["values", "conflict"]
    assert set(learned) == {("sat", name) for name in ("free", "force", "pick", "empty", "sound")}
    for fact in facts:
        assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
        assert fact["rounds"][-1] == 0 and len(fact["rounds"]) <= 5
        assert fact["examples"] > 20_000 and fact["test_examples"] > 4_000
        assert fact["spare"] == 4
        assert all(fact["in_use"][pool] <= fact["places"][pool] for pool in fact["places"])
        assert set(fact["weights"]) == set(fact["inner"] + fact["taught"])
    # A chain has its own method, and a chain with gradient descent has its own cost of the
    # size of a weight. The options of `learn` are no facts of the other method.
    assert [fact["method"] for fact in facts] == ["descent", "build"]
    assert (facts[0]["cost"], facts[0]["steps"]) == (1e-4, 3000)
    assert "cost" not in facts[1] and "steps" not in facts[1] and facts[1]["rounds"] == [0]
    assert facts[0]["places"] == {"free": 5} and facts[1]["places"] == {"empty": 8}
    assert facts[0]["in_use"] == {"free": 5} and facts[1]["in_use"] == {"empty": 8}
    # The inner neurons are the hand-written ones, each in another place: one neuron for a
    # variable with no value, and one for a clause with no alive literal.
    for name in ("free", "empty"):
        block = next(block for block in trained.BLOCKS["sat"] if block.name == name)
        assert lines(learned["sat", name]) == lines(trained.hand(written, "sat", block))
        assert learned["sat", name].shape == trained.hand(written, "sat", block).shape


def causes(model, task, size=SIZE, counts=(200, 20_000, 5_000), spare=4):
    """Return the layout of the chain `conflict` of a task and its examples."""
    layout = inner.Layout(task, chain_of(task, "conflict"), inner.sizes_of(model, task), spare)
    return layout, *inner.examples(layout, inner.states_of(task, size, *counts, seed=3))


def test_the_method_build_finds_the_causes_of_a_conflict(written, roles):
    """The method makes the hand-written neurons from the examples: one neuron for each cause
    of a conflict. No example says which cause it has."""
    for task, pool, count in (("sat", "empty", 8), ("sudoku", "empty_cell+no_place", 64)):
        layout, given, targets = causes(written, task)
        seen = []
        tables, facts = inner.build(layout, given, targets, 0, "cpu", report=seen.append)
        assert facts["rounds"] == [0] and facts["in_use"] == {pool: count}
        assert facts["detectors"] == count
        assert seen[0]["part"] == "build" and seen[0]["step"] == 0
        assert seen[0]["mistakes"] == int((targets["sound"] == 0).sum())
        narrow = layout.narrow()
        assert inner.wrong(narrow, tables, given, targets, "cpu") == 0
        hand = by_hand(written, task, chain_of(task, "conflict"))
        assert sorted(lines(tables[pool])) == sorted(lines(hand[pool]))
        assert (tables[pool] != hand[pool]).any()
        assert (tables["sound"] == hand["sound"]).all()
        assert tables["sound"].tolist() == [[-1] * count + [1]]
        # Each example of other states is right too.
        _, given, targets = causes(written, task, counts=(40, 4000, 1000), spare=1)
        assert inner.wrong(narrow, tables, given, targets, "cpu") == 0
        # Another seed gives the same neurons.
        layout, given, targets = causes(written, task)
        again, _ = inner.build(layout, given, targets, seed=1, device="cpu")
        assert sorted(lines(again[pool])) == sorted(lines(tables[pool]))

    # A neuron for a clause with no alive literal reads how tight the clause is: 2 is empty.
    assert sorted(lines(tables["empty_cell+no_place"]))[0].count(-1) == 4
    block = block_of("sat", "empty")
    assert set(lines(trained.hand(written, "sat", block))) == {
        tuple([0] * place + [1] + [0] * (7 - place) + [-1]) for place in range(8)
    }


def test_the_method_build_takes_the_neurons_away_that_the_examples_do_not_need(written):
    layout, given, targets = causes(written, "sat")
    empty, sound = layout.blocks
    given = {name: torch.as_tensor(value) for name, value in given.items()}
    targets = {name: torch.as_tensor(value) for name, value in targets.items()}
    tables = {block.name: torch.zeros(layout.shape(block)) for block in layout.blocks}
    inner._base(layout, tables, given, targets)
    # The neuron with a target has only a threshold: its sum is 1 in each example.
    assert torch.allclose(tables["sound"], torch.tensor([0.0] * 32 + [1.0]), atol=1e-4)
    # A neuron for a part of a cause: the clause 0 is empty and the clause 1 is not tight.
    tables["empty"][5] = torch.tensor([1.0, -1.0, 0, 0, 0, 0, 0, 0, -1.0])
    tables["sound"][0, 5] = -1.0
    generator = torch.Generator().manual_seed(0)
    assert inner._detect(layout, tables, empty, given, targets, generator) == 8
    assert not tables["empty"][5].any() and tables["sound"][0, 5] == 0
    hand = trained.hand(written, "sat", empty)
    assert sorted(lines(tables["empty"][tables["empty"].any(dim=1)].int().numpy())) == sorted(
        lines(hand)
    )

    # With too few neurons, the method stops and says how many examples are still wrong.
    _, given, targets = causes(written, "sat")
    sizes = inner.sizes_of(written, "sat") | {"empty": 5}
    short = inner.Layout("sat", chain_of("sat", "conflict"), sizes)
    tables, facts = inner.build(short, given, targets, seed=0, device="cpu")
    assert facts["detectors"] == 5 and facts["rounds"][0] > 0 and facts["in_use"] == {"empty": 5}
    assert inner.wrong(short, tables, given, targets, "cpu") == facts["rounds"][0]


def test_the_method_build_is_for_one_layer_of_neurons_with_a_threshold(written, roles):
    for task, name, block in (
        ("sudoku", "writes", "hidden"),  # No threshold.
        ("sudoku", "guess", "counters"),  # An inner block reads it.
        ("maze", "moves", "option"),  # An inner block reads it.
    ):
        layout = inner.Layout(task, chain_of(task, name), inner.sizes_of(written, task))
        given, targets = inner.examples(layout, roles[task])
        with pytest.raises(ValueError, match=f"The block {block} is no block for the method"):
            inner.build(layout, given, targets, device="cpu")


@pytest.fixture(scope="module")
def guess(written, roles):
    """The chain `guess` of Sudoku of the small model, trained with the method `derive` on the
    CPU: the layout, the examples, the teacher, the tables, the facts and the reports."""
    layout = inner.Layout("sudoku", chain_of("sudoku", "guess"), inner.sizes_of(written, "sudoku"))
    given, targets = inner.examples(layout, roles["sudoku"])
    ask, seen = inner.teacher("sudoku", SIZE, layout), []
    tables, facts = inner.derive(layout, given, targets, ask, 0, "cpu", seen.append)
    return types.SimpleNamespace(
        layout=layout, given=given, targets=targets, ask=ask, tables=tables, facts=facts, seen=seen
    )


def test_the_method_derive_solves_the_chain_guess(guess, written):
    """The method finds whole numbers for the four inner blocks in a row. It reads the
    candidates and the targets of `branch`, and it asks the teacher."""
    facts, tables, layout = guess.facts, guess.tables, guess.layout
    assert facts["rounds"] == [0] and "failed" not in facts
    assert facts["groups"] == 16 and facts["settings"] == 1
    assert guess.seen == [{"step": 1, "part": "derive", "loss": 0.0, "mistakes": 0}]
    # A group alone: 2 states for each of the 4 numbers of candidates. Two groups alone: a
    # state for each two numbers, for each of the 120 sets of two groups.
    assert facts["made"] == 16 * 4 * 2 + 120 * 16 and facts["asked"] > facts["made"]
    assert facts["in_use"] == {
        "two_up+three_up": 32,
        "pair": 16,
        "open": 16,
        "pick_pair": 16,
        "pick_open": 16,
    }
    assert inner.wrong(layout, tables, guess.given, guess.targets, "cpu") == 0
    # Each example of other states is right too.
    given, targets = inner.examples(layout, inner.states_of("sudoku", SIZE, 40, 20_000, 5000, 9))
    assert len(given["cand"]) > 25_000 and targets["branch"].any(axis=1).sum() > 10_000
    assert inner.wrong(layout, tables, given, targets, "cpu") == 0
    # The setting: the counters are relu(n - 2) and relu(n - 1) for a cell with n candidates.
    # The kinds are "2 candidates" and "2 candidates or more".
    setting = {"cost": 8, "counters": [[1, -2], [1, -1]], "kinds": [[-2, 1], [-1, 1]]}
    assert facts["setting"] == setting and json.loads(json.dumps(facts)) == facts
    hand = by_hand(written, "sudoku", chain_of("sudoku", "guess"))
    # The counters are the hand-written neurons, each in a place of the other group. The first
    # pick block has the hand-written weights: the first cell with 2 candidates.
    assert (tables["counters"][:16] == hand["counters"][16:]).all()
    assert (tables["counters"][16:] == hand["counters"][:16]).all()
    first = np.eye(16, dtype=np.int64) - np.tril(np.ones((16, 16), dtype=np.int64), -1)
    assert (tables["pick_pair"] == first).all() and (hand["pick_pair"] == first).all()
    # The other blocks have other weights than the hand-written ones, and no large weight.
    for name in ("kinds", "pick_open", "branch"):
        assert (tables[name] != hand[name]).any()
    assert {name: int(np.abs(table).max()) for name, table in tables.items()} == {
        "counters": 2,
        "kinds": 2,
        "pick_pair": 1,
        "pick_open": 1,
        "branch": 2,
    }
    assert all(table.dtype == np.int64 for table in tables.values())
    # A `branch` neuron reads the pick neurons of its cell, its candidate, and the smaller
    # candidates of its cell. The third digit needs the fourth one too: a cell of a guess has
    # 2 candidates or more. The last digit is never the smallest of 2 candidates.
    columns = layout.columns(block_of("sudoku", "branch"))
    for cell in range(16):
        for digit in range(3):
            line = tables["branch"][4 * cell + digit]
            needs = {4 * cell + digit: 1} | ({4 * cell + 3: 1} if digit == 2 else {})
            assert {int(place): int(line[place]) for place in np.flatnonzero(line)} == {
                **{4 * cell + smaller: -1 for smaller in range(digit)},
                **needs,
                columns["pick_pair"][0] + cell: 1,
                columns["pick_open"][0] + cell: 1,
                len(line) - 1: -len(needs),
            }
    assert not tables["branch"][3::4].any()


def test_the_method_derive_finds_the_cells_from_the_examples(guess):
    """With the neurons of `cand` and of `branch` in a secret random order, the method still
    solves the chain: the layout does not tell it which candidates are in one cell."""
    rng = np.random.default_rng(5)
    order, lines_ = rng.permutation(64), rng.permutation(64)
    given = {"cand": guess.given["cand"][:, order]}
    targets = {"branch": guess.targets["branch"][:, lines_]}

    def ask(values):
        real = np.zeros_like(values["cand"])
        real[:, order] = values["cand"]
        return {"branch": guess.ask({"cand": real})["branch"][:, lines_]}

    tables, facts = inner.derive(guess.layout, given, targets, ask, 0, "cpu")
    assert facts["rounds"] == [0] and facts["groups"] == 16
    assert inner.wrong(guess.layout, tables, given, targets, "cpu") == 0
    assert facts["setting"] == guess.facts["setting"]
    # The counters of a group read the 4 candidates of one cell.
    cells = [sorted(order[np.flatnonzero(line[:-1])] // 4) for line in tables["counters"]]
    assert sorted(cells) == sorted([cell] * 4 for cell in range(16) for _ in range(2))


def test_the_teacher_checks_the_conditions_of_a_neuron(guess):
    """In states in which the cell 5 has no candidate, each neuron seems to need this. The
    teacher takes these conditions away."""
    keep = ~guess.given["cand"][:, 20:24].any(axis=1)
    inputs = torch.as_tensor(guess.given["cand"][keep]).to(torch.int8)
    goal = torch.as_tensor(guess.targets["branch"][keep]).to(torch.int8)
    asked = []

    def answer(states):
        asked.append(len(states))
        return torch.as_tensor(guess.ask({"cand": states.numpy()})["branch"]).to(torch.int8)

    generator = torch.Generator().manual_seed(0)
    ones, zeros, live = inner._conditions(inputs, goal, answer, generator, 2)
    assert ones.shape == zeros.shape == (64, 64) and live.shape == (64,)
    # A neuron has a target in some state if it is for one of the first 3 digits of a cell.
    assert np.flatnonzero(live.numpy()).tolist() == [
        4 * cell + digit for cell in range(16) if cell != 5 for digit in range(3)
    ]
    chance = 0
    for neuron in np.flatnonzero(live.numpy()).tolist():
        cell, digit = divmod(neuron, 4)
        # The candidate of the neuron is there, and no smaller one of its cell. With the third
        # digit, the fourth one is there too: a cell of a guess has 2 candidates or more.
        needs = {neuron} | ({4 * cell + 3} if digit == 2 else set())
        found = set(np.flatnonzero(ones[neuron].numpy()).tolist())
        never = set(np.flatnonzero(zeros[neuron].numpy()).tolist())
        assert needs <= found and set(range(4 * cell, neuron)) <= never
        # No condition for another cell is left. One for the own cell can be chance: a small
        # example is not the smallest one. `derive` takes it away with its own states.
        assert all(place // 4 == cell for place in found | never)
        chance += len(found - needs) + len(never - set(range(4 * cell, neuron)))
    assert chance < 5
    assert not ones[~live].any() and not zeros[~live].any() and sum(asked) > 500
    assert inner._groups(ones, zeros, live) == [
        [4 * cell + digit for digit in range(3)] for cell in range(16) if cell != 5
    ]

    # A teacher that never gives a target takes no condition away.
    def silent(states):
        return torch.zeros((len(states), 64), dtype=torch.int8)

    ones, zeros, live = inner._conditions(inputs, goal, silent, generator, 2)
    assert all(zeros[neuron, 20:24].all() for neuron in np.flatnonzero(live.numpy()).tolist())
    # No neuron with a target: no condition and no group.
    ones, zeros, live = inner._conditions(inputs, torch.zeros_like(goal), answer, generator, 2)
    assert not ones.any() and not zeros.any() and not live.any()
    assert inner._groups(ones, zeros, live) == []
    # Two neurons that the conditions do not tell apart, in a group with a third one: no groups.
    ones = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 1, 1]], dtype=torch.bool)
    zeros = torch.tensor([[0, 1, 0], [0, 0, 0], [1, 0, 0]], dtype=torch.bool)
    assert inner._groups(ones, zeros, torch.ones(3, dtype=torch.bool)) is None
    assert inner._groups(ones[:2], zeros[:2], torch.ones(2, dtype=torch.bool)) == [[0, 1]]


def test_the_settings_of_the_counters_and_the_kinds():
    settings = inner._settings(4)
    assert [setting[0] for setting in settings] == sorted(setting[0] for setting in settings)
    kinds = [setting[5:] for setting in settings]
    assert len(set(kinds)) == len(kinds) == 34
    counts = np.arange(5)
    for cost, first, second, read_a, read_b, kind_a, kind_b in settings:
        outputs = [np.maximum(sign * counts + base, 0) for sign, base in (first, second)]
        for read, kind in ((read_a, kind_a), (read_b, kind_b)):
            assert tuple(np.maximum(read[0] * outputs[0] + read[1] * outputs[1], 0)) == kind
            assert set(kind) == {0, 1} and max(map(abs, read)) <= inner.KIND_MOST
        assert cost == abs(first[1]) + abs(second[1]) + sum(map(abs, read_a + read_b))
        assert first[0] in (1, -1) and second[0] in (1, -1) and kind_a != kind_b
    # The kinds of the hand-written rule are there: "2 candidates" and "2 candidates or more".
    place = kinds.index(((0, 0, 1, 0, 0), (0, 0, 1, 1, 1)))
    assert settings[place][:5] == (8, (1, -2), (1, -1), (-2, 1), (-1, 1)) and place > 0
    assert len(inner._settings(9)) == 54


def test_a_fit_that_may_stay_silent():
    """A neuron of the first pick block must give 1 for the first input that is 1. In a part
    of the examples the target is 1 and no input is 1: the neuron cannot fire there."""
    rng = np.random.default_rng(0)
    inputs = (rng.random((3000, 6)) < 0.25).astype(np.int8)
    first = inputs & (np.cumsum(inputs, axis=1) == 1)
    goal = first.copy()
    empty = np.flatnonzero(~inputs.any(axis=1))[::2]
    goal[empty, rng.integers(6, size=len(empty))] = 1
    inputs, goal = torch.as_tensor(inputs), torch.as_tensor(goal)
    generator = torch.Generator().manual_seed(0)
    weights, least = inner._fit(inputs, goal, generator, quiet=True, steps=1000)
    assert weights.dtype == torch.int64 and least.tolist() == [0] * 6
    assert (weights == torch.eye(6, dtype=torch.int64) - torch.ones(6, 6).tril(-1).long()).all()
    fires = torch.relu(inputs.long() @ weights.T)
    assert (fires == torch.as_tensor(first)).all() and (fires <= goal).all()
    # A fit that must give each target has wrong examples here: those with no input.
    weights, least = inner._fit(inputs, goal, generator, steps=500, tries=1)
    assert int(least.sum()) == len(empty) and (least > 0).all()
    # With the targets that a neuron can give, this fit is exact.
    weights, least = inner._fit(inputs, torch.as_tensor(first), generator, steps=1000)
    assert least.tolist() == [0] * 6 and (torch.relu(inputs.long() @ weights.T) == fires).all()
    # One input that is 1 in each example, and a target of 0 in 3 of them: a neuron that fires
    # is wrong there. The weights of 0 are right, and they are the first ones that a neuron
    # keeps: the neuron stays silent. With no step, the fit gives them too.
    ones = torch.ones((3000, 1), dtype=torch.int8)
    goal = ones.clone()
    goal[:3] = 0
    for steps in (500, 0):
        weights, least = inner._fit(ones, goal, generator, quiet=True, steps=steps)
        assert weights.tolist() == [[0]] and least.tolist() == [0]


def test_the_method_derive_is_for_one_form_of_chain(guess, written, roles):
    for task, name in (
        ("sudoku", "writes"),  # One inner block, and a target that is a sum.
        ("sudoku", "conflict"),  # No counters and no kinds.
        ("maze", "moves"),  # Two blocks with a target.
        ("sat", "values"),
    ):
        layout = inner.Layout(task, chain_of(task, name), inner.sizes_of(written, task))
        given, targets = inner.examples(layout, roles[task])
        text = f"The chain {name} of {task} has no form for the method `derive`."
        with pytest.raises(ValueError, match=text):
            inner.derive(layout, given, targets, None, device="cpu")
    # Only a chain of Sudoku that reads the candidates alone has a teacher: they are the
    # whole state.
    for task, name in (("sudoku", "writes"), ("maze", "moves"), ("sat", "values")):
        layout = inner.Layout(task, chain_of(task, name), inner.sizes_of(written, task))
        with pytest.raises(ValueError, match=f"The chain {name} of {task} has no teacher"):
            inner.teacher(task, SIZE, layout)
    answer = guess.ask({"cand": guess.given["cand"]})
    assert set(answer) == {"branch"} and (answer["branch"] == guess.targets["branch"]).all()
    # The cell 2 alone, with the digits 2 and 4: the guess is the digit 2.
    state = np.zeros((1, 64), dtype=np.int8)
    state[0, [9, 11]] = 1
    assert np.flatnonzero(guess.ask({"cand": state})["branch"]).tolist() == [9]
    twice = {"cand": guess.given["cand"] * 2}
    with pytest.raises(ValueError, match="needs outputs and targets of 0 and 1"):
        inner.derive(guess.layout, twice, guess.targets, guess.ask, device="cpu")
    # Numbers that are 0 and 1 only as small whole numbers: 256 and 257.
    large = {"cand": guess.given["cand"].astype(np.int64) + 256}
    with pytest.raises(ValueError, match="needs outputs and targets of 0 and 1"):
        inner.derive(guess.layout, large, guess.targets, guess.ask, device="cpu")

    def loud(values):
        return {"branch": guess.ask(values)["branch"].astype(np.int64) * 257}

    with pytest.raises(ValueError, match="needs outputs and targets of 0 and 1"):
        inner.derive(guess.layout, guess.given, guess.targets, loud, device="cpu")
    # A chain with a method that does not exist trains with no method.
    chain = dataclasses.replace(chain_of("sat", "values"), method="dervie")
    text = "The chain values of sat has the method `dervie`: there is no such method."
    with pytest.raises(ValueError, match=text):
        inner.train(SIZE, written, ("sat",), {"sat": (chain,)}, searches=1, random=0, few=0)
    # The chains of `CHAINS` have three of the methods, `SHARED_CHAINS` has the fourth, and
    # `COST_CHAINS` the fifth.
    used = {chain.method for chains in inner.CHAINS.values() for chain in chains}
    assert used == {"descent", "build", "derive"}
    assert used | {"shared", "cost"} == set(inner.METHODS)


def test_the_method_derive_says_which_step_fails(guess, written):
    layout, guesses = guess.layout, int(guess.targets["branch"].any(axis=1).sum())
    # Fewer places than cells.
    sizes = inner.sizes_of(written, "sudoku") | {"pick_pair": 5}
    short = inner.Layout("sudoku", chain_of("sudoku", "guess"), sizes)
    tables, facts = inner.derive(short, guess.given, guess.targets, guess.ask, device="cpu")
    assert facts["failed"] == "There are more groups than places for the inner neurons of a kind."
    assert facts["rounds"] == [guesses] and facts["groups"] == 0 and facts["made"] == 0
    assert all(not table.any() for table in tables.values())
    assert tables["pick_pair"].shape == (5, 16) and set(facts["in_use"].values()) == {0}
    # A teacher that never gives a target: a neuron then loses its target with each change
    # of an input, so each input that is the same in its examples looks needed. With these
    # conditions the neurons make no groups, and the method ends before its step 3.
    def silent(values):
        return {"branch": np.zeros((len(values["cand"]), 64), dtype=np.int8)}

    tables, facts = inner.derive(layout, guess.given, guess.targets, silent, device="cpu")
    text = "No groups: no neuron has a target, or two neurons of a group can fire."
    assert facts["failed"] == text and facts["made"] == 0 and facts["asked"] > 0
    assert facts["rounds"] == [guesses] and all(not table.any() for table in tables.values())
    # No neuron has a target: there is no group, and weights of 0 are right.
    none = {"branch": np.zeros_like(guess.targets["branch"])}
    tables, facts = inner.derive(layout, guess.given, none, guess.ask, device="cpu")
    assert facts["failed"].startswith("No groups") and facts["rounds"] == [0]
    # No example at all.
    empty = ({"cand": guess.given["cand"][:0]}, {"branch": guess.targets["branch"][:0]})
    tables, facts = inner.derive(layout, *empty, guess.ask, device="cpu")
    assert facts["failed"].startswith("No groups") and facts["rounds"] == [0]
    assert inner.wrong(layout.narrow(), tables, *empty, "cpu") == 0
    # No example of the inputs, and targets of some examples: this is no check.
    with pytest.raises(ValueError, match="do not have the same number of examples"):
        inner.wrong(layout.narrow(), tables, empty[0], guess.targets, "cpu")
    # The fits of the pick blocks get 1 step: no setting that the test of step 4 lets through
    # fits then. With the steps of the method, the first of these settings fits. The states
    # of step 3 are there.
    tables, facts = inner.derive(
        layout, guess.given, guess.targets, guess.ask, device="cpu", steps=1
    )
    assert facts["failed"] == "No setting of the counters and the kinds fits."
    assert facts["groups"] == 16 and facts["made"] == guess.facts["made"] == 2048
    assert facts["settings"] > guess.facts["settings"] == 1 and "setting" not in facts
    assert facts["rounds"][0] >= guesses and all(not table.any() for table in tables.values())


def test_the_states_of_step_3_must_fit_the_groups(guess):
    """`derive` makes its groups from the examples. The answers of the teacher to the states
    of step 3 must fit them: if not, the method fails and says why."""
    layout, made = guess.layout, guess.facts["made"]

    def changed(change):
        """Return a teacher that changes its answer to the states of step 3: these states
        have candidates in 1 or 2 cells."""

        def ask(values):
            answer = {"branch": guess.ask(values)["branch"].copy()}
            cells = values["cand"].reshape(len(values["cand"]), 16, 4).any(axis=2).sum(axis=1)
            if len(cells) == made and cells.max() <= 2:
                change(values["cand"], answer["branch"])
            return answer

        return ask

    # The neuron of the largest digit of a cell has no target in an example: the smallest
    # candidate of a cell with 2 candidates or more is never the largest digit.
    assert not guess.targets["branch"][:, 3].any()

    def first_target(states, targets):
        targets[0, 3] = 1

    tables, facts = inner.derive(
        layout, guess.given, guess.targets, changed(first_target), device="cpu"
    )
    text = "A state of step 3 gives a target to a neuron with no target in an example."
    assert facts["failed"] == text and facts["made"] == made
    assert all(not table.any() for table in tables.values())

    # The neuron of the digit 1 of the cell 1 gets a target in a state in which this digit
    # is no candidate of the cell. Its one condition is then false, and it has none against
    # the other neurons of its cell: they are no group.
    def no_candidate(states, targets):
        state = np.flatnonzero(states[:, 4] == 0)[0]
        targets[state] = 0
        targets[state, 4] = 1

    tables, facts = inner.derive(
        layout, guess.given, guess.targets, changed(no_candidate), device="cpu"
    )
    assert facts["failed"] == "The states of step 3 take away a condition that the groups need."
    assert all(not table.any() for table in tables.values())


# The first chain of the method `shared` of each task: `guess`, `moves` and `values`.
FIRST = {task: chains[:1] for task, chains in inner.SHARED_CHAINS.items()}


def shared_chain(task, name):
    return next(chain for chain in inner.SHARED_CHAINS[task] if chain.name == name)


def shared_layout(model, task, spare=2, name=None, **changes):
    """Return the layout of a chain of a task with the method `shared`: the first chain of
    the task, or the one with a name."""
    chain = FIRST[task][0] if name is None else shared_chain(task, name)
    chain = dataclasses.replace(chain, **changes)
    return inner.Layout(task, chain, inner.sizes_of(model, task), spare)


def test_the_chains_of_the_method_shared_are_chains_of_the_tasks():
    assert set(inner.SHARED_CHAINS) == set(trained.TASKS) and "shared" in inner.METHODS
    names = inspect.signature(inner.learn).parameters
    for task, chains in inner.SHARED_CHAINS.items():
        for chain in chains:
            base = chain_of(task, chain.name)
            assert (chain.inner, chain.taught) == (base.inner, base.taught)
            assert chain.method == "shared" and base.method != "shared"
            assert set(chain.wide) <= {*chain.inner, *chain.taught}
            assert set(chain.tight) <= set(chain.inner) and set(chain.alike) <= set(chain.inner)
            assert set(chain.loose) <= set(chain.inner)
            # The own options of a chain are options of `learn`.
            assert {name for name, _ in chain.options} <= set(names)
            # The sites of a chain have a name of the task, or the way of the task.
            known = {"sudoku": (None, "digits", "causes"), "maze": (None,)}
            known |= {"sat": ("variables", "clauses")}
            assert chain.sites in known[task]
            found = chain.sites in (None, "causes")
            assert found or (task, chain.sites) in inner.COUNTED
    names = {task: [one.name for one in chains] for task, chains in inner.SHARED_CHAINS.items()}
    assert names["sudoku"] == ["guess", "writes", "conflict"] and names["maze"] == ["moves"]
    assert names["sat"] == ["values", "conflict"]
    # Each chain of Sudoku has a chain of the method.
    assert [chain.name for chain in inner.CHAINS["sudoku"]] == ["writes", "conflict", "guess"]
    assert [chain[0].name for chain in FIRST.values()] == ["guess", "moves", "values"]
    # A weight from an inner neuron to a neuron with a target has no limit in the new
    # chains: a `pick` neuron and a `sound` neuron need weights below 0, and an inner neuron
    # of `writes` has more readers than inputs.
    for task, name in (("sudoku", "writes"), ("sat", "values"), ("sat", "conflict")):
        fold = {"fold": True} if (task, name) == ("sat", "conflict") else {}
        assert dict(shared_chain(task, name).options) == {"excite": False} | fold
        # The chain `conflict` of SAT trains with the sizes of the small model.
        small = inner.SMALL_SIZES if (task, name) == ("sat", "conflict") else None
        assert shared_chain(task, name).small == small
    assert inner.SHARED["excite"] is True


def test_the_weights_of_a_class_have_one_value():
    """`_Tie` has the class of each weight of a table. A weight of no class (-1) stays 0."""
    ids = np.array([[0, 1, -1, 0], [2, 2, 1, -1]])
    tie = inner._Tie(ids, 3, "cpu")
    values = torch.tensor([[1.0, 2.0, 9.0, 3.0], [4.0, 6.0, 4.0, 9.0]])
    assert tie.mean(values).tolist() == [[2.0, 3.0, 0.0, 2.0], [5.0, 5.0, 3.0, 0.0]]
    assert tie.first_of(values).tolist() == [[1.0, 2.0, 0.0, 1.0], [4.0, 4.0, 2.0, 0.0]]
    # The share of a weight in its class: the cost of the size of a weight counts a class one
    # time. A neuron that reads 3 of its 4 columns starts with larger weights.
    assert tie.part.tolist() == [[0.5, 0.5, 0.0, 0.5], [0.5, 0.5, 0.5, 0.0]]
    assert float((tie.first_of(values).abs() * tie.part).sum()) == 1 + 2 + 4
    assert torch.allclose(tie.fan, torch.tensor([(4 / 3) ** 0.5] * 2))
    # Steps of gradient descent with the mean of the gradients of each class: the weights of
    # a class stay the same, and a weight of no class stays 0.
    table = tie.first_of(values).requires_grad_()
    optimizer = torch.optim.Adam([table], lr=0.1)
    goal = torch.tensor([[5.0, 1.0, 5.0, 6.0], [3.0, 1.0, 0.0, 5.0]])
    for _ in range(20):
        optimizer.zero_grad()
        ((table - goal) ** 2).sum().backward()
        table.grad = tie.mean(table.grad)
        optimizer.step()
    after = table.detach()
    assert torch.equal(after, tie.first_of(after))
    assert ((after != tie.first_of(values)) == torch.tensor(ids >= 0)).all()
    # A table in which no weight has a class.
    none = inner._Tie(np.full((2, 3), -1), 0, "cpu")
    assert not none.mean(torch.ones(2, 3)).any() and not none.first_of(torch.ones(2, 3)).any()


def test_the_sites_of_the_maze_are_the_cells_of_the_grid(written):
    layout = shared_layout(written, "maze")
    sites = inner._grid_sites(layout, SIZE.rows, SIZE.columns)
    cells, kinds = SIZE.rows * SIZE.columns, 8
    assert sites.spots.tolist() == [[cell // 4, cell % 4] for cell in range(cells)]
    # `can_move` is one neuron for the whole grid: it has no sites.
    assert set(sites.site) == set(sites.kind) == {"here", "free", "visit", "step"}
    for name in sites.site:
        assert sites.site[name].tolist() == list(range(cells)) and not sites.kind[name].any()
    assert layout.width["option"] == layout.width["move"] == kinds * cells
    ties, apart, same = inner._ties(layout, sites, "cpu")
    assert set(ties) == {"option", "move", "can_move", "enters"}
    assert set(apart) == set(same) == {"option", "move"}
    # An inner neuron: its site and its kind.
    assert apart["option"].tolist() == [line % cells for line in range(kinds * cells)]
    assert same["move"].tolist() == [line // cells for line in range(kinds * cells)]

    def ids(name):
        return ties[name].ids.reshape(ties[name].shape).numpy()

    def cell(row, column):
        return 4 * row + column

    # An option neuron reads `here` and `free` of its cell and of the cells next to it, and
    # the threshold: 2 groups times 9 offsets, and 1.
    option = ids("option")
    none = ties["option"].classes
    assert none == kinds * (2 * 9 + 1) and option.shape == (kinds * cells, 2 * cells + 1)
    assert (option[cell(0, 0)] != none).sum() == 2 * 4 + 1
    assert (option[cell(1, 1)] != none).sum() == 2 * 9 + 1
    # The same kind, the same group and the same offset: one class.
    assert option[cell(0, 0), cell(0, 1)] == option[cell(1, 1), cell(1, 2)] != none
    assert option[cell(0, 0), cell(0, 1)] != option[cell(0, 0), cell(1, 0)]
    assert option[cell(0, 0), cell(0, 1)] != option[cell(0, 0), cells + cell(0, 1)]
    assert option[cell(0, 0), cell(0, 1)] != option[cells + cell(0, 0), cell(0, 1)]
    assert option[cell(0, 0), cell(0, 2)] == none and option[cell(0, 0), cell(2, 0)] == none
    assert len(set(option[:, -1])) == kinds and none not in option[:, -1]
    # A move neuron reads the option neurons of its own cell: no block of `wide`.
    move = ids("move")
    assert ties["move"].classes == kinds * kinds
    for line in (0, 5, cells + 7):
        read = np.flatnonzero(move[line] != kinds * kinds)
        assert read.tolist() == [kind * cells + line % cells for kind in range(kinds)]
    assert move[0, 0] == move[5, 5] != move[cells, 0]
    # `can_move` has one weight for each kind of move neuron.
    can_move = ids("can_move")
    assert ties["can_move"].classes == kinds and can_move.shape == (1, kinds * cells)
    assert can_move[0].tolist() == [column // cells for column in range(kinds * cells)]
    # `visit` and `step` read the move neurons of their cell and of the cells next to it.
    assert ties["enters"].classes == 2 * kinds * 9 and ids("enters").shape == (2 * cells, 96)
    # The largest offset of a block of `wide`: None is no limit.
    far = inner._ties(shared_layout(written, "maze", reach=None), sites, "cpu")[0]
    assert far["option"].classes == kinds * (2 * 5 * 7 + 1)
    # A block of `tight` has no spare neurons: 4 kinds of option neuron have weights.
    tight = inner._ties(shared_layout(written, "maze", tight=("option",)), sites, "cpu")[0]
    assert tight["option"].classes == 4 * 19 and tight["move"].classes == kinds * 4
    lines = tight["option"].ids.reshape(tight["option"].shape).numpy()
    assert (lines[4 * cells :] == 4 * 19).all() and (lines[: 4 * cells] != 4 * 19).any(axis=1).all()
    # The inner neurons of a group must be the same number in each site.
    few = dataclasses.replace(sites, spots=sites.spots[:5])
    with pytest.raises(ValueError, match="no whole number of neurons for each of the 5 sites"):
        inner._ties(layout, few, "cpu")
    wrong = dataclasses.replace(sites, site=sites.site | {"here": np.arange(3)})
    with pytest.raises(ValueError, match="do not have a number for each neuron of here"):
        inner._ties(layout, wrong, "cpu")
    # The offset between two sites must say which sites they are.
    for spots in (np.zeros_like(sites.spots), sites.spots / 2):
        with pytest.raises(ValueError, match="whole numbers, and no two sites can have one"):
            inner._ties(layout, dataclasses.replace(sites, spots=spots), "cpu")
    with pytest.raises(ValueError, match="The task sat has no sites"):
        inner.sites_of("sat", SIZE, layout, {}, {})


def classes(ties, name):
    return ties[name].ids.reshape(ties[name].shape).numpy()


def test_the_order_of_the_neurons_gives_the_sites_of_a_chain(written, roles):
    """The new chains of the method `shared` have sites that the order of the neurons of
    the model gives: the digits of the Sudoku, and the variables and the clauses of SAT."""
    # SAT, the chain `values`: a site is a variable, with its 2 literals side by side.
    layout = shared_layout(written, "sat", name="values")
    given, targets = inner.examples(layout, roles["sat"])
    sites, same, goals, facts = inner.sites_of("sat", SIZE, layout, given, targets)
    assert facts == {"sites": 5} and same is given and goals is targets
    assert sites.spots.tolist() == [[0], [1], [2], [3], [4]]
    assert set(sites.site) == set(sites.kind) == {"alive", "force", "pick"}
    for name in ("alive", "force"):
        assert sites.site[name].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        assert sites.kind[name].tolist() == [0, 1] * 5
    assert sites.site["pick"].tolist() == [0, 1, 2, 3, 4] and not sites.kind["pick"].any()
    ties, apart, kinds = inner._ties(layout, sites, "cpu")
    # A `free` neuron reads the 2 literals of its variable and the threshold. A `force`
    # neuron reads the `free` neurons of its variable, and a `pick` neuron those of each
    # variable: a weight of `pick` depends on the offset between two variables.
    free, force, pick = (classes(ties, name) for name in ("free", "force", "pick"))
    assert ties["free"].classes == 2 * 3 and ties["force"].classes == 2 * 2
    assert ties["pick"].classes == 2 * 9
    assert (free[0, :2] != 6).all() and (free[0, 2:10] == 6).all() and free[0, 10] != 6
    assert free[0, 0] == free[3, 6] != free[0, 1] and free[0, 0] != free[5, 0]
    assert (force != 4).sum(axis=1).tolist() == [2] * 10 and (pick != 18).all()
    assert pick[1, 0] == pick[4, 3] != pick[1, 2] and pick[1, 0] != pick[1, 5]
    # The hand-written weights have one value in each class: the rule fits these sites.
    hand = by_hand(written, "sat", shared_chain("sat", "values"))
    tight = inner._ties(shared_layout(written, "sat", 1, "values"), sites, "cpu")[0]
    for name, table in hand.items():
        table = torch.as_tensor(table, dtype=torch.float32)
        assert torch.equal(tight[name].first_of(table), table)
    assert hand["pick"][3].tolist() == [-1, -1, -1, 1, 0]

    # SAT, the chain `conflict`: a site is a clause. `sound` is one neuron with no site.
    layout = shared_layout(written, "sat", name="conflict")
    sites = inner.sites_of("sat", SIZE, layout, {}, {})[0]
    assert len(sites.spots) == 8 and set(sites.site) == {"tight"}
    assert sites.site["tight"].tolist() == list(range(8)) and not sites.kind["tight"].any()
    ties = inner._ties(layout, sites, "cpu")[0]
    assert ties["empty"].classes == 2 * 2 and ties["sound"].classes == 2 + 1
    hand = by_hand(written, "sat", shared_chain("sat", "conflict"))
    tight = inner._ties(shared_layout(written, "sat", 1, "conflict"), sites, "cpu")[0]
    for name, table in hand.items():
        table = torch.as_tensor(table, dtype=torch.float32)
        assert torch.equal(tight[name].first_of(table), table)

    # Sudoku, the chain `writes`: a site is a digit. The digits repeat in each group: the
    # neuron i is the digit i % 4 of the cell i // 4.
    layout = shared_layout(written, "sudoku", name="writes")
    sites = inner.sites_of("sudoku", SIZE, layout, {}, {})[0]
    assert sites.spots.tolist() == [[0], [1], [2], [3]]
    assert set(sites.site) == {"cand", "naked", "recall", "decide", "elim", "trail"}
    for name in sites.site:
        assert sites.site[name].tolist() == [0, 1, 2, 3] * 16
        assert sites.kind[name].tolist() == [cell for cell in range(16) for _ in range(4)]
    ties, apart, kinds = inner._ties(layout, sites, "cpu")
    # A hidden single reads the candidates of its digit only: 16 cells.
    hidden = classes(ties, "hidden")
    none = ties["hidden"].classes
    assert none == 3 * 2 * 16 * 16 and (hidden != none).sum(axis=1).tolist() == [16] * 384
    assert apart["hidden"][:6].tolist() == [0, 1, 2, 3, 0, 1]
    assert np.flatnonzero(hidden[1] != none).tolist() == list(range(1, 64, 4))
    assert hidden[0, 0] == hidden[1, 1] != hidden[0, 4] and hidden[0, 0] != hidden[4, 4]
    # `writes` is a block of `wide`: a candidate also leaves when its cell gets another
    # digit. The weight depends on the offset between the two digits.
    writes = classes(ties, "writes")
    assert (writes != ties["writes"].classes).all()
    assert writes[0, 1] == writes[1, 2] == writes[2, 3] != writes[0, 2]
    assert writes[1, 0] == writes[3, 2] != writes[0, 1] and writes[0, 0] == writes[3, 3]
    hand = by_hand(written, "sudoku", shared_chain("sudoku", "writes"))
    tight = inner._ties(shared_layout(written, "sudoku", 1, "writes"), sites, "cpu")[0]
    for name, table in hand.items():
        table = torch.as_tensor(table, dtype=torch.float32)
        assert torch.equal(tight[name].first_of(table), table)

    # A group whose number of neurons is no whole number of times the sites has no sites.
    lone = inner._counted_sites(layout, 3, False)
    assert lone.site == {} and lone.spots.tolist() == [[0], [1], [2]]
    side = inner._counted_sites(layout, 4, False)
    assert side.site["cand"].tolist() == [cell for cell in range(4) for _ in range(16)]
    assert side.kind["cand"].tolist() == list(range(16)) * 4
    with pytest.raises(ValueError, match="A chain has 1 site or more"):
        inner._counted_sites(layout, 0, True)
    # One site: each neuron is a kind of its own, and no two weights are one class.
    alone = dataclasses.replace(layout.chain, sites="one")
    layout = inner.Layout("sudoku", alone, inner.sizes_of(written, "sudoku"), 2)
    sites, _, _, facts = inner.sites_of("sudoku", SIZE, layout, {}, {})
    assert facts == {"sites": 1} and sites.site == {} and sites.spots.tolist() == [[0]]
    ties = inner._ties(layout, sites, "cpu")[0]
    for block in layout.blocks:
        rows, columns = layout.shape(block)
        assert ties[block.name].classes == rows * columns
        assert len(set(classes(ties, block.name).ravel().tolist())) == rows * columns
    # The sites of a chain are sites of its task.
    for task, name in (("sudoku", "variables"), ("sat", "digits"), ("maze", "found")):
        other = dataclasses.replace(layout.chain, sites=name)
        layout = inner.Layout("sudoku", other, inner.sizes_of(written, "sudoku"), 2)
        with pytest.raises(ValueError, match=f"The task {task} has no sites `{name}`"):
            inner.sites_of(task, SIZE, layout, {}, {})
    # A name with no letter is no name: only None is the way of the task.
    with pytest.raises(ValueError, match="The task sudoku has no sites ``"):
        inner.sites_of("sudoku", SIZE, shared_layout(written, "sudoku", sites=""), {}, {})
    # Each neuron of one site is a kind of its own: a chain that chooses the kinds of its
    # neurons (`loose`) has no training with one site.
    assert shared_chain("sudoku", "guess").loose
    with pytest.raises(ValueError, match="has no training with one site"):
        inner.sites_of("sudoku", SIZE, shared_layout(written, "sudoku", sites="one"), {}, {})


def test_the_method_shared_solves_the_chains_of_sat(written):
    """The two chains of SAT, trained on the CPU with shared weights: the same numbers as
    in the test of gradient descent with no shared weights."""
    few = {"searches": 300, "random": 20_000, "few": 0, "steps": 3000, "calm": 500}
    few |= {"harden": 1500, "batch": 1024, "device": "cpu", "seed": 2}
    learned, facts = inner.train(SIZE, written, ("sat",), inner.SHARED_CHAINS, **few)
    assert [(fact["chain"], fact["method"]) for fact in facts] == [
        ("values", "shared"),
        ("conflict", "shared"),
    ]
    assert set(learned) == {("sat", name) for name in ("free", "force", "pick", "empty", "sound")}
    for fact, sites, places in zip(facts, (5, 8), ({"free": 5}, {"empty": 8}), strict=True):
        assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
        assert fact["sites"] == sites and fact["in_use"] == fact["places"] == places
        assert fact["examples"] > 20_000 and fact["test_examples"] > 4_000
        # A training can fail: the next one has other first weights.
        assert 1 <= len(fact["tried"]) <= inner.SHARED["tries"]
        assert fact["tried"][-1] == {"seed": fact["tried"][-1]["seed"], "fits": True, "wrong": 0}
        assert not any(one["fits"] and one.get("wrong") == 0 for one in fact["tried"][:-1])
    assert (facts[0]["cost"], facts[1]["cost"]) == (1e-4, 1e-3)
    # The tables are those of the hand-written model: with the inner neurons of the method
    # in the places of the model, each line is the hand-written one.
    for name in ("free", "force", "pick", "empty", "sound"):
        hand = trained.hand(written, "sat", block_of("sat", name))
        assert (learned["sat", name] == hand).all()


def test_the_chain_conflict_of_sat_trains_with_the_clauses_of_the_small_model():
    """The model has 12 clauses and 6 variables. The training has 8 clauses, and its whole
    numbers go to the 12 clauses: a weight does not depend on the number of clauses."""
    size = shared.Sizes(2, 3, 4, 6, 12)
    model = build(size)
    chain = shared_chain("sat", "conflict")
    assert chain.small == SIZE != size
    few = {"searches": 300, "random": 20_000, "few": 0, "steps": 3000, "calm": 500}
    few |= {"harden": 1500, "batch": 1024, "device": "cpu", "seed": 2}
    learned, (fact,) = inner.train(size, model, ("sat",), {"sat": (chain,)}, **few)
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["small"] == dataclasses.asdict(SIZE) and fact["small_examples"] > 20_000
    assert fact["sites"] == 8 and fact["in_use"] == fact["places"] == {"empty": 12}
    assert fact["tried"][-1] == {"seed": fact["tried"][-1]["seed"], "fits": True, "wrong": 0}
    for name in ("empty", "sound"):
        hand = trained.hand(model, "sat", block_of("sat", name))
        assert learned["sat", name].shape == hand.shape and (learned["sat", name] == hand).all()


def test_the_two_sizes_of_widen_have_the_same_groups_with_sites(written):
    """With 1 clause, the one `sound` neuron counts as the neuron of the clause
    (`_counted_sites`). With 8 clauses it has no site: the weights of the 8 clauses do not
    go to a model with 1 clause."""
    chain = dataclasses.replace(shared_chain("sat", "conflict"), small=None)
    sizes = inner.sizes_of(written, "sat")
    layout = inner.Layout("sat", chain, sizes)
    sites = inner.sites_of("sat", SIZE, layout, {}, {})[0]
    assert set(sites.site) == {"tight"} and not inner._sited(layout, sites, "sound")
    hand = by_hand(written, "sat", chain)
    same = inner.widen(layout, sites, hand, layout, sites)
    assert all((same[name] == hand[name]).all() for name in hand)
    one = inner.Layout("sat", chain, sizes | {"tight": 1, "empty": 1})
    places = inner.sites_of("sat", shared.Sizes(2, 3, 4, 5, 1), one, {}, {})[0]
    assert set(places.site) == {"tight", "sound"} and inner._sited(one, places, "sound")
    with pytest.raises(ValueError, match="The group sound has sites in one of the two sizes"):
        inner.widen(layout, sites, hand, one, places)


def test_the_neurons_of_a_block_of_plain_have_no_sites(written):
    """`Chain.plain`: with digits as the sites, an `empty_cell` neuron of Sudoku is not the
    neuron of one digit. It has one weight for the candidates of a cell."""
    base = next(chain for chain in inner.CHAINS["sudoku"] if chain.name == "conflict")
    whole = inner.Chain("conflict", base.inner, base.taught, method="shared", sites="digits")
    chain = dataclasses.replace(whole, plain=("empty_cell",))
    sizes = inner.sizes_of(written, "sudoku")
    # Without `plain`, the two inner blocks learn as one block, and the hand-written weights
    # of `empty_cell` do not have one value in each class: no neuron of the digit 1 reads a
    # candidate of the digit 2.
    layout = inner.Layout("sudoku", whole, sizes)
    assert [block.name for block in layout.blocks] == ["empty_cell+no_place", "sound"]
    assert layout.plain == frozenset()
    sites = inner.sites_of("sudoku", SIZE, layout, {}, {})[0]
    tie = inner._ties(layout, sites, "cpu")[0]["empty_cell+no_place"]
    names = ("empty_cell", "no_place", "sound")
    hand = {name: trained.hand(written, "sudoku", block_of("sudoku", name)) for name in names}
    table = torch.as_tensor(layout.join(hand)["empty_cell+no_place"], dtype=torch.float32)
    assert not torch.equal(tie.first_of(table)[:16], table[:16])
    assert torch.equal(tie.first_of(table)[16:], table[16:])
    # With `plain`, `empty_cell` is a block of its own, and the hand-written weights of
    # each block have one value in each class.
    layout = inner.Layout("sudoku", chain, sizes)
    assert [block.name for block in layout.blocks] == ["empty_cell", "no_place", "sound"]
    assert layout.plain == {"empty_cell"} and layout.made == {"empty_cell", "no_place"}
    assert layout.pools == {"empty_cell": [("empty_cell",)], "no_place": [("no_place",)]}
    sites = inner.sites_of("sudoku", SIZE, layout, {}, {})[0]
    assert set(sites.site) == {"cand"} and sites.site["cand"].tolist() == [0, 1, 2, 3] * 16
    site, kind = inner._about(layout, sites, "empty_cell")
    assert site.tolist() == [-1] * 16 and kind.tolist() == list(range(16))
    site, kind = inner._about(layout, sites, "no_place")
    assert site.tolist() == [0, 1, 2, 3] * 12 and kind.tolist() == [n // 4 for n in range(48)]
    sited = [name for name in layout.width if inner._sited(layout, sites, name)]
    assert sited == ["cand", "no_place"]
    ties, apart, same = inner._ties(layout, sites, "cpu")
    # An `empty_cell` neuron has a weight for each of the 16 cells and for the threshold. A
    # `no_place` neuron reads the candidates of its digit: 16 cells. `sound` has a weight
    # for each `empty_cell` neuron and one for the 4 `no_place` neurons of a unit.
    assert {name: tie.classes for name, tie in ties.items()} == {
        "empty_cell": 16 * 17,
        "no_place": 12 * 17,
        "sound": 16 + 12 + 1,
    }
    empty, place, sound = (classes(ties, name) for name in ("empty_cell", "no_place", "sound"))
    assert (empty != 16 * 17).all() and len(set(empty[3, 20:24])) == 1
    assert empty[3, 20] != empty[3, 24] and empty[3, 20] != empty[4, 20]
    assert (place != 12 * 17).sum(axis=1).tolist() == [17] * 48
    assert place[5, 1] == place[6, 2] != place[5, 5] and place[5, 2] == 12 * 17
    assert len(set(sound[0, 16:20])) == 1 and len(set(sound[0, :16])) == 16
    # For the choices of the rounding, the neurons with no sites count as those of one site.
    assert apart["empty_cell"].tolist() == [0] * 16
    assert same["empty_cell"].tolist() == list(range(16))
    assert apart["no_place"].tolist() == [0, 1, 2, 3] * 12
    for block in layout.blocks:
        table = torch.as_tensor(trained.hand(written, "sudoku", block), dtype=torch.float32)
        assert torch.equal(ties[block.name].first_of(table), table)
    # The spare neurons of a block of `plain` are kinds of their own too.
    wide = inner.Layout("sudoku", chain, sizes, 2)
    more = inner._ties(wide, sites, "cpu")[0]
    assert more["empty_cell"].classes == 32 * 17 and more["no_place"].classes == 24 * 17
    assert more["sound"].classes == 32 + 24 + 1
    # A block of `plain` is an inner block with no other role, and its chain has no `fade`
    # and no `small`.
    for changes in ({"plain": ("sound",)}, {"plain": ("empty_cell",), "wide": ("empty_cell",)}):
        with pytest.raises(ValueError, match="The blocks of `plain` of the chain conflict"):
            inner.Layout("sudoku", dataclasses.replace(whole, **changes), sizes)
    for changes in ({"fade": 0.85}, {"small": SIZE}):
        with pytest.raises(ValueError, match="cannot have `fade` or `small`"):
            inner.Layout("sudoku", dataclasses.replace(chain, **changes), sizes)
    assert all(not one.plain for chains in inner.CHAINS.values() for one in chains)
    # `fade` as an option of `learn`, and a call of `widen`, are errors too.
    given = {name: np.zeros((2, layout.width[name]), dtype=np.float32) for name in layout.given}
    targets = {"sound": np.zeros((2, 1), dtype=np.float32)}
    options = {"sites": sites, "units": "outputs", "stages": True, "cycles": 0, "device": "cpu"}
    with pytest.raises(ValueError, match="`plain`.* has no `fade`"):
        inner.learn(layout, given, targets, fade=0.85, **options)
    hand = {block.name: trained.hand(written, "sudoku", block) for block in layout.blocks}
    with pytest.raises(ValueError, match="`plain`.* has one size only"):
        inner.widen(layout, sites, hand, layout, sites)


def causes_of(order):
    """Return the causes of a conflict of a Sudoku, each as the list of its candidates in
    the order of the model: the candidates of a cell, and those of a digit in the cells of a
    row, of a column and of a box. The causes are in the order of their candidates."""
    side = order**2
    units = [[row * side + column for column in range(side)] for row in range(side)]
    units += [[row * side + column for row in range(side)] for column in range(side)]
    for box in range(side):
        top, left = order * (box // order), order * (box % order)
        units.append([(top + i) * side + left + j for i in range(order) for j in range(order)])
    causes = [[cell * side + digit for digit in range(side)] for cell in range(side * side)]
    for unit in units:
        causes += [sorted(cell * side + digit for cell in unit) for digit in range(side)]
    return sorted(causes)


@pytest.fixture(scope="module")
def conflict(written, roles):
    """The chain `conflict` of Sudoku of the small model for the method `shared`: the layout
    of its training, the examples, the teacher, and what the search for its sites gives."""
    layout = shared_layout(written, "sudoku", spare=4, name="conflict")
    given, targets = inner.examples(layout, roles["sudoku"])
    ask = inner.teacher("sudoku", SIZE, layout)
    found = inner._cause_sites(layout, given, targets, ask, device="cpu")
    return types.SimpleNamespace(layout=layout, given=given, targets=targets, ask=ask, found=found)


def members_of(sites, name="cand"):
    """Return the neurons of a group of each site, for sites with tables (`inner.Sites`)."""
    table, count = np.asarray(sites.site[name]), len(sites.spots)
    return [np.flatnonzero((table == number).any(axis=1)).tolist() for number in range(count)]


def test_the_causes_of_a_conflict_come_from_the_teacher(conflict, written):
    """The sites "causes": a site is a set of candidates, and `sound` is 0 if each of them
    is 0. The search finds the 16 cells, and the 12 rows, columns and boxes with each of
    the 4 digits, from the examples and from the answers of the teacher."""
    layout, given, targets, ask = conflict.layout, conflict.given, conflict.targets, conflict.ask
    assert shared_chain("sudoku", "conflict").sites == "causes"
    assert [block.name for block in layout.blocks] == ["empty_cell+no_place", "sound"]
    sites, more, goals, facts = conflict.found
    assert facts == {"sites": 64, "asked": facts["asked"], "made": 64 * 5}
    # The teacher gets the two ends, the random states, the states of the walks and the
    # states of the check.
    assert facts["asked"] > 2 + 65_536 + 64 * 5
    expected = causes_of(2)
    assert len(expected) == 16 + 12 * 4 and members_of(sites) == expected
    assert sites.spots.tolist() == [[number] for number in range(64)]
    assert set(sites.site) == set(sites.kind) == {"cand"}
    # A candidate is in 4 causes: its cell, and its row, its column and its box with its
    # digit. Its kind in a cause is its number among the candidates of the cause.
    site, kind = sites.site["cand"], sites.kind["cand"]
    assert site.shape == kind.shape == (64, 4) and (site >= 0).all()
    assert all(len(set(line)) == 4 for line in site.tolist())
    for number, cause in enumerate(expected):
        for place, neuron in enumerate(cause):
            assert kind[neuron, site[neuron].tolist().index(number)] == place
    # `sites_of` gives the same sites for the name of the chain.
    same = inner.sites_of("sudoku", SIZE, layout, given, targets, device="cpu")
    assert (same[0].site["cand"] == site).all() and (same[0].kind["cand"] == kind).all()
    assert same[3] == facts
    # The states of the check are the last examples, with the answers of the teacher: a
    # cause alone is a conflict, and with one of its candidates there is none.
    made = facts["made"]
    assert len(more["cand"]) == len(goals["sound"]) == len(given["cand"]) + made
    assert (more["cand"][:-made] == given["cand"]).all()
    assert (goals["sound"][:-made] == targets["sound"]).all()
    assert goals["sound"].dtype == targets["sound"].dtype
    assert more["cand"].dtype == given["cand"].dtype
    last = more["cand"][-made:].reshape(64, 5, 64)
    for number, cause in enumerate(expected):
        assert np.flatnonzero(last[number, 0] == 0).tolist() == cause
        gone = [np.flatnonzero(state == 0).tolist() for state in last[number, 1:]]
        assert gone == [[n for n in cause if n != neuron] for neuron in cause]
    assert goals["sound"][-made:].reshape(64, 5).tolist() == [[0, 1, 1, 1, 1]] * 64
    assert (ask({"cand": more["cand"][-made:]})["sound"] == goals["sound"][-made:]).all()
    # Other random walks give the same sites.
    find = inner._cause_sites
    again = find(layout, given, targets, ask, seed=7, device="cpu", walks=5)[0]
    assert (again.site["cand"] == site).all() and (again.kind["cand"] == kind).all()
    # With the neurons in a secret random order, the causes are still the cells and the
    # units with a digit.
    rng = np.random.default_rng(5)
    order = rng.permutation(64)

    def secret(values):
        real = np.zeros_like(values["cand"])
        real[:, order] = values["cand"]
        return ask({"cand": real})

    hidden = find(layout, {"cand": given["cand"][:, order]}, targets, secret, device="cpu")[0]
    assert sorted(sorted(order[cause].tolist()) for cause in members_of(hidden)) == expected
    # The random states give the causes too. With the examples with no conflict only, the
    # search finds each cause. With no random states, no walk can start.
    calm = np.asarray(targets["sound"]).ravel() == 1
    part = {"cand": given["cand"][calm]}, {"sound": targets["sound"][calm]}
    assert 100 < calm.sum() < len(calm)
    alone = find(layout, *part, ask, device="cpu")
    assert (alone[0].site["cand"] == site).all() and alone[3]["sites"] == 64
    none = find(layout, *part, ask, device="cpu", random=0)
    assert none[0] is None and none[1] is part[0] and none[2] is part[1]
    text = "No example and no random state has a target of 0: no walk can start."
    assert none[3]["failed"] == text
    assert none[3]["asked"] == 2
    # With the examples and no random states, the search finds each cause too.
    plain = find(layout, given, targets, ask, device="cpu", random=0)
    assert (plain[0].site["cand"] == site).all() and plain[3]["asked"] < 65_536


def test_a_search_for_causes_that_fails_says_why(conflict, written):
    """The search has no sites if the target is not the one of a rule of causes, or if the
    causes do not fit the model."""
    layout, given, targets, ask = conflict.layout, conflict.given, conflict.targets, conflict.ask
    find = inner._cause_sites

    def failed(*arguments, **named):
        sites, same_given, same_targets, facts = find(*arguments, device="cpu", **named)
        assert sites is None and same_given is arguments[1] and same_targets is arguments[2]
        assert facts["sites"] == facts["made"] == 0
        return facts["failed"]

    # A target that is 1 in each state.
    def always(values):
        return {"sound": np.ones((len(values["cand"]), 1), dtype=np.int8)}

    text = "The neuron with a target is not 1 with each given neuron at 1"
    assert failed(layout, given, always(given), always) == f"{text}, and 0 with each at 0."

    # A target that is 1 if 32 or more of the 64 candidates are there: each set of 33
    # candidates is a cause, and the model has 64 places.
    def half(values):
        count = np.asarray(values["cand"]).sum(axis=1, keepdims=True)
        return {"sound": (count >= 32).astype(np.int8)}

    text = "There are more causes than places for inner neurons."
    assert failed(layout, given, half(given), half) == text

    # A target that is 0 if the first candidate is 0, or if each of the 7 candidates after
    # it is 0: the causes have 1 and 7 candidates.
    def two(values):
        there = np.asarray(values["cand"])
        both = there[:, 0] * there[:, 1:8].any(axis=1)
        return {"sound": both.reshape(-1, 1).astype(np.int8)}

    text = "The causes do not have the same number of neurons."
    assert failed(layout, given, two(given), two) == text

    # A target that reads the first cell only: no cause has the other candidates.
    def first(values):
        there = np.asarray(values["cand"])[:, :4].any(axis=1, keepdims=True)
        return {"sound": there.astype(np.int8)}

    assert failed(layout, given, first(given), first) == "A given neuron is in no cause."

    # A target that is 0 if a candidate that is not the last one is 0 while the last one is
    # there: no rule of causes, because a candidate that comes makes a conflict. The sets
    # at the ends of the walks then do not fit the states, or they do not fit the model.
    def odd(values):
        there = np.asarray(values["cand"])
        fine = there[:, :63].all(axis=1) | (there[:, 63] == 0) & there.any(axis=1)
        return {"sound": fine.reshape(-1, 1).astype(np.int8)}

    assert failed(layout, given, odd(given), odd) in (
        "A cause is 0 in a state with a target of 1.",
        "The causes do not have the same number of neurons.",
        "A state with one cause alone does not have the target of the causes.",
        "There are more causes than places for inner neurons.",
    )

    # A target of another form in one state, which only a walk gets. Each candidate alone
    # is a cause, but the state with the first candidate and no other has no conflict. The
    # examples are the state with no candidate, 2,000 times, and each state with one
    # candidate gone. Of 2,000 walks from the first state, one starts with the first
    # candidate: the answer of the teacher for this state does not fit the causes.
    def but_one(values):
        there = np.asarray(values["cand"])
        count = there.sum(axis=1)
        fine = (count == 64) | (count == 1) & (there[:, 0] == 1)
        return {"sound": fine.reshape(-1, 1).astype(np.int8)}

    kind = given["cand"].dtype
    gone = (~np.eye(64, dtype=bool)).astype(kind)
    states = {"cand": np.concatenate([np.zeros((2000, 64), dtype=kind), gone])}
    text = "A cause is 0 in a state with a target of 1."
    assert failed(layout, states, but_one(states), but_one, random=0, walks=4096) == text
    # With the states with one candidate gone only, no walk gets this state. The search
    # then has its 64 sites: it does not prove the form of the target in other states.
    states = {"cand": gone}
    found = find(layout, states, but_one(states), but_one, device="cpu", random=0)
    assert members_of(found[0]) == [[neuron] for neuron in range(64)]
    assert found[3] == {"sites": 64, "asked": 2 + 64 + 64 * 2, "made": 64 * 2}
    # The walks go one or more at a time.
    with pytest.raises(ValueError, match="needs one walk or more at a time"):
        find(layout, given, targets, ask, device="cpu", walks=0)
    # The inner groups of the training must have a whole number of neurons for each cause:
    # with 2 times the places, `empty_cell` has 32 neurons for 64 causes.
    small = shared_layout(written, "sudoku", spare=2, name="conflict")
    text = "An inner group does not have a whole number of neurons for each cause."
    assert failed(small, given, targets, ask) == text
    # Outputs and targets that are not 0 and 1.
    with pytest.raises(ValueError, match="needs outputs and targets of 0 and 1"):
        find(layout, {"cand": given["cand"] * 2}, targets, ask, device="cpu")
    # The search is for a chain with one given group and one neuron with a target.
    with pytest.raises(ValueError, match="its causes cannot be found"):
        find(shared_layout(written, "maze"), {}, {}, None)
    with pytest.raises(ValueError, match="does not have one neuron with a target"):
        find(shared_layout(written, "sudoku", loose=()), {}, {}, None)
    # Only Sudoku has these sites.
    with pytest.raises(ValueError, match="The task sat has no sites `causes`"):
        inner.sites_of("sat", SIZE, shared_layout(written, "sat", sites="causes"), {}, {})


def test_a_given_neuron_can_be_in_more_than_one_site(conflict, written):
    """`Sites` with a table for a group: an inner neuron reads the given neurons of its own
    site, and a weight has the kind of the given neuron in this site."""
    layout, sites = conflict.layout, conflict.found[0]
    expected = causes_of(2)
    site, kind = inner._about(layout, sites, "cand", many=True)
    assert site is not None and site.shape == kind.shape == (64, 4)
    # The inner neurons: 1 kind of `empty_cell` and 3 kinds of `no_place` in each site.
    assert layout.width["empty_cell"] == 64 and layout.width["no_place"] == 192
    assert inner._about(layout, sites, "empty_cell")[0].tolist() == list(range(64))
    assert inner._about(layout, sites, "no_place")[1].tolist() == [n // 64 for n in range(192)]
    ties, apart, same = inner._ties(layout, sites, "cpu")
    # A block of `tight` has neurons with weights for the places of the model only. The
    # model has fewer places of a group than sites here: no neuron would have a weight.
    names = ("empty_cell", "no_place")
    narrow = shared_layout(written, "sudoku", spare=4, name="conflict", tight=names)
    with pytest.raises(ValueError, match="places in the model: fewer than the 64 sites"):
        inner._ties(narrow, sites, "cpu")
    # A kind has a weight for each of the 4 candidates of a cause and one for the threshold.
    # `sound` has a weight for each kind, and its threshold.
    assert {name: tie.classes for name, tie in ties.items()} == {
        "empty_cell+no_place": 4 * (4 + 1),
        "sound": 4 + 1,
    }
    inside, none = classes(ties, "empty_cell+no_place"), 4 * (4 + 1)
    assert inside.shape == (256, 65)
    for line in range(256):
        cause = expected[line % 64]
        assert np.flatnonzero(inside[line, :64] != none).tolist() == cause
        assert inside[line, 64] != none
        # The same classes in each site, in the order of the candidates of the cause.
        assert inside[line, cause].tolist() == inside[line - line % 64, expected[0]].tolist()
        assert len(set(inside[line, cause])) == 4
    assert len({inside[line, 64] for line in range(256)}) == 4
    assert inside[0, 64] == inside[63, 64] != inside[64, 64]
    assert apart["empty_cell+no_place"].tolist() == list(range(64)) * 4
    assert same["empty_cell+no_place"].tolist() == [line // 64 for line in range(256)]
    top = classes(ties, "sound")
    assert top.shape == (1, 257) and len(set(top[0, :64])) == 1 and len(set(top[0])) == 5
    # The rule by hand, with one kind of neuron: a neuron of each cause reads each of its
    # candidates with -1 and has a threshold of 1, and `sound` reads each with -1.
    tables = {"empty_cell+no_place": np.zeros((256, 65)), "sound": np.zeros((1, 257))}
    for number, cause in enumerate(expected):
        tables["empty_cell+no_place"][64 + number, cause] = -1
        tables["empty_cell+no_place"][64 + number, 64] = 1
    tables["sound"][0, 64:128], tables["sound"][0, 256] = -1, 1
    for name, table in tables.items():
        table = torch.as_tensor(table, dtype=torch.float32)
        assert torch.equal(ties[name].first_of(table), table)
    whole = {name: table.astype(np.int64) for name, table in tables.items()}
    _, given, targets, _ = conflict.found
    assert inner.wrong(layout, whole, given, targets, "cpu") == 0
    # The 64 neurons go to the places of the two blocks of the model.
    narrow, in_use = inner._narrow(layout, whole)
    assert in_use == {"empty_cell+no_place": 64}
    assert inner.wrong(layout.narrow(), narrow, given, targets, "cpu") == 0
    parts = layout.narrow().split(narrow)
    assert parts["empty_cell"].shape == (16, 65) and parts["no_place"].shape == (48, 65)
    # A weight of another site is no weight: with one, the classes take it away.
    bad = torch.as_tensor(tables["empty_cell+no_place"], dtype=torch.float32)
    other = next(n for n in range(64) if n not in expected[0])
    bad[64, other] = -1
    assert ties["empty_cell+no_place"].first_of(bad)[64, other] == 0
    # A caller that does not read tables gets an error, and so does a block of `alike`.
    with pytest.raises(ValueError, match="group cand are in more than one site"):
        inner._about(layout, sites, "cand")
    alike = shared_layout(written, "sudoku", spare=4, name="conflict", alike=("empty_cell",))
    with pytest.raises(ValueError, match="group cand are in more than one site"):
        inner._ties(alike, sites, "cpu")
    # A block of `wide` reads other sites, and a neuron of a block of `plain` has no site:
    # they cannot read such a group.
    for changes in ({"wide": ("empty_cell", "no_place")}, {"plain": ("empty_cell", "no_place")}):
        other = shared_layout(written, "sudoku", spare=4, name="conflict", **changes)
        with pytest.raises(ValueError, match="reads a group whose neurons are in more than one"):
            inner._ties(other, sites, "cpu")
    # A neuron that gets its site from examples of two states gets one site.
    with pytest.raises(ValueError, match="`late` has no neuron in more than one site"):
        inner.late_sites("sudoku", layout, sites, None, None, None, SIZE)
    # A neuron is in a site one time, and the tables have the form of the group.
    twice = inner.Sites(sites.spots, {"cand": site.copy()}, {"cand": kind.copy()})
    twice.site["cand"][5, 1] = twice.site["cand"][5, 0]
    with pytest.raises(ValueError, match="A neuron of the group cand is in one site two times"):
        inner._ties(layout, twice, "cpu")
    short = inner.Sites(sites.spots, {"cand": site[:60]}, {"cand": kind[:60]})
    with pytest.raises(ValueError, match="do not have a number for each neuron of cand"):
        inner._ties(layout, short, "cpu")
    # A neuron with fewer sites has -1 in the rest of its line: it has fewer weights.
    fewer = inner.Sites(sites.spots, {"cand": site.copy()}, {"cand": kind.copy()})
    gone = int(fewer.site["cand"][5, 3])
    fewer.site["cand"][5, 3] = fewer.kind["cand"][5, 3] = -1
    less = classes(inner._ties(layout, fewer, "cpu")[0], "empty_cell+no_place")
    assert less[gone, 5] == none and (less[gone] != none).sum() == 4
    assert (less[np.arange(256) % 64 != gone] == inside[np.arange(256) % 64 != gone]).all()


def test_a_weight_from_a_given_neuron_stays_at_zero_or_below(
    conflict, guess, written, monkeypatch
):
    """`below` of `learn`: a weight of an inner neuron from a given neuron is not above 0,
    from the first weights on, and also when an idle neuron gets new weights."""
    layout, (sites, given, targets, _) = conflict.layout, conflict.found
    names = inspect.signature(inner.learn).parameters
    assert list(names)[-3:] == ["inhibit", "per_weight", "below"]
    assert names["below"].default is False
    assert dict(shared_chain("sudoku", "conflict").options)["below"] is True
    options = {name: value for name, value in inner.SHARED.items() if name != "tries"}
    options |= {"steps": 6, "calm": 2, "harden": 2, "batch": 64, "check": 100, "device": "cpu"}
    options |= {"give_up": 0.0, "sites": sites, "inhibit": True, "again": 2}
    used = []

    class Far(torch.optim.Adam):
        """An optimizer that keeps the weights of each step, and then throws each weight
        of an inner neuron to 5 and each other weight to 0: each inner neuron is idle."""

        def step(self, *given, **named):
            tables = [table for group in self.param_groups for table in group["params"]]
            used.append([table.detach().clone() for table in tables])
            result = super().step(*given, **named)
            with torch.no_grad():
                for table in tables:
                    table.fill_(5.0 if len(table) > 1 else 0.0)
            return result

    class Stop(Exception):
        """The end of the search: the stages do not run with such weights."""

    def stop(*given, **named):
        raise Stop

    def weights(below):
        used.clear()
        with monkeypatch.context() as patch:
            patch.setattr(torch.optim, "Adam", Far)
            patch.setattr(inner, "_units", stop)
            with pytest.raises(Stop):
                inner.learn(layout, given, targets, below=below, **options)
        # The weights of the inner block for the candidates and for the threshold, in each
        # step of the search.
        return [step[0][:, :64] for step in used[:6]], [step[0][:, 64] for step in used[:6]]

    inputs, thresholds = weights(True)
    # The first weights, and the new weights of the idle neurons after 2 and 4 steps: none
    # is above 0, and some are below it. A weight has a value only in the cause of its
    # neuron.
    for step in (0, 2, 4):
        assert inputs[step].max() == 0 and (inputs[step] < 0).sum() == 256 * 4
        assert (thresholds[step] != 5).all()
    # After a step that threw them to 5, the limit made them 0. The threshold has no limit.
    for step in (1, 3, 5):
        assert (inputs[step] == 0).all() and (thresholds[step] == 5).all()
    # Without the option, the weights have both signs and no limit.
    inputs, thresholds = weights(False)
    for step in (0, 2, 4):
        assert inputs[step].min() < 0 < inputs[step].max()
    for step in (1, 3, 5):
        assert (inputs[step] == 5).all()
    # A block of `alike` counts the given neurons of a site with a weight that is not below
    # 0: its chain has no `below`.
    cells = inner._found_sites(guess.layout, guess.given, guess.targets, guess.ask)[0]
    alike = shared_layout(written, "sudoku", loose=())
    assert alike.chain.alike == ("counters",)
    zeros = {name: np.zeros((2, alike.width[name]), dtype=np.float32) for name in alike.given}
    goals = {"branch": np.zeros((2, alike.width["branch"]), dtype=np.float32)}
    few = options | {"sites": cells, "below": True, "inhibit": False}
    with pytest.raises(ValueError, match="A chain with a block of `alike` has no `below`"):
        inner.learn(alike, zeros, goals, **few)


def test_the_method_shared_solves_the_chain_conflict_of_sudoku(written):
    """The chain `conflict` of Sudoku, trained on the CPU: the sites are the causes that the
    search finds with the teacher, and each cause gets one inner neuron."""
    chain = shared_chain("sudoku", "conflict")
    assert chain.sites == "causes" and chain.plain == () and chain.tries is None
    assert dict(chain.options) == {"rate": 0.003, "again": 1000, "inhibit": True, "below": True}
    few = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
    few |= {"harden": 1500, "batch": 1024, "device": "cpu", "seed": 2}
    learned, (fact,) = inner.train(SIZE, written, ("sudoku",), {"sudoku": (chain,)}, **few)
    assert (fact["chain"], fact["method"]) == ("conflict", "shared")
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["sites"] == 64 and fact["made"] == 64 * 5 and fact["asked"] > 65_536
    assert fact["in_use"] == fact["places"] == {"empty_cell+no_place": 64}
    assert fact["examples"] > 40_000 and fact["test_examples"] > 8_000
    # A training can fail: the next one has other first weights.
    assert 1 <= len(fact["tried"]) <= inner.SHARED["tries"]
    assert fact["tried"][-1] == {"seed": fact["tried"][-1]["seed"], "fits": True, "wrong": 0}
    assert not any(one["fits"] and one.get("wrong") == 0 for one in fact["tried"][:-1])
    assert set(learned) == {("sudoku", name) for name in ("empty_cell", "no_place", "sound")}
    empty, place, sound = (learned["sudoku", name] for name in ("empty_cell", "no_place", "sound"))
    assert empty.shape == (16, 65) and place.shape == (48, 65) and sound.shape == (1, 65)
    # Each inner neuron is the neuron of one cause, and each cause has one: the weights are
    # those of the hand-written rule, with the neurons in other places. A place of
    # `empty_cell` can have the neuron of a row with a digit.
    both = np.concatenate([empty, place])
    assert (both[:, 64] == 1).all() and set(np.unique(both[:, :64])) == {-1, 0}
    assert sorted(np.flatnonzero(line[:64]).tolist() for line in both) == causes_of(2)
    assert sound.tolist() == [[-1] * 64 + [1]]
    # The model with these weights does what the hand-written model does.
    hand = {name: trained.hand(written, "sudoku", block_of("sudoku", name)) for name in ("sound",)}
    assert (sound == hand["sound"]).all()


def answer_chain(name):
    return next(chain for chain in inner.ANSWER_CHAINS["sudoku"] if chain.name == name)


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def test_the_chains_of_a_run_with_answers():
    """`ANSWER_CHAINS`: the chains of the method "shared", with puzzles and their answers as
    the source of the three chains of Sudoku. Each other chain keeps the teacher, and so
    does each chain of the two other sets."""
    assert inner.SOURCES == ("teacher", "answers")
    assert inner.ANSWER_ROLES == ("cand", "recall", "decide", "naked", "causes", "sound")
    assert inner.GUESS_ROLES == ("pick", "branch") and inner.ANSWER_SITES == {"guess": "cells"}
    assert set(inner.ANSWER_CHAINS) == set(inner.SHARED_CHAINS) == set(trained.TASKS)
    sources = {}
    for task in trained.TASKS:
        pairs = zip(inner.ANSWER_CHAINS[task], inner.SHARED_CHAINS[task], strict=True)
        for chain, base in pairs:
            assert base.source == "teacher" and chain_of(task, chain.name).source == "teacher"
            # The chain `guess` has the cells as its sites: the teacher finds no sites.
            assert dataclasses.replace(chain, source="teacher", sites=base.sites) == base
            assert chain.sites == base.sites or (task, chain.name) == ("sudoku", "guess")
            sources[task, chain.name] = chain.source
    assert sources == {
        ("sudoku", "guess"): "answers",
        ("sudoku", "writes"): "answers",
        ("sudoku", "conflict"): "answers",
        ("maze", "moves"): "teacher",
        ("sat", "values"): "teacher",
        ("sat", "conflict"): "teacher",
    }
    assert {kind: chains for kind, (chains, _) in inner.RUNS.items()} == {
        "plain": inner.CHAINS,
        "shared": inner.SHARED_CHAINS,
        "answers": inner.ANSWER_CHAINS,
    }
    # The sites of the three chains need no question to the teacher: the order of the
    # neurons gives those of `writes` and of `guess`, and the causes are those of
    # `conflict`.
    assert answer_chain("writes").sites == "digits" and answer_chain("conflict").sites == "causes"
    assert answer_chain("guess").sites == "cells" and shared_chain("sudoku", "guess").sites is None
    assert set(inner.ANSWER_TWO) == set(inner.TWO_STATES) == {("sudoku", "branch")}


def test_the_puzzles_of_the_data_file(monkeypatch):
    """`answers.puzzles_of` for 81 cells: puzzles of the first half of `data/train.csv` for a
    training, and of the second half for its check. `answers.dataset_lines` chooses them,
    and it does not read the file. The file of this test is made up, with 1,000 puzzles."""
    lines = np.arange(1000 * 81).reshape(1000, 9, 9)
    file, seen = types.SimpleNamespace(clues=lines, solutions=-lines), []
    monkeypatch.setattr(answers.data, "TRAIN_PUZZLES", 1000)
    monkeypatch.setattr(answers.data, "load_train", lambda path: seen.append(path) or file)
    quiz, grids = answers.puzzles_of(3, 40, seed=5)
    assert quiz.shape == grids.shape == (40, 81) and (grids == -quiz).all()
    chosen = quiz[:, 0] // 81
    assert (quiz == lines[chosen].reshape(40, 81)).all()
    assert (chosen == answers.dataset_lines(40, 5, 0, 500)).all()
    assert chosen.max() < 500 and (np.diff(chosen) > 0).all()
    fresh, _ = answers.puzzles_of(3, 40, seed=5, fresh=True)
    assert (fresh[:, 0] // 81 == answers.dataset_lines(40, 5, 500, 1000)).all()
    assert (fresh[:, 0] // 81).min() >= 500
    assert seen == [answers.TRAIN_FILE] * 2
    assert answers.TRAIN_FILE == REPO_DIR / "data" / "train.csv"
    # Another seed has other puzzles. Each puzzle is chosen once at most.
    assert not (answers.dataset_lines(40, 6, 0, 500) == chosen).all()
    assert answers.dataset_lines(500, 1, 0, 500).tolist() == list(range(500))
    with pytest.raises(ValueError):
        answers.dataset_lines(501, 1, 0, 500)
    assert len(seen) == 2
    with pytest.raises(ValueError, match="a Sudoku of 16 or of 81 cells"):
        answers.puzzles_of(4, 10, seed=0)


@pytest.fixture(scope="module")
def lesson_of_answers():
    """The states of a training of the small model with no teacher, and those of its test."""
    roles, causes, facts = inner.answer_states(SIZE, 200, 3000, 1000, seed=3)
    fresh, same, check = inner.answer_states(SIZE, 40, 600, 200, seed=3, causes=causes)
    assert same is causes
    return types.SimpleNamespace(roles=roles, causes=causes, facts=facts, fresh=fresh, check=check)


def test_the_states_of_a_training_with_no_teacher(lesson_of_answers, monkeypatch):
    """`answer_states`: puzzles and their answers give the causes of a conflict, the states
    and the roles. The rule function of the teacher says the same of each state, and the
    function does not call it."""
    mine = lesson_of_answers
    assert mine.causes == causes_of(2) == answers.known_causes(2)
    # The seeds of the states of a check are 5 higher: its states with few candidates, the
    # last ones, are those of `sudoku_few` with the seed 3 + 5 + 3, and not 3 + 3.
    for roles, count, seed in ((mine.roles, 1000, 3 + 3), (mine.fresh, 200, 3 + 5 + 3)):
        few = inner.sudoku_few(count, 2, seed)["alive"].reshape(count, -1)
        assert np.array_equal(np.asarray(roles["cand"])[-count:] > 0, few)
    few = inner.sudoku_few(200, 2, 3 + 3)["alive"].reshape(200, -1)
    assert not np.array_equal(np.asarray(mine.fresh["cand"])[-200:] > 0, few)
    assert mine.facts == {
        "answers": 200,
        "distinct": mine.facts["distinct"],
        "pairs_apart": 320,
        "steps": mine.facts["steps"],
        "causes": 64,
        "sizes": [4],
        "known": True,
        "states": 4000,
    }
    assert 50 < mine.facts["distinct"] <= 200 and mine.facts["steps"] >= 64
    assert mine.check == {"answers": 40, "misfits": 0, "states": 800}
    for roles, count in ((mine.roles, 4000), (mine.fresh, 800)):
        assert tuple(roles) == inner.ANSWER_ROLES
        shapes = {name: table.shape for name, table in roles.items()}
        assert shapes == {name: (count, 1 if name == "sound" else 64) for name in roles}
        assert all(table.dtype == np.int8 for table in roles.values())
        tables = [roles[name].reshape(count, 16, 4) for name in ("cand", "recall", "decide")]
        taught = trained.sudoku_roles(*tables, order=2)
        for name in inner.ANSWER_ROLES:
            assert (roles[name] == taught[name]).all(), name
        # States with a conflict and without one, with clues and with a guess, and
        # candidates that more than one cause removes.
        assert 0.1 < roles["sound"].mean() < 0.9 and roles["causes"].max() > 1
        assert 0 < roles["recall"].any(axis=1).mean() < 0.2
        assert 0.2 < roles["decide"].any(axis=1).mean() < 0.4
    # The seeds of the states: the seed of the function and 1, 2 and 3 more for the random
    # states, their marks and the states with few candidates. The states of a check have
    # 5 more each, and its puzzles are made with another seed.
    quiz, grids = answers.puzzles_of(2, 200, 3)
    fresh_quiz, fresh_grids = answers.puzzles_of(2, 40, 3, fresh=True)
    assert not {tuple(line) for line in quiz} & {tuple(line) for line in fresh_quiz}
    assert answers.misfits(fresh_grids, mine.causes, 2) == 0
    sets = (
        (mine.roles, quiz, grids, 3000, 1000, 3),
        (mine.fresh, fresh_quiz, fresh_grids, 600, 200, 3 + 5),
    )
    for roles, some, their, random, few, start in sets:
        alive, _ = answers.random_states(some, their, 2, random, start + 1)
        recall, decide = answers.marks(random, 2, start + 2)
        sparse = inner.sudoku_few(few, 2, start + 3)
        for name, first, last in (
            ("cand", alive, sparse["alive"]),
            ("recall", recall, sparse["recall"]),
            ("decide", decide, sparse["decide"]),
        ):
            assert (roles[name][:random] == first.reshape(random, -1)).all(), name
            assert (roles[name][random:] == last.reshape(few, -1)).all(), name
    assert not (mine.fresh["cand"][:600] == mine.roles["cand"][:600]).all()
    assert not (mine.fresh["cand"][600:] == mine.roles["cand"][3000:3200]).all()
    # `train` gets its states from `_answer_lesson`: the same ones, with a fifth as many
    # other puzzles and states for the test, and the seeds of a check.
    lesson = inner._answer_lesson(SIZE, 200, 3000, 1000, 3)
    assert lesson["causes"] == mine.causes and lesson["first"] is None
    assert set(lesson) == {"roles", "fresh", "causes", "facts", "first"}
    assert lesson["facts"] == mine.facts | {"check": mine.check}
    for name in inner.ANSWER_ROLES:
        assert (lesson["roles"][name] == mine.roles[name]).all(), name
        assert (lesson["fresh"][name] == mine.fresh[name]).all(), name
    # A test has one state or more: a random one, or one with few candidates.
    least = inner._answer_lesson(SIZE, 200, 3, 4, 3)["fresh"]
    alive, _ = answers.random_states(fresh_quiz, fresh_grids, 2, 1, 3 + 5 + 1)
    assert least["cand"].shape == (1, 64) and (least["cand"] == alive.reshape(1, -1)).all()
    least = inner._answer_lesson(SIZE, 200, 0, 4, 3)["fresh"]
    sparse = inner.sudoku_few(1, 2, 3 + 5 + 3)["alive"]
    assert least["cand"].shape == (1, 64) and (least["cand"] == sparse.reshape(1, -1)).all()
    # The states of a check are drawn again, and they are not all new: a state with few
    # candidates of the check can be one of the training (here the state with none).
    rows = {name: mine.roles[name][3024] for name in ("cand", "recall", "decide")}
    assert all((mine.fresh[name][654] == row).all() for name, row in rows.items())
    assert not rows["cand"].any()
    # The states with few candidates need no puzzle, and the teacher has the same ones for
    # these numbers and this seed (`states_of`): their targets are made in two ways.
    taught = inner.states_of("sudoku", SIZE, 2, 50, 1000, 3)
    assert (taught["cand"][-1000:] == mine.roles["cand"][3000:]).all()
    assert (taught["sound"][-1000:] == mine.roles["sound"][3000:]).all()
    assert not (taught["cand"][:50] == mine.roles["cand"][:50]).all()
    # The first third of the random states fits the answer of its puzzle: no conflict.
    hot = answers.one_hot(grids, 4).reshape(len(grids), -1)
    random = mine.roles["cand"][:3000]
    fits = [(random[number] >= hot).all(axis=1).any() for number in range(0, 3000, 3)]
    assert all(fits) and mine.roles["sound"][:3000:3].all()

    # No function of the teacher runs: not its roles, and not a search.
    for name in ("sudoku_roles", "roles_of", "search_states", "sudoku_steps", "sudoku_random"):
        monkeypatch.setattr(trained, name, no_teacher)
    again, causes, facts = inner.answer_states(SIZE, 200, 3000, 1000, seed=3)
    assert causes == mine.causes and facts == mine.facts
    assert all((again[name] == mine.roles[name]).all() for name in inner.ANSWER_ROLES)
    # The roles are made in parts: the size of a part changes nothing. A part has fewer
    # states if there are many causes: `ANSWER_PAIRS` pairs of a state and a cause at most.
    again, _, _ = inner.answer_states(SIZE, 200, 3000, 1000, seed=3, part=700)
    assert all((again[name] == mine.roles[name]).all() for name in inner.ANSWER_ROLES)
    sizes, real = [], answers.cause_roles

    def cause_roles(cand, *given, **named):
        sizes.append(len(cand))
        return real(cand, *given, **named)

    monkeypatch.setattr(answers, "cause_roles", cause_roles)
    again, _, _ = inner.answer_states(SIZE, 200, 3000, 1000, seed=3)
    assert sizes == [4000] and inner.ANSWER_PAIRS == 2**25
    monkeypatch.setattr(inner, "ANSWER_PAIRS", 64 * 900)
    sizes.clear()
    again, _, _ = inner.answer_states(SIZE, 200, 3000, 1000, seed=3)
    assert sizes == [900, 900, 900, 900, 400]
    assert all((again[name] == mine.roles[name]).all() for name in inner.ANSWER_ROLES)
    monkeypatch.setattr(inner, "ANSWER_PAIRS", 1)
    sizes.clear()
    inner.answer_states(SIZE, 200, 3, 2, seed=3)
    assert sizes == [1] * 5
    monkeypatch.undo()
    other, _, _ = inner.answer_states(SIZE, 200, 3000, 1000, seed=4)
    assert not (other["cand"] == mine.roles["cand"]).all()
    # Only random states, and only states with few candidates.
    for random, few in ((300, 0), (0, 300)):
        roles, _, facts = inner.answer_states(SIZE, 200, random, few, seed=3)
        assert facts["states"] == len(roles["cand"]) == 300
    # Causes that are not those of the answers: the answers of the check do not fit them.
    wrong = [[0, 1, 2, 4], *mine.causes[1:]]
    _, _, check = inner.answer_states(SIZE, 40, 60, 20, seed=3, causes=wrong)
    assert check["answers"] == 40 and check["misfits"] > 0
    # Too few answers: a candidate is in none of them.
    with pytest.raises(answers.TooFew, match="A candidate is in no answer"):
        inner.answer_states(SIZE, 3, 30, 10, seed=3)
    assert issubclass(answers.TooFew, ValueError)
    for random, few in ((0, 0), (-1, 5), (5, -1)):
        with pytest.raises(ValueError, match="needs a random state or a state with few"):
            inner.answer_states(SIZE, 200, random, few, seed=3)


def test_the_causes_of_the_answers_are_the_sites_of_a_chain(
    conflict, lesson_of_answers, written, monkeypatch
):
    """`_answer_sites`: the causes that the answers give are the sites of the chain
    `conflict`, in the form of the search with the teacher, and the teacher gets no
    question."""
    layout, causes = conflict.layout, lesson_of_answers.causes
    given, targets = inner.examples(layout, lesson_of_answers.roles)
    assert set(given) == {"cand"} and set(targets) == {"sound"}
    sites, more, goals, facts = inner._answer_sites(layout, given, targets, causes)
    assert facts == {"sites": 64, "asked": 0, "made": 64 * 5}
    theirs, their_more, their_goals, _ = conflict.found
    assert members_of(sites) == causes and (sites.spots == theirs.spots).all()
    assert set(sites.site) == set(sites.kind) == {"cand"}
    assert (sites.site["cand"] == theirs.site["cand"]).all()
    assert (sites.kind["cand"] == theirs.kind["cand"]).all()
    # The states with one cause alone join the examples: the cause with each of its
    # candidates at 0 (a conflict), and this state with one of them at 1 (no conflict).
    count = len(given["cand"])
    assert len(more["cand"]) == len(goals["sound"]) == count + 320
    assert more["cand"].dtype == given["cand"].dtype and goals["sound"].dtype == np.int8
    assert (more["cand"][:count] == given["cand"]).all()
    assert (goals["sound"][:count] == targets["sound"]).all()
    alone = more["cand"][count:].reshape(64, 5, 64)
    for number, cause in enumerate(causes):
        assert not alone[number, 0, cause].any() and alone[number, 0].sum() == 60
        for place, neuron in enumerate(cause):
            assert alone[number, 1 + place].sum() == 61 and alone[number, 1 + place, neuron]
    assert goals["sound"][count:].reshape(64, 5).tolist() == [[0, 1, 1, 1, 1]] * 64
    # These are the states that the search with the teacher adds, with its targets.
    assert (their_more["cand"][-320:] == more["cand"][count:]).all()
    assert (their_goals["sound"][-320:] == goals["sound"][count:]).all()

    # `sites_of` with the causes: no question to the teacher.
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(inner, "_cause_sites", no_teacher)
    same = inner.sites_of("sudoku", SIZE, layout, given, targets, device="cpu", causes=causes)
    assert (same[0].site["cand"] == sites.site["cand"]).all() and same[3] == facts
    assert (same[1]["cand"] == more["cand"]).all() and (same[2]["sound"] == goals["sound"]).all()
    assert layout.chain.source == "teacher"
    with pytest.raises(AssertionError, match="The teacher got a question."):
        inner.sites_of("sudoku", SIZE, layout, given, targets, device="cpu")
    # The same chain with the source "answers" needs the causes: the function does not
    # ask the teacher in their place.
    own = inner.Layout("sudoku", answer_chain("conflict"), inner.sizes_of(written, "sudoku"), 4)
    with pytest.raises(ValueError, match="the causes of the answers, and none are given"):
        inner.sites_of("sudoku", SIZE, own, given, targets, device="cpu")
    same = inner.sites_of("sudoku", SIZE, own, given, targets, device="cpu", causes=causes)
    assert (same[0].site["cand"] == sites.site["cand"]).all() and same[3] == facts
    # The sites "found" come from a search that asks the teacher.
    found = shared_layout(written, "sudoku", name="guess")
    with pytest.raises(ValueError, match="The search for the sites `found` asks the teacher."):
        inner.sites_of("sudoku", SIZE, found, given, targets, causes=causes)

    # Causes that do not fit the model: the sites are None, and the fact says why.
    for wrong, text in (
        ([*causes[:-1], causes[-1][:3]], "The causes do not have the same number of neurons."),
        ([cause for cause in causes if 0 not in cause], "A given neuron is in no cause."),
        ([*causes, [0, 5, 10, 15]], "There are more causes than places for inner neurons."),
        (causes[:-1], "An inner group does not have a whole number of neurons"),
    ):
        result = inner._answer_sites(layout, given, targets, wrong)
        assert result[0] is None and result[1] is given and result[2] is targets
        assert result[3]["failed"].startswith(text) and result[3]["asked"] == 0
    # A chain of another form has no causes as its sites.
    other = inner.Layout(
        "sudoku",
        dataclasses.replace(answer_chain("writes"), sites="causes"),
        inner.sizes_of(written, "sudoku"),
        4,
    )
    with pytest.raises(ValueError, match="its causes cannot be found"):
        inner._answer_sites(other, given, targets, causes)


def test_a_chain_that_cannot_learn_from_answers(written, monkeypatch):
    """The source "answers" is for a chain with the method "shared" that needs no
    teacher, and whose groups are among the roles that the answers give."""

    def refused(task, chain, text):
        with pytest.raises(ValueError, match=text):
            inner.train(SIZE, written, (task,), {task: (chain,)}, searches=3, random=9, few=9)

    def changed(task, name, **changes):
        return dataclasses.replace(shared_chain(task, name), **changes)

    refused("sudoku", changed("sudoku", "conflict", source="books"), "there is no such source")
    text = "it is for a chain with the method `shared`"
    refused("maze", dataclasses.replace(chain_of("maze", "moves"), source="answers"), text)
    refused("sat", dataclasses.replace(chain_of("sat", "values"), source="answers"), text)
    refused("sat", dataclasses.replace(chain_of("sat", "conflict"), source="answers"), text)
    refused("sudoku", dataclasses.replace(chain_of("sudoku", "writes"), source="answers"), text)
    text = "with `small` or with the sites `found` needs the teacher"
    refused("sudoku", changed("sudoku", "guess", source="answers"), text)
    refused("sudoku", changed("sudoku", "guess", source="answers", late=(), sites="found"), text)
    refused("sudoku", changed("sudoku", "conflict", source="answers", sites=None), text)
    refused("sudoku", changed("sudoku", "conflict", source="answers", small=SIZE), text)
    # A block of `late` needs a rule for two states that reads no role of the teacher.
    text = "the block sound of `late` has no rule for two states with no teacher"
    refused("sudoku", changed("sudoku", "conflict", source="answers", late=("sound",)), text)
    # A role that neither the answers nor the cost of a search give: the chain `conflict`
    # with one inner block less has the target `no_place`.
    text = "the answers do not give the role `no_place`"
    fewer = {"inner": ("empty_cell",), "taught": ("no_place", "sound"), "sites": "one"}
    refused("sudoku", changed("sudoku", "conflict", source="answers", **fewer), text)
    # A chain with the causes as its sites must have the form of such a chain: one given
    # group, and one neuron with a target. The 3 answers of this training are too few for
    # the search for the causes too: the form comes first.
    text = "does not have one given group and one group with a target"
    refused("sudoku", dataclasses.replace(answer_chain("writes"), sites="causes"), text)
    # Sites that Sudoku does not have, or that such a chain cannot have: the errors of
    # `sites_of`, before a lesson. With 3 answers, no lesson would get to that function.
    for name in ("grid", "variables", "rows"):
        text = f"The task sudoku has no sites `{name}` for the method `shared`."
        refused("sudoku", dataclasses.replace(answer_chain("conflict"), sites=name), text)
    loose = dataclasses.replace(answer_chain("writes"), sites="one", loose=("hidden",))
    refused("sudoku", loose, "A chain with blocks of `loose` has no training with one site.")
    # A candidate is in more than one cause: a block of `wide` cannot read the candidates
    # of a chain with the causes as its sites. With enough answers, the classes of the
    # weights would say so after the search. A block of `wide` that reads the inner
    # neurons is no error.
    text = "is a block of `wide`, and it reads a group whose neurons are in more than one cause"
    for name in ("empty_cell", "no_place"):
        refused("sudoku", dataclasses.replace(answer_chain("conflict"), wide=(name,)), text)
    wide = dataclasses.replace(answer_chain("conflict"), wide=("sound",))
    sizes = inner.sizes_of(written, "sudoku")
    inner._answer_form("sudoku", wide, sizes, 4)
    # Without the check of the form, the error comes after the search, with 200 answers.
    monkeypatch.setattr(inner, "_answer_form", lambda *given: None)
    chain = dataclasses.replace(wide, wide=("empty_cell",))
    numbers = {"searches": 200, "random": 30, "few": 10, "device": "cpu"}
    with pytest.raises(ValueError, match="a group whose neurons are in more than one site"):
        inner.train(SIZE, written, ("sudoku",), {"sudoku": (chain,)}, **numbers)
    monkeypatch.undo()
    # More puzzles than the first half of the file has, for 81 cells. The small model
    # has made-up puzzles, and no such number.
    most = answers.most_puzzles(3)
    assert most == 1_915_997 and answers.most_puzzles(2) is None
    inner._answer_numbers(1, 0, 3, most)
    inner._answer_numbers(0, 1, 2, 10 * most)
    inner._answer_numbers(0, 1)
    full = shared.Sizes(3, **shared.BASE)
    text = "A training from answers has 1,915,997 puzzles at most for this size"
    for call in (
        lambda: inner._answer_numbers(1, 0, 3, most + 1),
        lambda: inner._answer_lesson(full, most + 1, 5, 5, 0),
        lambda: inner.answer_states(full, most + 1, 5, 5, 0),
    ):
        monkeypatch.setattr(answers, "puzzles_of", no_teacher)
        with pytest.raises(ValueError, match=text):
            call()
        monkeypatch.undo()
    # The limit is for the puzzles of the file. Other problems (`problems`) have none: their
    # record draws them, and the file is not read. Here the search of the record stops.
    drawn = []

    def stop(grids, size):
        raise answers.TooFew("A made-up reason.")

    other = dataclasses.replace(
        inner.PROBLEMS["sudoku"],
        draw=lambda count, size, seed: (drawn.append(count), ([], []))[1],
        find=stop,
    )
    def no_limit(call):
        try:
            return call()
        except ValueError as error:
            raise AssertionError(f"Other problems have the limit of the file: {error}") from None

    monkeypatch.setattr(answers, "puzzles_of", no_teacher)
    lesson = no_limit(lambda: inner._answer_lesson(full, most + 1, 5, 5, 0, problems=other))
    assert lesson == {"failed": "A made-up reason."} and drawn == [most + 1]
    # In a training too: with a limit of 100 puzzles for the small model.
    monkeypatch.setattr(inner, "states_of", no_teacher)
    monkeypatch.setattr(answers, "most_puzzles", lambda order: 100)
    chains = {"sudoku": (answer_chain("conflict"),)}
    numbers = {"searches": 101, "random": 5, "few": 5, "device": "cpu"}
    text = "A training from answers has 100 puzzles at most for this size"
    for problems in (None, {}, {"sat": other}):
        with pytest.raises(ValueError, match=text):
            inner.train(SIZE, written, ("sudoku",), chains, problems=problems, **numbers)
    learned, (fact,) = no_limit(
        lambda: inner.train(
            SIZE, written, ("sudoku",), chains, problems={"sudoku": other}, **numbers
        )
    )
    assert not learned and fact["failed"] == "A made-up reason." and drawn == [most + 1, 101]
    monkeypatch.undo()
    # Numbers with no state for such a chain, before any state is made.
    monkeypatch.setattr(inner, "states_of", no_teacher)
    monkeypatch.setattr(answers, "puzzles_of", no_teacher)
    for random, few in ((0, 0), (-1, 5)):
        numbers = {"searches": 30, "random": random, "few": few}
        chains = {"sudoku": (answer_chain("conflict"),)}
        with pytest.raises(ValueError, match="needs a|1 or more as `spare`"):
            inner.train(SIZE, written, ("sudoku",), chains, **numbers)
    with pytest.raises(ValueError, match="needs a random state or a state with few"):
        inner.train(SIZE, written, ("sudoku",), chains, searches=30, random=0, few=0)
    monkeypatch.undo()
    # The three chains of the run pass this check.
    sizes = inner.sizes_of(written, "sudoku")
    for name in ("guess", "writes", "conflict"):
        assert inner._answer_form("sudoku", answer_chain(name), sizes, 4) is None


def formula_chain(name):
    return next(chain for chain in inner.ANSWER_FORMULAS if chain.name == name)


def test_a_chain_of_sat_that_cannot_learn_from_answers(written, monkeypatch):
    """A chain of SAT with the source "answers": the order of the neurons gives its sites,
    it has no examples of two states, and its groups are among the roles that formulas and
    their answers give. The errors come before a formula is made."""
    monkeypatch.setattr(sat_answers, "planted", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)

    def refused(chain, text, **numbers):
        numbers = {"searches": 30, "random": 9, "few": 9} | numbers
        with pytest.raises(ValueError, match=text):
            inner.train(SIZE, written, ("sat",), {"sat": (chain,)}, **numbers)

    def changed(name, **changes):
        return dataclasses.replace(formula_chain(name), **changes)

    text = "The chain values of sat has the source `answers`: a chain of SAT has no rule for two"
    refused(changed("values", late=("pick",)), text)
    # The causes of the answers can be the sites, and no other search can.
    for name in ("found", "grid", "links", "digits", None):
        text = f"The task sat has no sites `{name}` for the method `shared` and the source"
        refused(changed("values", sites=name), text)
        refused(changed("conflict", sites=name), text)
    loose = changed("values", sites="one", loose=("free",))
    refused(loose, "A chain with blocks of `loose` has no training with one site.")
    # A role that formulas and their answers do not give: an inner block as a block with a
    # target. The causes say nothing of a neuron that the training places itself.
    for name, role in (("values", "free"), ("conflict", "empty")):
        chain = changed(name, inner=(), taught=(formula_chain(name).inner[0],), sites="one")
        chain = dataclasses.replace(chain, wide=(), small=None)
        text = f"of sat has the source `answers`: the answers do not give the role `{role}`"
        refused(chain, text)
    # Only the states that are made from formulas have the target `sound`.
    text = "The chain conflict of sat has the source `answers`: it learns `sound`, which only"
    refused(formula_chain("conflict"), f"{text} the states made from formulas have", random=0)
    # Numbers with no state.
    for name in ("values", "writes", "can_branch", "conflict"):
        text = "A training from answers needs a random state or a state with few candidates"
        refused(formula_chain(name), text, random=0, few=0)
    for random, few in ((-1, 5), (5, -1), (0, 0)):
        with pytest.raises(ValueError, match=text):
            inner._formula_lesson(SIZE, 30, random, few, 0)
    # The four chains pass the check of the form: `small` is no error for a chain of SAT.
    sizes = inner.sizes_of(written, "sat")
    for chain in inner.ANSWER_FORMULAS:
        assert inner._answer_form("sat", chain, sizes, 4) is None
        assert inner._formula_form(chain, sizes, 4) is None
    assert formula_chain("conflict").small == SIZE


def test_the_chains_of_sat_with_answers(written):
    """`ANSWER_FORMULAS`: each block of SAT that learns is in one of four chains with the
    source "answers"."""
    names = [chain.name for chain in inner.ANSWER_FORMULAS]
    assert names == ["values", "conflict", "writes", "can_branch"]
    assert {(chain.source, chain.method) for chain in inner.ANSWER_FORMULAS} == {
        ("answers", "shared")
    }
    # The first two are the chains of the method "shared", with another source. The
    # variables as the sites of a chain come from the causes of the answers, and the
    # clauses from the order of the neurons, as with the teacher.
    sites = {"variables": "causes", "clauses": "clauses"}
    for chain, base in zip(inner.ANSWER_FORMULAS, inner.SHARED_CHAINS["sat"], strict=False):
        other = dataclasses.replace(base, source="answers", sites=sites[base.sites])
        assert chain == other and base.source == "teacher"
    assert [chain.sites for chain in inner.ANSWER_FORMULAS[:2]] == ["causes", "clauses"]
    # The two others are the blocks of no chain of the teacher: chains with no inner block.
    writes, can_branch = inner.ANSWER_FORMULAS[2:]
    assert (writes.inner, writes.taught, writes.sites) == ((), ("writes",), "causes")
    assert (can_branch.inner, can_branch.taught, can_branch.sites) == ((), ("can_branch",), "one")
    blocks = [name for chain in inner.ANSWER_FORMULAS for name in (*chain.inner, *chain.taught)]
    assert sorted(blocks) == sorted(block.name for block in trained.BLOCKS["sat"])
    assert len(blocks) == len(set(blocks)) == 7
    left = set(blocks) - {n for c in inner.SHARED_CHAINS["sat"] for n in (*c.inner, *c.taught)}
    assert left == {"writes", "can_branch"}
    # What each chain reads and learns: the roles that formulas and their answers give.
    sizes = inner.sizes_of(written, "sat")
    needed = {
        chain.name: inner._needed(inner.Layout("sat", chain, sizes, 4))
        for chain in inner.ANSWER_FORMULAS
    }
    assert needed == {
        "values": ["alive", "force_input", "pick"],
        "conflict": ["tight", "sound"],
        "writes": ["force", "decide", "undecide", "falsify", "falsify"],
        "can_branch": ["pick", "can_branch"],
    }
    assert inner.SAT_ANSWER_ROLES == (
        *("alive", "tight", "force", "decide", "undecide"),
        *("force_input", "pick", "can_branch", "falsify", "sound"),
    )
    assert {name for names in needed.values() for name in names} == set(inner.SAT_ANSWER_ROLES)
    # No role of an inner neuron is among them.
    assert not {"free", "empty"} & set(inner.SAT_ANSWER_ROLES)
    # No hand-written neuron reads an inner neuron of these chains, and no chain of SAT
    # needs the roles of a guess of Sudoku.
    for chain in inner.ANSWER_FORMULAS:
        assert inner.obstacles(written, "sat", chain) == []
        assert not inner._needs_guess("sat", chain, sizes, 4)


def test_the_lesson_of_the_formulas(written, monkeypatch):
    """`_formula_lesson`: made-up formulas with an answer each, the causes of the answers,
    and the roles in states of two sets. The teacher makes no state and no target."""
    monkeypatch.setattr(trained, "sat_roles", no_teacher)
    monkeypatch.setattr(trained, "sat_steps", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    drawn, planted = [], sat_answers.planted

    def spied(count, size, seed):
        drawn.append((count, size, seed))
        return planted(count, size, seed)

    monkeypatch.setattr(sat_answers, "planted", spied)
    lesson = inner._formula_lesson(SIZE, 300, 4000, 1000, 7)
    monkeypatch.undo()
    # The formulas of the training, and a fifth as many others for the test.
    assert drawn == [(300, SIZE, 7), (60, SIZE, 12)]
    assert set(lesson) == {"roles", "fresh", "causes", "facts"}
    assert lesson["causes"] == sat_answers.known_causes(5) == [[2 * v, 2 * v + 1] for v in range(5)]
    facts = lesson["facts"]
    assert (facts["answers"], facts["causes"], facts["sizes"]) == (300, 5, [2]) and facts["known"]
    assert (facts["states"], facts["marked"]) == (5000, 4000)
    assert facts["check"] == {"answers": 60, "misfits": 0, "states": 1000, "marked": 800}
    numbers = {"roles": (300, 4000, 1000, 7), "fresh": (60, 800, 200, 12)}
    for key, (count, random, few, seed) in numbers.items():
        roles = lesson[key]
        assert set(roles) == set(inner.SAT_ANSWER_ROLES)
        # The states: those of the formulas first, then those with few causes.
        quiz, values = sat_answers.planted(count, SIZE, seed)
        states, sound = sat_answers.states(quiz, values, SIZE, random, seed + 1)
        states = trained.joined(states, inner.sat_few(few, 5, 8, seed + 4))
        for name in ("alive", "tight", "force", "decide", "undecide"):
            assert roles[name].shape == (random + few, states[name].shape[1])
            assert (roles[name] == states[name]).all()
        # The states with few causes are not those of the teacher, which have the seed
        # before: the check of the teacher has other states.
        theirs = inner.sat_few(few, 5, 8, seed + 3)
        assert (theirs["alive"] != roles["alive"][random:]).any(axis=1).mean() > 0.5
        # The targets of the causes are those of the teacher, in each state.
        told = trained.sat_roles(**states)
        for name in ("force_input", "pick", "can_branch", "falsify"):
            assert roles[name].shape == told[name].shape and (roles[name] == told[name]).all()
            assert roles[name].dtype == told[name].dtype
        # `sound` is for the states of the formulas only, and says what an answer is. For
        # these states it is the role of the teacher too.
        assert roles["sound"].shape == (random, 1) and (roles["sound"][:, 0] == sound).all()
        assert (roles["sound"] == told["sound"][:random]).all()
        assert 0.5 < roles["sound"].mean() < 0.9
        # A state with few causes mostly has a clause with no alive literal, and no mark of
        # the answers: its counts are random numbers.
        assert (told["sound"][random:] == 0).mean() > 0.5
    # A chain that learns `sound` has the states of the formulas only. Each other chain has
    # each state.
    sizes = inner.sizes_of(written, "sat")
    for name in ("values", "conflict", "writes", "can_branch"):
        layout = inner.Layout("sat", formula_chain(name), sizes, 4)
        mine = inner._lesson_of(lesson, layout)
        assert mine["causes"] is lesson["causes"] and mine["facts"] is lesson["facts"]
        counts = (4000, 800) if name == "conflict" else (5000, 1000)
        for key, count in zip(("roles", "fresh"), counts, strict=True):
            given, targets = inner.examples(layout, mine[key])
            lengths = {len(table) for table in (*given.values(), *targets.values())}
            assert lengths == {count}
            for role, table in mine[key].items():
                assert (table == lesson[key][role][:count]).all()
    # A lesson that failed stays as it is.
    failed = {"failed": "The reason."}
    layout = inner.Layout("sat", formula_chain("conflict"), sizes, 4)
    assert inner._lesson_of(failed, layout) is failed
    # One state for a test with no fifth: a state of a formula if the lesson has one, also
    # next to states with few causes. So the test of a chain that learns `sound` has an
    # example.
    cases = ((4, 0, (1, 1)), (0, 4, (1, 0)), (4, 4, (1, 1)), (5, 5, (2, 1)))
    cases += ((4, 5, (2, 1)), (1, 600, (121, 1)), (0, 600, (120, 0)), (9, 4, (1, 1)))
    for random, few, counts in cases:
        small = inner._formula_lesson(SIZE, 300, random, few, 7)
        check = small["facts"]["check"]
        assert (check["states"], check["marked"]) == counts
        given, targets = inner.examples(layout, inner._lesson_of(small, layout)["fresh"])
        assert len(targets["sound"]) == len(given["tight"]) == min(random, 1)
    with pytest.raises(ValueError, match="needs a random state or a state with few candidates"):
        inner._formula_lesson(SIZE, 300, 0, 0, 7)


def test_the_lesson_of_the_formulas_has_the_targets_of_its_causes(monkeypatch):
    """The causes of a lesson are those of the search in its answers, and no fixed pairs.
    The check gives a lesson other causes than the two literals of each variable: each
    target of a rule neuron then follows these causes, and so does `force` of the states
    that are made from formulas."""
    mixed = [[4, 5], [3, 0], [6, 7], [1, 2], [8, 9]]
    partner = [3, 2, 1, 0, 5, 4, 7, 6, 9, 8]
    # The cause number n, in the order of its smallest literal, has the guess neuron n.
    ordered = [[0, 3], [1, 2], [4, 5], [6, 7], [8, 9]]
    quiz, values = sat_answers.planted(300, SIZE, 7)
    roles = inner._formula_roles(SIZE, quiz, values, mixed, 4000, 1000, 7)
    plain = inner._formula_roles(SIZE, quiz, values, sat_answers.known_causes(5), 4000, 1000, 7)
    states, sound = sat_answers.states(quiz, values, SIZE, 4000, 8, mixed)
    states = trained.joined(states, inner.sat_few(1000, 5, 8, 11))
    for name in ("alive", "tight", "force", "decide", "undecide"):
        assert (roles[name] == states[name]).all()
    assert (roles["sound"][:, 0] == sound).all() and (roles["sound"] == plain["sound"]).all()
    for name in ("alive", "tight", "decide", "undecide"):
        assert (roles[name] == plain[name]).all()
    # `force` of a state of a formula: the tight clauses of a literal whose partner in the
    # cause is alive too. The states with few causes have random numbers.
    owner = np.repeat(np.arange(300), 13 + (np.arange(300) < 100))
    assert len(owner) == 4000
    assert (roles["force"][4000:] == plain["force"][4000:]).all()
    for name in ("force", "force_input", "pick", "falsify"):
        assert (roles[name] != plain[name]).any(), name
    for state in (*range(0, 4000, 37), *range(4000, 5000, 11)):
        alive, force = roles["alive"][state], roles["force"][state]
        decide, undecide = roles["decide"][state], roles["undecide"][state]
        open_ = [bool(alive[a] and alive[b]) for a, b in ordered]
        assert roles["force_input"][state].tolist() == [
            int(alive[k] and alive[partner[k]]) for k in range(10)
        ]
        first = open_.index(True) if any(open_) else None
        assert roles["pick"][state].tolist() == [int(n == first) for n in range(5)]
        assert roles["can_branch"][state].tolist() == [int(any(open_))]
        falsify = [int(force[partner[k]]) for k in range(10)]
        for number, (low, high) in enumerate(ordered):
            falsify[low] += int(undecide[number])
            falsify[high] += int(decide[number])
        assert roles["falsify"][state].tolist() == falsify
        if state < 4000:
            counts = sat_answers.counts_of(quiz[owner[state]], 5)
            tight = roles["tight"][state]
            assert force.tolist() == [
                int(alive[k] and alive[partner[k]])
                * sum(int(tight[c]) * int(counts[c, k]) for c in range(len(counts)))
                for k in range(10)
            ]
    assert roles["can_branch"].mean() > 0.3 and roles["falsify"].max() >= 2
    # The lesson gives the causes that it found to each of its two sets of states.
    real = inner.formula_causes

    def found(size, formulas, seed, problems):
        assert problems is None
        return real(size, formulas, seed) | {"causes": mixed}

    monkeypatch.setattr(inner, "formula_causes", found)
    lesson = inner._formula_lesson(SIZE, 300, 4000, 1000, 7)
    monkeypatch.undo()
    assert lesson["causes"] == mixed
    for name, table in roles.items():
        assert (lesson["roles"][name] == table).all(), name
    fresh_quiz, fresh_values = sat_answers.planted(60, SIZE, 12)
    fresh = inner._formula_roles(SIZE, fresh_quiz, fresh_values, mixed, 800, 200, 12)
    for name, table in fresh.items():
        assert (lesson["fresh"][name] == table).all(), name
    usual = inner._formula_lesson(SIZE, 300, 4000, 1000, 7)
    assert usual["causes"] == sat_answers.known_causes(5)
    assert all((usual["roles"][name] == plain[name]).all() for name in plain)


def test_the_keys_of_the_given_values_of_examples():
    """`_keys`: two examples have the same key if each given neuron has the same value."""
    first = {"b": np.array([[1, 0], [1, 0], [0, 1], [0, 0]]), "a": np.array([[2], [2], [2], [0]])}
    keys = inner._keys(first)
    assert len(keys) == 4 and keys[0] == keys[1] and len(set(keys)) == 3
    assert all(isinstance(key, bytes) and len(key) == 16 for key in keys)
    # The type of the numbers and the order of the groups in the dictionary change nothing.
    other = {"a": first["a"].astype(np.int8), "b": first["b"].astype(bool)}
    assert inner._keys(other) == keys
    assert inner._keys({"a": first["a"].ravel(), "b": first["b"]}) == keys
    # Another value of one neuron is another key, and so is a value in another group.
    changed = {"a": first["a"], "b": np.array([[1, 0], [1, 1], [0, 1], [0, 0]])}
    assert [a == b for a, b in zip(inner._keys(changed), keys, strict=True)] == [1, 0, 1, 1]
    moved = {"a": np.array([[1], [0]]), "b": np.array([[0, 0], [1, 0]])}
    assert len(set(inner._keys(moved))) == 2
    # More examples than one part has, and no example.
    many = {"a": np.arange(70_000) % 7, "b": np.zeros((70_000, 3))}
    keys = inner._keys(many)
    assert len(keys) == 70_000 and len(set(keys)) == 7 and keys[65_536] == keys[65_536 % 7]
    assert inner._keys({"a": np.zeros((0, 4))}) == []


def test_a_lesson_of_formulas_with_too_few_answers(monkeypatch):
    """Three ways to fail, each with its reason and with no roles."""
    made = []
    monkeypatch.setattr(inner, "_formula_roles", lambda *given: made.append(given))
    # One answer: a literal is in no answer.
    reason = "A candidate is in no answer: the search needs more answers."
    assert inner._formula_lesson(SIZE, 1, 30, 10, 0) == {"failed": reason}
    # A few answers: the search returns sets that an answer of the test does not fit, or
    # sets that are not one for each variable. Some seeds of 40 give each of the two.
    kinds = collections.Counter()
    for seed in range(40):
        result = inner._formula_lesson(SIZE, 4, 30, 10, seed)
        assert set(result) == {"failed"}
        kinds[re.sub(r"^\d+ pairs", "pairs", result["failed"])] += 1
    text = "pairs of an answer of the formulas of the test and a cause do not fit: the search"
    form = "A literal is in no cause or in more than one cause. The search for the causes"
    assert set(kinds) == {
        reason,
        f"{text} for the causes needs more answers.",
        f"{form} needs more answers.",
    }
    assert min(kinds.values()) >= 2 and not made
    # Sets with each literal in one cause, and fewer causes than variables.
    wide = [[0, 1, 2, 3], [4, 5], [6, 7], [8, 9]]
    monkeypatch.setattr(sat_answers, "causes", lambda values: (wide, {"causes": 4}))
    monkeypatch.setattr(sat_answers, "misfits", lambda values, found: 0)
    text = "There are not as many causes as neurons of a guess. The search for the causes"
    assert inner._formula_lesson(SIZE, 300, 30, 10, 0) == {"failed": f"{text} needs more answers."}
    assert not made
    monkeypatch.undo()
    # With answers enough, each lesson of 40 seeds has the causes of the formulas.
    for seed in range(40):
        assert inner._formula_lesson(SIZE, 30, 4, 4, seed)["facts"]["known"]


def test_a_chain_learns_from_answers_with_no_target_of_the_teacher(written, monkeypatch):
    """The chain `conflict` of Sudoku with the source "answers", trained on the CPU: the
    examples and the sites come from puzzles and their answers. The teacher gets no
    question and gives no target. After the training it is a check, and it does not
    choose."""
    chain = answer_chain("conflict")
    assert chain.source == "answers" and chain.sites == "causes"
    few = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
    few |= {"harden": 1500, "batch": 1024, "device": "cpu", "seed": 2}
    seen, real = [], inner.learn

    def learn(layout, given, targets, **named):
        tables, more = real(layout, given, targets, **named)
        seen.append((given, targets, named["sites"], tables, dict(more), named["seed"]))
        return tables, more

    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(inner, "_cause_sites", no_teacher)
    learned, (fact,) = inner.train(SIZE, written, ("sudoku",), {"sudoku": (chain,)}, **few)
    assert (fact["chain"], fact["method"], fact["source"]) == ("conflict", "shared", "answers")
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["examples"] == 40_000 and fact["test_examples"] == 8_000
    assert fact["sites"] == 64 and fact["made"] == 64 * 5 and fact["asked"] == 0
    assert fact["in_use"] == fact["places"] == {"empty_cell+no_place": 64}
    told = fact["answers"]
    assert (told["answers"], told["causes"], told["sizes"], told["known"]) == (300, 64, [4], True)
    assert told["states"] == 40_000
    assert told["check"] == {"answers": 60, "misfits": 0, "states": 8_000}
    # The check with the teacher: its examples, and those of its test.
    assert fact["teacher_examples"] > 40_000 and fact["teacher_test_examples"] > 8_000
    assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
    assert 1 <= len(fact["tried"]) == len(seen) <= inner.SHARED["tries"]
    # Each training has other first weights: the seed of the run, and 1,000 more each time.
    seeds = [2 + 1000 * number for number in range(len(seen))]
    assert [one[5] for one in seen] == seeds == [tried["seed"] for tried in fact["tried"]]
    assert fact["tried"][-1] == {"seed": seeds[-1], "fits": True, "wrong": 0}
    # Each training got the states and the targets of `answer_states`, and the states
    # with one cause alone, whose targets the causes give too. The teacher made none of
    # these targets. Its states with few candidates are the same states
    # (`test_the_states_of_a_training_with_no_teacher`).
    roles, causes, _ = inner.answer_states(SIZE, 300, 20_000, 20_000, seed=2)
    for given, targets, sites, _, _, _ in seen:
        assert set(given) == {"cand"} and set(targets) == {"sound"}
        assert len(given["cand"]) == len(targets["sound"]) == 40_000 + 320
        assert (given["cand"][:40_000] == roles["cand"]).all()
        assert (targets["sound"][:40_000] == roles["sound"]).all()
        assert members_of(sites) == causes == causes_of(2)
    # The weights are those of the hand-written rule, with the neurons in other places.
    assert set(learned) == {("sudoku", name) for name in ("empty_cell", "no_place", "sound")}
    empty, place, sound = (learned["sudoku", name] for name in ("empty_cell", "no_place", "sound"))
    both = np.concatenate([empty, place])
    assert (both[:, 64] == 1).all() and set(np.unique(both[:, :64])) == {-1, 0}
    assert sorted(np.flatnonzero(line[:64]).tolist() for line in both) == causes_of(2)
    assert sound.tolist() == [[-1] * 64 + [1]]
    line = inner._line(fact)
    assert line.startswith("sudoku conflict (shared, from answers): solved, 0 of 40000 examples")
    text = f"0 of {fact['teacher_examples']} examples and 0 of {fact['teacher_test_examples']}"
    assert f"0 of 8000 test examples wrong, {text} test examples of the teacher wrong, " in line
    # A chain with inner blocks has its inner neurons in use in the line.
    assert "wrong, inner neurons in use: 64 of 64 empty_cell+no_place, " in line

    # A teacher that says the opposite of each state. The training has the same examples,
    # and the result is the same and is still solved: only the check differs.
    states_of, result = inner.states_of, seen[-1]

    def opposite(task, size, *numbers):
        roles = dict(states_of(task, size, *numbers))
        return roles | {"sound": 1 - roles["sound"]}

    def same_result(layout, given, targets, **named):
        assert (given["cand"] == result[0]["cand"]).all()
        assert (targets["sound"] == result[1]["sound"]).all()
        return result[3], dict(result[4])

    monkeypatch.setattr(inner, "states_of", opposite)
    monkeypatch.setattr(inner, "learn", same_result)
    again, (other,) = inner.train(SIZE, written, ("sudoku",), {"sudoku": (chain,)}, **few)
    assert other["exact"] and other["wrong_examples"] == other["test_wrong_examples"] == 0
    assert other["teacher_wrong_examples"] == other["teacher_examples"] == fact["teacher_examples"]
    assert other["teacher_test_wrong_examples"] == other["teacher_test_examples"]
    assert all((again[name] == learned[name]).all() for name in learned)
    # With the teacher as the source, the same result is not solved.
    base = shared_chain("sudoku", "conflict")
    monkeypatch.setattr(inner, "learn", lambda *given, **named: (result[3], dict(result[4])))
    monkeypatch.setattr(inner, "sites_of", lambda *given: (result[2], given[3], given[4], {}))
    kept, (third,) = inner.train(SIZE, written, ("sudoku",), {"sudoku": (base,)}, **few)
    assert third["source"] == "teacher" and "teacher_examples" not in third
    assert not third["exact"] and third["wrong_examples"] == third["examples"] and not kept


@pytest.mark.parametrize("seed", [2, 5])
def test_the_block_naked_learns_from_answers_as_a_chain_of_its_own(seed, written, monkeypatch):
    """`ANSWER_NAKED`: the block `naked` of Sudoku as a chain with no inner block, trained
    on the CPU. Its examples are the states of the lesson from answers, and its target is
    the role `naked` that the causes give. The teacher gets no question and gives no
    target: it is a check after the training."""
    chain = inner.ANSWER_NAKED
    assert (chain.name, chain.inner, chain.taught) == ("naked", (), ("naked",))
    assert (chain.method, chain.sites, chain.source) == ("shared", "one", "answers")
    block = block_of("sudoku", "naked")
    assert (block.targets, block.sources, block.bias, block.linear) == (
        ("naked",),
        ("cand",),
        False,
        False,
    )
    few = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
    few |= {"harden": 1500, "batch": 1024, "device": "cpu", "seed": seed}
    seen, real, events = [], inner.learn, []

    def learn(layout, given, targets, **named):
        tables, more = real(layout, given, targets, **named)
        seen.append((given, targets, named["sites"], layout, tables, dict(more)))
        events.append("learn")
        return tables, more

    # The teacher: its rule function and the function that makes its states. Each call of
    # one of them is an event, and so is each draw of puzzles.
    rules, states_of, puzzles_of = trained.sudoku_roles, inner.states_of, answers.puzzles_of

    def told(*given, **named):
        events.append("teacher")
        return rules(*given, **named)

    def asked(*given, **named):
        events.append("teacher")
        return states_of(*given, **named)

    def drawn(*given, **named):
        events.append(("puzzles", given, named))
        return puzzles_of(*given, **named)

    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(inner, "_cause_sites", no_teacher)
    monkeypatch.setattr(trained, "sudoku_roles", told)
    monkeypatch.setattr(inner, "states_of", asked)
    monkeypatch.setattr(answers, "puzzles_of", drawn)
    learned, (fact,) = inner.train(SIZE, written, ("sudoku",), {"sudoku": (chain,)}, **few)
    # The teacher has its first call after the last training: it is a check, and no
    # training reads it.
    last = len(events) - 1 - events[::-1].index("learn")
    assert "teacher" in events[last:] and "teacher" not in events[:last]
    # The puzzles of the lesson and those of its test, a fifth as many: the draws of each
    # chain with this source, before the first training.
    draws = [event for event in events if event != "learn" and event != "teacher"]
    assert draws == [("puzzles", (2, 300, seed), {}), ("puzzles", (2, 60, seed), {"fresh": True})]
    assert events.index("learn") > max(events.index(draw) for draw in draws)
    monkeypatch.setattr(answers, "puzzles_of", puzzles_of)
    assert (fact["chain"], fact["method"], fact["source"]) == ("naked", "shared", "answers")
    assert (fact["inner"], fact["taught"]) == ([], ["naked"])
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["examples"] == 40_000 and fact["test_examples"] == 8_000
    # One site, and no place for an inner neuron.
    assert fact["sites"] == 1 and fact["in_use"] == fact["places"] == {}
    told = fact["answers"]
    assert (told["answers"], told["causes"], told["known"]) == (300, 64, True)
    assert told["states"] == 40_000 and "guess" not in told
    # The check with the teacher: its examples, and those of its test.
    assert fact["teacher_examples"] > 40_000 and fact["teacher_test_examples"] > 8_000
    assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
    assert 1 <= len(fact["tried"]) == len(seen) <= inner.SHARED["tries"]
    assert fact["tried"][-1]["fits"] and fact["tried"][-1]["wrong"] == 0
    # Each training got the states of `answer_states` and the role `naked` of the causes.
    # No two weights are shared: the layout has the block alone, and one site.
    roles, causes, _ = inner.answer_states(SIZE, 300, 20_000, 20_000, seed=seed)
    members = np.zeros((len(causes), 64), dtype=np.int64)
    for number, cause in enumerate(causes):
        members[number, cause] = 1
    cells = members[[len({candidate // 4 for candidate in cause}) == 1 for cause in causes]]
    assert len(cells) == 16
    for given, targets, sites, layout, _, _ in seen:
        assert set(given) == {"cand"} and set(targets) == {"naked"}
        assert (given["cand"] == roles["cand"]).all()
        assert (targets["naked"] == roles["naked"]).all()
        assert [one.name for one in layout.blocks] == ["naked"] and not layout.inner
        assert len(sites.spots) == 1
    # The role: the candidate is alive, and it is the only one of the cause of its cell.
    alive = np.asarray(roles["cand"])
    single = alive * (((alive @ cells.T) == 1) @ cells)
    assert (np.asarray(roles["naked"]) == single).all()
    assert 0 < single.sum() < alive.sum()
    # The table is the hand-written one: 1 for the candidate, -1 for each other candidate
    # of its cell, and no weight for a candidate of another cell.
    assert set(learned) == {("sudoku", "naked")}
    table = learned["sudoku", "naked"]
    assert (table == trained.hand(written, "sudoku", block)).all()
    assert (table == 2 * np.eye(64) - np.kron(np.eye(16), np.ones((4, 4)))).all()
    assert fact["weights"] == {"naked": 256}
    line = inner._line(fact)
    assert line.startswith("sudoku naked (shared, from answers): solved, 0 of 40000 examples")
    # The line has no list of inner neurons in use: the chain has none.
    assert " examples of the teacher wrong, no inner neuron, 0 repair cycles, " in line
    assert "in use" not in line and line.endswith(f" s, {len(fact['tried'])} trainings")

    # A teacher that says the opposite of each state. The training has the same examples,
    # and the result is the same and is still solved: only the check differs.
    result = seen[-1]

    def opposite(task, size, *numbers):
        roles = dict(states_of(task, size, *numbers))
        return roles | {"naked": 1 - roles["naked"]}

    def same_result(layout, given, targets, **named):
        assert (given["cand"] == result[0]["cand"]).all()
        assert (targets["naked"] == result[1]["naked"]).all()
        return result[4], dict(result[5])

    monkeypatch.setattr(inner, "states_of", opposite)
    monkeypatch.setattr(inner, "learn", same_result)
    again, (other,) = inner.train(SIZE, written, ("sudoku",), {"sudoku": (chain,)}, **few)
    assert other["exact"] and other["wrong_examples"] == other["test_wrong_examples"] == 0
    assert other["teacher_wrong_examples"] == other["teacher_examples"] == fact["teacher_examples"]
    assert other["teacher_test_wrong_examples"] == other["teacher_test_examples"]
    assert (again["sudoku", "naked"] == table).all()


FORMULA_NUMBERS = {"searches": 300, "random": 20_000, "few": 5_000, "steps": 3000, "calm": 500}
FORMULA_NUMBERS |= {"harden": 1500, "batch": 1024, "device": "cpu"}


@pytest.mark.parametrize("seed", [1, 4])
def test_the_chains_of_sat_learn_from_formulas_and_their_answers(seed, written, monkeypatch):
    """The four chains of `ANSWER_FORMULAS`, trained on the CPU. Each example of each
    training comes from formulas and their answers: the lesson that is made with no
    function of the teacher. The teacher is a check after a training."""
    few, base_of = FORMULA_NUMBERS | {"seed": seed}, hand_store(written)
    # The lesson, with no teacher: its seed is the one of the task in a training.
    start = seed + 10 * trained.TASKS.index("sat")
    with monkeypatch.context() as patch:
        patch.setattr(trained, "sat_roles", no_teacher)
        patch.setattr(trained, "sat_steps", no_teacher)
        patch.setattr(inner, "states_of", no_teacher)
        lesson = inner._formula_lesson(SIZE, 300, 20_000, 5_000, start)
    sizes = inner.sizes_of(written, "sat")
    seen, real, events = [], inner.learn, []

    def learn(layout, given, targets, **named):
        tables, more = real(layout, given, targets, **named)
        seen.append((layout.chain.name, given, targets, tables, dict(more), named["sites"]))
        events.append(("learn", layout.chain.name))
        return tables, more

    rules, states_of, planted = trained.sat_roles, inner.states_of, sat_answers.planted
    steps, program, inside = trained.sat_steps, sat.dpll, []

    # The functions of the teacher run when the teacher makes its states for a check, and
    # at no other time: not for a lesson, and not in a training.
    def told(*given, **named):
        events.append("rules of the teacher" if inside else "rules with no check")
        return rules(*given, **named)

    def searched(*given, **named):
        events.append("search of the teacher" if inside else "search with no check")
        return steps(*given, **named)

    def solved(*given, **named):
        events.append("program")
        return program(*given, **named)

    def asked(*given, **named):
        events.append(("states of the teacher", given))
        inside.append(True)
        try:
            return states_of(*given, **named)
        finally:
            inside.pop()

    def drawn(count, size, seed):
        events.append(("formulas", count, size, seed))
        return planted(count, size, seed)

    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(trained, "sat_roles", told)
    monkeypatch.setattr(trained, "sat_steps", searched)
    monkeypatch.setattr(sat, "dpll", solved)
    monkeypatch.setattr(inner, "states_of", asked)
    monkeypatch.setattr(sat_answers, "planted", drawn)
    chains = {"sat": inner.ANSWER_FORMULAS}
    learned, facts = inner.train(SIZE, written, ("sat",), chains, **few)
    monkeypatch.undo()
    names = ["values", "conflict", "writes", "can_branch"]
    assert [fact["chain"] for fact in facts] == names
    # The formulas are drawn once for the lesson of the task and once for its test, before
    # each training. The teacher makes its states once, after the last training of the
    # first chain: a check of each chain reads them.
    assert events[:2] == [("formulas", 300, SIZE, start), ("formulas", 60, SIZE, start + 5)]
    assert [event for event in events if event[0] == "formulas"] == events[:2]
    asked_for = [event for event in events if event[0] == "states of the teacher"]
    assert [event[1] for event in asked_for] == [
        ("sat", SIZE, 300, 20_000, 5_000, start),
        ("sat", SIZE, 60, 4_000, 1_000, start + 5),
    ]
    first = events.index(asked_for[0])
    assert events.index("rules of the teacher") > first
    assert "search of the teacher" in events
    assert not {"rules with no check", "search with no check", "program"} & set(events)
    assert {event[1] for event in events[2:first]} == {"values"}
    assert [event[1] for event in events[first:] if event[0] == "learn"][0] == "conflict"
    # Each training of a chain has the examples of the lesson, and no other one: those of
    # the states of the formulas for `conflict`, and each state for each other chain.
    assert [one[0] for one in seen] == [event[1] for event in events if event[0] == "learn"]
    for name, given, targets, *_ in seen:
        layout = inner.Layout("sat", formula_chain(name), sizes, 4)
        mine = inner._lesson_of(lesson, layout)
        expected = inner.examples(layout, mine["roles"])
        for got, wanted in zip((given, targets), expected, strict=True):
            assert set(got) == set(wanted)
            assert all(np.array_equal(got[role], wanted[role]) for role in wanted)
    counts = {"values": 25_000, "conflict": 20_000, "writes": 25_000, "can_branch": 25_000}
    for fact in facts:
        name = fact["chain"]
        assert fact["exact"] and (fact["source"], fact["method"]) == ("answers", "shared")
        assert (fact["examples"], fact["test_examples"]) == (counts[name], counts[name] // 5)
        assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
        # The facts of the lesson.
        told = fact["answers"]
        assert (told["answers"], told["causes"], told["known"]) == (300, 5, True)
        assert (told["states"], told["marked"]) == (25_000, 20_000)
        assert told["check"] == {"answers": 60, "misfits": 0, "states": 5_000, "marked": 4_000}
        assert "small" not in fact and "small_answers" not in fact and "failed" not in fact
        # The check with the teacher: its states are others, and each of them is right.
        assert fact["teacher_examples"] > 25_000 and fact["teacher_test_examples"] > 5_000
        assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
        # A training can fail: the next one follows, with the same examples.
        assert 1 <= len(fact["tried"]) <= inner.SHARED["tries"]
        assert fact["tried"][-1] == {"seed": fact["tried"][-1]["seed"], "fits": True, "wrong": 0}
        line = inner._line(fact)
        assert line.startswith(f"sat {name} (shared, from answers): solved, 0 of {counts[name]}")
    assert [fact["sites"] for fact in facts] == [5, 8, 5, 1]
    assert [fact["in_use"] for fact in facts] == [{"free": 5}, {"empty": 8}, {}, {}]
    # The examples of each check that the lesson has too: the count of the facts is the
    # count of the lines that are the same, neuron for neuron.
    told = [states_of("sat", SIZE, 300, 20_000, 5_000, start)]
    told += [states_of("sat", SIZE, 60, 4_000, 1_000, start + 5)]

    def lines_of(given):
        tables = [np.asarray(given[name]).reshape(len(given[name]), -1) for name in sorted(given)]
        return [tuple(line) for line in np.concatenate(tables, axis=1).tolist()]

    for fact in facts:
        layout = inner.Layout("sat", formula_chain(fact["chain"]), sizes, 4)
        mine = inner._lesson_of(lesson, layout)
        known = set(lines_of(inner.examples(layout, mine["roles"])[0]))
        checks = [mine["fresh"], *told]
        names = ("test_seen", "teacher_seen", "teacher_test_seen")
        for name, roles in zip(names, checks, strict=True):
            lines = lines_of(inner.examples(layout, roles)[0])
            assert fact[name] == sum(line in known for line in lines)
            assert len(lines) == fact[name.replace("seen", "examples")]
    # A model of this size has few states: most examples of a check are no new states. The
    # neuron of `can_branch` reads 5 neurons of which one fires at most.
    by_name = {fact["chain"]: fact for fact in facts}
    assert by_name["can_branch"]["teacher_seen"] == by_name["can_branch"]["teacher_examples"]
    assert 0 < by_name["conflict"]["teacher_seen"] < by_name["conflict"]["teacher_examples"]
    assert 0 < by_name["writes"]["teacher_seen"] < by_name["writes"]["teacher_examples"]
    assert by_name["values"]["test_seen"] > 0.9 * by_name["values"]["test_examples"]
    assert all("no inner neuron" in inner._line(fact) for fact in facts[2:])
    assert all("inner neurons in use" in inner._line(fact) for fact in facts[:2])
    # Each table is the hand-written one: each block of SAT that learns has one.
    blocks = ("free", "force", "pick", "empty", "sound", "writes", "can_branch")
    assert set(learned) == {("sat", name) for name in blocks}
    for name in blocks:
        hand = trained.hand(written, "sat", block_of("sat", name))
        assert learned["sat", name].shape == hand.shape and (learned["sat", name] == hand).all()
    # A store with these tables only gives a model with the net: no block of SAT has a
    # table of the base store then. The model runs each formula as the normal program.
    store = {trained.key("sat", SIZE): {name: learned["sat", name] for name in blocks}}
    base = {key: {name: 0 * table for name, table in one.items()} for key, one in base_of.items()}
    base |= {key: base_of[key] for key in base_of if not key.startswith("sat")}
    model = inner.inner_model(store, base, 3, 4, 5, 8, order=2, form=NET)
    formulas = sat.mixed_formulas(60, 5, 0, 8, seed=70 + seed)
    counts = shared.compare_formulas(FastKernel(model), formulas, LIMIT)
    assert counts["stopped"] == counts["same_answer"] == counts["same_guesses"] == 60
    assert counts["formulas"] == 60

    # A teacher that says the opposite of each target. The trainings have the same
    # examples, and each chain is still solved with the same tables: only the check differs.
    results = {}
    for name, given, targets, tables, more, _ in seen:
        results[name] = (given, targets, tables, more)

    def opposite(task, size, *numbers):
        roles = dict(states_of(task, size, *numbers))
        for role in ("force_input", "pick", "can_branch", "sound"):
            roles[role] = 1 - roles[role]
        return roles | {"falsify": roles["falsify"] + 1}

    def same_result(layout, given, targets, **named):
        wanted = results[layout.chain.name]
        for got, old in zip((given, targets), wanted[:2], strict=True):
            assert all(np.array_equal(got[role], old[role]) for role in old)
        return wanted[2], dict(wanted[3])

    monkeypatch.setattr(inner, "states_of", opposite)
    monkeypatch.setattr(inner, "learn", same_result)
    again, others = inner.train(SIZE, written, ("sat",), chains, **few)
    assert set(again) == set(learned)
    assert all((again[key] == table).all() for key, table in learned.items())
    for fact, other in zip(facts, others, strict=True):
        assert other["exact"] and other["wrong_examples"] == other["test_wrong_examples"] == 0
        assert other["teacher_examples"] == fact["teacher_examples"]
        assert other["teacher_wrong_examples"] > 0.2 * other["teacher_examples"]
        assert other["teacher_test_wrong_examples"] > 0.2 * other["teacher_test_examples"]
        same = ("examples", "test_examples", "answers", "weights", "in_use", "sites")
        # `can_branch` reads the neurons of `pick`, which this teacher gives other values:
        # its examples of the teacher are others. Each other chain reads the state.
        same += ("test_seen",)
        if fact["chain"] != "can_branch":
            same += ("teacher_seen", "teacher_test_seen")
        assert all(other[key] == fact[key] for key in same)


def test_the_chain_conflict_of_sat_learns_from_answers_with_the_small_sizes(monkeypatch):
    """The model has 12 clauses and 6 variables. The chain trains with 8 clauses, and both
    lessons come from formulas and their answers: that of the small sizes for the training,
    and that of the model for the check of the whole numbers."""
    size = shared.Sizes(2, 3, 4, 6, 12)
    model, chain, seed = build(size), formula_chain("conflict"), 2
    assert chain.small == SIZE != size
    few = FORMULA_NUMBERS | {"seed": seed}
    start = seed + 10 * trained.TASKS.index("sat")
    planted, states_of, real = sat_answers.planted, inner.states_of, inner.learn
    rules, steps, program = trained.sat_roles, trained.sat_steps, sat.dpll
    drawn, seen, events, inside = [], [], [], []

    def spied(count, sizes, seed):
        drawn.append((count, sizes, seed))
        return planted(count, sizes, seed)

    def asked(*given, **named):
        events.append("teacher")
        inside.append(True)
        try:
            return states_of(*given, **named)
        finally:
            inside.pop()

    def learn(layout, given, targets, **named):
        seen.append((given, targets))
        events.append("learn")
        return real(layout, given, targets, **named)

    # A function of the teacher that runs when the teacher makes no states for a check, and
    # the search program at any time.
    def other(name, function):
        def run(*given, **named):
            if name == "program" or not inside:
                events.append(name)
            return function(*given, **named)

        return run

    monkeypatch.setattr(sat_answers, "planted", spied)
    monkeypatch.setattr(inner, "states_of", asked)
    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(trained, "sat_roles", other("rules", rules))
    monkeypatch.setattr(trained, "sat_steps", other("search", steps))
    monkeypatch.setattr(sat, "dpll", other("program", program))
    learned, (fact,) = inner.train(size, model, ("sat",), {"sat": (chain,)}, **few)
    monkeypatch.undo()
    # The lesson of the model and its test, then those of the small sizes. No state of the
    # teacher is made before the last training, and no function of the teacher runs for a
    # lesson or in a training: the targets of the small sizes come from the answers too.
    assert drawn == [
        (300, size, start),
        (60, size, start + 5),
        (300, SIZE, start),
        (60, SIZE, start + 5),
    ]
    last = len(events) - 1 - events[::-1].index("learn")
    assert events[last + 1 :] == ["teacher", "teacher"] and "teacher" not in events[:last]
    assert set(events) == {"learn", "teacher"}
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["small"] == dataclasses.asdict(SIZE) and fact["small_examples"] == 20_000
    assert (fact["examples"], fact["test_examples"]) == (20_000, 4_000)
    assert fact["sites"] == 8 and fact["in_use"] == fact["places"] == {"empty": 12}
    assert fact["tried"][-1] == {"seed": fact["tried"][-1]["seed"], "fits": True, "wrong": 0}
    assert fact["widened"] == 0
    assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
    assert fact["teacher_examples"] > 20_000
    # The facts of the two lessons: 6 variables in the model, and 5 in the training.
    assert (fact["answers"]["causes"], fact["answers"]["marked"]) == (6, 20_000)
    assert (fact["small_answers"]["causes"], fact["small_answers"]["marked"]) == (5, 20_000)
    # The counts of the examples of a check that the lesson of the model has too.
    assert 0 < fact["teacher_seen"] < fact["teacher_examples"]
    assert 0 < fact["test_seen"] <= fact["test_examples"]
    assert 0 < fact["teacher_test_seen"] < fact["teacher_test_examples"]
    assert fact["small_answers"]["known"] and fact["small_answers"]["check"]["misfits"] == 0
    assert list(fact).index("small") < list(fact).index("small_answers")
    # The examples of each training are those of the lesson of the small sizes.
    little = inner._formula_lesson(SIZE, 300, 20_000, 5_000, start)["roles"]
    for given, targets in seen:
        assert set(given) == {"tight"} and set(targets) == {"sound"}
        assert np.array_equal(given["tight"], little["tight"][:20_000])
        assert np.array_equal(targets["sound"], little["sound"])
    for name in ("empty", "sound"):
        hand = trained.hand(model, "sat", block_of("sat", name))
        assert learned["sat", name].shape == hand.shape and (learned["sat", name] == hand).all()
    line = inner._line(fact)
    assert "trained with the sizes of a smaller model (20000 examples)" in line

    # A lesson of the small sizes that fails is the reason of the chain: no training.
    whole = inner._formula_lesson

    def lesson(sizes, *numbers):
        if sizes == SIZE:
            return {"failed": "The reason of the small sizes."}
        return whole(sizes, *numbers)

    monkeypatch.setattr(inner, "_formula_lesson", lesson)
    monkeypatch.setattr(inner, "learn", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    learned, (fact,) = inner.train(size, model, ("sat",), {"sat": (chain,)}, **few)
    assert not learned and not fact["exact"] and fact["examples"] == 0
    assert fact["failed"] == "The reason of the small sizes." and "tried" not in fact
    assert fact["small_answers"] is None and fact["answers"]["causes"] == 6


def test_too_few_formulas_fail_each_chain_of_sat_with_answers(written, monkeypatch):
    """With too few answers the lesson fails: no chain trains, and the teacher makes no
    state."""
    monkeypatch.setattr(inner, "learn", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    monkeypatch.setattr(trained, "sat_roles", no_teacher)
    chains = {"sat": inner.ANSWER_FORMULAS}
    options = {"searches": 1, "random": 300, "few": 100, "device": "cpu"}
    learned, facts = inner.train(SIZE, written, ("sat",), chains, **options)
    assert not learned and len(facts) == 4
    for fact in facts:
        assert fact["source"] == "answers" and not fact["exact"] and fact["examples"] == 0
        assert fact["failed"] == "A candidate is in no answer: the search needs more answers."
        assert "tried" not in fact and "answers" not in fact and "wrong_examples" not in fact
        assert "small" not in fact
        assert inner._line(fact).startswith(f"sat {fact['chain']} (shared, from answers): not")


def maze_chain(name):
    return next(chain for chain in inner.ANSWER_MAZE if chain.name == name)


def test_a_chain_of_the_maze_that_cannot_learn_from_answers(written, monkeypatch):
    """A chain of the maze with the source "answers": its sites are the grid or one site,
    it has no examples of two states, and its groups are among the roles that mazes and
    their ways give. The errors come before a maze is made."""
    monkeypatch.setattr(maze_answers, "planted", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)

    def refused(chains, text, **numbers):
        numbers = {"searches": 30, "random": 9, "few": 0} | numbers
        with pytest.raises(ValueError, match=text):
            inner.train(SIZE, written, ("maze",), {"maze": chains}, **numbers)

    def changed(name, **changes):
        return dataclasses.replace(maze_chain(name), **changes)

    text = "The chain moves of maze has the source `answers`: a chain of the maze has no rule"
    refused((changed("moves", late=("move",)),), f"{text} for two states")
    for name in ("causes", "found", "digits", "variables", "cells"):
        text = f"The task maze has no sites `{name}` for the method `shared` and the source"
        refused((changed("moves", sites=name),), text)
        refused((changed("arrived", sites=name),), text)
    text = "of maze has the source `answers`: a chain of the maze with blocks of `loose`"
    refused((changed("moves", loose=("option",)),), text)
    refused((changed("arrived", loose=("arrived",)),), text)
    # A role that mazes and their ways do not give: an inner block as a block with a
    # target, or as a given group. The links say nothing of a neuron that the training
    # places itself.
    for name in ("option", "move"):
        chain = inner.Chain("some", (), (name,), method="shared", sites="one", source="answers")
        text = "of maze has the source `answers`: the answers do not give the role `option`"
        refused((chain,), text)
    chain = inner.Chain("some", (), ("can_move",), method="shared", sites="one", source="answers")
    refused((chain,), "of maze has the source `answers`: the answers do not give the role `move`")
    # The chains of the maze have one source: the search of a lesson from ways has
    # another order of the directions than the teacher.
    text = "The chains of the maze have one source: a search from answers has another order"
    for other in (changed("arrived", source="teacher"), inner.SHARED_CHAINS["maze"][0]):
        refused((maze_chain("moves"), other), text)
        refused((other, maze_chain("arrived")), text)
    # Numbers below 0, also with no chain that reads them.
    for numbers in ({"random": -1}, {"few": -1}, {"searches": 0}):
        refused(inner.ANSWER_MAZE, "A training needs 1 made-up problem or more", **numbers)
    # The two chains pass the check of the form: the links or the grid as the sites, the
    # grid with a name or with none, and `small` are no errors for a chain of the maze.
    sizes = inner.sizes_of(written, "maze")
    grids = (changed("moves", sites="grid"), changed("moves", sites=None))
    for chain in (*inner.ANSWER_MAZE, *grids):
        assert inner._answer_form("maze", chain, sizes, 4) is None
        assert inner._maze_form(chain, sizes, 4) is None
    assert maze_chain("moves").small == SIZE and maze_chain("moves").sites == "links"


def test_the_chains_of_the_maze_with_answers(written):
    """`ANSWER_MAZE`: each block of the maze that learns is in one of two chains with the
    source "answers"."""
    names = [chain.name for chain in inner.ANSWER_MAZE]
    assert names == ["moves", "arrived"]
    assert {(chain.source, chain.method) for chain in inner.ANSWER_MAZE} == {("answers", "shared")}
    # The first one is the chain of the method "shared", with another source.
    (base,) = inner.SHARED_CHAINS["maze"]
    # Its sites come from the links of the ways, and not from the rows and the columns.
    assert base.sites is None
    assert inner.ANSWER_MAZE[0] == dataclasses.replace(base, source="answers", sites="links")
    assert base.source == "teacher"
    # The other one is the block of no chain of the teacher: a chain with no inner block.
    arrived = inner.ANSWER_MAZE[1]
    assert (arrived.inner, arrived.taught, arrived.sites) == ((), ("arrived",), "one")
    assert arrived.small is None
    blocks = [name for chain in inner.ANSWER_MAZE for name in (*chain.inner, *chain.taught)]
    assert sorted(blocks) == sorted(block.name for block in trained.BLOCKS["maze"])
    assert len(blocks) == len(set(blocks)) == 5
    # What each chain reads and learns: the roles that mazes and their ways give. The block
    # `enters` has two groups with the same target.
    sizes = inner.sizes_of(written, "maze")
    needed = {
        chain.name: inner._needed(inner.Layout("maze", chain, sizes, 4))
        for chain in inner.ANSWER_MAZE
    }
    assert needed == {
        "moves": ["here", "free", "can_move", "enters", "enters"],
        "arrived": ["arrive", "arrived"],
    }
    assert inner.MAZE_ANSWER_ROLES == ("here", "free", "arrive", "can_move", "arrived", "enters")
    assert {name for names in needed.values() for name in names} == set(inner.MAZE_ANSWER_ROLES)
    # No role of an inner neuron is among them.
    assert not {"option", "move"} & set(inner.MAZE_ANSWER_ROLES)
    # No hand-written neuron reads an inner neuron of these chains, and no chain of the
    # maze needs the roles of a guess of Sudoku.
    for chain in inner.ANSWER_MAZE:
        assert inner.obstacles(written, "maze", chain) == []
        assert not inner._needs_guess("maze", chain, sizes, 4)
    # A model with the net has these chains: no block of its maze is left to the teacher.
    assert inner.COST_CHAINS["maze"] is inner.ANSWER_MAZE


def test_the_lesson_of_the_maze(written, monkeypatch):
    """`_maze_lesson`: made-up mazes with a way each, the links of the ways, and the roles
    in the states of the ways and in random states. The teacher makes no state and no
    target."""
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(trained, "maze_steps", no_teacher)
    monkeypatch.setattr(maze, "escape", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    drawn, planted = [], maze_answers.planted

    def spied(count, size, seed):
        drawn.append((count, size, seed))
        return planted(count, size, seed)

    monkeypatch.setattr(maze_answers, "planted", spied)
    lesson = inner._maze_lesson(SIZE, 300, 4000, 0, 7)
    monkeypatch.undo()
    # The mazes of the training, and a fifth as many others for the test.
    assert drawn == [(300, SIZE, 7), (60, SIZE, 12)]
    assert set(lesson) == {"roles", "fresh", "links", "moves", "facts"}
    links = lesson["links"]
    assert links.shape == (12, 12) and (links == maze_answers.known_links(3, 4)).all()
    facts = lesson["facts"]
    assert (facts["answers"], facts["links"], facts["known"]) == (300, 34, True)
    # What the steps into a cell have in common: the search is in a neighbor, and the cell
    # is free. The second is one neuron for each of the 12 cells.
    assert maze_answers.same_moves(lesson["moves"], maze_answers.known_moves(3, 4))
    assert (facts["needs"], facts["rule"]) == (12, True)
    check = facts["check"]
    assert (check["answers"], check["misfits"], check["strays"]) == (60, 0, 0)
    assert json.loads(json.dumps(facts)) == facts
    numbers = {"roles": (300, 4000, 7, facts), "fresh": (60, 800, 12, check)}
    for key, (count, random, seed, told) in numbers.items():
        roles = lesson[key]
        assert set(roles) == set(inner.MAZE_ANSWER_ROLES)
        # The states: those of the ways first, then the random ones.
        quiz, ways = maze_answers.planted(count, SIZE, seed)
        states = maze_answers.states(quiz, ways, seed + 1)
        of_ways = sum(len(way) for way in ways)
        assert len(states["here"]) == of_ways and told["states"] == of_ways + random
        states = trained.joined(states, trained.maze_random(random, 3, 4, seed + 4))
        for name in ("here", "free", "arrive"):
            assert roles[name].shape == (of_ways + random, 12)
            assert (roles[name] == states[name]).all()
        # The random states are not those of the teacher, which have another seed: the
        # check of the teacher has other states.
        theirs = trained.maze_random(random, 3, 4, seed + 2)
        assert (theirs["free"] != roles["free"][of_ways:]).any(axis=1).mean() > 0.5
        # The targets of the links are those of the teacher with the order of the cells, in
        # each state, and not those of the teacher with the order of the hand-written model.
        sizes = {"rows": 3, "columns": 4}
        told = trained.roles_of("maze", states, sizes | {"directions": maze.CELL_ORDER})
        for name in ("can_move", "arrived", "enters"):
            assert roles[name].shape == told[name].shape and (roles[name] == told[name]).all()
            assert roles[name].dtype == told[name].dtype
        hand = trained.roles_of("maze", states, sizes)
        assert 0.02 < (roles["enters"] != hand["enters"]).any(axis=1).mean() < 0.5
        assert 0.3 < roles["can_move"].mean() < 0.9 and 0.1 < roles["arrived"].mean() < 0.4
    assert check["steps"] == sum(len(way) - 1 for way in maze_answers.planted(60, SIZE, 12)[1])
    # Each chain has each state.
    sizes = inner.sizes_of(written, "maze")
    for chain in inner.ANSWER_MAZE:
        layout = inner.Layout("maze", chain, sizes, 4)
        mine = inner._lesson_of(lesson, layout)
        assert mine["links"] is lesson["links"] and mine["facts"] is lesson["facts"]
        for key, count in (("roles", facts["states"]), ("fresh", check["states"])):
            given, targets = inner.examples(layout, mine[key])
            lengths = {len(table) for table in (*given.values(), *targets.values())}
            assert lengths == {count}
            assert all((table == lesson[key][role]).all() for role, table in mine[key].items())
    # A lesson that failed stays as it is.
    failed = {"failed": "The reason."}
    assert inner._lesson_of(failed, inner.Layout("maze", maze_chain("moves"), sizes, 4)) is failed
    # The maze has no states with few causes: `few` is not read. With no random state, the
    # lesson has the states of the ways.
    other = inner._maze_lesson(SIZE, 300, 4000, 999, 7)
    assert all((other["roles"][name] == lesson["roles"][name]).all() for name in lesson["roles"])
    assert other["facts"] == facts
    none = inner._maze_lesson(SIZE, 300, 0, 0, 7)
    count = facts["states"] - 4000
    assert none["facts"]["states"] == count and none["facts"]["check"]["states"] > 100
    assert (none["roles"]["free"] == lesson["roles"]["free"][:count]).all()
    # Fewer than 5 random states: the test has the states of its ways.
    assert inner._maze_lesson(SIZE, 300, 4, 0, 7)["facts"]["check"] == none["facts"]["check"]


def test_a_lesson_of_the_maze_needs_two_rows_and_two_columns():
    """A cell at an end of a grid of one row or of one column has one neighbor, and what
    the steps into it have in common is then more than a move needs: no lesson is made."""
    for change in ({"rows": 1}, {"columns": 1}):
        size = dataclasses.replace(inner.SMALL_SIZES, **change)
        with pytest.raises(ValueError, match="needs a grid with two rows and two columns"):
            inner._maze_lesson(size, 20, 100, 0, 0)
    two = dataclasses.replace(inner.SMALL_SIZES, rows=2)
    assert "roles" in inner._maze_lesson(two, 300, 100, 0, 0)


def test_the_lesson_of_the_maze_has_the_targets_of_its_steps(monkeypatch):
    """The targets of a lesson follow what the steps of its ways have in common, and no
    table of the grid. The check gives a lesson other common things: a step enters the
    cell 7 from each cell, and a cell of the last row with no need that it is free. Each
    target then follows these."""
    real, grid = maze_answers.moves, maze_answers.known_moves(3, 4)
    near = maze_answers.known_links(3, 4)

    def changed(mazes, ways):
        found = real(mazes, ways)
        found["never"]["here"][7, :] = False
        found["always"]["free"][8:, :] = False
        return found

    monkeypatch.setattr(maze_answers, "moves", changed)
    # The two tables of the grid are for the facts `known` and `rule` only.
    monkeypatch.setattr(maze_answers, "known_links", lambda rows, columns: near)
    monkeypatch.setattr(maze_answers, "known_moves", no_teacher)
    monkeypatch.setattr(maze_answers, "link_roles", no_teacher)
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(maze, "neighbors", no_teacher)
    with pytest.raises(AssertionError, match="The teacher got a question"):
        inner.maze_moves(SIZE, 300, 3)
    monkeypatch.setattr(maze_answers, "known_moves", lambda rows, columns: grid)
    lesson = inner._maze_lesson(SIZE, 300, 3000, 0, 3)
    monkeypatch.undo()
    facts = lesson["facts"]
    # The links are those of the ways: nothing changed them.
    assert (lesson["links"] == near).all() and facts["known"] and facts["links"] == 34
    assert not facts["rule"] and facts["needs"] == 8
    assert facts["check"]["misfits"] == facts["check"]["strays"] == 0
    for roles in (lesson["roles"], lesson["fresh"]):
        here, free, enters = roles["here"] > 0, roles["free"] > 0, roles["enters"]
        other = 0
        for number in range(len(here)):
            (place,) = np.flatnonzero(here[number])
            cells = [
                cell
                for cell in range(12)
                if (near[place, cell] or cell == 7) and (free[number, cell] or cell >= 8)
            ]
            assert enters[number].tolist() == [int(cell in cells[:1]) for cell in range(12)]
            assert roles["can_move"][number, 0] == bool(cells)
            plain = [cell for cell in range(12) if near[place, cell] and free[number, cell]]
            other += cells[:1] != plain[:1]
        # Many states have another target than with the rule of the grid.
        assert other > 0.1 * len(here)

    # Too few ways give too few links: a step of a way of the test is no link, the lesson
    # fails with the reason, and no roles are made.
    monkeypatch.setattr(inner, "_maze_roles", no_teacher)
    full = shared.Sizes(3, **shared.BASE)
    failed = inner._maze_lesson(full, 100, 3000, 0, 0)
    assert set(failed) == {"failed"}
    count, rest = failed["failed"].split(" ", 1)
    assert int(count) > 0 and rest == (
        "steps of the ways of the mazes of the test are no links: the ways of the training "
        "are too few for each link."
    )
    assert inner.maze_links(full, 100, 0) == failed
    # The check reads the ways of the test only: it gets the links of the training.
    seen = []
    monkeypatch.setattr(
        maze_answers, "misfits", lambda ways, links: seen.append((len(ways), links.sum())) or 2
    )
    assert inner.maze_links(SIZE, 300, 3)["failed"].startswith("2 steps of the ways")
    assert seen == [(60, 34)]
    monkeypatch.undo()
    # Ways enough for each link can be too few for what the steps have in common: a step
    # of a way of the test does not have a thing that each step of the training had. The
    # lesson fails then too, with its own reason.
    monkeypatch.setattr(inner, "_maze_roles", no_teacher)
    kinds = {"links": 0, "steps": 0, "fine": 0}
    for seed in range(40):
        found, links = inner.maze_moves(SIZE, 50, seed), inner.maze_links(SIZE, 50, seed)
        if "failed" in links:
            assert found == links
            kinds["links"] += 1
        elif "failed" in found:
            count, rest = found["failed"].split(" ", 1)
            assert int(count) > 0 and rest == (
                "steps of the ways of the mazes of the test do not have what the steps of the "
                "ways of the training have in common: the ways of the training are too few."
            )
            assert inner._maze_lesson(SIZE, 50, 3000, 0, seed) == found
            kinds["steps"] += 1
        else:
            assert found["check"]["strays"] == 0 and found["facts"]["needs"] >= 12
            kinds["fine"] += 1
    assert min(kinds.values()) >= 1, kinds
    # The check reads the mazes and the ways of the test, with the things of the training.
    seen = []

    def strays(mazes, ways, found):
        seen.append((len(mazes), len(ways), int(found["always"]["free"].sum())))
        return 3

    monkeypatch.setattr(maze_answers, "misfit_steps", strays)
    assert inner.maze_moves(SIZE, 300, 3)["failed"].startswith("3 steps of the ways")
    assert seen == [(60, 60, 12)]


def cell_order_tables(size, chains=inner.ANSWER_MAZE):
    """Return the hand-written tables of the chains of the maze for a search with the order
    of the cells: those of a model that is built with this order of the four directions.
    The model of `build` has the order of `maze.DIRECTIONS`."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(maze, "DIRECTIONS", maze.CELL_ORDER)
        other = build(size)
    return {chain.name: by_hand(other, "maze", chain) for chain in chains}


def plain_rule(layout, rows, columns, directions):
    """Return the tables of the hand-written rule of the chain `moves` in the form of a
    training with shared weights, for an order of the four directions: whole numbers, the
    same in each cell. The kind number d of the option neurons and of the move neurons of
    a cell is for the direction number d. An option neuron fires if the search is in its
    cell and the neighbor in its direction is free, and a move neuron if its option fires
    and no option of an earlier direction of its cell does."""
    cells = rows * columns
    blocks = {block.name: block for block in layout.blocks}
    tables = {name: np.zeros(layout.shape(block), dtype=np.int64) for name, block in blocks.items()}
    begin = {name: layout.columns(block) for name, block in blocks.items()}
    for here in range(cells):
        row, column = divmod(here, columns)
        for kind, (down, right) in enumerate(directions):
            line = kind * cells + here
            other = None
            if 0 <= row + down < rows and 0 <= column + right < columns:
                other = (row + down) * columns + column + right
            tables["option"][line, begin["option"]["here"][0] + here] = 1
            tables["option"][line, -1] = -1
            if other is not None:
                tables["option"][line, begin["option"]["free"][0] + other] = 1
                for start, _ in layout.rows(blocks["enters"]).values():
                    tables["enters"][start + other, begin["enters"]["move"][0] + line] = 1
            for earlier in range(kind + 1):
                column_of = begin["move"]["option"][0] + earlier * cells + here
                tables["move"][line, column_of] = 1 if earlier == kind else -1
            tables["can_move"][0, begin["can_move"]["move"][0] + line] = 1
    return tables


MAZE_NUMBERS = {"searches": 300, "random": 4_000, "few": 0, "device": "cpu"}


def given_lines(given):
    """Return the given values of some examples as one line for each example: the values of
    each given group, side by side."""
    tables = [np.asarray(given[name]).reshape(len(given[name]), -1) for name in sorted(given)]
    return [tuple(line) for line in np.concatenate(tables, axis=1).tolist()]


@pytest.mark.parametrize("seed", [1, 4])
def test_the_chains_of_the_maze_get_their_examples_from_mazes_and_their_ways(
    seed, written, monkeypatch
):
    """The two chains of `ANSWER_MAZE`, with a training that is made up: it returns the
    hand-written tables of a search with the order of the cells. Each example of each
    training comes from mazes and their ways: the lesson that is made with no function of
    the teacher. These tables give each target of the lesson. The teacher is a check
    after a training, with the order of the cells."""
    few, base_of = MAZE_NUMBERS | {"seed": seed}, hand_store(written)
    # The lesson, with no teacher: its seed is the one of the task in a training.
    start = seed + 10 * trained.TASKS.index("maze")
    with monkeypatch.context() as patch:
        patch.setattr(trained, "maze_roles", no_teacher)
        patch.setattr(trained, "maze_steps", no_teacher)
        patch.setattr(inner, "states_of", no_teacher)
        lesson = inner._maze_lesson(SIZE, 300, 4_000, 0, start)
    sizes = inner.sizes_of(written, "maze")
    ordered, in_hand_order = cell_order_tables(SIZE), {}
    for chain in inner.ANSWER_MAZE:
        in_hand_order[chain.name] = by_hand(written, "maze", chain)
    assert (ordered["arrived"]["arrived"] == in_hand_order["arrived"]["arrived"]).all()
    assert (ordered["moves"]["enters"] != in_hand_order["moves"]["enters"]).any()
    seen, events, results = [], [], [ordered]

    def learn(layout, given, targets, **named):
        name = layout.chain.name
        seen.append((name, given, targets, named["sites"]))
        events.append(("learn", name))
        used = {"option": 34, "move": 34} if name == "moves" else {}
        return results[0][name], {"joined": 0, "rounds": [0], "loss": 0.0, "in_use": used}

    rules, states_of, planted = trained.maze_roles, inner.states_of, maze_answers.planted
    steps, program, inside = trained.maze_steps, maze.escape, []

    # The functions of the teacher run when the teacher makes its states for a check, and
    # at no other time: not for a lesson, and not in a training.
    def told(*given, **named):
        events.append("rules of the teacher" if inside else "rules with no check")
        return rules(*given, **named)

    def searched(*given, **named):
        events.append("search of the teacher" if inside else "search with no check")
        return steps(*given, **named)

    def solved(*given, **named):
        events.append("program")
        return program(*given, **named)

    def asked(*given, **named):
        events.append(("states of the teacher", given, tuple(named)))
        inside.append(True)
        try:
            return states_of(*given, **named)
        finally:
            inside.pop()

    def drawn(count, size, seed):
        events.append(("mazes", count, size, seed))
        return planted(count, size, seed)

    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(trained, "maze_roles", told)
    monkeypatch.setattr(trained, "maze_steps", searched)
    monkeypatch.setattr(maze, "escape", solved)
    monkeypatch.setattr(inner, "states_of", asked)
    monkeypatch.setattr(maze_answers, "planted", drawn)
    chains = {"maze": inner.ANSWER_MAZE}
    learned, facts = inner.train(SIZE, written, ("maze",), chains, **few)
    assert [fact["chain"] for fact in facts] == ["moves", "arrived"]
    # The mazes are drawn once for the lesson of the task and once for its test, before
    # each training. The teacher makes its states once, after the training of the first
    # chain, with the order of the cells: a check of each chain reads them.
    assert events[:2] == [("mazes", 300, SIZE, start), ("mazes", 60, SIZE, start + 5)]
    assert [event for event in events if event[0] == "mazes"] == events[:2]
    asked_for = [event for event in events if event[0] == "states of the teacher"]
    assert [event[1:] for event in asked_for] == [
        (("maze", SIZE, 300, 4_000, 0, start, maze.CELL_ORDER), ()),
        (("maze", SIZE, 60, 800, 0, start + 5, maze.CELL_ORDER), ()),
    ]
    assert events[2] == ("learn", "moves") and events[3] == asked_for[0]
    assert "rules of the teacher" in events and "search of the teacher" in events
    assert not {"rules with no check", "search with no check", "program"} & set(events)
    assert [event for event in events if event[0] == "learn"] == [
        ("learn", "moves"),
        ("learn", "arrived"),
    ]
    # Each training of a chain has the examples of the lesson, and no other one. The sites
    # of `moves` are the cells of the grid, and `arrived` is one site.
    for name, given, targets, sites in seen:
        layout = inner.Layout("maze", maze_chain(name), sizes, 4)
        expected = inner.examples(layout, inner._lesson_of(lesson, layout)["roles"])
        for got, wanted in zip((given, targets), expected, strict=True):
            assert set(got) == set(wanted)
            assert all(np.array_equal(got[role], wanted[role]) for role in wanted)
        assert len(sites.spots) == (12 if name == "moves" else 1)
    # The links of the lesson give the cells their rows and columns: those of the grid.
    assert seen[0][3].spots.tolist() == [[cell // 4, cell % 4] for cell in range(12)]
    assert set(seen[0][1]) == {"here", "free"} and set(seen[0][2]) == {"can_move", "enters"}
    assert set(seen[1][1]) == {"arrive"} and set(seen[1][2]) == {"arrived"}
    count = lesson["facts"]["states"]
    assert count == sum(len(way) for way in planted(300, SIZE, start)[1]) + 4_000
    for fact in facts:
        name = fact["chain"]
        assert fact["exact"] and (fact["source"], fact["method"]) == ("answers", "shared")
        assert fact["examples"] == count
        assert fact["test_examples"] == lesson["facts"]["check"]["states"] > 800
        assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
        # The facts of the lesson.
        told_of = fact["answers"]
        assert (told_of["answers"], told_of["links"], told_of["known"]) == (300, 34, True)
        assert told_of == lesson["facts"] and told_of["check"]["misfits"] == 0
        assert "small" not in fact and "small_answers" not in fact and "failed" not in fact
        # The check with the teacher: its states are others, and each of them is right.
        assert fact["teacher_examples"] > 4_000 and fact["teacher_test_examples"] > 800
        assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
        assert fact["tried"] == [{"seed": seed, "fits": True, "wrong": 0}]
        line = inner._line(fact)
        assert line.startswith(f"maze {name} (shared, from answers): solved, 0 of {count}")
    assert [fact["sites"] for fact in facts] == [12, 1]
    # The examples of each check that the lesson has too: the count of the facts is the
    # count of the lines that are the same, neuron for neuron.
    told_states = [states_of("maze", SIZE, 300, 4_000, 0, start, maze.CELL_ORDER)]
    told_states += [states_of("maze", SIZE, 60, 800, 0, start + 5, maze.CELL_ORDER)]
    for fact in facts:
        layout = inner.Layout("maze", maze_chain(fact["chain"]), sizes, 4)
        known = set(given_lines(inner.examples(layout, lesson["roles"])[0]))
        checks = [lesson["fresh"], *told_states]
        names = ("test_seen", "teacher_seen", "teacher_test_seen")
        for name, roles in zip(names, checks, strict=True):
            lines = given_lines(inner.examples(layout, roles)[0])
            assert fact[name] == sum(line in known for line in lines)
            assert len(lines) == fact[name.replace("seen", "examples")]
    # A model of this size has few states: most examples of a check are no new states. The
    # neuron of `arrived` reads 12 neurons of which one fires at most.
    by_name = {fact["chain"]: fact for fact in facts}
    assert by_name["arrived"]["teacher_seen"] == by_name["arrived"]["teacher_examples"]
    assert 0.2 * by_name["moves"]["teacher_examples"] < by_name["moves"]["teacher_seen"]
    assert by_name["moves"]["teacher_seen"] < by_name["moves"]["teacher_examples"]
    # The tables of the trainings are the learned weights: each block of the maze has one.
    blocks = ("option", "move", "can_move", "enters", "arrived")
    assert set(learned) == {("maze", name) for name in blocks}
    for name in blocks:
        chain = "arrived" if name == "arrived" else "moves"
        assert (learned["maze", name] == ordered[chain][name]).all()
    # A store with these tables only gives a model with the net: no block of the maze has a
    # table of the base store then. The model makes the moves of the normal program with
    # the order of the cells in each maze, and not those of the program with the order of
    # the hand-written model in each.
    monkeypatch.setattr(maze, "escape", program)
    store = {trained.key("maze", SIZE): {name: learned["maze", name] for name in blocks}}
    base = {key: {name: 0 * table for name, table in one.items()} for key, one in base_of.items()}
    base |= {key: base_of[key] for key in base_of if not key.startswith("maze")}
    model = inner.inner_model(store, base, 3, 4, 5, 8, order=2, form=NET)
    mazes = maze.random_mazes(80, 3, 4, seed=70 + seed)
    fast = FastKernel(model)
    counts = shared.compare_mazes(fast, mazes, LIMIT, directions=maze.CELL_ORDER)
    assert counts["stopped"] == counts["same_answer"] == counts["same_moves"] == counts["mazes"]
    assert counts["mazes"] == 80 and 40 < counts["way_out"] < 80
    other = shared.compare_mazes(fast, mazes, LIMIT)
    assert other["stopped"] == 80 and other["way_out"] == counts["way_out"]
    assert 20 < other["same_moves"] <= other["same_answer"] < 80
    # A model with no net has no chain `arrived`: the block is a block of no chain there.
    with pytest.raises(ValueError, match="The store has the block arrived of maze, which is in"):
        inner.inner_model(store, base, 3, 4, 5, 8, order=2)
    with pytest.raises(ValueError, match="The store has only a part of the chain moves of maze"):
        part = {trained.key("maze", SIZE): {"option": learned["maze", "option"]}}
        inner.inner_model(part, base, 3, 4, 5, 8, order=2, form=NET)
    monkeypatch.setattr(maze, "escape", solved)

    # The tables of the hand-written model do not give the targets of the lesson: their
    # search has another order of the directions. The chain `moves` is then not solved.
    events.clear()
    results[0] = in_hand_order
    again, others = inner.train(SIZE, written, ("maze",), chains, **few)
    assert set(again) == {("maze", "arrived")} and [fact["exact"] for fact in others] == [0, 1]
    assert others[0]["tried"] == [{"seed": seed, "fits": True, "wrong": 0}]
    assert 0.02 * count < others[0]["wrong_examples"] < 0.5 * count
    assert others[0]["teacher_wrong_examples"] > 0.02 * others[0]["teacher_examples"]
    assert not {"rules with no check", "search with no check", "program"} & set(events)

    # A teacher with the order of the hand-written model as the check. The trainings have
    # the same examples, and each chain is still solved with the same tables: only the
    # check differs, and for the chain `moves` only.
    def hand_order(task, size, *numbers):
        return states_of(task, size, *numbers[:4])

    results[0] = ordered
    monkeypatch.setattr(inner, "states_of", hand_order)
    again, others = inner.train(SIZE, written, ("maze",), chains, **few)
    assert set(again) == set(learned)
    assert all((again[key] == table).all() for key, table in learned.items())
    for fact, other in zip(facts, others, strict=True):
        assert other["exact"] and other["wrong_examples"] == other["test_wrong_examples"] == 0
        same = ("examples", "test_examples", "answers", "weights", "in_use", "sites", "test_seen")
        assert all(other[key] == fact[key] for key in same)
    assert others[0]["teacher_wrong_examples"] > 0.02 * others[0]["teacher_examples"]
    assert others[0]["teacher_test_wrong_examples"] > 0.02 * others[0]["teacher_test_examples"]
    assert others[1]["teacher_wrong_examples"] == others[1]["teacher_test_wrong_examples"] == 0

    # The chain of the maze with the teacher as its source: the states of the teacher are
    # its lesson, with the order of the teacher, which is no argument of the call. The
    # hand-written tables give each target of them.
    events.clear()
    results[0] = in_hand_order
    monkeypatch.setattr(inner, "states_of", asked)
    told = {"maze": inner.SHARED_CHAINS["maze"]}
    again, (fact,) = inner.train(SIZE, written, ("maze",), told, **few)
    asked_for = [event for event in events if event[0] == "states of the teacher"]
    assert [event[1:] for event in asked_for] == [
        (("maze", SIZE, 300, 4_000, 0, start), ()),
        (("maze", SIZE, 60, 800, 0, start + 5), ()),
    ]
    assert events[0] == asked_for[0] and not [event for event in events if event[0] == "mazes"]
    assert fact["exact"] and fact["source"] == "teacher" and "answers" not in fact
    assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0


def test_the_chain_moves_of_the_maze_gets_two_lessons_with_the_small_sizes(monkeypatch):
    """The model has 4 rows and 5 columns. The chain trains with 3 rows and 4 columns, and
    both lessons come from mazes and their ways: that of the small sizes for the training,
    and that of the model for the check of the whole numbers. The training is made up: it
    returns the hand-written rule in the order of the cells, with the weights of a cell
    in each cell of the small sizes (`plain_rule`)."""
    size = shared.Sizes(2, 4, 5, 5, 8)
    model, chain, seed = build(size), maze_chain("moves"), 2
    assert chain.small == SIZE != size
    few = MAZE_NUMBERS | {"seed": seed}
    start = seed + 10 * trained.TASKS.index("maze")
    planted, states_of = maze_answers.planted, inner.states_of
    rules, steps, program = trained.maze_roles, trained.maze_steps, maze.escape
    large = cell_order_tables(size, (chain,))["moves"]
    drawn, seen, events, inside = [], [], [], []

    def spied(count, sizes, seed):
        drawn.append((count, sizes, seed))
        return planted(count, sizes, seed)

    def asked(*given, **named):
        events.append("teacher")
        assert given[-1] == maze.CELL_ORDER
        inside.append(True)
        try:
            return states_of(*given, **named)
        finally:
            inside.pop()

    def learn(layout, given, targets, **named):
        seen.append((layout, given, targets))
        events.append("learn")
        used = {"option": 48, "move": 48}
        small = plain_rule(layout, SIZE.rows, SIZE.columns, maze.CELL_ORDER)
        return small, {"joined": 0, "rounds": [0], "loss": 0.0, "in_use": used}

    # A function of the teacher that runs when the teacher makes no states for a check, and
    # the search program at any time.
    def other(name, function):
        def run(*given, **named):
            if name == "program" or not inside:
                events.append(name)
            return function(*given, **named)

        return run

    monkeypatch.setattr(maze_answers, "planted", spied)
    monkeypatch.setattr(inner, "states_of", asked)
    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(trained, "maze_roles", other("rules", rules))
    monkeypatch.setattr(trained, "maze_steps", other("search", steps))
    monkeypatch.setattr(maze, "escape", other("program", program))
    learned, (fact,) = inner.train(size, model, ("maze",), {"maze": (chain,)}, **few)
    monkeypatch.undo()
    # The lesson of the model and its test, then those of the small sizes. No state of the
    # teacher is made before the training, and no function of the teacher runs for a
    # lesson or in a training: the targets of the small sizes come from the ways too.
    assert drawn == [
        (300, size, start),
        (60, size, start + 5),
        (300, SIZE, start),
        (60, SIZE, start + 5),
    ]
    assert events == ["learn", "teacher", "teacher"]
    whole = inner._maze_lesson(size, 300, 4_000, 0, start)
    little = inner._maze_lesson(SIZE, 300, 4_000, 0, start)
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["small"] == dataclasses.asdict(SIZE)
    assert fact["small_examples"] == little["facts"]["states"]
    assert fact["examples"] == whole["facts"]["states"] > fact["small_examples"]
    assert fact["test_examples"] == whole["facts"]["check"]["states"]
    assert fact["sites"] == 12 and fact["widened"] == 0
    assert fact["tried"] == [{"seed": seed, "fits": True, "wrong": 0}]
    assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
    assert fact["teacher_examples"] > 4_000
    # The facts of the two lessons: 62 links in the model, and 34 in the training.
    assert fact["answers"] == whole["facts"] and fact["small_answers"] == little["facts"]
    assert (fact["answers"]["links"], fact["small_answers"]["links"]) == (62, 34)
    assert fact["answers"]["known"] and fact["small_answers"]["known"]
    assert list(fact).index("small") < list(fact).index("small_answers")
    assert 0 < fact["teacher_seen"] < fact["teacher_examples"]
    # The examples of each check that the lesson of the model has too, counted line for
    # line. The lesson is the one of the larger grid: the examples of the training have
    # 12 cells, and no example of a check is one of them.
    wide = inner.Layout("maze", chain, inner.sizes_of(model, "maze"), 4)
    known = set(given_lines(inner.examples(wide, whole["roles"])[0]))
    assert len(next(iter(known))) == 2 * 20 and len(known) < fact["examples"]
    told = [states_of("maze", size, 300, 4_000, 0, start, maze.CELL_ORDER)]
    told += [states_of("maze", size, 60, 800, 0, start + 5, maze.CELL_ORDER)]
    names = ("test_seen", "teacher_seen", "teacher_test_seen")
    counts = []
    for name, roles in zip(names, (whole["fresh"], *told), strict=True):
        lines = given_lines(inner.examples(wide, roles)[0])
        assert fact[name] == sum(line in known for line in lines)
        assert len(lines) == fact[name.replace("seen", "examples")]
        assert 0 < fact[name] < len(lines)
        counts.append(fact[name])
    assert len(set(counts)) == 3
    # The examples of the training are those of the lesson of the small sizes.
    ((layout, given, targets),) = seen
    assert layout.width["here"] == 12 and layout.spare == 4
    expected = inner.examples(layout, little["roles"])
    for got, wanted in zip((given, targets), expected, strict=True):
        assert set(got) == set(wanted)
        assert all(np.array_equal(got[role], wanted[role]) for role in wanted)
    # The weights of the small sizes at each site of the model: as many weights as the
    # hand-written tables of the model in the order of the cells have, for the two blocks
    # with a target. The places of the inner neurons are others.
    assert set(learned) == {("maze", name) for name in ("option", "move", "can_move", "enters")}
    for name in ("option", "move", "can_move", "enters"):
        assert learned["maze", name].shape == large[name].shape
    for name in ("can_move", "enters"):
        assert np.count_nonzero(learned["maze", name]) == np.count_nonzero(large[name])
    assert np.count_nonzero(large["enters"]) == 2 * 62
    # The rule in the order of the hand-written model is wrong in examples of both lessons.
    in_hand_order = plain_rule(layout, SIZE.rows, SIZE.columns, maze.DIRECTIONS)
    assert inner.wrong(layout, in_hand_order, given, targets, "cpu") > 0.02 * len(given["here"])
    in_cell_order = plain_rule(layout, SIZE.rows, SIZE.columns, maze.CELL_ORDER)
    assert inner.wrong(layout, in_cell_order, given, targets, "cpu") == 0
    line = inner._line(fact)
    assert f"trained with the sizes of a smaller model ({fact['small_examples']} examples)" in line

    # A lesson of the small sizes that fails is the reason of the chain: no training.
    real = inner._maze_lesson

    def lesson(sizes, *numbers):
        if sizes == SIZE:
            return {"failed": "The reason of the small sizes."}
        return real(sizes, *numbers)

    monkeypatch.setattr(inner, "_maze_lesson", lesson)
    monkeypatch.setattr(inner, "learn", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    learned, (fact,) = inner.train(size, model, ("maze",), {"maze": (chain,)}, **few)
    assert not learned and not fact["exact"] and fact["examples"] == 0
    assert fact["failed"] == "The reason of the small sizes." and "tried" not in fact
    assert fact["small_answers"] is None and fact["answers"]["links"] == 62


def test_the_trainings_of_moves_of_a_larger_model_are_those_of_the_small_model(monkeypatch):
    """With the same seed, the chain `moves` of a larger model gets the calls of the descent
    that the chain of the small model gets: the same examples, the same sites, the same seed
    of each training and the same settings. The trainings are made up: one stops, one gives
    whole numbers with wrong examples, and the third solves the chain."""
    chain, seed, larger = maze_chain("moves"), 2, shared.Sizes(2, 4, 5, 5, 8)
    assert chain.small == SIZE
    few = MAZE_NUMBERS | {"seed": seed}
    solved = cell_order_tables(SIZE, (chain,))["moves"]
    runs = {}

    def learn(layout, given, targets, **named):
        calls = runs[size]
        calls.append((layout, given, targets, named))
        if len(calls) == 1:
            facts = {"joined": 0, "rounds": [], "stopped": "the search", "mistakes": 9}
            return None, facts | {"loss": 0.5, "in_use": {}}
        tables, used = solved, {"option": 34, "move": 34}
        if not named["narrow"]:
            # The tables of a training that the module then puts at each cell of the model.
            tables = plain_rule(layout, SIZE.rows, SIZE.columns, maze.CELL_ORDER)
            used = {"option": 48, "move": 48}
        wrong = 5 if len(calls) == 2 else 0
        return tables, {"joined": 0, "rounds": [wrong], "loss": 0.1 * wrong, "in_use": used}

    monkeypatch.setattr(inner, "learn", learn)
    facts = {}
    for size in (SIZE, larger):
        runs[size] = []
        both = inner.train(size, build(size), ("maze",), {"maze": (chain,)}, **few)
        learned, (facts[size],) = both
        assert facts[size]["exact"] and len(learned) == 4
    small, large = runs[SIZE], runs[larger]
    assert len(small) == len(large) == 3
    for (layout, given, targets, named), (other, more, goals, options) in zip(
        small, large, strict=True
    ):
        # The layout of the training is the one of the small model.
        assert other.chain == layout.chain == chain and other.task == layout.task == "maze"
        assert other.width == layout.width and other.spare == layout.spare
        assert layout.width["here"] == 12
        for got, wanted in ((more, given), (goals, targets)):
            assert set(got) == set(wanted)
            assert all(np.array_equal(got[role], wanted[role]) for role in wanted)
        # The settings: the larger model gets tables to put at each of its cells, and the
        # small model the tables in its own form. Nothing else differs.
        apart = ("sites", "report", "narrow")
        assert {key: value for key, value in options.items() if key not in apart} == {
            key: value for key, value in named.items() if key not in apart
        }
        assert named["narrow"] is True and options["narrow"] is False
        assert np.array_equal(options["sites"].spots, named["sites"].spots)
        for name in ("site", "kind"):
            mine, theirs = getattr(options["sites"], name), getattr(named["sites"], name)
            assert set(mine) == set(theirs)
            assert all(np.array_equal(mine[group], theirs[group]) for group in theirs)
    # The seed of each training, and the examples: the same in each training of a run.
    seeds = [seed, seed + 1000, seed + 2000]
    assert [call[3]["seed"] for call in small] == [call[3]["seed"] for call in large] == seeds
    for calls in (small, large):
        assert all(call[1] is calls[0][1] and call[2] is calls[0][2] for call in calls)
    assert [one["seed"] for one in facts[SIZE]["tried"]] == seeds
    assert [one["seed"] for one in facts[larger]["tried"]] == seeds
    assert facts[larger]["small_examples"] == facts[SIZE]["examples"] == len(small[0][1]["here"])
    assert facts[larger]["small_answers"] == facts[SIZE]["answers"]
    assert facts[larger]["examples"] != facts[SIZE]["examples"]
    # Another seed gives other examples and other seeds of the trainings.
    runs[SIZE] = []
    size = SIZE
    inner.train(SIZE, build(SIZE), ("maze",), {"maze": (chain,)}, **few | {"seed": seed + 1})
    assert [call[3]["seed"] for call in runs[SIZE]] == [seed + 1, seed + 1001, seed + 2001]
    assert len(runs[SIZE][0][1]["here"]) != len(small[0][1]["here"]) or (
        runs[SIZE][0][1]["here"] != small[0][1]["here"]
    ).any()


@pytest.mark.parametrize("size", [SIZE, shared.Sizes(2, 4, 5, 5, 8)])
def test_no_function_of_the_teacher_runs_in_a_real_training_of_the_maze(size, monkeypatch):
    """A short training of the two chains with the real descent, on the processor. It need
    not solve a chain. The rule function of the teacher, its search and the normal program
    run for the states of a check after a training only: not while a lesson is made, and
    not while the descent runs."""
    model = build(size)
    learn, lesson, states_of = inner.learn, inner._maze_lesson, inner.states_of
    rules, steps, program = trained.maze_roles, trained.maze_steps, maze.escape
    where, events, fits = [], [], []

    def part(name, function):
        """Run a function as a named part of the training."""

        def run(*given, **named):
            where.append(name)
            try:
                return function(*given, **named)
            finally:
                where.pop()

        return run

    def watched(name, function):
        """Note each call of a function of the teacher, with the part in which it runs."""

        def run(*given, **named):
            events.append((name, tuple(where)))
            return function(*given, **named)

        return run

    def fit(layout, given, targets, **named):
        widths = {name: layout.width[name] for name in given}
        fits.append((layout.chain.name, widths, named["steps"]))
        return part("fit", learn)(layout, given, targets, **named)

    monkeypatch.setattr(inner, "learn", fit)
    monkeypatch.setattr(inner, "_maze_lesson", part("lesson", lesson))
    monkeypatch.setattr(inner, "states_of", part("check", states_of))
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(trained, "maze_roles", watched("rules", rules))
    monkeypatch.setattr(trained, "maze_steps", watched("search", steps))
    monkeypatch.setattr(maze, "escape", watched("program", program))
    short = {"steps": 300, "calm": 50, "harden": 100, "tries": 1}
    numbers = {"searches": 60, "random": 400, "few": 0, "seed": 3, "device": "cpu"}
    chains = {"maze": inner.ANSWER_MAZE}
    learned, facts = inner.train(size, model, ("maze",), chains, **numbers, **short)
    # The real descent ran one time for each chain, with the examples of the small grid for
    # `moves` and with those of the model for `arrived`.
    cells = size.rows * size.columns
    assert fits == [
        ("moves", {"here": 12, "free": 12}, 300),
        ("arrived", {"arrive": cells}, 300),
    ]
    assert [fact["chain"] for fact in facts] == ["moves", "arrived"]
    assert all(len(fact["tried"]) == 1 and fact["examples"] > 400 for fact in facts)
    assert ("small_examples" in facts[0]) == (size != SIZE) and not where
    # No function of the teacher ran in a lesson or in a descent, and none outside the
    # making of the states of a check. The normal program did not run.
    assert all(place == ("check",) for _, place in events)
    assert "program" not in {name for name, _ in events}
    # The states of a check are made if a training gave tables, and then with both
    # functions of the teacher.
    checked = any("teacher_examples" in fact for fact in facts)
    assert checked == bool(events)
    assert not events or {name for name, _ in events} == {"rules", "search"}
    # The notes are live: a call in each part is seen with its part.
    events.clear()
    inner.states_of("maze", size, 3, 10, 0, 1, maze.CELL_ORDER)
    assert {name for name, _ in events} == {"rules", "search"}
    assert all(place == ("check",) for _, place in events)
    events.clear()
    part("lesson", trained.maze_steps)(maze.parse("S.G"))
    part("fit", trained.maze_roles)(**trained.maze_random(2, 3, 4, 0), rows=3, columns=4)
    maze.escape(maze.parse("S.G"))
    assert ("search", ("lesson",)) in events and ("rules", ("fit",)) in events
    assert events[-1] == ("program", ()) and ("rules", ("lesson",)) in events


def same_sites(sites, other):
    """Return if two results of a search for sites are the same sites."""
    return (
        np.array_equal(sites.spots, other.spots)
        and set(sites.site) == set(other.site)
        and all(np.array_equal(sites.site[name], other.site[name]) for name in sites.site)
        and all(np.array_equal(sites.kind[name], other.kind[name]) for name in sites.kind)
    )


def line_links(size):
    """Return the links of one way through each cell of the grid of some sizes, row by row
    and back, and the way: links that are a grid of one row, and not the grid of the
    sizes."""
    path = [
        row * size.columns + (column if row % 2 == 0 else size.columns - 1 - column)
        for row in range(size.rows)
        for column in range(size.columns)
    ]
    line = np.zeros((len(path), len(path)), dtype=bool)
    line[path[:-1], path[1:]] = line[path[1:], path[:-1]] = True
    return line, path


@pytest.mark.parametrize("size", [SIZE, shared.Sizes(2, 4, 5, 5, 8), shared.Sizes(2, 5, 4, 5, 8)])
def test_the_sites_of_the_maze_from_the_links(size, monkeypatch):
    """The sites "links": a cell gets its row and its column from the links of the ways of
    a lesson. They are the sites of the grid, and no function reads the rows and the
    columns of the model for them."""
    cells = size.rows * size.columns
    model = build(size)
    sizes = inner.sizes_of(model, "maze")
    chain = dataclasses.replace(maze_chain("moves"), small=None)
    layout = inner.Layout("maze", chain, sizes, 4)
    found = inner.maze_links(size, 300, 3)
    assert found["facts"]["known"]
    given = {"here": np.zeros((2, cells)), "free": np.zeros((2, cells))}
    targets = {"can_move": np.zeros((2, 1)), "enters": np.zeros((2, 2 * cells))}
    by_grid = dataclasses.replace(chain, sites="grid")
    grid, *_ = inner.sites_of("maze", size, inner.Layout("maze", by_grid, sizes, 4), given, targets)
    with monkeypatch.context() as patch:
        patch.setattr(inner, "_grid_sites", no_teacher)
        patch.setattr(maze, "neighbors", no_teacher)
        patch.setattr(maze_answers, "known_links", no_teacher)
        sites, same_given, same_targets, fact = inner.sites_of(
            "maze", size, layout, given, targets, links=found["links"]
        )
    assert same_given is given and same_targets is targets and fact == {"sites": cells}
    assert same_sites(sites, grid)
    assert sites.spots.tolist() == [[c // size.columns, c % size.columns] for c in range(cells)]
    # Each group with a neuron for each cell has the sites: two given ones, two targets.
    assert set(sites.site) == {"here", "free", "visit", "step"}
    # With no links, the sites have no source: the teacher has none.
    with pytest.raises(ValueError, match="come from the links of the ways of a lesson, and none"):
        inner.sites_of("maze", size, layout, given, targets)
    with pytest.raises(ValueError, match="another number of cells than the model has"):
        inner.sites_of("maze", size, layout, given, targets, links=found["links"][:-1, :-1])
    # Links that are no grid give no sites, and the reason: a missing link, and one more.
    for cell, other, there in ((0, 1, False), (0, cells - 1, True)):
        links = found["links"].copy()
        links[cell, other] = links[other, cell] = there
        sites, _, _, fact = inner.sites_of("maze", size, layout, given, targets, links=links)
        assert sites is None
        assert fact == {
            "failed": "The links are no grid: they are not the pairs of two neighbors of one."
        }
    # Links that are a grid of another form than the model give no sites either: here
    # each cell in one line. `grid_of` reads them as a grid of one row. The weights of
    # such sites would be shared between the wrong cells.
    line, path = line_links(size)
    assert maze_answers.grid_of(line).tolist() == [[0, path.index(cell)] for cell in range(cells)]
    sites, _, _, fact = inner.sites_of("maze", size, layout, given, targets, links=line)
    assert sites is None
    text = f"The links are a grid of 1 by {cells} cells, and not of"
    assert fact == {"failed": f"{text} {size.rows} by {size.columns}."}


def test_links_that_are_no_grid_fail_the_chain_of_the_maze(written, monkeypatch):
    """A lesson whose links are no grid has no sites for the chain `moves`: no training of
    this chain starts, and the fact has the reason. The chain `arrived` is one site, and it
    trains."""
    real = inner._maze_lesson

    def lesson(*numbers):
        whole = real(*numbers)
        links = whole["links"].copy()
        links[0, 11] = links[11, 0] = True
        return whole | {"links": links}

    monkeypatch.setattr(inner, "_maze_lesson", lesson)
    tables = cell_order_tables(SIZE)
    asked = []

    def learn(layout, given, targets, **named):
        asked.append(layout.chain.name)
        return tables[layout.chain.name], {"joined": 0, "rounds": [0], "loss": 0.0, "in_use": {}}

    monkeypatch.setattr(inner, "learn", learn)
    chain = dataclasses.replace(maze_chain("moves"), small=None)
    chains = {"maze": (chain, maze_chain("arrived"))}
    learned, facts = inner.train(SIZE, written, ("maze",), chains, **MAZE_NUMBERS, seed=1)
    assert asked == ["arrived"] and set(learned) == {("maze", "arrived")}
    moves, arrived = facts
    assert not moves["exact"] and "tried" not in moves
    assert moves["failed"] == (
        "The links are no grid: they are not the pairs of two neighbors of one."
    )
    assert arrived["exact"] and "failed" not in arrived
    # Links that are a grid of another form than the model: one line through each cell.
    # No training of `moves` starts with them either.
    monkeypatch.setattr(
        inner, "_maze_lesson", lambda *numbers: real(*numbers) | {"links": line_links(SIZE)[0]}
    )
    asked.clear()
    learned, (moves, arrived) = inner.train(
        SIZE, written, ("maze",), chains, **MAZE_NUMBERS, seed=1
    )
    assert asked == ["arrived"] and set(learned) == {("maze", "arrived")}
    assert not moves["exact"] and "tried" not in moves
    assert moves["failed"] == "The links are a grid of 1 by 12 cells, and not of 3 by 4."
    # With `small`, the links of the lesson of the model give the sites of the model, and
    # those of the lesson of the small sizes the sites of the training. Wrong links in
    # either lesson stop the training: one link too many, or the links of a line.
    size = shared.Sizes(2, 4, 5, 5, 8)
    asked.clear()

    def one_more(links, sizes):
        links = links.copy()
        links[0, len(links) - 1] = links[len(links) - 1, 0] = True
        return links

    def of_one_size(sizes, *numbers):
        whole = real(sizes, *numbers)
        return whole | {"links": spoil(whole["links"], sizes)} if sizes == bad else whole

    monkeypatch.setattr(inner, "_maze_lesson", of_one_size)
    for spoil, text in (
        (one_more, "The links are no grid"),
        (lambda links, sizes: line_links(sizes)[0], "The links are a grid of 1 by"),
    ):
        for bad in (size, SIZE):
            chains = {"maze": (maze_chain("moves"),)}
            learned, (fact,) = inner.train(size, build(size), ("maze",), chains, **MAZE_NUMBERS)
            assert not learned and not asked and not fact["exact"], bad
            assert fact["failed"].startswith(text), bad
            if spoil is not one_more:
                end = f"{bad.rows * bad.columns} cells, and not of {bad.rows} by {bad.columns}."
                assert fact["failed"].endswith(end), bad


def test_a_training_has_the_sites_of_the_links_of_its_lesson(written, monkeypatch):
    """`train` gives the search for the sites the links of the lesson of the chain, and not
    the grid of the model: with other links in a lesson, `learn` gets the sites of these
    links. Here the links are those of a grid of 3 rows and 4 columns in which the cells 0
    and 5 have swapped their places."""
    real = inner._maze_lesson
    swapped = np.arange(12)
    swapped[[0, 5]] = 5, 0
    links = maze_answers.known_links(3, 4)[np.ix_(swapped, swapped)]

    monkeypatch.setattr(inner, "_maze_lesson", lambda *numbers: real(*numbers) | {"links": links})
    monkeypatch.setattr(inner, "_grid_sites", no_teacher)
    seen = []

    def learn(layout, given, targets, sites=None, **named):
        seen.append(sites)
        return None, {"rounds": [], "in_use": {}, "stopped": "the search"}

    monkeypatch.setattr(inner, "learn", learn)
    chain = dataclasses.replace(maze_chain("moves"), small=None)
    numbers = MAZE_NUMBERS | {"tries": 2}
    learned, (fact,) = inner.train(SIZE, written, ("maze",), {"maze": (chain,)}, **numbers)
    assert not learned and len(seen) == 2 and seen[0] is seen[1]
    # The first corner is the corner with the smallest number: the cell 3. The cell 5 is
    # the corner at the other end of its row, so the columns count from the cell 3.
    where = {cell: [cell // 4, 3 - cell % 4] for cell in range(12)}
    where[0], where[5] = where[5], where[0]
    assert seen[0].spots.tolist() == [where[cell] for cell in range(12)]
    assert where[0] == [1, 2] and where[5] == [0, 3]
    assert set(seen[0].site) == {"here", "free", "visit", "step"}


def test_a_training_has_the_sites_of_the_causes_of_its_lesson(written, monkeypatch):
    """`train` gives the search for the sites the causes of the lesson of the chain, and
    not the pairs of the rule: with other pairs in a lesson, `learn` gets the sites of
    these pairs, for each group of the chains `values` and `writes`."""
    real = inner._formula_lesson
    pairs = [[0, 9], [1, 2], [3, 4], [5, 6], [7, 8]]
    monkeypatch.setattr(
        inner, "_formula_lesson", lambda *numbers: real(*numbers) | {"causes": pairs}
    )
    monkeypatch.setattr(inner, "_counted_sites", no_teacher)
    seen = {}

    def learn(layout, given, targets, sites=None, **named):
        seen[layout.chain.name] = sites
        return None, {"rounds": [], "in_use": {}, "stopped": "the search"}

    monkeypatch.setattr(inner, "learn", learn)
    chains = {"sat": (formula_chain("values"), formula_chain("writes"))}
    numbers = FORMULA_NUMBERS | {"tries": 1}
    learned, facts = inner.train(SIZE, written, ("sat",), chains, **numbers)
    assert not learned and len(facts) == 2
    groups = {
        "values": (("alive", "force"), ("pick",)),
        "writes": (("force", "false", "trail"), ("decide", "undecide")),
    }
    assert set(seen) == set(groups)
    for name, (of_literals, of_causes) in groups.items():
        sites = seen[name]
        assert set(sites.site) == {*of_literals, *of_causes}, name
        assert sites.spots.tolist() == [[0], [1], [2], [3], [4]]
        for group in of_literals:
            assert sites.site[group].tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 0], group
            assert sites.kind[group].tolist() == [0, 0, 1, 0, 1, 0, 1, 0, 1, 1], group
        for group in of_causes:
            assert sites.site[group].tolist() == [0, 1, 2, 3, 4], group
            assert sites.kind[group].tolist() == [0] * 5, group
    # A chain with `small`: the sites of the descent are from the causes of the lesson of
    # the small sizes, and not from those of the lesson of the model.
    size = shared.Sizes(2, 3, 4, 6, 12)
    chain = dataclasses.replace(formula_chain("values"), small=SIZE)

    def of_one_size(sizes, *numbers):
        whole = real(sizes, *numbers)
        return whole | {"causes": pairs} if sizes == SIZE else whole

    monkeypatch.setattr(inner, "_formula_lesson", of_one_size)
    seen.clear()
    learned, (fact,) = inner.train(size, build(size), ("sat",), {"sat": (chain,)}, **numbers)
    assert not learned and fact["small"] == dataclasses.asdict(SIZE)
    assert seen["values"].spots.tolist() == [[0], [1], [2], [3], [4]]
    assert seen["values"].site["alive"].tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 0]
    assert seen["values"].kind["alive"].tolist() == [0, 0, 1, 0, 1, 0, 1, 0, 1, 1]


def test_the_sites_of_sat_from_the_causes(written, monkeypatch):
    """The sites "causes" of SAT: a site is a cause of the answers of a lesson. With the
    two literals of each variable as the causes, they are the sites that the order of the
    neurons gives. With other pairs of literals, the sites follow the pairs."""
    sizes = inner.sizes_of(written, "sat")
    known = sat_answers.known_causes(SIZE.variables)
    pairs = [[0, 9], [1, 2], [3, 4], [5, 6], [7, 8]]
    groups = {"values": ("alive", "pick"), "writes": ("force", "decide")}
    for name, (of_literals, of_causes) in groups.items():
        chain = formula_chain(name)
        assert chain.sites == "causes" and chain.small is None
        layout = inner.Layout("sat", chain, sizes, 4)
        counted = inner._counted_sites(layout, SIZE.variables, False)
        with monkeypatch.context() as patch:
            patch.setattr(inner, "_counted_sites", no_teacher)
            patch.setattr(sat_answers, "known_causes", no_teacher)
            sites, given, targets, fact = inner.sites_of("sat", SIZE, layout, {}, {}, causes=known)
            mixed = [set(cause) for cause in reversed(known)]
            again = inner.sites_of("sat", SIZE, layout, {}, {}, causes=mixed)[0]
            other = inner.sites_of("sat", SIZE, layout, {}, {}, causes=pairs)[0]
        assert given == {} and targets == {} and fact == {"sites": 5}
        assert same_sites(sites, counted) and same_sites(again, counted)
        assert sites.spots.tolist() == [[0], [1], [2], [3], [4]]
        # Other pairs: the neuron of a literal is of the site of its pair, and the smaller
        # literal of a pair is the first kind. A neuron of a cause is of its cause.
        assert not same_sites(other, counted)
        assert other.site[of_literals].tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 0]
        assert other.kind[of_literals].tolist() == [0, 0, 1, 0, 1, 0, 1, 0, 1, 1]
        assert other.site[of_causes].tolist() == [0, 1, 2, 3, 4]
        assert other.kind[of_causes].tolist() == [0] * 5
        assert set(other.site) == set(counted.site)
        # With no causes, the sites have no source.
        with pytest.raises(ValueError, match="come from the causes of the answers, and none"):
            inner.sites_of("sat", SIZE, layout, {}, {})
        # Causes of another form give no sites.
        wrong = {
            "A literal is in no cause or in more than one cause": pairs[:4],
            "A cause has one literal": [[0], [1, 2], [3, 4], [5, 6], [7, 8], [9]],
            "A cause is a pair of literals, one for each variable": [[0, 1, 2, 3], *known[2:]],
        }
        # A literal that is no whole number from 0 to 9. A table would read -1 as the
        # literal 9, and 9.0 or 8.5 would become a whole number with no error.
        text = "A literal of a cause is no whole number of a literal of the model"
        for literal in (-1, 10, 9.0, 8.5, True, "9", None):
            wrong[f"{text}{' ' * len(wrong)}"] = [*known[:4], [8, literal]]
        for reason, causes in wrong.items():
            with pytest.raises(ValueError, match=f"The causes give no sites: {reason.strip()}"):
                inner.sites_of("sat", SIZE, layout, {}, {}, causes=causes)
        # A whole number of numpy is a literal.
        whole = [[np.int64(literal) for literal in cause] for cause in known]
        assert same_sites(inner.sites_of("sat", SIZE, layout, {}, {}, causes=whole)[0], counted)
        # The groups with sites are the groups of the literals and of the causes, by their
        # names: each group of the chain is one of them.
        assert set(counted.site) <= {*inner.LITERAL_GROUPS, *inner.CAUSE_GROUPS}
        # Causes for another number of variables than the groups of the layout have.
        with pytest.raises(ValueError, match="neurons, and the causes give sites for"):
            inner._formula_sites(layout, sat_answers.known_causes(4), 4)
    # A group with as many neurons as the model has literals is no group of the literals by
    # this number alone: `tight` has a neuron for each clause, 12 of them here, and the
    # model has 12 literals. It gets no site.
    wide = shared.Sizes(2, 3, 4, 6, 12)
    conflict = dataclasses.replace(formula_chain("conflict"), sites="causes", small=None)
    layout = inner.Layout("sat", conflict, inner.sizes_of(build(wide), "sat"), 4)
    assert layout.width["tight"] == 12 == 2 * wide.variables
    sites = inner._formula_sites(layout, sat_answers.known_causes(6), 6)
    assert sites.site == {} and sites.kind == {}
    # A chain with the teacher as its source has no causes of answers for its sites.
    by_teacher = dataclasses.replace(formula_chain("values"), source="teacher")
    layout = inner.Layout("sat", by_teacher, sizes, 4)
    with pytest.raises(ValueError, match="The task sat has no sites `causes`"):
        inner.sites_of("sat", SIZE, layout, {}, {})


def test_the_fact_known_reads_no_order_of_the_causes():
    """`known` of the problems of Sudoku and of SAT: the found causes are those of the
    rules, in any order of the causes and of the members of a cause."""
    rules = {"sudoku": answers.known_causes(SIZE.order)}
    rules["sat"] = sat_answers.known_causes(SIZE.variables)
    for task, known in rules.items():
        record = inner.PROBLEMS[task]
        assert record.known(known, SIZE) is True
        turned = [list(reversed(cause)) for cause in reversed(known)]
        assert turned != known and record.known(turned, SIZE) is True
        assert record.known([set(cause) for cause in turned], SIZE) is True
        assert record.known(known[1:], SIZE) is False
        other = [[*known[0][:-1], known[1][-1]], [*known[1][:-1], known[0][-1]], *known[2:]]
        assert record.known(other, SIZE) is False


def test_the_first_half_of_a_lesson_is_one_function():
    """`found_of`: problems with answers, what the answers have in common, and a check
    with other answers. The steps are the same for each task, and `Problems` has what a
    task gives. Here the task is made up: an answer is a number."""
    calls = []

    def draw(count, size, seed):
        calls.append(("draw", count, size, seed))
        return ["a problem"] * count, list(range(count))

    def fresh(count, size, seed):
        calls.append(("fresh", count, size, seed))
        return ["another"] * count, list(range(100, 100 + count))

    def find(solved, size):
        calls.append(("find", tuple(solved), size))
        return set(solved), {"answers": len(solved)}

    def misfits(solved, found, size):
        calls.append(("misfits", tuple(solved), found, size))
        return 0

    made = inner.Problems(
        draw=draw,
        fresh=fresh,
        find=find,
        known=lambda found, size: found == set(range(10)),
        misfits=misfits,
        unfit="answers of the test do not fit.",
    )
    found = inner.found_of(made, "a size", 10, 3)
    assert found == {
        "quiz": ["a problem"] * 10,
        "answers": list(range(10)),
        "fresh_quiz": ["another"] * 2,
        "fresh_answers": [100, 101],
        "found": set(range(10)),
        "facts": {"answers": 10, "known": True},
        "check": {"answers": 2, "misfits": 0},
    }
    # The steps in their order: a fifth as many other problems for the test, and the
    # check of their answers against what the answers of the training have in common.
    assert calls == [
        ("draw", 10, "a size", 3),
        ("find", tuple(range(10)), "a size"),
        ("fresh", 2, "a size", 3),
        ("misfits", (100, 101), set(range(10)), "a size"),
    ]
    # One problem or more for the test, and `known` is a fact.
    few = inner.found_of(made, "a size", 3, 0)
    assert few["check"]["answers"] == 1 and few["facts"] == {"answers": 3, "known": False}
    # More facts of the answers of the test come before the misfits.
    more = dataclasses.replace(made, counts=lambda solved: {"sum": sum(solved)})
    check = inner.found_of(more, "a size", 10, 3)["check"]
    assert check == {"answers": 2, "sum": 201, "misfits": 0}

    # The three ways to fail, each with its reason and nothing else.
    def too_few(solved, size):
        raise answers.TooFew("The answers are too few.")

    failed = inner.found_of(dataclasses.replace(made, find=too_few), "a size", 10, 3)
    assert failed == {"failed": "The answers are too few."}
    calls.clear()
    misfit = dataclasses.replace(made, misfits=lambda solved, found, size: 7)
    failed = inner.found_of(misfit, "a size", 10, 3)
    assert failed == {"failed": "7 answers of the test do not fit."}
    no_form = dataclasses.replace(made, form=lambda found, size: f"{len(found)} things, {size}.")
    assert inner.found_of(no_form, "a size", 10, 3) == {"failed": "10 things, a size."}
    # The form is checked after the answers of the test.
    both = dataclasses.replace(misfit, form=no_teacher)
    assert inner.found_of(both, "a size", 10, 3) == {"failed": "7 answers of the test do not fit."}

    # Another error of a search is an error.
    def broken(solved, size):
        raise ValueError("Another error.")

    with pytest.raises(ValueError, match="Another error"):
        inner.found_of(dataclasses.replace(made, find=broken), "a size", 10, 3)


def test_the_three_tasks_have_the_same_first_half(monkeypatch):
    """Each task has its problems (`inner.PROBLEMS`), and the first half of its lesson is
    `found_of` with them: no teacher makes a state or a target there."""
    assert list(inner.PROBLEMS) == ["sudoku", "sat", "maze"]
    assert set(inner.PROBLEMS) == set(trained.TASKS)
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    monkeypatch.setattr(trained, "sat_roles", no_teacher)
    monkeypatch.setattr(trained, "sudoku_roles", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    # SAT: the causes of the answers of made-up formulas.
    found = inner.found_of(inner.PROBLEMS["sat"], SIZE, 300, 7)
    mine = inner.formula_causes(SIZE, 300, 7)
    assert found["found"] == mine["causes"] == sat_answers.known_causes(5)
    assert found["facts"] == mine["facts"] and found["check"] == mine["check"]
    assert found["facts"]["known"] and found["check"] == {"answers": 60, "misfits": 0}
    values, other = sat_answers.planted(300, SIZE, 7)[1], sat_answers.planted(60, SIZE, 12)[1]
    assert np.array_equal(found["answers"], values) and np.array_equal(mine["values"], values)
    assert np.array_equal(found["fresh_answers"], other)
    # The maze: the links of the ways of made-up mazes, and the steps of the test.
    found = inner.found_of(inner.PROBLEMS["maze"], SIZE, 300, 7)
    mine = inner.maze_links(SIZE, 300, 7)
    assert np.array_equal(found["found"], mine["links"])
    assert np.array_equal(found["found"], maze_answers.known_links(3, 4))
    assert found["facts"] == mine["facts"] == {"answers": 300, "links": 34, "known": True}
    assert found["check"] == mine["check"]
    assert list(found["check"]) == ["answers", "steps", "misfits"]
    ways = maze_answers.planted(60, SIZE, 12)[1]
    assert found["check"]["steps"] == sum(len(way) - 1 for way in ways)
    assert all(np.array_equal(a, b) for a, b in zip(found["fresh_answers"], ways, strict=True))
    # Sudoku: the causes of the answers of puzzles of 16 cells.
    found = inner.found_of(inner.PROBLEMS["sudoku"], SIZE, 200, 7)
    lesson = inner._answer_lesson(SIZE, 200, 500, 500, 7)
    assert found["found"] == lesson["causes"] == answers.known_causes(2)
    assert found["facts"]["known"] and found["check"] == {"answers": 40, "misfits": 0}
    quiz, grids = answers.puzzles_of(2, 200, 7)
    assert np.array_equal(found["quiz"], quiz) and np.array_equal(found["answers"], grids)
    assert np.array_equal(found["fresh_answers"], answers.puzzles_of(2, 40, 7, fresh=True)[1])
    # Too few answers fail each task with a reason of its own.
    assert "failed" in inner.found_of(inner.PROBLEMS["sudoku"], SIZE, 3, 7)
    assert "failed" in inner.found_of(inner.PROBLEMS["sat"], SIZE, 3, 7)
    full = shared.Sizes(3, **shared.BASE)
    failed = inner.found_of(inner.PROBLEMS["maze"], full, 100, 0)
    assert failed["failed"].endswith("the ways of the training are too few for each link.")
    assert failed == inner.maze_links(full, 100, 0)


def test_a_lesson_of_each_task_draws_the_problems_that_it_is_given(monkeypatch):
    """Each function of a lesson with no teacher takes a record of its task (`problems`):
    the record draws the problems then, and not the record of the module. Here the record
    draws the problems of the seed 1,000 more."""
    monkeypatch.setattr(inner, "states_of", no_teacher)
    drawn = []

    def record(task):
        base = inner.PROBLEMS[task]

        def draw(count, size, seed):
            drawn.append((task, count, size, seed))
            return base.draw(count, size, seed + 1000)

        return dataclasses.replace(base, draw=draw)

    def once(task, count, call):
        """Return the result of a call that must draw its problems one time by the record."""
        drawn.clear()
        result = call()
        assert drawn == [(task, count, SIZE, 7)]
        return result

    # SAT: the answers are those of the formulas of the record.
    other = record("sat")
    mine = once("sat", 300, lambda: inner.formula_causes(SIZE, 300, 7, other))
    values = sat_answers.planted(300, SIZE, 1007)[1]
    assert np.array_equal(mine["values"], values)
    assert not np.array_equal(inner.formula_causes(SIZE, 300, 7)["values"], values)
    lesson = once("sat", 300, lambda: inner._formula_lesson(SIZE, 300, 30, 10, 7, other))
    plain = inner._formula_lesson(SIZE, 300, 30, 10, 7)
    assert lesson["causes"] == plain["causes"] and lesson["facts"]["known"]
    # The maze: the ways are those of the mazes of the record.
    other = record("maze")
    ways = maze_answers.planted(300, SIZE, 1007)[1]
    for call in (inner.maze_links, inner.maze_moves):
        mine = once("maze", 300, lambda call=call: call(SIZE, 300, 7, other))
        assert all(np.array_equal(a, b) for a, b in zip(mine["ways"], ways, strict=True))
        plain = [list(map(int, way)) for way in call(SIZE, 300, 7)["ways"]]
        assert plain != [list(map(int, way)) for way in ways]
    lesson = once("maze", 300, lambda: inner._maze_lesson(SIZE, 300, 40, 0, 7, other))
    assert lesson["facts"]["known"] and "roles" in lesson
    # Sudoku: the answers are those of the puzzles of the record.
    other = record("sudoku")
    numbers = (SIZE, 200, 500, 500, 7)
    lesson = once("sudoku", 200, lambda: inner._answer_lesson(*numbers, problems=other))
    assert lesson["causes"] == answers.known_causes(2) and lesson["facts"]["known"]
    # With no record, the record of the module draws.
    drawn.clear()
    inner._answer_lesson(SIZE, 200, 500, 500, 7)
    inner._formula_lesson(SIZE, 300, 30, 10, 7)
    inner._maze_lesson(SIZE, 300, 40, 0, 7)
    assert not drawn


def test_a_training_takes_other_problems_of_a_task(written, monkeypatch):
    """`problems` of `train`: the lesson of a task with no teacher is made from the problems
    that the argument gives. Here the mazes of the training are those of another seed."""
    drawn = []

    def draw(count, size, seed):
        drawn.append((count, size, seed))
        return maze_answers.planted(count, size, seed + 1000)

    other = dataclasses.replace(inner.PROBLEMS["maze"], draw=draw)
    seen = []

    def learn(layout, given, targets, **named):
        seen.append(given)
        tables = by_hand(written, "maze", layout.chain)
        return tables, {"joined": 0, "rounds": [0], "loss": 0.0, "in_use": {}}

    monkeypatch.setattr(inner, "learn", learn)
    chains = {"maze": (maze_chain("arrived"),)}
    numbers = MAZE_NUMBERS | {"seed": 2}
    start = 2 + 10 * trained.TASKS.index("maze")
    for problems, mazes_seed in (({"maze": other}, start + 1000), (None, start), ({}, start)):
        seen.clear()
        drawn.clear()
        learned, (fact,) = inner.train(
            SIZE, written, ("maze",), chains, problems=problems, **numbers
        )
        assert fact["exact"] and len(seen) == 1
        assert drawn == ([(300, SIZE, start)] if problems else [])
        quiz, ways = maze_answers.planted(300, SIZE, mazes_seed)
        states = maze_answers.states(quiz, ways, start + 1)
        count = len(states["arrive"])
        assert np.array_equal(seen[0]["arrive"][:count], states["arrive"])
    # The problems of another task are not read.
    seen.clear()
    learned, (fact,) = inner.train(
        SIZE, written, ("maze",), chains, problems={"sat": no_teacher}, **numbers
    )
    assert fact["exact"]


@pytest.mark.parametrize("task", ["maze", "sat", "sudoku"])
def test_a_record_whose_problems_the_teacher_does_not_know(task, written, monkeypatch):
    """`Problems.teacher` is False: a chain of each task has no check with the teacher after
    its training. The teacher makes no state, the chain has no fact of the teacher, and it
    keeps the facts of its own test. The chain of Sudoku is the guess, which also has
    examples of two states (`late`). With True, the same training asks the teacher. The
    trainings are made up: they give the hand-written tables."""
    chain = {"maze": maze_chain("arrived"), "sat": formula_chain("values")}.get(task)
    chain = answer_chain("guess") if chain is None else chain
    assert bool(chain.late) == (task == "sudoku")
    numbers = {"maze": MAZE_NUMBERS, "sat": FORMULA_NUMBERS}.get(task)
    if numbers is None:
        numbers = {"searches": 300, "random": 6000, "few": 2000, "spare": 2, "device": "cpu"}
    hand = by_hand(written, task, dataclasses.replace(chain, loose=()))
    in_use = {"pair": 16} if task == "sudoku" else {}

    def learn(layout, given, targets, **named):
        return hand, {"joined": 0, "rounds": [0], "loss": 0.0, "in_use": in_use}

    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(answers, "guess_costs", lambda *more: ("pair", {"first": "pair"}))
    asked, real = [], inner.states_of

    def states_of(*given, **named):
        asked.append(given[0])
        return real(*given, **named)

    monkeypatch.setattr(inner, "states_of", states_of)
    for known in (False, True):
        asked.clear()
        record = dataclasses.replace(inner.PROBLEMS[task], teacher=known)
        learned, (fact,) = inner.train(
            SIZE, written, (task,), {task: (chain,)}, problems={task: record}, seed=2, **numbers
        )
        assert "failed" not in fact and set(learned) == {(task, name) for name in hand}
        assert fact["test_examples"] > 0 and "test_wrong_examples" in fact
        told = {name for name in fact if name.startswith("teacher")}
        assert bool(asked) == known and bool(told) == known
        # A chain of Sudoku counts the seen examples of its test if the test is its only
        # check. A chain of the other tasks counts them each time.
        assert ("test_seen" in fact) == (task != "sudoku" or not known)
        if chain.late:
            assert fact["test_two_states"] > 0
            assert ("teacher_two_states" in told) == known
        if known:
            names = ("examples", "wrong_examples", "test_examples", "test_wrong_examples")
            assert {f"teacher_{name}" for name in names} <= told
            assert ("teacher_seen" in told) == (task != "sudoku")


def test_a_training_gives_each_lesson_the_problems_of_its_task(written, monkeypatch):
    """`problems` of `train` reaches the lesson of each task, and the lesson of the small
    sizes of a chain with `small`: each gets the record of its own task, or None. The
    lessons are stopped here, so no chain trains."""
    names = {"sudoku": "_answer_lesson", "sat": "_formula_lesson", "maze": "_maze_lesson"}
    real = {name: getattr(inner, name) for name in names.values()}
    calls, given_numbers = [], []

    def spy(name, stop):
        def lesson(size, *numbers):
            # The record of the task is the last argument of each of the three lessons.
            calls.append((name, size, numbers[-1]))
            given_numbers.append(numbers[:-1])
            return {"failed": "A made-up reason."} if stop(size) else real[name](size, *numbers)

        return lesson

    # A copy of a record is equal to the record of the module: only `is` tells them apart.
    records = {task: dataclasses.replace(inner.PROBLEMS[task]) for task in trained.TASKS}
    assert all(records[task] is not inner.PROBLEMS[task] for task in records)
    monkeypatch.setattr(inner, "learn", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    for name in real:
        monkeypatch.setattr(inner, name, spy(name, lambda size: True))
    chains = {"sudoku": (answer_chain("conflict"),), "sat": (formula_chain("values"),)}
    chains |= {"maze": (maze_chain("arrived"),)}
    # A second copy for the maze: `train` reads from each record if the teacher knows it.
    some = {"sat": records["sat"], "maze": dataclasses.replace(records["maze"])}
    for given in (records, None, {}, some, {"sudoku": records["sudoku"]}):
        calls.clear()
        learned, facts = inner.train(
            SIZE, written, trained.TASKS, chains, problems=given, **MAZE_NUMBERS
        )
        assert not learned and len(facts) == 3
        assert all(fact["failed"] == "A made-up reason." for fact in facts)
        assert sorted(name for name, _, _ in calls) == sorted(names.values())
        for name, size, record in calls:
            (task,) = (task for task in names if names[task] == name)
            assert size == SIZE and record is (given or {}).get(task)
    # The two lessons of a chain with `small`: that of the model, and that of the small
    # sizes. Both get the record of the task.
    for task, size, chain in (
        ("maze", shared.Sizes(2, 4, 5, 5, 8), maze_chain("moves")),
        ("sat", shared.Sizes(2, 3, 4, 6, 12), formula_chain("conflict")),
    ):
        assert chain.small == SIZE != size
        monkeypatch.setattr(inner, names[task], spy(names[task], lambda sizes: sizes == SIZE))
        numbers = (MAZE_NUMBERS if task == "maze" else FORMULA_NUMBERS) | {"seed": 2}
        for given in ({task: records[task]}, None):
            calls.clear()
            learned, (fact,) = inner.train(
                size, build(size), (task,), {task: (chain,)}, problems=given, **numbers
            )
            assert not learned and fact["failed"] == "A made-up reason."
            assert [(name, sizes) for name, sizes, _ in calls] == [
                (names[task], size),
                (names[task], SIZE),
            ]
            assert all(record is (given or {}).get(task) for _, _, record in calls)
            # Both lessons have the same numbers: those of a training of a model with the
            # small sizes, with the same seed. So the lesson of the small sizes is the
            # lesson of that training.
            lesson_seed = 2 + 10 * trained.TASKS.index(task)
            same = (numbers["searches"], numbers["random"], numbers["few"], lesson_seed)
            assert given_numbers[-2:] == [same, same]


def test_too_few_ways_fail_each_chain_of_the_maze_with_answers(monkeypatch):
    """With too few ways the lesson fails: no chain trains, and the teacher makes no
    state."""
    monkeypatch.setattr(inner, "learn", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    monkeypatch.setattr(trained, "maze_roles", no_teacher)
    size = shared.Sizes(2, 8, 8, 5, 8)
    chains = {"maze": inner.ANSWER_MAZE}
    options = {"searches": 20, "random": 300, "few": 0, "device": "cpu"}
    learned, facts = inner.train(size, build(size), ("maze",), chains, **options)
    assert not learned and len(facts) == 2
    for fact in facts:
        assert fact["source"] == "answers" and not fact["exact"] and fact["examples"] == 0
        count, rest = fact["failed"].split(" ", 1)
        assert int(count) > 0 and rest.startswith("steps of the ways of the mazes of the test")
        assert "tried" not in fact and "answers" not in fact and "wrong_examples" not in fact
        assert "small_examples" not in fact and "small_answers" not in fact
        assert inner._line(fact).startswith(f"maze {fact['chain']} (shared, from answers): not")


def test_too_few_answers_fail_the_chains_with_this_source_only(written, monkeypatch):
    """With too few answers the search has no causes: a chain with the source "answers"
    has no training, and the reason is in its facts. A chain of the teacher still
    trains."""
    calls = []

    def learn(layout, given, targets, **named):
        calls.append(layout.chain.name)
        return None, {"rounds": [], "in_use": {}, "stopped": "the search"}

    monkeypatch.setattr(inner, "learn", learn)
    chains = {"sudoku": (answer_chain("conflict"), answer_chain("writes"))}
    chains["sudoku"] += (shared_chain("sudoku", "writes"),)
    options = {"searches": 3, "random": 300, "few": 100, "device": "cpu", "tries": 2}
    learned, facts = inner.train(SIZE, written, ("sudoku",), chains, **options)
    assert not learned and calls == ["writes", "writes"]
    for fact in facts[:2]:
        assert fact["source"] == "answers" and not fact["exact"] and fact["examples"] == 0
        assert fact["failed"] == "A candidate is in no answer: the search needs more answers."
        assert "tried" not in fact and "answers" not in fact and "wrong_examples" not in fact
        assert inner._line(fact).startswith(f"sudoku {fact['chain']} (shared, from answers): not")
        assert "the method failed: A candidate is in no answer" in inner._line(fact)
    last = facts[2]
    assert last["source"] == "teacher" and last["examples"] > 400 and len(last["tried"]) == 2
    assert last["failed"].startswith("None of 2 trainings gave whole numbers")

    # With these two chains alone, no chain trains: the states of the teacher are not made.
    monkeypatch.setattr(inner, "states_of", no_teacher)
    two = {"sudoku": chains["sudoku"][:2]}
    learned, alone = inner.train(SIZE, written, ("sudoku",), two, **options)
    assert not learned and calls == ["writes", "writes"]
    drop = ("seconds",)
    assert [{k: v for k, v in fact.items() if k not in drop} for fact in alone] == [
        {k: v for k, v in fact.items() if k not in drop} for fact in facts[:2]
    ]
    with pytest.raises(AssertionError, match="The teacher got a question."):
        inner.train(SIZE, written, ("sudoku",), chains, **options)
    monkeypatch.undo()
    monkeypatch.setattr(inner, "learn", learn)
    calls.clear()

    # Causes that an answer of the puzzles of the test does not fit: the answers were too
    # few, and the chains have no training. This check reads answers only. No roles are
    # made, and the teacher of the third chain still trains.
    real, known = answers.causes, causes_of(2)
    wrong = [[0, 1, 2, 4], *known[1:]]
    monkeypatch.setattr(answers, "causes", lambda grids, order: (wrong, real(grids, order)[1]))
    monkeypatch.setattr(inner, "_answer_roles", no_teacher)
    calls.clear()
    learned, facts = inner.train(SIZE, written, ("sudoku",), chains, **options | {"searches": 200})
    assert not learned and calls == ["writes", "writes"]
    text = " pairs of an answer of the puzzles of the test and a cause do not fit: the search"
    for fact in facts[:2]:
        count, rest = fact["failed"].split(" ", 1)
        assert 0 < int(count) <= 40 and " " + rest == f"{text} for the causes needs more answers."
        assert not fact["exact"] and fact["examples"] == 0 and "tried" not in fact
    assert inner._answer_lesson(SIZE, 200, 300, 100, 0) == {"failed": facts[0]["failed"]}
    # More causes than places for inner neurons, with causes that each answer fits: the
    # lesson ends before its roles are made if `most` says how many places there are.
    monkeypatch.setattr(answers, "causes", lambda grids, order: (known * 2, real(grids, order)[1]))
    failed = {"failed": "There are more causes than places for inner neurons."}
    assert inner._answer_lesson(SIZE, 200, 300, 100, 3, most=127) == failed
    with pytest.raises(AssertionError, match="The teacher got a question."):
        inner._answer_lesson(SIZE, 200, 300, 100, 3, most=128)
    # `train` gives this number if each chain of the lesson has the causes as its sites:
    # the chain `conflict` has 64 places. Another chain needs the roles in each case.
    seen = []

    def lesson(size, puzzles, random, few, seed, most=None, guess=False, problems=None):
        seen.append(most)
        assert not guess and problems is None
        return failed

    monkeypatch.setattr(inner, "_answer_lesson", lesson)
    for some in (chains["sudoku"][:1], chains["sudoku"][:2], chains["sudoku"][1:]):
        _, facts = inner.train(SIZE, written, ("sudoku",), {"sudoku": some}, **options)
        assert facts[0]["failed"] == failed["failed"] and facts[0]["source"] == "answers"
    assert seen == [64, None, None]


def at_rest(flat, order):
    """Take candidates away from a state with the rows, the columns and the boxes, written in
    another way than `answers.settle`: return the state at rest, or None at a conflict."""
    side = order * order
    alive = np.array(flat, dtype=bool).reshape(side * side, side)
    units = [[row * side + column for column in range(side)] for row in range(side)]
    units += [[row * side + column for row in range(side)] for column in range(side)]
    for box in range(side):
        top, left = order * (box // order), order * (box % order)
        units.append([(top + i) * side + left + j for i in range(order) for j in range(order)])
    while True:
        if not alive.any(axis=1).all():
            return None
        if not all(alive[unit, digit].any() for unit in units for digit in range(side)):
            return None
        gone = np.zeros_like(alive)
        for cell in range(side * side):
            for digit in np.flatnonzero(alive[cell]).tolist():
                mine = [unit for unit in units if cell in unit]
                single = alive[cell].sum() == 1
                single = single or any(alive[unit, digit].sum() == 1 for unit in mine)
                if single:
                    gone[cell] = True
                    gone[[other for unit in mine for other in unit], digit] = True
                    gone[cell, digit] = False
        if not (alive & gone).any():
            return alive.reshape(-1)
        alive &= ~gone


def search_by_hand(flat, order, pick, first=None):
    """Run a plain search written in another way than `answers.random_search`: return the
    number of its guesses, the states in which it makes a guess, and its last state (None
    if it has no guess left to take back)."""
    side = order * order
    seen, count = [], [0]

    def walk(state, forced):
        state = at_rest(state, order)
        while state is not None and state.sum() > side * side:
            seen.append(state.copy())
            guess, forced = (pick(state) if forced is None else forced), None
            count[0] += 1
            new = state.copy().reshape(-1, side)
            new[guess // side] = False
            new[guess // side, guess % side] = True
            end = walk(new.reshape(-1), None)
            if end is not None:
                return end
            state[guess] = False
            state = at_rest(state, order)
        return state

    end = walk(np.array(flat, dtype=bool), first)
    return count[0], seen, end


def test_a_plain_search_with_the_causes_of_the_answers():
    """`answers.settle` and `answers.random_search`: a search that takes candidates away
    with the causes, and that makes random guesses. A search written by hand with rows,
    columns and boxes does the same."""
    known = causes_of(2)
    tables = answers.search_tables(known, 2)
    causes, near = tables
    assert causes.tolist() == known and near.shape == (64, 64) and near.dtype == bool
    # Two candidates are near if they are in one cell, or have one digit in one row, one
    # column or one box.
    for one in range(64):
        (row, column), digit = divmod(one // 4, 4), one % 4
        for two in range(64):
            (other_row, other_column), other = divmod(two // 4, 4), two % 4
            box = (row // 2, column // 2) == (other_row // 2, other_column // 2)
            unit = digit == other and (row == other_row or column == other_column or box)
            assert near[one, two] == (one != two and (one // 4 == two // 4 or unit))
    with pytest.raises(ValueError, match="another number of candidates than a cell has"):
        answers.search_tables([[0, 1, 2]] + known[1:], 2)
    # The first state of a puzzle.
    clues = np.array([3, 0, 0, 1] + [0] * 12)
    state = answers.clue_state(clues, 4)
    assert state.shape == (64,) and state.dtype == bool
    assert state[:4].tolist() == [False, False, True, False] and state[4:12].all()
    assert state[12:16].tolist() == [True, False, False, False] and state[16:].all()
    # `settle`, in random states with few and with many candidates.
    rng = np.random.default_rng(4)
    sound = 0
    for share in (0.4, 0.6, 0.8, 0.9, 1.0) * 40:
        flat = rng.random(64) < share
        mine, hand = flat.copy(), at_rest(flat, 2)
        fine = answers.settle(mine, tables)
        assert fine == (hand is not None)
        assert not fine or (mine == hand).all()
        assert not (mine & ~flat).any()
        sound += fine
    assert 40 < sound < 160
    # A cell with one candidate takes its digit from its row, its column and its box.
    flat = np.ones(64, dtype=bool)
    flat[1:4] = False
    assert answers.settle(flat, tables) and flat[0] and not flat[[4, 8, 12, 16, 20, 32, 48]].any()
    assert flat.reshape(16, 4)[1:, 1:].all() and flat.sum() == 64 - 3 - 7
    # A search of a puzzle with few clues: the same guesses and the same states as the
    # search by hand, with the same random numbers.
    quiz, grids = trained.sudoku_puzzles(40, 2, 6, 0.1, 0.3)

    def pick_of(rng):
        def pick(state):
            counts = state.reshape(-1, 4).sum(axis=1)
            return int(rng.choice(np.flatnonzero(state & np.repeat(counts > 1, 4))))

        return pick

    total = 0
    for number, clues in enumerate(quiz):
        first = answers.clue_state(clues, 4)
        seen = []
        rng = np.random.default_rng(number)
        guesses = answers.random_search(first, tables, 4, rng, 1000, seen=seen)
        count, states, end = search_by_hand(first, 2, pick_of(np.random.default_rng(number)))
        assert guesses == count == len(seen) >= (len(states) > 0) and len(seen) == len(states)
        assert all((mine == other).all() for mine, other in zip(seen, states, strict=True))
        # The search ends with an answer of the puzzle: a grid with each clue.
        grid = end.reshape(16, 4).argmax(axis=1) + 1
        assert end.sum() == 16 and trained.sudoku_roles(end.reshape(1, 16, 4), order=2)["sound"]
        assert (grid[clues > 0] == clues[clues > 0]).all()
        assert not (first != np.array(answers.clue_state(clues, 4))).any()
        total += guesses
        # Each state of a guess is at rest, with no conflict and with an open cell.
        for state in seen:
            assert answers.settle(state.copy(), tables) and (at_rest(state, 2) == state).all()
            assert (state.reshape(16, 4).sum(axis=1) > 1).any()
        # With a first guess: the search starts with it, in a state of a guess.
        for state in seen[:2]:
            can = np.flatnonzero(state & np.repeat(state.reshape(16, 4).sum(axis=1) > 1, 4))
            for candidate in can[[0, -1]].tolist():
                rng = np.random.default_rng([number, candidate])
                cost = answers.random_search(state, tables, 4, rng, 1000, first=candidate)
                other = pick_of(np.random.default_rng([number, candidate]))
                assert cost == search_by_hand(state, 2, other, first=candidate)[0] >= 1
    assert total > 40
    # Puzzles of 81 cells need more guesses, and guesses after a guess that was taken back.
    wide = answers.search_tables(causes_of(3), 3)
    more, _ = trained.sudoku_puzzles(12, 3, 6, 0.25, 0.35)
    counts = []
    for number, clues in enumerate(more):
        first = answers.clue_state(clues, 9)

        def pick(state, rng=np.random.default_rng(number)):
            counts_ = state.reshape(-1, 9).sum(axis=1)
            return int(rng.choice(np.flatnonzero(state & np.repeat(counts_ > 1, 9))))

        seen = []
        mine = np.random.default_rng(number)
        count = answers.random_search(first, wide, 9, mine, 1000, seen=seen)
        hand, states, end = search_by_hand(first, 3, pick)
        assert count == hand == len(seen) == len(states) and end.sum() == 81
        assert all((one == other).all() for one, other in zip(seen, states, strict=True))
        counts.append(count)
    assert max(counts) > 10 and min(counts) > 0
    # A state with no answer and with no conflict before a guess: the search ends with no
    # guess left to take back. Here 4 cells have 2 digits each, and no two of the first 3
    # cells can have the digit 0: these causes are no Sudoku. With the guess of the digit 0
    # in the first cell, the two other cells get the digit 1: a conflict. Without it, the
    # first cell has the digit 1, and the two others cannot both have the digit 0.
    odd = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [2, 4], [0, 4]]
    members = np.zeros((7, 8), dtype=int)
    members[np.arange(7)[:, None], np.array(odd)] = 1
    small = np.array(odd), ((members.T @ members) > 0) & ~np.eye(8, dtype=bool)
    seen = []
    whole = np.ones(8, dtype=bool)
    assert answers.random_search(whole, small, 2, rng, 1000, first=0, seen=seen) == 1
    assert len(seen) == 1 and seen[0].all() and whole.all()
    # With the guess in the last cell first, the search needs a second guess for the same.
    assert answers.random_search(whole, small, 2, np.random.default_rng(0), 1000, first=6) >= 2
    # A state with a conflict has no guess, and a state with an answer has none.
    assert answers.random_search(np.zeros(64, dtype=bool), tables, 4, rng, 1000) == 0
    full = answers.one_hot(grids[:1], 4).reshape(-1)
    assert answers.random_search(full, tables, 4, rng, 1000) == 0
    # The limit of the guesses.
    empty = answers.clue_state(np.zeros(16, dtype=int), 4)
    assert answers.random_search(empty, tables, 4, np.random.default_rng(1), 2) == 2
    assert answers.random_search(empty, tables, 4, np.random.default_rng(1), 1000) > 2
    # A puzzle with few clues, made from an answer.
    rng = np.random.default_rng(3)
    loose = answers.few_clues(grids, rng, 0.1, 0.3)
    assert loose.shape == grids.shape and ((loose == 0) | (loose == grids)).all()
    assert 0.1 < (loose > 0).mean() < 0.3 and (loose > 0).any(axis=1).mean() > 0.6
    assert (answers.few_clues(grids, rng, 1.0, 1.0) == grids).all()
    assert not answers.few_clues(grids, rng, 0.0, 0.0).any()


def test_the_cost_of_a_guess_gives_the_order_of_two_classes_of_cells(monkeypatch):
    """`answers.guess_costs`: the cost of a first guess in a cell with 2 candidates, and in
    a cell with more. The count reads the puzzles and the causes, and no teacher."""
    known = causes_of(2)
    quiz, grids = answers.puzzles_of(2, 300, 4)
    monkeypatch.setattr(trained, "sudoku_roles", no_teacher)
    first, facts = answers.guess_costs(quiz, grids, known, 2, seed=4)
    # A puzzle of 16 cells with one answer needs no guess: the count is that of puzzles
    # with few clues, made from the answers. A guess costs less there in a cell with more
    # than 2 candidates.
    assert first == facts["first"] == "more" and facts["few_clues"]
    assert facts["guesses_before"] == 0 and facts["puzzles"] == 200 < facts["guesses"]
    assert facts["states"] == min(facts["kept"], 400) >= 30 and facts["capped"] == 0
    assert 2 * facts["states"] <= facts["first_guesses"] <= 12 * facts["states"]
    assert facts["gap"] > 3 * facts["error"] > 0 and facts["pair"] > facts["more"] > 0
    assert set(facts) == {"puzzles", "guesses", "few_clues", "guesses_before", "kept", "states"} | {
        "first_guesses", "capped", "pair", "more", "gap", "error", "first"
    }
    # The same seed gives the same count, and another seed another one with the same result.
    assert answers.guess_costs(quiz, grids, known, 2, seed=4) == (first, facts)
    other = answers.guess_costs(quiz, grids, known, 2, seed=5)
    assert other[0] == "more" and other[1] != facts
    # In step 2 the count reads the answers, and the puzzles add nothing to it: the answers
    # as their own puzzles, which need no guess either, give the same count.
    assert (quiz != grids).any()
    assert answers.guess_costs(grids, grids, known, 2, seed=4) == (first, facts)
    # Puzzles with few clues need guesses themselves: the count is then theirs.
    loose = answers.few_clues(grids, np.random.default_rng(0), 0.1, 0.3)
    again, told = answers.guess_costs(loose, grids, known, 2, seed=4, puzzles=300, states=50)
    assert again == "more" and not told["few_clues"] and "guesses_before" not in told
    assert told["puzzles"] == 300 and told["states"] == 50 < told["kept"]
    with pytest.raises(ValueError, match="has no number `state`"):
        answers.guess_costs(quiz, grids, known, 2, seed=4, state=5)
    monkeypatch.undo()

    # Made-up searches with a made-up cost. A search of a puzzle gives three states: one
    # with cells of both classes, one with cells of 2 candidates only, and one with cells
    # of 3 only. The cost of a first guess depends on the class of its cell only.
    def state_of(counts):
        state = np.zeros((16, 4), dtype=bool)
        for cell, count in enumerate(counts):
            state[cell, :count] = True
        return state.reshape(-1)

    both = state_of([2, 2, 3, 4] + [1] * 12)
    pairs, mores = state_of([2] * 3 + [1] * 13), state_of([3] * 5 + [1] * 11)
    costs, calls = {"pair": 2, "more": 6}, []

    def search(state, tables, side, rng, limit, first=None, seen=None):
        assert side == 4 and limit == 20_000 and tables[0].tolist() == known
        if first is None:
            seen.extend([both, pairs, mores])
            return 7
        assert (state == both).all() and seen is None and state[first]
        calls.append(first)
        return costs["pair" if state.reshape(16, 4)[first // 4].sum() == 2 else "more"]

    monkeypatch.setattr(answers, "random_search", search)
    first, facts = answers.guess_costs(quiz[:50], grids[:50], known, 2, seed=1, tried=3)
    # 50 searches give 50 states with both classes. Each has 4 candidates in cells with 2
    # and 7 in cells with more: 3 of each are a first guess.
    assert facts == {
        "puzzles": 50,
        "guesses": 350,
        "few_clues": False,
        "kept": 50,
        "states": 50,
        "first_guesses": 300,
        "capped": 0,
        "pair": round(float(np.log(2)), 4),
        "more": round(float(np.log(6)), 4),
        "gap": round(float(np.log(2) - np.log(6)), 4),
        "error": 0.0,
        "first": "pair",
    }
    assert first == "pair" and len(calls) == 300
    assert sum(call < 8 for call in calls) == 150
    assert set(calls) == {0, 1, 4, 5, 8, 9, 10, 12, 13, 14, 15}
    # The other order of the costs, and costs that say nothing.
    costs |= {"pair": 6, "more": 2}
    first, facts = answers.guess_costs(quiz[:50], grids[:50], known, 2, seed=1)
    assert first == "more" and facts["gap"] == round(float(np.log(3)), 4)
    assert facts["first_guesses"] == 50 * (4 + 6)
    # The same cost in both classes is a tie: the error of equal gaps is 0, and a
    # difference of rounding between the means of 4 and of 6 equal numbers must not choose.
    for same in (4, 6):
        costs |= {"pair": same, "more": same}
        for clear in (3.0, 0.0):
            first, facts = answers.guess_costs(
                quiz[:50], grids[:50], known, 2, seed=1, clear=clear
            )
            assert first is None and facts["first"] is None
            assert facts["gap"] == facts["error"] == 0
    # A gap that is not 0 and below `answers.TIE` is a tie too. The 4 first guesses of the
    # cells with 2 candidates cost 19,000, 19,000, 18,999 and 19,001, and each other one
    # 19,000: the gap of each state is log(1 - 1 / 19,000**2) / 4, about -6.9e-10.
    near, base = {0: 19_000, 1: 19_000, 4: 18_999, 5: 19_001}, [19_000]

    def nearly(state, tables, side, rng, limit, first=None, seen=None):
        if first is None:
            seen.append(both)
            return 7
        return near.get(first, base[0])

    tiny = float(np.log(1 - 1 / 19_000**2) / 4)
    assert -answers.TIE < tiny < -6e-10 and answers.TIE == 1e-9
    monkeypatch.setattr(answers, "random_search", nearly)
    for clear in (3.0, 0.0):
        first, facts = answers.guess_costs(quiz[:50], grids[:50], known, 2, seed=1, clear=clear)
        assert first is None and facts["first"] is None and facts["states"] == 50
        assert facts["gap"] == facts["error"] == 0 and facts["capped"] == 0
    # A gap above it gives an order again: the same costs around 190, a gap near -6.9e-6.
    near |= {0: 190, 1: 190, 4: 189, 5: 191}
    base[0] = 190
    assert float(np.log(1 - 1 / 190**2) / 4) < -1000 * answers.TIE
    first, facts = answers.guess_costs(quiz[:50], grids[:50], known, 2, seed=1, clear=0.0)
    assert first == facts["first"] == "pair" and facts["gap"] == facts["error"] == 0
    # A gap and an error with numbers of their own. Each search gives two states: `wide`
    # has 2 candidates in a cell with 2 and 9 in cells with more, and `narrow` has 6 and 3.
    # A first guess costs 1 or 4 in the cell with 2 candidates of `wide` and 8 in its other
    # cells, and 32 and 4 in `narrow`. The gap of a state is the difference of the means of
    # the logarithms of its two classes: -log(4) and log(8). The mean of log(1) and log(4)
    # is log(2), and the logarithm of the mean of 1 and 4 is another number. The gap of the
    # count is the mean of the gaps of the 100 states, and not the difference of the means
    # of all first guesses, which is another number here.
    wide = state_of([2, 3, 3, 3] + [1] * 12)
    narrow = state_of([2, 2, 2, 3] + [1] * 12)
    price = {(True, True): 2, (True, False): 8, (False, True): 32, (False, False): 4}

    def uneven(state, tables, side, rng, limit, first=None, seen=None):
        if first is None:
            seen.extend([wide, narrow])
            return 1
        mine = bool((state == wide).all()), state.reshape(16, 4)[first // 4].sum() == 2
        # The two candidates of the first cell of `wide`: 1 and 4, in the place of 2 and 2.
        return {0: 1, 1: 4}[first] if mine == (True, True) else price[mine]

    monkeypatch.setattr(answers, "random_search", uneven)
    gaps = np.array([-np.log(4), np.log(8)] * 50)
    gap, error = float(gaps.mean()), float(gaps.std(ddof=1) / 10)
    assert round(gap, 4) == 0.3466 and round(error, 4) == 0.1742 and 1.9 < gap / error < 2.0
    assert np.mean(np.log([1, 4])) == np.log(2) != np.log(np.mean([1, 4]))
    pooled = (2 * np.log(2) + 6 * np.log(32)) / 8, (6 * np.log(8) + 3 * np.log(4)) / 9
    for clear, wanted in ((3.0, None), (2.0, None), (1.9, "more"), (0.0, "more")):
        first, facts = answers.guess_costs(quiz[:50], grids[:50], known, 2, seed=1, clear=clear)
        assert first == facts["first"] == wanted
        assert (facts["kept"], facts["states"], facts["first_guesses"]) == (100, 100, 850)
        assert (facts["gap"], facts["error"]) == (0.3466, 0.1742)
        assert (facts["pair"], facts["more"]) == tuple(round(float(mean), 4) for mean in pooled)
    assert round(float(pooled[0] - pooled[1]), 4) == 0.9242 != facts["gap"]
    # A search at the limit counts as `capped`.
    monkeypatch.setattr(answers, "random_search", search)
    costs |= {"pair": 20_000, "more": 2}
    assert answers.guess_costs(quiz[:50], grids[:50], known, 2, seed=1)[1]["capped"] == 200
    # Too few states with both classes, also in the puzzles with few clues: no result,
    # and no gap.
    costs |= {"pair": 2, "more": 6}
    first, facts = answers.guess_costs(quiz[:29], grids[:29], known, 2, seed=1)
    assert first is None and facts == {
        "puzzles": 29,
        "guesses": 203,
        "few_clues": True,
        "guesses_before": 203,
        "kept": 29,
        "states": 29,
        "first_guesses": 29 * 10,
        "capped": 0,
        "first": None,
    }
    assert answers.guess_costs(quiz[:29], grids[:29], known, 2, seed=1, least=29)[0] == "pair"


def test_the_roles_of_the_guess_for_an_order_of_the_classes(lesson_of_answers):
    """`answers.guess_roles`: the cell of the guess is the first cell of the class in which
    a guess costs less, and the guess is its smallest candidate. With a cell with 2
    candidates first, this is the rule of the teacher."""
    cand = lesson_of_answers.roles["cand"]
    alive = cand.reshape(len(cand), 16, 4) > 0
    taught = trained.sudoku_roles(alive, order=2)
    pair = answers.guess_roles(cand, 2, "pair")
    more = answers.guess_roles(cand, 2, "more", part=7)
    assert set(pair) == set(more) == set(inner.GUESS_ROLES) == {"pick", "branch"}
    assert pair["pick"].shape == (len(cand), 16) and pair["branch"].shape == (len(cand), 64)
    assert pair["pick"].dtype == pair["branch"].dtype == bool
    assert (pair["pick"] == ((taught["pick_pair"] > 0) | (taught["pick_open"] > 0))).all()
    assert (pair["branch"] == (taught["branch"] > 0)).all()
    # The other order, by hand: the first cell with more than 2 candidates, and the first
    # cell with 2 if there is none.
    for state, pick, guess in zip(alive, more["pick"], more["branch"], strict=True):
        counts = state.sum(axis=1).tolist()
        cells = [cell for cell, count in enumerate(counts) if count > 2]
        cells = cells or [cell for cell, count in enumerate(counts) if count == 2]
        assert pick.tolist() == [cell in cells[:1] for cell in range(16)]
        mine = np.zeros(64, dtype=bool)
        if cells:
            mine[cells[0] * 4 + int(np.flatnonzero(state[cells[0]])[0])] = True
        assert (guess == mine).all()
    # The states in which the two orders pick another cell: those with cells of both classes
    # in which the first cell of one class is not the first of the other.
    differ = int((pair["pick"] != more["pick"]).any(axis=1).sum())
    assert 0.1 * len(cand) < differ < 0.9 * len(cand)
    counts = alive.sum(axis=2)
    assert differ == int(((counts == 2).any(axis=1) & (counts > 2).any(axis=1)).sum())
    assert (answers.guess_digit(alive, more["pick"]).reshape(len(cand), 64) == more["branch"]).all()
    # A pick of more than one cell gives the smallest candidate of each of them.
    some = np.array([[[False, True, True, False], [True, False, False, True], [False] * 4]])
    assert answers.guess_digit(some, np.array([[True, True, True]])).tolist() == [
        [[False, True, False, False], [True, False, False, False], [False] * 4]
    ]
    assert answers.guess_digit(some, np.array([[False, True, False]])).sum() == 1
    empty = answers.guess_roles(cand[:0], 2, "pair")
    assert empty["pick"].shape == (0, 16) and empty["branch"].shape == (0, 64)
    with pytest.raises(ValueError, match="A guess has no class of cells `open`"):
        answers.guess_roles(cand, 2, "open")


def test_the_random_states_for_the_choice_of_a_guess(monkeypatch):
    """`answers.choice_states`: random states in which two random cells are open, so that
    each cell is the cell of a guess in many states, the first cells more often than the
    last ones. They are the states of the kind 3 of the random states of the teacher, and
    no teacher makes them. The random states of the teacher are the states that they were
    before `trained.choice_states` was a function of its own."""
    monkeypatch.setattr(trained, "sudoku_roles", no_teacher)
    for order in (2, 3):
        side, cells = order * order, order**4
        states = answers.choice_states(6000, order, 5)
        assert states.shape == (6000, cells, side) and states.dtype == bool
        assert (states == answers.choice_states(6000, order, 5)).all()
        assert (states != answers.choice_states(6000, order, 6)).any()
        counts = states.sum(axis=2)
        # A state has one or two chosen cells with 2 candidates or more, and no cell before
        # the first of them has more than 1 candidate.
        assert (counts > 1).any(axis=1).all() and counts.max() == side and counts.min() == 0
        for first in answers.CLASSES:
            pick = answers.guess_roles(states.reshape(6000, -1), order, first)["pick"]
            assert (pick.sum(axis=1) == 1).all()
            where = pick.argmax(axis=1)
            # Each cell is the cell of the guess in some states: the last cells too, with
            # a quarter of an even share or more. The first cells have more than this share.
            shares = np.bincount(where, minlength=cells) * cells / 6000
            assert shares.min() >= 0.25 and shares[: cells // 4].mean() > 1.1
            assert shares[-(cells // 4) :].mean() < 0.9
        # The cases that a random state of a lesson seldom has: the only cell with 2
        # candidates comes after a cell with more, and no cell has 2 candidates.
        pairs, wide = counts == 2, counts > 2
        late = pairs.sum(axis=1) == 1
        late &= wide.cumsum(axis=1)[np.arange(6000), pairs.argmax(axis=1)] > 0
        assert late.mean() > 0.05 and (~pairs.any(axis=1)).mean() > 0.1
    # The parts: each has random numbers of its own.
    whole = answers.choice_states(70, 2, 5, part=50)
    parts = [
        trained.choice_states(count, 2, np.random.default_rng([5, begin, 3]))
        for begin, count in ((0, 50), (50, 20))
    ]
    assert (whole == np.concatenate(parts)).all()
    assert answers.choice_states(0, 3, 5).shape == (0, 81, 9)
    # The teacher has these states as the kind 3 of its random states: the half of them.
    seen = []

    def choice(count, order, rng):
        seen.append((count, order))
        return np.zeros((count, order**4, order**2), dtype=bool)

    monkeypatch.setattr(trained, "choice_states", choice)
    alive = trained.sudoku_random(120, 2, 0)["alive"]
    assert seen == [(120, 2)] and not alive[np.arange(120) % 6 >= 3].any()
    assert alive[np.arange(120) % 6 < 3].any(axis=(1, 2)).mean() > 0.9
    monkeypatch.undo()

    # The random states of the teacher did not change with the new function: these marks
    # are those of the states of the code before it, with the draws in the same order.
    def mark(states):
        whole = hashlib.sha256()
        for name in ("alive", "recall", "decide"):
            table = np.ascontiguousarray(states[name])
            whole.update(f"{name}{table.shape}{table.dtype}".encode())
            whole.update(np.packbits(table).tobytes())
        return whole.hexdigest()[:16]

    marks = {
        (600, 2, 0): "88f2c4ef4b0a6558",
        (2500, 3, 7, 1000): "8d3b2add891bf1d2",
        (7, 3, 1): "ce9369c49418ca64",
    }
    for given, known in marks.items():
        assert mark(trained.sudoku_random(*given)) == known, given


def test_a_lesson_from_answers_with_the_roles_of_the_guess(monkeypatch):
    """`_answer_lesson` with `guess`: the cost of a first guess gives the order of the two
    classes of cells, and the roles of the guess for this order join the roles. The lesson
    of the module has the states of the other chains and no more. With the share of a
    control (`GUESS_CHOICE`), random states for the choice of a guess come after the
    states of the other chains, whose lesson stays as it is."""
    monkeypatch.setattr(trained, "sudoku_roles", no_teacher)
    plain = inner._answer_lesson(SIZE, 300, 3000, 1000, 2)
    # The share of the module is 0: no state for the choice of a guess.
    assert inner.GUESS_CHOICE == 0
    bare = inner._answer_lesson(SIZE, 300, 3000, 1000, 2, guess=True)
    assert bare["first"] == "more" and set(bare) == set(plain)
    for part, count in (("roles", 4000), ("fresh", 800)):
        assert tuple(bare[part]) == inner.ANSWER_ROLES + inner.GUESS_ROLES
        assert all(len(table) == count for table in bare[part].values())
        assert all((bare[part][name] == plain[part][name]).all() for name in inner.ANSWER_ROLES)
        roles = answers.guess_roles(bare[part]["cand"], 2, "more")
        assert all((bare[part][name] == roles[name]).all() for name in inner.GUESS_ROLES)
    cost = bare["facts"]["guess"]
    assert (cost["choice_states"], cost["check"]["choice_states"]) == (0, 0)
    assert (bare["facts"]["states"], bare["facts"]["check"]["states"]) == (4000, 800)
    # The share of a control: the half, as in the random states of the teacher.
    monkeypatch.setattr(inner, "GUESS_CHOICE", 0.5)
    mine = inner._answer_lesson(SIZE, 300, 3000, 1000, 2, guess=True)
    assert set(plain) == set(mine) == {"roles", "fresh", "causes", "facts", "first"}
    assert plain["first"] is None and mine["first"] == "more"
    assert mine["causes"] == plain["causes"] == causes_of(2)
    # Half as many states for the choice as random states: 1500 of 3000, and 300 of 600.
    for part, count, more, start in (("roles", 4000, 1500, 2), ("fresh", 800, 300, 7)):
        assert tuple(plain[part]) == inner.ANSWER_ROLES
        assert tuple(mine[part]) == inner.ANSWER_ROLES + inner.GUESS_ROLES
        assert all(len(table) == count for table in plain[part].values())
        assert all(len(table) == count + more for table in mine[part].values())
        for name in inner.ANSWER_ROLES:
            assert (mine[part][name][:count] == plain[part][name]).all()
        assert all(table.dtype == np.int8 for table in mine[part].values())
        # The last states: those of `answers.choice_states`, with marks of their own and
        # with the roles that the causes give each state.
        last = {name: table[count:] for name, table in mine[part].items()}
        choice = answers.choice_states(more, 2, start + 4)
        assert (last["cand"] == choice.reshape(more, -1)).all()
        recall, decide = answers.marks(more, 2, start + 4)
        assert (last["recall"] == recall.reshape(more, -1)).all()
        assert (last["decide"] == decide.reshape(more, -1)).all()
        told = answers.cause_roles(last["cand"], last["recall"], last["decide"], causes_of(2), 2)
        for name in inner.ANSWER_ROLES[3:]:
            assert (last[name] == np.asarray(told[name]).reshape(more, -1)).all()
        # At 16 cells a guess costs less in a cell with more than 2 candidates.
        roles = answers.guess_roles(mine[part]["cand"], 2, "more")
        whole = count + more
        assert mine[part]["pick"].shape == (whole, 16) and mine[part]["branch"].shape == (whole, 64)
        assert all((mine[part][name] == roles[name]).all() for name in inner.GUESS_ROLES)
        other = answers.guess_roles(mine[part]["cand"], 2, "pair")
        assert (mine[part]["branch"] != other["branch"]).any(axis=1).mean() > 0.1
    # The facts of the count, for the puzzles of the training and for those of the test:
    # the seed of the lesson, and 5 more for the test. `states` is the number of the states
    # of each chain, and the count has the number of the states for the choice.
    cost = mine["facts"]["guess"]
    rest = {name: fact for name, fact in mine["facts"].items() if name != "guess"}
    assert rest == plain["facts"] and rest["states"] == 4000 and rest["check"]["states"] == 800
    assert (cost["choice_states"], cost["check"]["choice_states"]) == (1500, 300)
    quiz, grids = answers.puzzles_of(2, 300, 2)
    first, facts = answers.guess_costs(quiz, grids, mine["causes"], 2, 2)
    assert first == "more" and facts | {"choice_states": 1500} == {
        name: fact for name, fact in cost.items() if name != "check"
    }
    quiz, grids = answers.puzzles_of(2, 60, 2, fresh=True)
    first, facts = answers.guess_costs(quiz, grids, mine["causes"], 2, 7)
    assert first == "more" and facts | {"choice_states": 300} == cost["check"]
    assert cost["check"]["puzzles"] == 60

    # A count that does not say which class costs less, and a check that gives the other
    # class: the lesson has no roles of the guess, and it says why.
    replies, seeds = [], []

    def costs(quiz, grids, found, order, seed):
        seeds.append((len(quiz), seed))
        return replies[len(seeds) % 2 - 1], {"first": replies[len(seeds) % 2 - 1]}

    monkeypatch.setattr(answers, "guess_costs", costs)
    for first, check, text in (
        (None, "pair", "does not say in which class of cells a guess costs less."),
        (None, None, "does not say in which class of cells a guess costs less."),
        ("pair", "more", "in the puzzles of the test does not give the class of the puzzles"),
        ("more", None, "in the puzzles of the test does not give the class of the puzzles"),
    ):
        replies[:] = [first, check]
        seeds.clear()
        none = inner._answer_lesson(SIZE, 300, 300, 100, 2, guess=True)
        assert seeds == [(300, 2), (60, 7)]
        assert set(none) == {"roles", "fresh", "causes", "facts", "no_guess", "first"}
        assert none["no_guess"].startswith("The cost of a first guess ")
        assert text in none["no_guess"] and none["first"] is None
        assert tuple(none["roles"]) == tuple(none["fresh"]) == inner.ANSWER_ROLES
        # No roles of the guess, and no states for the choice of a guess.
        assert (len(none["roles"]["cand"]), len(none["fresh"]["cand"])) == (400, 80)
        assert none["facts"]["guess"] == {"first": first, "check": {"first": check}}
    # With the same class in both counts, the roles are those of this class.
    for first in ("pair", "more"):
        replies[:] = [first, first]
        some = inner._answer_lesson(SIZE, 300, 300, 100, 2, guess=True)
        roles = answers.guess_roles(some["roles"]["cand"], 2, first)
        assert "no_guess" not in some and (some["roles"]["branch"] == roles["branch"]).all()
        assert some["first"] == first and len(roles["branch"]) == 400 + 150
        assert (some["fresh"]["pick"].sum(axis=1) <= 1).all() and len(some["fresh"]["pick"]) == 110
        assert some["facts"]["guess"] == {
            "first": first,
            "choice_states": 150,
            "check": {"first": first, "choice_states": 30},
        }
        assert (some["facts"]["states"], some["facts"]["check"]["states"]) == (400, 80)
    # With no random state, the lesson has no state for the choice of a guess.
    none = inner._answer_lesson(SIZE, 300, 0, 100, 2, guess=True)
    assert len(none["roles"]["cand"]) == 100 and none["facts"]["guess"]["choice_states"] == 0
    # Too few answers can give causes of other sizes, which the answers of the test fit by
    # chance. The plain search of the count is not for such causes: no count runs, the
    # lesson says why, and a chain that learns the guess has no training.
    monkeypatch.undo()
    monkeypatch.setattr(inner, "learn", no_teacher)
    few = inner._answer_lesson(SIZE, 12, 30, 10, 650, guess=True)
    assert few["facts"]["sizes"] == [3, 4, 5, 6, 7] and few["facts"]["check"]["misfits"] == 0
    assert few["first"] is None and "guess" not in few["facts"]
    assert few["no_guess"] == (
        "A cause has another number of candidates than a cell has digits: the cost of a"
        " first guess has no count."
    )
    assert tuple(few["roles"]) == inner.ANSWER_ROLES and len(few["roles"]["cand"]) == 40
    with pytest.raises(ValueError, match="A cause has another number of candidates"):
        answers.search_tables(few["causes"], 2)
    assert "no_guess" not in inner._answer_lesson(SIZE, 12, 30, 10, 650)
    model = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)
    (chain,) = [one for one in inner.ANSWER_CHAINS["sudoku"] if one.name == "guess"]
    numbers = {"searches": 12, "random": 30, "few": 10, "spare": 4, "seed": 650}
    # With no training there is no result to check: the teacher makes no state.
    monkeypatch.setattr(inner, "states_of", no_teacher)
    monkeypatch.setattr(trained, "sudoku_roles", no_teacher)
    learned, (fact,) = inner.train(SIZE, model, ("sudoku",), {"sudoku": (chain,)}, **numbers)
    assert learned == {} and not fact["exact"] and fact["failed"] == few["no_guess"]


def test_the_chain_guess_learns_from_the_cost_of_a_search(written, monkeypatch):
    """The chain `guess` of Sudoku with the source "answers": its examples come from
    puzzles, their answers and the cost of a first guess, its sites are the cells, and its
    examples of two states have a rule that reads no role of the teacher. The teacher gets
    no question, and it is a check after the training."""
    chain = answer_chain("guess")
    assert (chain.source, chain.sites, chain.late) == ("answers", "cells", ("branch",))
    sizes = inner.sizes_of(written, "sudoku")
    assert inner._needs_guess("sudoku", chain, sizes, 4)
    for name in ("writes", "conflict"):
        assert not inner._needs_guess("sudoku", answer_chain(name), sizes, 4)
    # The cells as the sites: the order of the neurons gives them, and they are the sites
    # that the search with the teacher finds for the chain of the teacher.
    model = dataclasses.replace(chain, loose=())
    layout = inner.Layout("sudoku", model, sizes)
    lesson = inner._answer_lesson(SIZE, 300, 3000, 1000, 2, guess=True)
    given, targets = inner.examples(layout, lesson["roles"])
    assert set(given) == {"cand"} and set(targets) == {"branch"}
    assert (targets["branch"] == lesson["roles"]["branch"]).all()
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(inner, "_found_sites", no_teacher)
    sites, same, goals, facts = inner.sites_of("sudoku", SIZE, layout, given, targets)
    assert facts == {"sites": 16} and same is given and goals is targets
    assert sites.spots.tolist() == [[cell] for cell in range(16)]
    for name in ("cand", "branch"):
        assert sites.site[name].tolist() == [place // 4 for place in range(64)]
        assert sites.kind[name].tolist() == [place % 4 for place in range(64)]
    assert set(sites.site) == {"cand", "branch"}
    monkeypatch.undo()
    base = dataclasses.replace(shared_chain("sudoku", "guess"), loose=())
    base = inner.Layout("sudoku", base, sizes)
    taught = inner.states_of("sudoku", SIZE, 30, 3000, 1000, seed=2)
    found = inner.sites_of("sudoku", SIZE, base, *inner.examples(base, taught))[0]
    two = inner.two_states("sudoku", base, taught, SIZE, 0)
    found = inner.late_sites("sudoku", base, found, taught, *two, SIZE)
    assert (found.spots == sites.spots).all() and set(found.site) == set(sites.site)
    for name in ("cand", "branch"):
        assert (found.site[name] == sites.site[name]).all()
        assert (found.kind[name] == sites.kind[name]).all()

    # The examples of two states: the smallest candidate, in the second state, of the cell
    # that the first state picks. The pick is the role `pick` of the lesson.
    monkeypatch.setattr(trained, "sudoku_roles", no_teacher)
    monkeypatch.setitem(inner.TWO_STATES, ("sudoku", "branch"), no_teacher)
    pairs, aims = inner.two_states("sudoku", layout, lesson["roles"], SIZE, seed=0)
    assert set(pairs) == {"cand", inner.later("cand")} and set(aims) == {"branch"}
    first, second = pairs["cand"], pairs[inner.later("cand")]
    assert (first == lesson["roles"]["cand"]).all()
    assert 0 < (first == second).all(axis=1).mean() < 0.5
    alive = second.reshape(len(second), 16, 4) > 0
    want = np.zeros_like(alive)
    for state, cell in zip(*np.nonzero(lesson["roles"]["pick"]), strict=True):
        if alive[state, cell].any():
            want[state, cell, alive[state, cell].argmax()] = True
    assert (aims["branch"].reshape(want.shape) == want).all() and aims["branch"].dtype == np.int8
    assert (aims["branch"] != targets["branch"]).any()
    # Each neuron of `branch` has its site already: the examples of two states change none.
    more = inner.late_sites("sudoku", layout, sites, lesson["roles"], pairs, aims, SIZE)
    assert all((more.site[name] == sites.site[name]).all() for name in sites.site)
    assert all((more.kind[name] == sites.kind[name]).all() for name in sites.kind)
    monkeypatch.undo()
    # With the rules of the teacher, the roles of the teacher give its own examples: this
    # is the check of such a chain. The roles of a lesson do not have the picks of the
    # teacher.
    teacher = inner.two_states("sudoku", layout, taught, SIZE, seed=0, source="teacher")
    again = inner.two_states("sudoku", base, taught, SIZE, seed=0)
    assert all((teacher[0][name] == again[0][name]).all() for name in again[0])
    assert (teacher[1]["branch"] == again[1]["branch"]).all()
    with pytest.raises(KeyError, match="pick"):
        inner.two_states("sudoku", layout, taught, SIZE, seed=0)
    with pytest.raises(KeyError, match="pick_pair"):
        inner.two_states("sudoku", layout, lesson["roles"], SIZE, seed=0, source="teacher")

    # `train`. The count of the cost says "more" at 16 cells: here a made-up count says
    # "pair", and the hand-written weights are then right in each example.
    seen, calls, order = {}, [], ["pair"]
    hand = by_hand(written, "sudoku", layout.chain)
    # `seeds` has the seed of each training, and a training with a seed of `fails` gives no
    # whole numbers. The clock of the module stands still but for a training (3 seconds)
    # and for a call of the teacher for states (10 seconds).
    seeds, fails, clock = [], set(), [0.0]
    # `every` has the examples of each training, also of one that fails.
    every = []

    def learn(low, given, targets, seed, **options):
        calls.append(low.chain.name)
        seeds.append(seed)
        clock[0] += 3.0
        every.append((given, targets))
        if low.chain.name != "guess" or seed in fails:
            return None, {"rounds": [], "in_use": {}, "stopped": "the search"}
        seen.update(given=given, targets=targets, sites=options["sites"])
        return hand, {"joined": 0, "rounds": [0], "loss": 0.0, "in_use": {"pair": 16}}

    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(inner, "_found_sites", no_teacher)
    monkeypatch.setattr(inner, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    made_by_teacher = inner.states_of
    # `made` has the targets of each call of `examples`, and `gone` says for each call of
    # the teacher if one of them only was in the memory then: the targets of the test of
    # the chain, which the test after the teacher reads. Those of the lesson are gone.
    made, gone, make_examples = [], [], inner.examples

    def examples(layout, roles):
        result = make_examples(layout, roles)
        made.extend(weakref.ref(target) for target in result[1].values())
        return result

    def told_states(*given, **named):
        calls.append("teacher")
        clock[0] += 10.0
        gone.append(sum(target() is not None for target in made) == 1)
        return made_by_teacher(*given, **named)

    monkeypatch.setattr(inner, "examples", examples)
    monkeypatch.setattr(inner, "states_of", told_states)
    real = answers.guess_costs
    monkeypatch.setattr(answers, "guess_costs", lambda *more: (order[0], {"first": order[0]}))
    few = {"searches": 300, "random": 6000, "few": 2000, "spare": 2, "device": "cpu", "seed": 2}
    chains = {"sudoku": (chain,)}
    # The lesson of the module has no state for the choice of a guess: the share is 0. A
    # control has half as many of them as random states, and they join the examples.
    assert inner.GUESS_CHOICE == 0
    for share, more in ((0.5, 3000), (0.0, 0)):
        monkeypatch.setattr(inner, "GUESS_CHOICE", share)
        whole, fresh = 8000 + more, 1600 + more // 5
        learned, (fact,) = inner.train(SIZE, written, ("sudoku",), chains, **few)
        # One training. The teacher makes its states, those of its examples and those of
        # its test, only after it: no training runs after a question to the teacher.
        assert calls[-3:] == ["guess", "teacher", "teacher"] and len(calls) % 3 == 0
        # The targets of the lesson left the memory before the teacher made its states.
        assert gone[-2:] == [True, True]
        assert fact["tried"] == [{"seed": 2, "fits": True, "wrong": 0}] and seeds[-1] == 2
        # The time of the chain is that of its training: the 20 seconds in which the
        # teacher makes the states of the check are the time of no chain.
        assert fact["seconds"] == 3.0
        assert (fact["chain"], fact["method"], fact["source"]) == ("guess", "shared", "answers")
        assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
        # The 8000 states of each chain of the lesson, and the states for the choice of a guess.
        assert (fact["examples"], fact["test_examples"], fact["sites"]) == (whole, fresh, 16)
        assert (fact["two_states"], fact["test_two_states"]) == (whole, fresh)
        assert fact["test_two_states_wrong"] == 0 and "asked" not in fact and fact["made"] == 2048
        assert fact["answers"]["guess"] == {
            "first": "pair",
            "choice_states": more,
            "check": {"first": "pair", "choice_states": more // 5},
        }
        assert (fact["answers"]["states"], fact["answers"]["check"]["states"]) == (8000, 1600)
        assert fact["answers"]["known"] and fact["answers"]["check"]["misfits"] == 0
        assert set(learned) == {("sudoku", name) for name in (*chain.inner, *chain.taught)}
        # The training got the states of the lesson with the targets of `answers.guess_roles`,
        # then the states with one cell alone and with two cells alone, and then one example of
        # two states for each state of the lesson. No state of the teacher is among them, and
        # the teacher gave no target.
        roles = inner._answer_lesson(SIZE, 300, 6000, 2000, 2, guess=True)["roles"]
        early, late = seen["given"]["cand"], seen["given"][inner.later("cand")]
        assert len(roles["cand"]) == whole
        assert len(early) == len(late) == len(seen["targets"]["branch"]) == 2 * whole + 2048
        assert early.dtype == late.dtype == seen["targets"]["branch"].dtype == np.int8
        end = whole + 2048
        assert (early[:whole] == roles["cand"]).all() and (late[:end] == early[:end]).all()
        assert (early[end:] == early[:whole]).all() and (late[end:] != early[end:]).any()
        mine = answers.guess_roles(roles["cand"], 2, "pair")
        assert (seen["targets"]["branch"][:whole] == mine["branch"]).all()
        # A cell alone, 2 states for each number of its candidates, and two cells alone, a
        # state for each two such numbers: 16 * 4 * 2 and 120 * 16 states.
        alone = early[whole:end]
        cells = [np.arange(4 * cell, 4 * cell + 4) for cell in range(16)]
        assert (alone == inner._alone(cells, 64, np.random.default_rng(2))).all()
        used = (alone.reshape(2048, 16, 4).sum(axis=2) > 0).sum(axis=1)
        assert np.bincount(used).tolist() == [0, 128, 1920]
        mine = answers.guess_roles(alone, 2, "pair")
        assert (seen["targets"]["branch"][whole:end] == mine["branch"]).all()
        assert mine["pick"].sum(axis=1).tolist().count(1) > 1500
        pairs, aims = inner.two_states("sudoku", layout, roles, SIZE, seed=2)
        assert (late[end:] == pairs[inner.later("cand")]).all()
        assert (seen["targets"]["branch"][end:] == aims["branch"]).all()
        assert (seen["sites"].site["branch"] == sites.site["branch"]).all()
        # The check with the teacher: its examples, those of its test, and its examples of two
        # states. With a cell with 2 candidates first, the rule is the one of the teacher.
        assert fact["teacher_examples"] > 8000 and fact["teacher_test_examples"] > 1600
        assert fact["teacher_two_states"] == fact["teacher_test_examples"]
        assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
        assert fact["teacher_two_states_wrong"] == 0
        line = inner._line(fact)
        head = f"sudoku guess (shared, from answers): solved, 0 of {whole} examples"
        assert line.startswith(head)
        text = f"0 of {fact['teacher_two_states']} examples of two states of the teacher wrong,"
        assert f"0 of {fresh} test examples of two states wrong, " in line
        assert f"{text} inner" in line
        assert json.loads(json.dumps(fact)) == fact

    # A teacher that says another thing in each state. The training gets the same examples,
    # and the chain is still solved, with the same tables: the teacher is a check after the
    # training, and it does not choose.
    states_of, before = inner.states_of, dict(seen)

    def opposite(task, size, *numbers, **named):
        roles = dict(states_of(task, size, *numbers, **named))
        picks = {name: np.roll(roles[name], 1, axis=1) for name in ("pick_pair", "pick_open")}
        return roles | picks | {"branch": 1 - roles["branch"]}

    monkeypatch.setattr(inner, "states_of", opposite)
    count = len(calls)
    again, (told,) = inner.train(SIZE, written, ("sudoku",), chains, **few)
    monkeypatch.setattr(inner, "states_of", states_of)
    # One training again, with the same first weights: a teacher that disagrees starts no
    # other training, so it cannot choose among the results of several.
    assert calls[count:] == ["guess", "teacher", "teacher"] and told["tried"] == fact["tried"]
    assert seeds[-1] == 2 and told["seconds"] == 3.0

    def same_examples(count=1):
        """Say if each of the last `count` trainings got the examples of the first run of
        this test."""
        return all(
            (part[key] == value).all()
            for mine in every[-count:]
            for name, part in zip(("given", "targets"), mine, strict=True)
            for key, value in before[name].items()
        )

    assert same_examples() and every[-1][1] is seen["targets"]
    # A first training that fails: the second one has the next seed, with each teacher, and
    # the teacher makes its states after both. Each of them gets the same examples.
    fails.add(2)
    two_tries = [{"seed": 2, "fits": False, "stopped": "the search"}]
    two_tries += [{"seed": 1002, "fits": True, "wrong": 0}]
    for teacher_states in (states_of, opposite):
        monkeypatch.setattr(inner, "states_of", teacher_states)
        count, start = len(calls), len(seeds)
        twice, (retried,) = inner.train(SIZE, written, ("sudoku",), chains, **few)
        assert calls[count:] == ["guess", "guess", "teacher", "teacher"]
        assert seeds[start:] == [2, 1002] and retried["tried"] == two_tries
        assert retried["exact"] and retried["seconds"] == 6.0 and same_examples(2)
        assert all((twice[name] == learned[name]).all() for name in learned)
    assert retried["teacher_wrong_examples"] == retried["teacher_examples"] > 0
    monkeypatch.setattr(inner, "states_of", states_of)
    fails.clear()
    assert len(gone) == calls.count("teacher") and all(gone)
    assert told["exact"] and told["wrong_examples"] == told["test_wrong_examples"] == 0
    assert told["test_two_states_wrong"] == 0
    assert told["teacher_wrong_examples"] == told["teacher_examples"] == fact["teacher_examples"]
    assert told["teacher_test_wrong_examples"] == told["teacher_test_examples"]
    assert told["teacher_two_states_wrong"] > 0.2 * told["teacher_two_states"]
    assert set(again) == set(learned)
    assert all((again[name] == learned[name]).all() for name in learned)

    # With the other order of the classes, the same weights are wrong in examples of the
    # lesson, and the chain is not solved. They are still right for the teacher: the
    # teacher does not say if a chain is solved.
    order[0] = "more"
    kept, (other,) = inner.train(SIZE, written, ("sudoku",), chains, **few)
    assert not kept and not other["exact"] and other["wrong_examples"] > 800
    assert other["test_wrong_examples"] > 160 and other["test_two_states_wrong"] > 160
    assert other["teacher_wrong_examples"] == other["teacher_two_states_wrong"] == 0
    # The targets of this training are those of the order "more" in each example: in the
    # states of the lesson, in the states of cells alone, and in the examples of two
    # states. The rule of the teacher has the other order, so no target is its role.
    early, goals = seen["given"]["cand"], seen["targets"]["branch"]
    assert (whole, end, len(early)) == (8000, 10_048, 18_048)
    wanted = answers.guess_roles(early[:end], 2, "more")["branch"]
    theirs = answers.guess_roles(early[:end], 2, "pair")["branch"]
    assert (goals[:end] == wanted).all()
    assert (wanted[:whole] != theirs[:whole]).any(axis=1).mean() > 0.05
    # Two cells alone, one with 2 candidates and one with more: 4 of 16 such states.
    assert (wanted[whole:] != theirs[whole:]).any(axis=1).sum() == 480
    roles = inner._answer_lesson(SIZE, 300, 6000, 2000, 2, guess=True)["roles"]
    assert (roles["cand"] == early[:whole]).all() and (roles["branch"] == wanted[:whole]).all()
    pairs, aims = inner.two_states("sudoku", layout, roles, SIZE, seed=2)
    assert (seen["given"][inner.later("cand")][end:] == pairs[inner.later("cand")]).all()
    assert (goals[end:] == aims["branch"]).all()
    assert (goals[end:] != before["targets"]["branch"][end:]).any(axis=1).mean() > 0.05
    # The count of the lesson is the one of `answers.guess_costs`, which says "more" here.
    monkeypatch.setattr(answers, "guess_costs", real)
    _, (third,) = inner.train(SIZE, written, ("sudoku",), chains, **few)
    cost = third["answers"]["guess"]
    assert cost["first"] == cost["check"]["first"] == "more" and cost["few_clues"]
    assert third["wrong_examples"] == other["wrong_examples"] and not third["exact"]

    # A count that gives no order: the chain has no training, and the reason is in its
    # facts. A chain that does not need the roles of the guess still trains.
    order[0] = None
    monkeypatch.setattr(answers, "guess_costs", lambda *more: (order[0], {"first": order[0]}))
    calls.clear()
    both = {"sudoku": (chain, answer_chain("conflict"))}
    # The chain `conflict` needs 4 times the neurons of the model for its sites.
    one = few | {"tries": 1, "spare": 4}
    learned, (fact, second) = inner.train(SIZE, written, ("sudoku",), both, **one)
    assert calls == ["conflict"] and not fact["exact"] and fact["examples"] == 0
    text = "The cost of a first guess does not say in which class of cells a guess costs less."
    assert fact["failed"] == text and "tried" not in fact and "wrong_examples" not in fact
    assert fact["answers"]["guess"] == {"first": None, "check": {"first": None}}
    assert inner._line(fact).startswith("sudoku guess (shared, from answers): not solved, the")
    assert second["chain"] == "conflict" and second["examples"] == 8000 and "tried" in second
    # The count is a fact of the chain that needs it, and each other fact of the lesson is
    # a fact of both.
    assert "guess" not in second["answers"]
    assert second["answers"] | {"guess": fact["answers"]["guess"]} == fact["answers"]

    # A chain that does not learn the guess has the lesson without the states for the
    # choice of a guess, here with the share of a control: its training gets the examples
    # of a lesson with no guess chain.
    got = {}

    def learn(low, given, targets, seed, **options):
        got[low.chain.name] = (given, targets)
        return None, {"rounds": [], "in_use": {}, "stopped": "the search"}

    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(inner, "GUESS_CHOICE", 0.5)
    order[0] = "pair"
    both = {"sudoku": (chain, answer_chain("writes"))}
    _, (fact, second) = inner.train(SIZE, written, ("sudoku",), both, **one)
    assert (fact["examples"], second["examples"]) == (11_000, 8000)
    assert "made" not in second and "guess" not in second["answers"]
    mixed = got["writes"]
    alone = {"sudoku": (answer_chain("writes"),)}
    _, (single,) = inner.train(SIZE, written, ("sudoku",), alone, **one)
    assert single["examples"] == 8000 and single["answers"] == second["answers"]
    for old, new in zip(mixed, got["writes"], strict=True):
        assert set(old) == set(new) and all((old[name] == new[name]).all() for name in old)
        assert all(len(table) == 8000 for table in new.values())


def test_a_soft_example_has_a_factor_and_is_no_mistake(written):
    """`inner.SOFT`: the error of a soft example counts with its factor, and no check counts a
    soft example as a mistake. A normal example with a wrong target is still a mistake."""
    layout, given, targets = causes(written, "sudoku", counts=(40, 4000, 1000))
    narrow = layout.narrow()
    hand = by_hand(written, "sudoku", chain_of("sudoku", "conflict"))
    assert inner.wrong(narrow, hand, given, targets, "cpu") == 0
    assert inner.SOFT not in {b.name for task in trained.TASKS for b in trained.BLOCKS[task]}
    # Each fifth example gets the other target: the hand-written rule is wrong there.
    other = np.arange(len(targets["sound"])) % 5 == 0
    sound = np.where(other[:, None], 1 - targets["sound"], targets["sound"])
    assert inner.wrong(narrow, hand, given, {"sound": sound}, "cpu") == int(other.sum())
    # As soft examples, they are no mistakes.
    factor = np.where(other, 0.5, 1.0)[:, None].astype(np.float32)
    soft = {"sound": sound, inner.SOFT: factor}
    assert inner.wrong(narrow, hand, given, soft, "cpu") == 0
    # A factor of 1 is a normal example. A factor of 0 is a soft example too.
    normal = {"sound": sound, inner.SOFT: np.ones_like(factor)}
    assert inner.wrong(narrow, hand, given, normal, "cpu") == int(other.sum())
    none = {"sound": sound, inner.SOFT: np.where(other, 0.0, 1.0)[:, None].astype(np.float32)}
    assert inner.wrong(narrow, hand, given, none, "cpu") == 0
    # A factor that is 1 as a float32 number is a normal example in the exact check too.
    near = {"sound": sound, inner.SOFT: np.where(other, 0.99999999, 1.0)[:, None]}
    assert near[inner.SOFT].dtype == np.float64 and (near[inner.SOFT][other] < 1).all()
    assert inner.wrong(narrow, hand, given, near, "cpu") == int(other.sum())
    # One normal example with a wrong target among the soft ones is one mistake.
    mixed = factor.copy()
    mixed[0] = 1.0
    assert inner.wrong(narrow, hand, given, {"sound": sound, inner.SOFT: mixed}, "cpu") == 1
    # The error of each sum has the factor of its example.
    tables = {name: torch.tensor(table, dtype=torch.float32) for name, table in hand.items()}
    values = {name: torch.as_tensor(value) for name, value in given.items()}
    goals = {name: torch.as_tensor(value) for name, value in soft.items()}
    values, goals, ones = inner._batch(values, goals, slice(None), torch.float32)
    sums = inner._sums(narrow, tables, values, ones)
    plain = inner._errors(narrow, sums, {"sound": goals["sound"]})
    changed = torch.as_tensor(other)
    assert (plain[changed] != 0).all() and (plain[~changed] == 0).all()
    assert (inner._errors(narrow, sums, goals) == 0.5 * plain).all()
    hard = {"sound": goals["sound"]}
    far = inner._mistakes(narrow, tables, values, hard, 0.3, torch.float32, 999)
    assert far.tolist() == other.tolist()
    assert not inner._mistakes(narrow, tables, values, goals, 0.3, torch.float32, 999).any()


def test_a_neuron_with_the_same_output_in_each_state_goes_to_the_thresholds(written):
    """`_fold`: an inner neuron with a threshold weight above 0 and no other input weight is
    a second threshold of the neurons that read it."""
    layout = shared_layout(written, "sat", name="conflict")
    sites = inner.sites_of("sat", SIZE, layout, {}, {})[0]
    ties = inner._ties(layout, sites, "cpu")[0]
    empty, sound = block_of("sat", "empty"), block_of("sat", "sound")

    def tables():
        """The first `empty` neuron of each clause is the hand-written one. The second one
        has the output 2 in each state, and `sound` reads each with a sixteenth: 8 of them
        are its threshold of 1."""
        first = torch.zeros(layout.shape(empty))
        first[torch.arange(8), torch.arange(8)] = 1.0
        first[:8, -1] = -1.0
        first[8:, -1] = 2.0
        second = torch.zeros(layout.shape(sound))
        second[0, :8], second[0, 8:16] = -1.0, 1 / 16
        return {"empty": first, "sound": second}

    some = tables()
    assert all(torch.equal(ties[name].first_of(table), table) for name, table in some.items())
    assert inner._fold(layout, some, empty, ties) == 8
    assert not some["empty"][8:].any() and torch.equal(some["empty"][:8], tables()["empty"][:8])
    assert some["sound"][0].tolist() == [-1.0] * 8 + [0.0] * 8 + [1.0]
    # No neuron of this kind is left: nothing changes.
    assert inner._fold(layout, some, empty, ties) == 0
    assert some["sound"][0].tolist() == [-1.0] * 8 + [0.0] * 8 + [1.0]
    # A stage keeps the threshold weight of `sound`, or one of the weights that would
    # leave: nothing changes.
    for column in (-1, 9):
        some, kept = tables(), torch.zeros(layout.shape(sound), dtype=torch.bool)
        kept[0, column] = True
        assert inner._fold(layout, some, empty, ties, {"sound": kept}) == 0
        assert all(torch.equal(some[name], table) for name, table in tables().items())
    some, kept = tables(), torch.zeros(layout.shape(sound), dtype=torch.bool)
    kept[0, 3] = True
    assert inner._fold(layout, some, empty, ties, {"sound": kept}) == 8
    # A neuron with another input weight does not have the same output in each state. Nor
    # does one with a threshold weight that is not above 0: its output is 0.
    for change in ("input", "none", "below"):
        some = tables()
        if change == "input":
            some["empty"][torch.arange(8, 16), torch.arange(8)] = 1.0
        else:
            some["empty"][8:, -1] = 0.0 if change == "none" else -2.0
        before = {name: table.clone() for name, table in some.items()}
        assert all(torch.equal(ties[name].first_of(table), table) for name, table in some.items())
        assert inner._fold(layout, some, empty, ties) == 0, change
        assert all(torch.equal(some[name], table) for name, table in before.items())
    # A part of the neurons of one class of threshold weights of the block would lose the
    # weight: nothing changes. Here the sharing of `empty` is made up (each other weight is
    # a class of its own), and `sound` does not read these neurons: no reader says no.
    ids = np.arange(some["empty"].numel()).reshape(some["empty"].shape)
    ids[8:, -1] = ids[8, -1]
    own = ties | {"empty": inner._Tie(ids, ids.size, "cpu")}
    some = tables()
    some["sound"][0, 8:16] = 0.0
    some["empty"][12, 4] = 1.0
    before = {name: table.clone() for name, table in some.items()}
    assert torch.equal(own["empty"].first_of(some["empty"]), some["empty"])
    assert inner._fold(layout, some, empty, own) == 0
    assert all(torch.equal(some[name], table) for name, table in before.items())
    assert inner._fold(layout, some, empty) == 7 and bool(some["empty"][12].any())
    # A second reader with no threshold says no after the first one: nothing changes.
    real = inner._readers

    def two(layout, block):
        ((pool, lines, reader, columns),) = real(layout, block)
        other = dataclasses.replace(reader, name="other", bias=False)
        return [(pool, lines, reader, columns), (pool, lines, other, columns)]

    some = tables()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inner, "_readers", two)
        assert inner._fold(layout, some, empty, ties) == 0
    assert all(torch.equal(some[name], table) for name, table in tables().items())
    # A reader with no threshold: the `force` and `pick` neurons of the chain `values`.
    values = shared_layout(written, "sat", name="values")
    free = block_of("sat", "free")
    some = {block.name: torch.zeros(values.shape(block)) for block in values.blocks}
    some["free"][:, -1] = 1.0
    some["force"][:] = 0.5
    assert inner._fold(values, some, free) == 0 and bool((some["free"][:, -1] == 1).all())

    # With shared weights, the readers of one class of threshold weights must get one
    # value. Here the sharing is made up: the threshold weight of `sound` has no class, so
    # it is 0, and nothing changes.
    ids = classes(ties, "sound").copy()
    ids[0, -1] = -1
    ids[ids == ties["sound"].classes] = -1
    odd = ties | {"sound": inner._Tie(ids, ties["sound"].classes, "cpu")}
    some = tables()
    assert inner._fold(layout, some, empty, odd) == 0
    assert all(torch.equal(some[name], table) for name, table in tables().items())
    assert inner._fold(layout, some, empty) == 8
    # A very small weight of no class is a weight too.
    some = tables()
    some["sound"][0, 8:16] = 2.0**-25
    before = {name: table.clone() for name, table in some.items()}
    assert inner._fold(layout, some, empty, odd) == 0
    assert all(torch.equal(some[name], table) for name, table in before.items())
    assert inner._fold(layout, some, empty, ties) == 8
    assert some["sound"][0, -1] == 2.0**-21 and not some["sound"][0, 8:16].any()
    # Two readers of one class of threshold weights (made up: a block `two` with 2 neurons
    # that read the 8 neurons). With the same weights they get the same threshold weight.
    # With one weight that is a little larger, they would get two values: nothing changes.
    ids = np.arange(2 * 17).reshape(2, 17)
    ids[1, -1] = ids[0, -1]
    more = ties | {"two": inner._Tie(ids, ids.size, "cpu")}

    def other(layout, block):
        ((pool, lines, reader, columns),) = real(layout, block)
        return [(pool, lines, dataclasses.replace(reader, name="two"), columns)]

    for extra, count in ((0.0, 8), (2.0**-18, 0)):
        some = tables() | {"two": torch.zeros(2, 17)}
        some["two"][:, 8:16] = torch.tensor([0.3, 0.1, 0.7, 0.2, 0.9, 0.4, 0.6, 0.5]) / 16
        some["two"][:, -1] = 0.5
        some["two"][1, 11] += extra
        before = {name: table.clone() for name, table in some.items()}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(inner, "_readers", other)
            assert inner._fold(layout, some, empty, more) == count
        if count:
            assert some["two"][0, -1] == some["two"][1, -1] and not some["two"][:, 8:16].any()
            assert abs(float(some["two"][0, -1]) - (0.5 + 3.7 / 8)) < 1e-6
        else:
            assert all(torch.equal(some[name], table) for name, table in before.items())

    # The maze: only the `option` neurons have a threshold, and the `move` neurons that read
    # them have none.
    maze = shared_layout(written, "maze")
    option = next(block for block in maze.blocks if block.name == "option")
    some = {block.name: torch.zeros(maze.shape(block)) for block in maze.blocks}
    some["option"][:, -1] = 1.0
    some["move"][:] = 0.25
    assert option.bias and inner._fold(maze, some, option) == 0
    assert bool((some["option"][:, -1] == 1).all()) and bool((some["move"] == 0.25).all())


def test_the_sites_of_the_chain_guess_come_from_the_examples(guess, written):
    """A site is a cell: its 4 candidates and its `branch` neurons."""
    find = inner._found_sites
    sites, given, targets, facts = find(guess.layout, guess.given, guess.targets, guess.ask)
    assert facts == {"sites": 16, "asked": facts["asked"], "made": 16 * 4 * 2 + 120 * 16}
    assert facts["asked"] > facts["made"]
    assert sites.spots.tolist() == [[cell] for cell in range(16)]
    assert sites.site["cand"].tolist() == [place // 4 for place in range(64)]
    assert sites.kind["cand"].tolist() == [place % 4 for place in range(64)]
    # The last digit is never the smallest of 2 candidates: its neuron has no target and no
    # site.
    last = np.arange(64) % 4 == 3
    assert (sites.site["branch"][last] == -1).all() and (sites.kind["branch"][last] == -1).all()
    assert sites.site["branch"][~last].tolist() == [cell for cell in range(16) for _ in range(3)]
    assert sites.kind["branch"][~last].tolist() == [0, 1, 2] * 16
    # The states that the search made are the last examples, with the answers of the teacher.
    made = facts["made"]
    assert len(given["cand"]) == len(targets["branch"]) == len(guess.given["cand"]) + made
    assert (given["cand"][:-made] == guess.given["cand"]).all()
    assert (targets["branch"][:-made] == guess.targets["branch"]).all()
    answers = guess.ask({"cand": given["cand"][-made:]})["branch"]
    assert (targets["branch"][-made:] == answers).all()
    # The classes of the weights: a pick neuron reads the kinds of each cell, and a weight
    # depends on the offset between the two cells. Here a counter sees the digits, and the
    # pick blocks are blocks of `tight`: a spare pick neuron has no weight.
    picks = ("pick_pair", "pick_open")
    layout = shared_layout(written, "sudoku", alike=(), tight=picks, loose=())
    ties, apart, same = inner._ties(layout, sites, "cpu")
    assert ties["counters"].classes == 2 * 2 * (4 + 1) and ties["kinds"].classes == 2 * 2 * 4
    assert ties["pick_pair"].classes == 31 * 2 and ties["pick_open"].classes == 31 * 4
    assert ties["branch"].classes == 3 * (4 + 1 + 1 + 1)
    pick = ties["pick_pair"].ids.reshape(ties["pick_pair"].shape).numpy()
    assert pick.shape == (32, 32) and (pick[16:] == 62).all() and (pick[:16] != 62).all()
    assert pick[0, 3] == pick[5, 8] != pick[0, 4] and pick[0, 3] != pick[3, 0]
    # With the neurons in a secret random order, the sites are still the cells.
    rng = np.random.default_rng(5)
    order, lines_ = rng.permutation(64), rng.permutation(64)
    mixed = {"cand": guess.given["cand"][:, order]}
    goals = {"branch": guess.targets["branch"][:, lines_]}

    def ask(values):
        real = np.zeros_like(values["cand"])
        real[:, order] = values["cand"]
        return {"branch": guess.ask({"cand": real})["branch"][:, lines_]}

    hidden = find(guess.layout, mixed, goals, ask)[0]
    cells = [set(order[hidden.site["cand"] == site] // 4) for site in range(16)]
    assert all(len(cell) == 1 for cell in cells) and len(set.union(*cells)) == 16
    # Examples with a guess in the first 3 cells only give 3 groups: these are not the
    # sites, because the candidates of the other cells would get no weight.
    cells = np.asarray(guess.targets["branch"]).reshape(-1, 16, 4).any(axis=2)
    some = ~cells[:, 3:].any(axis=1)
    assert cells[some].any(axis=0).tolist() == [True] * 3 + [False] * 13
    part = {"cand": guess.given["cand"][some]}, {"branch": guess.targets["branch"][some]}
    part = find(guess.layout, *part, guess.ask)
    assert part[0] is None and part[3]["failed"] == "A given neuron is the input of no group."
    # A search with no group says why, and it has no sites.
    silent = {"branch": np.zeros_like(guess.targets["branch"])}
    nothing = find(guess.layout, guess.given, silent, lambda values: silent)
    assert nothing[0] is None and nothing[3]["failed"].startswith("No groups")
    # The search is for a chain with one given group and one group with a target.
    with pytest.raises(ValueError, match="its sites cannot be found"):
        find(shared_layout(written, "maze"), {}, {}, None)


def test_the_unit_of_a_neuron_from_its_outputs():
    """The unit is the smallest clear output of the neuron, divided by a whole number if its
    input weights then are whole numbers."""
    chain = chain_of("sat", "conflict")
    layout = inner.Layout("sat", chain, {"tight": 3, "empty": 5, "sound": 1})
    table = torch.tensor(
        [
            [0.6, 0.6, 0.6, -1.2],  # relu(a + b + c - 2) times 0.6: its outputs are 0 and 0.6.
            [1.0, 1.0, 0.0, 0.0],  # Its smallest output is 2: halves, so the unit is 1.
            [0.9, 0.31, -0.5, 0.0],  # No whole numbers: the unit is the smallest output.
            [0.3, 0.3, 0.0, 0.0],  # It fires in no example: it keeps its weights.
            [0.02, 0.0, 0.0, 0.01],  # No weight above `SMALL`: it loses each weight.
        ]
    )
    outputs = torch.tensor(
        [
            [0.0, 0.0, 0.31, 0.0, 0.02],
            [0.6, 2.0, 1.21, 0.0, 0.03],
            [0.0, 2.0, 0.0, 0.0, 0.0],
            # An output below 15% of the largest one is no step of the neuron.
            [0.05, 0.0, 0.9, 0.0, 0.0],
        ]
    )
    tables = {"empty": table.clone(), "sound": torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 0.5]])}
    inner._scale_out(layout, tables, layout.blocks[0], {"empty": outputs})
    assert torch.allclose(tables["empty"][0], torch.tensor([1.0, 1.0, 1.0, -2.0]))
    assert torch.allclose(tables["empty"][1], torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.allclose(tables["empty"][2], table[2] / 0.31)
    assert torch.allclose(tables["empty"][3], table[3]) and not tables["empty"][4].any()
    assert torch.allclose(tables["sound"], torch.tensor([[0.6, 2.0, 0.93, 4.0, 0.0, 0.5]]))
    # Two neurons with the same weights in two sites. The smallest output of the second one
    # in the examples is larger: alone, it has another unit.
    twins, seen = table.clone(), outputs.clone()
    twins[3], seen[:, 3] = table[2], torch.tensor([0.0, 1.21, 0.0, 0.9])
    tables = {"empty": twins.clone(), "sound": torch.ones(1, 6)}
    inner._scale_out(layout, tables, layout.blocks[0], {"empty": seen})
    assert torch.allclose(tables["empty"][3], table[2] / 0.9)
    # Neurons of one kind get one unit: the smallest clear output of all of them.
    tables = {"empty": twins.clone(), "sound": torch.ones(1, 6)}
    same = {"empty": torch.tensor([0, 1, 2, 2, 3])}
    inner._scale_out(layout, tables, layout.blocks[0], {"empty": seen}, same)
    assert torch.allclose(tables["empty"][2], table[2] / 0.31)
    assert torch.allclose(tables["empty"][3], table[2] / 0.31)
    assert torch.allclose(tables["sound"], torch.tensor([[0.6, 1.0, 0.31, 0.31, 0.0, 1.0]]))


def test_gradient_descent_with_shared_weights(written, monkeypatch):
    """Each class of weights has one value in each step, the weights from an inner neuron to
    a neuron with a target stay from 0 to 1, and the stages make whole numbers."""
    layout = shared_layout(written, "maze")
    given, targets = inner.examples(layout, inner.states_of("maze", SIZE, 30, 2000, 0, seed=3))
    sites = inner._grid_sites(layout, SIZE.rows, SIZE.columns)
    ties = inner._ties(layout, sites, "cpu")[0]
    seen, early, settle, units, reports = [], [], inner._settle, inner._units, []

    def copy(tables):
        return {name: table.detach().clone() for name, table in tables.items()}

    def watch(layout, tables, apart=None):
        seen.append(copy(tables))
        return settle(layout, tables, apart)

    def first(layout, tables, *more, **named):
        early.append(copy(tables))
        return units(layout, tables, *more, **named)

    monkeypatch.setattr(inner, "_settle", watch)
    monkeypatch.setattr(inner, "_units", first)
    options = {name: value for name, value in inner.SHARED.items() if name != "tries"}
    options |= {"steps": 60, "calm": 10, "harden": 10, "batch": 256, "check": 20}
    options |= {"device": "cpu", "sites": sites, "report": reports.append}
    tables, facts = inner.learn(layout, given, targets, **options | {"give_up": 0.0})
    # After the steps with fractions: one value for each class, and a limit.
    soft, (before,) = early[0], seen
    for name, tie in ties.items():
        assert torch.equal(soft[name], tie.first_of(soft[name]))
        assert (soft[name] != soft[name].round()).any()
        assert len(soft[name].unique()) > tie.classes // 2
    for name in ("can_move", "enters"):
        assert soft[name].min() >= 0 and soft[name].max() <= 1
    assert soft["option"].min() < 0 and soft["move"].min() < 0
    # After the stages: whole numbers, and still one value for each class.
    for name, tie in ties.items():
        assert torch.equal(before[name], tie.first_of(before[name]))
        assert torch.equal(before[name], before[name].round())
    for name in ("can_move", "enters"):
        assert set(before[name].unique().tolist()) <= {0.0, 1.0}
    assert len(facts["rounds"]) == 1 and "stopped" not in facts
    # The stages: the option neurons, the weights from the move neurons with their limit,
    # and the move neurons. No weight is left for a last stage.
    rounds = [fact["weights"] for fact in reports if fact["part"] == "round"]
    assert rounds == [["option"], ["can_move", "enters"], ["move"]]
    parts = {fact["part"] for fact in reports}
    assert {"grow", "round"} <= parts <= {"grow", "calm", "harden", "adapt", "round"}
    # Two runs with one seed give the same weights.
    seen.clear(), early.clear()
    inner.learn(layout, given, targets, **options | {"give_up": 0.0})
    assert all(torch.equal(early[0][name], soft[name]) for name in soft)
    # With `give_up`, a training with too many wrong examples stops: here at the step in
    # which the cost has its whole size.
    seen.clear()
    tables, facts = inner.learn(layout, given, targets, **options)
    assert tables is None and not seen and facts["stopped"] == "the search"
    assert facts["rounds"] == [] and facts["in_use"] == {}
    assert facts["mistakes"] > 0.1 * len(given["here"])
    with pytest.raises(ValueError, match="There is no unit `sums`"):
        inner.learn(layout, given, targets, **options | {"units": "sums"})
    # The unit of `_scale` is one for a neuron, and not for a kind.
    with pytest.raises(ValueError, match="With shared weights, the unit of a neuron comes"):
        inner.learn(layout, given, targets, **options | {"units": "weights"})
    # A repair cycle and whole numbers in one step make choices for one neuron too.
    for more in ({"cycles": 1}, {"stages": False}):
        with pytest.raises(ValueError, match="come in stages, and there is no cycle."):
            inner.learn(layout, given, targets, **options | more)
    # A weight that is no number is an error, and not a training that stops early.
    with pytest.raises(ValueError, match="The training gave a weight that is no number."):
        inner.learn(layout, given, targets, **options | {"init": float("inf")})
    # With `narrow` False, the result is the whole numbers before `_settle`: the count of
    # the wrong examples is theirs, and not the one of the tables after it.
    def spoil(layout, tables, apart=None):
        with torch.no_grad():
            for table in tables.values():
                table.fill_(1.0)
        return 0

    monkeypatch.setattr(inner, "_settle", spoil)
    wide = options | {"give_up": 0.0, "narrow": False}
    tables, facts = inner.learn(layout, given, targets, **wide)
    assert facts["rounds"] == [inner.wrong(layout, tables, given, targets, "cpu")]
    ones = {name: np.ones_like(table) for name, table in tables.items()}
    assert facts["rounds"] != [inner.wrong(layout, ones, given, targets, "cpu")]


def test_a_limit_from_minus_one_and_a_cost_for_each_weight(written, monkeypatch):
    """With `inhibit`, the limit of a weight from an inner neuron to a neuron with a target
    is from -1 to 1, and from 0 to 1 without it. With `per_weight`, the cost of the size of
    a weight counts each weight of a class, and not a class one time."""
    layout = shared_layout(written, "maze")
    given, targets = inner.examples(layout, inner.states_of("maze", SIZE, 30, 2000, 0, seed=3))
    sites = inner._grid_sites(layout, SIZE.rows, SIZE.columns)
    early, units, mass, counted, reports = [], inner._units, inner._mass, [], []

    def first(layout, tables, *more, **named):
        early.append({name: table.detach().clone() for name, table in tables.items()})
        return units(layout, tables, *more, **named)

    def count(table, tie=None, per_weight=False):
        counted.append((tie is not None, per_weight))
        return mass(table, tie, per_weight)

    monkeypatch.setattr(inner, "_units", first)
    monkeypatch.setattr(inner, "_mass", count)
    options = {name: value for name, value in inner.SHARED.items() if name != "tries"}
    options |= {"steps": 60, "calm": 10, "harden": 10, "batch": 256, "check": 20}
    options |= {"device": "cpu", "sites": sites, "give_up": 0.0}
    # The columns of the weights from an inner neuron, in the blocks with a target.
    limited = [
        (block.name, span)
        for block in layout.blocks
        if block.name not in layout.inner
        for name, span in layout.columns(block).items()
        if name in layout.made
    ]
    assert {name for name, _ in limited} == {"can_move", "enters"}
    thrown, kept, mistakes = [], [], inner._mistakes

    class Far(torch.optim.Adam):
        """An optimizer that throws each weight far out of each limit: after a step, the
        weights of a line of a table are -5 and 5 by turns."""

        def step(self, *given, **named):
            result = super().step(*given, **named)
            with torch.no_grad():
                for group in self.param_groups:
                    for table in group["params"]:
                        table.fill_(5.0)
                        table[:, ::2] = -5.0
            thrown.append(True)
            return result

    class Stop(Exception):
        """The end of the search: the stages do not run with such weights."""

    def watch(layout, tables, *more):
        if thrown:
            kept.append({name: table.detach().clone() for name, table in tables.items()})
        return mistakes(layout, tables, *more)

    def stop(*given, **named):
        raise Stop

    # The limit after a step, at each count of the wrong examples of the search: the
    # weights that were thrown out are at the two ends of the limit. Each weight of the two
    # tables with a target has the limit, and the tables of the inner blocks have none:
    # their weights are as the optimizer left them.
    for inhibit, low in ((True, -1.0), (False, 0.0)):
        thrown.clear(), kept.clear()
        with monkeypatch.context() as patch:
            patch.setattr(torch.optim, "Adam", Far)
            patch.setattr(inner, "_mistakes", watch)
            patch.setattr(inner, "_units", stop)
            with pytest.raises(Stop):
                inner.learn(layout, given, targets, **options | {"inhibit": inhibit})
        assert len(kept) > 1
        for name in layout.inner:
            assert set(kept[0][name].unique().tolist()) == {-5.0, 5.0}
        for name, (begin, end) in limited:
            for tables in kept:
                part = tables[name][:, begin:end]
                assert part.min() >= low and part.max() <= 1.0
            first = kept[0][name]
            assert first[:, begin:end].min() == low and first[:, begin:end].max() == 1.0
    # A training with the limit from -1 to 1 gives whole numbers.
    tables, facts = inner.learn(layout, given, targets, **options | {"inhibit": True})
    assert len(facts["rounds"]) == 1 and "stopped" not in facts
    # The stages are those of `excite`: the weights with the limit before the last inner
    # block.
    inner.learn(layout, given, targets, **options | {"inhibit": True, "report": reports.append})
    rounds = [fact["weights"] for fact in reports if fact["part"] == "round"]
    assert rounds == [["option"], ["can_move", "enters"], ["move"]]
    with pytest.raises(ValueError, match="`inhibit` is a limit of `excite`"):
        inner.learn(layout, given, targets, **options | {"inhibit": True, "excite": False})
    # The cost: each table has shared weights, and a class counts one time.
    assert counted and set(counted) == {(True, False)}
    counted.clear()
    inner.learn(layout, given, targets, **options | {"per_weight": True})
    assert counted and set(counted) == {(True, True)}
    # A class of 2 weights, a class of 1 weight, and a weight of no class.
    tie = inner._Tie(np.array([[0, 0, 1, -1]]), 2, "cpu")
    table = torch.tensor([[2.0, 2.0, -3.0, 0.0]])
    assert float(inner._mass(table, tie)) == 5.0
    assert float(inner._mass(table, tie, per_weight=True)) == 7.0
    assert float(inner._mass(table)) == 7.0


def test_the_method_shared_does_some_trainings(written, monkeypatch):
    """`train` does up to `tries` trainings of a chain, each with other random weights."""
    few = {"searches": 30, "random": 2000, "few": 500, "spare": 2}
    few |= {"steps": 60, "calm": 10, "harden": 10, "batch": 256, "device": "cpu"}
    learned, facts = inner.train(SIZE, written, ("sudoku", "maze"), FIRST, tries=3, seed=4, **few)
    assert learned == {} and [fact["chain"] for fact in facts] == ["guess", "moves"]
    for fact, sites, cost in zip(facts, (16, 12), (1e-4, 1e-3), strict=True):
        assert fact["method"] == "shared" and not fact["exact"] and fact["sites"] == sites
        assert (fact["cost"], fact["steps"], fact["spare"]) == (cost, 60, 2)
        assert [one["seed"] for one in fact["tried"]] == [4, 1004, 2004]
        assert all(one == {"seed": one["seed"], "fits": False, "stopped": "the search"}
                   for one in fact["tried"])
        text = "None of 3 trainings gave whole numbers that are right in each example."
        assert fact["failed"] == text and "wrong_examples" not in fact
        assert f"not solved, the method failed: {text}" in inner._line(fact)
        assert json.loads(json.dumps(fact)) == fact
    # The search for the sites of Sudoku asks the teacher. The grid of the maze is given.
    assert facts[0]["made"] == 16 * 4 * 2 + 120 * 16 and facts[0]["asked"] > facts[0]["made"]
    assert "made" not in facts[1] and "asked" not in facts[1]

    # A training with whole numbers that are right and that fit the places ends the tries.
    chain = chain_of("sat", "conflict")
    hand = by_hand(written, "sat", chain)
    calls = []

    def learn(layout, given, targets, seed, **options):
        calls.append((seed, options["sites"], options["give_up"], "tries" in options))
        if len(calls) < 2:
            return None, {"joined": 0, "rounds": [7], "loss": 0.5, "in_use": {"empty": 9}}
        return hand, {"joined": 0, "rounds": [0], "loss": 0.0, "in_use": {"empty": 8}}

    monkeypatch.setattr(inner, "learn", learn)
    found = {"sites": 8}
    monkeypatch.setattr(inner, "sites_of", lambda *more: ("the sites", more[3], more[4], found))
    chains = {"sat": (dataclasses.replace(chain, method="shared"),)}
    learned, (fact,) = inner.train(SIZE, written, ("sat",), chains, tries=5, **few)
    assert calls == [(0, "the sites", 0.1, False), (1000, "the sites", 0.1, False)]
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["tried"] == [
        {"seed": 0, "fits": False, "wrong": 7},
        {"seed": 1000, "fits": True, "wrong": 0},
    ]
    assert "failed" not in fact and set(learned) == {("sat", "empty"), ("sat", "sound")}
    assert inner._line(fact).endswith(", 2 trainings")
    # Whole numbers that are right and do not fit the places: no chain is solved.
    calls.clear()
    monkeypatch.setattr(
        inner, "learn", lambda *more, **options: (None, {"rounds": [0], "in_use": {"empty": 9}})
    )
    learned, (fact,) = inner.train(SIZE, written, ("sat",), chains, tries=2, **few)
    assert learned == {} and not fact["exact"] and len(fact["tried"]) == 2
    text = "whole numbers that are right in each example and that fit the places"
    assert fact["failed"] == f"None of 2 trainings gave {text}: 2 gave {text[:28]}."
    # The text is for each training, and not for the last one: here the first one gave
    # whole numbers that are right, and the second one stopped.
    results = [
        (None, {"rounds": [0], "in_use": {"empty": 9}}),
        (None, {"rounds": [], "stopped": "the search", "mistakes": 3, "in_use": {}}),
    ]
    monkeypatch.setattr(inner, "learn", lambda *more, **options: results.pop(0))
    learned, (fact,) = inner.train(SIZE, written, ("sat",), chains, tries=2, **few)
    assert [one.get("wrong") for one in fact["tried"]] == [0, None] and learned == {}
    assert fact["failed"] == f"None of 2 trainings gave {text}: 1 gave {text[:28]}."
    # A search for sites that fails: no training.
    monkeypatch.setattr(inner, "learn", None)
    lost = {"sites": 0, "failed": "No groups."}
    monkeypatch.setattr(inner, "sites_of", lambda *more: (None, more[3], more[4], lost))
    learned, (fact,) = inner.train(SIZE, written, ("sat",), chains, tries=2, **few)
    assert learned == {} and not fact["exact"] and "tried" not in fact
    assert fact["failed"] == "No groups." and fact["rounds"] == []
    assert "not solved, the method failed: No groups." in inner._line(fact)


def maze_rule(layout, rows, columns, first=(0, 0)):
    """Return the tables of a rule for the chain `moves` that a training with shared weights
    found, for a grid of each size: whole numbers, the same in each cell. The program tries
    the moves in the order up, right, down, left. Two kinds of option neurons are in the cell
    of the agent (the moves left and down), and two are in the cell that the agent enters
    (the moves up and right). `first` has the first kind of the option neurons and of the
    move neurons of the rule."""
    cells = rows * columns
    blocks = {block.name: block for block in layout.blocks}
    tables = {name: np.zeros(layout.shape(block), dtype=np.int64) for name, block in blocks.items()}
    begin = {name: layout.columns(block) for name, block in blocks.items()}

    def cell(row, column):
        inside = 0 <= row < rows and 0 <= column < columns
        return row * columns + column if inside else None

    # The cell of the agent, and the weight of each free cell: offsets from the neuron.
    options = (
        ((1, 0), {(0, 0): 1}),  # Up into this cell.
        ((0, 0), {(-1, 0): -1, (0, 1): -1, (1, 0): -1, (0, -1): 1}),  # Left.
        ((0, -1), {(-1, -1): -1, (0, 0): 1}),  # Right into this cell.
        ((0, 0), {(-1, 0): -1, (0, 1): -1, (1, 0): 1}),  # Down.
    )
    # The option neurons that a kind of move neuron reads, and the offset from the cell that
    # the agent enters to the move neuron.
    moves = (((1,), (0, 1)), ((3,), (-1, 0)), ((0, 2), (0, 0)))
    for row in range(rows):
        for column in range(columns):
            here = cell(row, column)
            for kind, (agent, free) in enumerate(options):
                line = (first[0] + kind) * cells + here
                spot = cell(row + agent[0], column + agent[1])
                if spot is not None:
                    tables["option"][line, begin["option"]["here"][0] + spot] = 1
                for (down, right), weight in free.items():
                    spot = cell(row + down, column + right)
                    if spot is not None:
                        tables["option"][line, begin["option"]["free"][0] + spot] = weight
                tables["option"][line, -1] = -1
            for kind, (read, offset) in enumerate(moves):
                line = (first[1] + kind) * cells + here
                for option in read:
                    column_of = begin["move"]["option"][0] + (first[0] + option) * cells + here
                    tables["move"][line, column_of] = 1
                tables["can_move"][0, begin["can_move"]["move"][0] + line] = 1
                reader = cell(row - offset[0], column - offset[1])
                if reader is not None:
                    for start, _ in layout.rows(blocks["enters"]).values():
                        tables["enters"][start + reader, begin["enters"]["move"][0] + line] = 1
    return tables


def test_the_weights_of_a_class_go_to_a_model_of_another_size(written, roles):
    """`widen` gives each weight of the tables for another size the value of its class. A
    rule with shared weights that is right in a small maze is right in a larger one."""
    low = shared_layout(written, "maze", small=None)
    sites = inner._grid_sites(low, SIZE.rows, SIZE.columns)
    small = maze_rule(low, SIZE.rows, SIZE.columns, first=(3, 5))
    given, targets = inner.examples(low, roles["maze"])
    assert inner.wrong(low, small, given, targets, "cpu") == 0
    size = shared.Sizes(2, 5, 6, 5, 8)
    tight = inner.Layout("maze", low.chain, inner.sizes_of(build(size), "maze"))
    places = inner._grid_sites(tight, size.rows, size.columns)
    # A kind of option neurons with input weights and no output weight is not in use.
    idle = small["option"].copy()
    idle[np.arange(12), np.arange(12)] = 3
    large = inner.widen(low, sites, small | {"option": idle}, tight, places)
    # The kinds in use get the numbers from 0 on: 4 kinds of option neurons, 3 of move neurons.
    rule = maze_rule(tight, size.rows, size.columns)
    assert set(large) == set(rule) and all((large[name] == rule[name]).all() for name in rule)
    states = inner.states_of("maze", size, 30, 3000, 0, seed=3)
    assert inner.wrong(tight, large, *inner.examples(tight, states), "cpu") == 0
    # The way back gives the tables of the small maze, with the kinds from 0 on.
    narrow = inner.Layout("maze", low.chain, inner.sizes_of(written, "maze"))
    back = inner.widen(tight, places, large, narrow, sites)
    rule = maze_rule(narrow, SIZE.rows, SIZE.columns)
    assert all((back[name] == rule[name]).all() for name in rule)
    # A fifth kind of option neurons in use has no place: the model has 4 in a cell.
    more = {name: table.copy() for name, table in small.items()}
    more["option"][:12] = more["option"][3 * 12 : 4 * 12]
    more["move"][7 * 12 + np.arange(12), np.arange(12)] = 1
    assert inner.widen(low, sites, more, tight, places) is None
    assert inner.widen(low, sites, more, inner.Layout(
        "maze", low.chain, inner.sizes_of(build(size), "maze"), 2), places) is not None
    # A kind with no input weight above 0 never fires: it needs no place.
    dead = {name: table.copy() for name, table in small.items()}
    dead["option"][np.arange(12), -1] = -1
    dead["move"][7 * 12 + np.arange(12), np.arange(12)] = 1
    again = inner.widen(low, sites, dead, tight, places)
    assert all((again[name] == large[name]).all() for name in large)
    # A kind that reads only a kind that never fires never fires either: it needs no place,
    # also with a neuron that reads it. Here it would be a fourth kind of move neurons.
    dead["move"][np.arange(12), np.arange(12)] = 1
    dead["can_move"][0, np.arange(12)] = 1
    again = inner.widen(low, sites, dead, tight, places)
    assert all((again[name] == large[name]).all() for name in large)
    # A weight with an offset that the chain does not allow: a move neuron reads its own
    # cell only, and an option neuron the cells next to its cell. The last one is a weight
    # of a kind with no use.
    cases = (("move", 5 * 12, 3 * 12 + 1), ("option", 3 * 12, 2), ("move", 1, 3 * 12))
    for name, line, column in cases:
        far = {name: table.copy() for name, table in small.items()}
        assert far[name][line, column] == 0
        far[name][line, column] = 1
        with pytest.raises(ValueError, match=f"A weight of {name} has an offset between two"):
            inner.widen(low, sites, far, tight, places)
    # Tables with no shared weights: two values for a class, and a value in a part of it.
    bad = {name: table.copy() for name, table in small.items()}
    line, column = (part[0] for part in np.nonzero(bad["option"]))
    bad["option"][line, column] += 1
    with pytest.raises(ValueError, match="A class of the weights of option has two values."):
        inner.widen(low, sites, bad, tight, places)
    bad["option"][line, column] = 0
    with pytest.raises(ValueError, match="has a value in a part of its weights only."):
        inner.widen(low, sites, bad, tight, places)
    # The positions of the sites of the two sizes have the same number of parts.
    line = dataclasses.replace(sites, spots=np.arange(12)[:, None])
    with pytest.raises(ValueError, match="The positions of the sites of the two sizes"):
        inner.widen(low, line, small, tight, places)
    # A neuron at the border of a grid has a part of the weights of its kind. Here a move
    # neuron reads one kind of option neurons in the row below and, with a weight below 0,
    # another kind in the row above. In a grid of 2 rows, no neuron has both weights, and
    # each kind of option neurons has a neuron that reads it. Both are in the larger grid.
    chain = dataclasses.replace(low.chain, wide=(*low.chain.wide, "move"))
    two = inner.Layout("maze", chain, inner.sizes_of(written, "maze"), 2)
    edge = {block.name: np.zeros(two.shape(block), dtype=np.int64) for block in two.blocks}
    edge["option"][:24, -1] = 1
    cell = np.arange(6)
    edge["move"][cell, cell + 6] = 1
    edge["move"][cell + 6, 12 + cell] = -1
    edge["can_move"][0, :12] = 1
    roomy = inner.Layout("maze", chain, inner.sizes_of(build(size), "maze"))
    there = inner._grid_sites(roomy, size.rows, size.columns)
    grown = inner.widen(two, inner._grid_sites(two, 2, 6), edge, roomy, there)
    assert (grown["move"] > 0).sum() == (grown["move"] < 0).sum() == 4 * 6


def test_a_kind_with_a_reader_in_some_sites_gets_no_new_weights(written):
    """A neuron at the border of a grid can have no neuron that reads it. With shared weights
    it gets no new weights: its weights are those of its kind in each other cell."""
    low = shared_layout(written, "maze", small=None)
    sites = inner._grid_sites(low, SIZE.rows, SIZE.columns)
    ties, _, kinds = inner._ties(low, sites, "cpu")
    rule = maze_rule(low, SIZE.rows, SIZE.columns, first=(3, 5))
    before = {name: torch.as_tensor(table, dtype=torch.float32) for name, table in rule.items()}
    # Only the neurons of `enters` read the move neurons: none reads a move out of the grid.
    before["can_move"].zero_()
    move = next(block for block in low.blocks if block.name == "move")
    read = (inner._use(low, before, move).reshape(8, 12) > 0).sum(dim=1)
    assert read.tolist() == [0, 0, 0, 0, 0, 9, 8, 12]
    # 4 of the 8 kinds of option neurons and 3 of the 8 kinds of move neurons are in use.
    generator = torch.Generator().manual_seed(0)
    soft = {name: table.clone() for name, table in before.items()}
    assert inner._revive(low, soft, 1.0, generator, ties=ties, kinds=kinds) == (4 + 5) * 12
    kept = (slice(5 * 12, 8 * 12), slice(3 * 12, 7 * 12))
    assert torch.equal(soft["move"][kept], before["move"][kept])
    # With a choice for each neuron, the 7 move neurons at the border get new weights.
    soft = {name: table.clone() for name, table in before.items()}
    assert inner._revive(low, soft, 1.0, generator, ties=ties) == (4 + 5) * 12 + 7
    assert not torch.equal(soft["move"][kept], before["move"][kept])
    # The number of a class has a limit: positions that are too far apart are an error.
    far = dataclasses.replace(sites, spots=sites.spots * 2**30)
    with pytest.raises(ValueError, match="The positions of the sites are too far apart"):
        inner._ties(low, far, "cpu")


def test_the_number_of_trainings_is_for_the_method_shared_only(written, monkeypatch):
    """`tries` is an option of the chains with the method "shared": in the same call, a chain
    with gradient descent does not get it."""
    chain = next(chain for chain in inner.CHAINS["sat"] if chain.method == "descent")
    seen = {}

    class Stop(Exception):
        pass

    def learn(layout, given, targets, **options):
        seen.update(options)
        raise Stop

    monkeypatch.setattr(inner, "learn", learn)
    few = {"searches": 30, "random": 2000, "few": 2000, "device": "cpu"}
    with pytest.raises(Stop):
        inner.train(SIZE, written, ("sat",), {"sat": (chain,)}, tries=2, **few)
    assert "tries" not in seen and seen["steps"] == chain.steps


def test_neurons_that_do_one_work_in_parts_become_one(written, roles):
    """`_join_parts` adds up the input weights of neurons with the same direction of input
    weights and of output weights. With shared weights, a kind is one neuron."""
    layout = shared_layout(written, "maze", small=None)
    sites = inner._grid_sites(layout, SIZE.rows, SIZE.columns)
    _, apart, same = inner._ties(layout, sites, "cpu")
    rule = maze_rule(layout, SIZE.rows, SIZE.columns)
    whole = {name: torch.tensor(table, dtype=torch.float32) for name, table in rule.items()}
    move = next(block for block in layout.blocks if block.name == "move")
    cells = np.arange(12)

    def parts():
        """The move neurons of the kind 2 in two parts: the kind 5 has a half of the size
        of the output weights, and 1.2 times the input weights."""
        tables = {name: table.clone() for name, table in whole.items()}
        tables["move"][5 * 12 + cells] = 1.2 * tables["move"][2 * 12 + cells]
        tables["move"][2 * 12 + cells] *= 0.4
        for name in ("can_move", "enters"):
            tables[name][:, 5 * 12 + cells] = 0.5 * tables[name][:, 2 * 12 + cells]
        return tables

    given, targets = inner.examples(layout, roles["maze"])
    values = {name: torch.as_tensor(value, dtype=torch.float32) for name, value in given.items()}
    ones = torch.ones(len(values["here"]), 1)
    tables = parts()
    before = inner._sums(layout, tables, values, ones)
    assert inner._join_parts(layout, tables, move, apart, same) == 12
    # The kind with the largest output weights stays: 0.4 + 0.5 * 1.2 is 1.
    assert all(torch.allclose(tables[name], whole[name]) for name in whole)
    after = inner._sums(layout, tables, values, ones)
    assert all(torch.allclose(before[name], after[name], atol=1e-5) for name in before)
    # No two other kinds have one direction: nothing more changes.
    assert inner._join_parts(layout, tables, move, apart, same) == 0
    # Without sites, each neuron is a kind of its own.
    tables = parts()
    assert inner._join_parts(layout, tables, move) == 12
    assert all(torch.allclose(tables[name], whole[name]) for name in whole)
    # Parts with other output weights are not parts of one neuron.
    tables = parts()
    tables["can_move"][:, 5 * 12 + cells] = 0
    assert inner._join_parts(layout, tables, move, apart, same) == 0


def test_two_kinds_become_one_in_each_site_or_in_none(written):
    """With shared weights, `_join_near` and `_scale_out` make one choice for a kind: a cell
    at the border of the grid has fewer weights, and it must not get a choice of its own."""
    layout = shared_layout(written, "maze", small=None)
    sites = inner._grid_sites(layout, SIZE.rows, SIZE.columns)
    ties, apart, same = inner._ties(layout, sites, "cpu")
    rule = maze_rule(layout, SIZE.rows, SIZE.columns)
    whole = {name: torch.tensor(table, dtype=torch.float32) for name, table in rule.items()}
    option = layout.blocks[0]
    cells = np.arange(12)
    free = layout.columns(option)["free"][0]

    def shared_weights(tables):
        return all(bool((ties[n].first_of(t) == t).all()) for n, t in tables.items())

    # The kind 4 is the kind 1 with no weight for the free cell above. The 4 cells of the
    # first row have no cell above: there the two kinds have the same weights.
    tables = {name: table.clone() for name, table in whole.items()}
    tables["option"][4 * 12 + cells] = tables["option"][12 + cells]
    for cell in range(4, 12):
        tables["option"][4 * 12 + cell, free + cell - 4] = 0
    tables["move"][:, 4 * 12 + cells] = 0.5 * tables["move"][:, 12 + cells]
    assert shared_weights(tables)
    kept = {name: table.clone() for name, table in tables.items()}
    inner._join_near(layout, tables, option, apart=apart, same=same)
    assert all(bool((tables[name] == kept[name]).all()) for name in kept)
    # With no kinds, the two neurons of a cell of the first row become one: the classes of
    # the weights of the two kinds then have two values.
    inner._join_near(layout, tables, option, apart=apart)
    assert not tables["option"][4 * 12 + cells[:4]].any() and not shared_weights(tables)
    # Two kinds with the same weights in each cell become one in each cell.
    tables = {name: table.clone() for name, table in whole.items()}
    tables["option"][4 * 12 + cells] = tables["option"][12 + cells]
    tables["move"][:, 4 * 12 + cells] = 0.5 * tables["move"][:, 12 + cells]
    inner._join_near(layout, tables, option, apart=apart, same=same)
    assert not tables["option"][4 * 12 + cells].any() and shared_weights(tables)
    assert bool((tables["move"][:, 12 + cells] == 1.5 * whole["move"][:, 12 + cells]).all())

    # The unit of a kind: one for each of its neurons. The neuron of the second site has
    # fewer weights, and alone it would have another unit, or lose its weights.
    chain = chain_of("sat", "conflict")
    layout = inner.Layout("sat", chain, {"tight": 3, "empty": 4, "sound": 1})
    table = torch.tensor(
        [
            [0.5, 0.25, 0.0, 0.0],  # Quarters of the smallest output: the unit is 0.25.
            [0.5, 0.0, 0.0, 0.0],  # Alone: halves.
            [0.6, 0.0, 0.0, -0.6],
            [0.0, 0.02, 0.0, 0.01],  # Alone: no weight above `SMALL`.
        ]
    )
    outputs = torch.tensor([[1.0, 1.0, 0.6, 0.0], [0.0, 0.0, 0.0, 0.0]])
    tables = {"empty": table.clone(), "sound": torch.ones(1, 5)}
    kinds = {"empty": torch.tensor([0, 0, 1, 1])}
    inner._scale_out(layout, tables, layout.blocks[0], {"empty": outputs}, kinds)
    assert torch.allclose(tables["empty"][:2], table[:2] * 4)
    assert torch.allclose(tables["empty"][2:], table[2:] / 0.6)
    assert torch.allclose(tables["sound"], torch.tensor([[0.25, 0.25, 0.6, 0.6, 1.0]]))
    tables = {"empty": table.clone(), "sound": torch.ones(1, 5)}
    inner._scale_out(layout, tables, layout.blocks[0], {"empty": outputs})
    assert torch.allclose(tables["empty"][1], table[1] * 2) and not tables["empty"][3].any()


def test_a_chain_trains_with_the_sizes_of_a_smaller_model(written, monkeypatch):
    """A chain with `small` trains with these sizes and with examples of its own. `widen`
    then gives the model the weights, and the examples of the model check them."""
    (chain,) = inner.SHARED_CHAINS["maze"]
    assert chain.small == inner.SMALL_SIZES == SIZE and chain.rest == 0.1
    size = shared.Sizes(2, 5, 6, 5, 8)
    model = build(size)
    few = {"searches": 30, "random": 2000, "few": 0, "spare": 2, "device": "cpu"}
    calls = []

    def learn(layout, given, targets, seed, **options):
        calls.append((layout.width["here"], len(given["here"]), options["narrow"]))
        assert options["rest"] == 0.1 and options["sites"].spots.shape == (12, 2)
        tables = maze_rule(layout, SIZE.rows, SIZE.columns, first=(2, 1))
        if len(calls) == 1:
            # Whole numbers with a wrong example of the small maze do not go to the model.
            return tables, {"joined": 0, "rounds": [5], "loss": 0.1, "in_use": {}}
        if len(calls) == 2:
            facts = {"joined": 0, "rounds": [], "stopped": "the search", "mistakes": 9}
            return None, facts | {"loss": 0.5, "in_use": {}}
        return tables, {"joined": 0, "rounds": [0], "loss": 0.0, "in_use": {}}

    monkeypatch.setattr(inner, "learn", learn)
    # A chain with `small` has no examples of two states.
    both = {"maze": (dataclasses.replace(chain, late=("enters",)),)}
    with pytest.raises(ValueError, match="The chain moves of maze has `small` and `late`"):
        inner.train(size, model, ("maze",), both, tries=5, **few)
    # Nor has it blocks that read the same groups in the training.
    both = {"maze": (dataclasses.replace(chain, loose=("move",)),)}
    with pytest.raises(ValueError, match="The chain moves of maze has `small` and `loose`"):
        inner.train(size, model, ("maze",), both, tries=5, **few)
    assert calls == []
    learned, (fact,) = inner.train(size, model, ("maze",), inner.SHARED_CHAINS, tries=5, **few)
    # The training has the 12 cells of the small maze, and the tables of the training.
    assert len(calls) == 3 and len(set(calls)) == 1 and calls[0][0] == 12 and not calls[0][2]
    assert fact["small"] == dataclasses.asdict(SIZE) and fact["small_examples"] == calls[0][1]
    assert fact["examples"] != fact["small_examples"] and fact["sites"] == 12
    assert fact["tried"] == [
        {"seed": 0, "fits": False, "wrong": 5},
        {"seed": 1000, "fits": False, "stopped": "the search"},
        {"seed": 2000, "fits": True, "wrong": 0},
    ]
    assert fact["exact"] and fact["widened"] == 0 and "failed" not in fact
    assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert set(learned) == {("maze", name) for name in ("option", "move", "can_move", "enters")}
    places = {"option": 4 * 30, "move": 4 * 30}
    assert fact["places"] == places and learned["maze", "move"].shape == (120, 120)
    assert all(0 < fact["in_use"][name] <= places[name] for name in places)
    assert json.loads(json.dumps(fact)) == fact
    assert "trained with the sizes of a smaller model" in inner._line(fact)
    # The tables are right in new examples of a maze of 5 by 6: other states of the program.
    narrow = inner.Layout("maze", chain, inner.sizes_of(model, "maze"))
    states = inner.states_of("maze", size, 20, 1000, 0, seed=9)
    tables = narrow.join({name: learned["maze", name] for _, name in learned})
    assert inner.wrong(narrow, tables, *inner.examples(narrow, states), "cpu") == 0

    # Whole numbers that are right in the small maze and wrong in the maze of the model.
    real = inner.widen

    def other(*given):
        tables = real(*given)
        tables["can_move"][:] = 0
        return tables

    monkeypatch.setattr(inner, "widen", other)
    calls.clear()
    calls += [None, None]
    learned, (fact,) = inner.train(size, model, ("maze",), inner.SHARED_CHAINS, tries=2, **few)
    assert learned == {} and not fact["exact"] and fact["widened"] > 0
    assert [one["wrong"] for one in fact["tried"]] == [fact["widened"]] * 2
    assert fact["failed"].startswith("None of 2 trainings gave whole numbers that are right")
    # More kinds in use than the model has places in a cell: the weights do not fit.
    monkeypatch.setattr(inner, "widen", lambda *given: None)
    learned, (fact,) = inner.train(size, model, ("maze",), inner.SHARED_CHAINS, tries=2, **few)
    assert learned == {} and fact["failed"].endswith("2 gave whole numbers that are right.")
    assert "and that fit the places" in fact["failed"]
    assert fact["tried"][-1] == {"seed": 1000, "fits": False, "wrong": 0}
    # The examples that check the weights are those of the search for the sites of the
    # model: here one more than the examples of the chain, with wrong targets.
    real_sites = inner.sites_of

    def one_more(task, size_, *more):
        sites, given, targets, found = real_sites(task, size_, *more)
        if size_ != SIZE:
            given = {name: np.concatenate([value, value[:1]]) for name, value in given.items()}
            targets = {name: np.concatenate([t, 1 - t[:1]]) for name, t in targets.items()}
        return sites, given, targets, found

    monkeypatch.setattr(inner, "sites_of", one_more)
    monkeypatch.setattr(inner, "widen", real)
    learned, (fact,) = inner.train(size, model, ("maze",), inner.SHARED_CHAINS, tries=1, **few)
    assert learned == {} and fact["widened"] == 1 and fact["tried"] == [
        {"seed": 0, "fits": True, "wrong": 1}
    ]
    monkeypatch.setattr(inner, "sites_of", real_sites)
    # No sites for the sizes of the model: no training, and the facts say why.

    def no_places(task, size_, *more):
        found = real_sites(task, size_, *more)
        return found if size_ == SIZE else (None, *found[1:3], {"sites": 0, "failed": "No grid."})

    monkeypatch.setattr(inner, "sites_of", no_places)
    monkeypatch.setattr(inner, "learn", None)
    learned, (fact,) = inner.train(size, model, ("maze",), inner.SHARED_CHAINS, tries=2, **few)
    assert learned == {} and fact["failed"] == "No grid." and "tried" not in fact
    monkeypatch.setattr(inner, "sites_of", real_sites)
    # With the sizes of the small model itself, the chain trains with them as before.
    monkeypatch.setattr(inner, "learn", lambda *given, **options: calls.append(options) or (
        None, {"rounds": [], "stopped": "the search", "mistakes": 1, "in_use": {}}))
    learned, (fact,) = inner.train(SIZE, written, ("maze",), inner.SHARED_CHAINS, tries=1, **few)
    assert calls[-1]["narrow"] and "small" not in fact and "widened" not in fact
    # The numbers of a chain go to `learn`: here the share of the steps of `fade`.
    assert calls[-1]["rest"] == 0.1 and calls[-1]["fade"] == 0.0
    fading = {"maze": (dataclasses.replace(chain, fade=0.9, rest=None),)}
    inner.train(SIZE, written, ("maze",), fading, tries=1, **few)
    assert calls[-1]["rest"] == 0.0 and calls[-1]["fade"] == 0.9


def test_a_block_counts_the_given_neurons_of_a_site_alike(guess, written):
    """A block of `alike` has one weight for the given neurons of a site: a counter of
    Sudoku then counts the candidates of its cell, and does not see their digits."""
    sites = inner._found_sites(guess.layout, guess.given, guess.targets, guess.ask)[0]
    layout = shared_layout(written, "sudoku", loose=())
    assert layout.chain.alike == ("counters",) and layout.chain.tight == ()
    ties = inner._ties(layout, sites, "cpu")[0]
    # A kind of counter: one weight for the 4 candidates of its cell, and a threshold.
    none = ties["counters"].classes
    assert none == 2 * 2 * (1 + 1)
    counters = ties["counters"].ids.reshape(ties["counters"].shape).numpy()
    assert len(set(counters[0, :4])) == 1 and counters[0, 0] not in (none, counters[0, -1])
    assert (counters[0, 4:64] == none).all() and counters[0, 0] == counters[5, 20]
    assert counters[0, 0] != counters[16, 0] and counters[0, 0] != counters[32, 0]
    # Each other block sees the digits: a `branch` neuron has a weight for each candidate,
    # and one for each of the 2 kinds of each pick neuron of the training.
    assert ties["kinds"].classes == 2 * 2 * 4 and ties["branch"].classes == 3 * (4 + 2 + 2 + 1)
    assert ties["pick_pair"].classes == 31 * 2 * 2 and ties["pick_open"].classes == 31 * 2 * 4
    # In the training of the chain, the two pick blocks are one block that reads both
    # kinds (`loose`): 4 kinds of pick neurons, each with a weight for each of 4 kinds.
    loose = inner._ties(shared_layout(written, "sudoku"), sites, "cpu")[0]
    assert loose["pick_pair+pick_open"].classes == 31 * 4 * 4
    assert loose["counters"].classes == none and loose["branch"].classes == 3 * (4 + 2 + 2 + 1)
    # The hand-written counters count: their weights go through `widen` as they are.
    narrow = inner.Layout("sudoku", layout.chain, inner.sizes_of(written, "sudoku"))
    hand = by_hand(written, "sudoku", layout.chain)
    same = inner.widen(narrow, sites, hand, narrow, sites)
    assert (same["counters"] == hand["counters"]).all()
    assert inner.wrong(narrow, same, guess.given, guess.targets, "cpu") == 0
    # A counter with another weight for one digit, in each cell: the weights of this chain
    # are not shared then. They are for a chain in which a counter sees the digits.
    bad = hand | {"counters": hand["counters"].copy()}
    bad["counters"][np.arange(16), 4 * np.arange(16) + 1] += 1
    with pytest.raises(ValueError, match="A class of the weights of counters has two values."):
        inner.widen(narrow, sites, bad, narrow, sites)
    plain = shared_layout(written, "sudoku", alike=(), loose=()).narrow()
    assert (inner.widen(plain, sites, bad, plain, sites)["counters"] == bad["counters"]).all()


def test_a_block_that_reads_later_trains_with_examples_of_two_states(
    guess, written, roles, monkeypatch
):
    """The block `branch` reads the candidates some rounds after the counters. An example of
    two states has newer candidates for it, and the rule of the program for both states as
    its target: weights that are right in each state only are wrong there."""
    # The chain with the blocks of the model: in its training, the two pick blocks are one
    # block (`loose`).
    chain = dataclasses.replace(inner.SHARED_CHAINS["sudoku"][0], loose=())
    layout = inner.Layout("sudoku", chain, inner.sizes_of(written, "sudoku"))
    assert chain.late == ("branch",) and inner.SHARED_CHAINS["maze"][0].late == ()
    mine = roles["sudoku"]
    given, targets = inner.two_states("sudoku", layout, mine, SIZE, seed=0)
    assert set(given) == {"cand", inner.later("cand")} and set(targets) == {"branch"}
    first, second = given["cand"], given[inner.later("cand")]
    assert (first == mine["cand"]).all() and second.shape == first.shape
    # The second state has a share of the candidates of another example: from none to all.
    equal = (first == second).all(axis=1)
    assert 0 < equal.sum() < len(equal) / 2
    # The target: the smallest candidate, in the second state, of the cell that the first
    # state picks.
    picked = (mine["pick_pair"] > 0) | (mine["pick_open"] > 0)
    alive = second.reshape(len(second), 16, 4) > 0
    want = np.zeros_like(alive)
    for state, cell in zip(*np.nonzero(picked), strict=True):
        if alive[state, cell].any():
            want[state, cell, alive[state, cell].argmax()] = True
    assert (targets["branch"].reshape(want.shape) == want).all()
    assert (targets["branch"][equal] == guess.targets["branch"][equal]).all()
    assert (targets["branch"] != guess.targets["branch"]).any()
    # The hand-written weights are right in each example of two states.
    hand = by_hand(written, "sudoku", layout.chain)
    assert inner.wrong(layout, hand, given, targets, "cpu") == 0
    # A rule that is right in each state only: the largest digit is not the guess of a cell
    # with 2 candidates or more. Between two states, the picked cell can have this digit only.
    short = hand | {"branch": hand["branch"].copy()}
    short["branch"][3::4] = 0
    assert inner.wrong(layout, short, guess.given, guess.targets, "cpu") == 0
    assert inner.wrong(layout, short, given, targets, "cpu") > 0
    # A chain with no block of `late` reads the first state in each block.
    plain = inner.Layout("sudoku", dataclasses.replace(chain, late=()), layout.slots)
    assert inner.wrong(plain, hand, given, targets, "cpu") > 0
    # The largest digit of a cell is the guess of no state: its neuron has no site from the
    # examples of one state. Between two states it needs its candidate, and no other one:
    # it gets the site of this candidate, and a kind of its own.
    sites = inner._found_sites(guess.layout, guess.given, guess.targets, guess.ask)[0]
    old = sites.site["branch"].reshape(16, 4).copy()
    assert (old[:, 3] == -1).all() and (old[:, :3] >= 0).all()
    more = inner.late_sites("sudoku", layout, sites, mine, given, targets, SIZE)
    assert (more.site["branch"] == more.site["cand"]).all()
    assert (more.kind["branch"].reshape(16, 4) == np.arange(4)).all()
    assert (more.site["cand"] == sites.site["cand"]).all() and more.spots is sites.spots
    assert (sites.site["branch"].reshape(16, 4) == old).all()
    # A new kind has one number in each site, also if the sites have other kinds. Here the
    # first cell has the kinds 0, 1 and 3, and each other cell has the kinds 0, 1 and 2.
    kinds = sites.kind | {"branch": sites.kind["branch"].copy()}
    kinds["branch"][2] = 3
    odd = dataclasses.replace(sites, kind=kinds)
    odd = inner.late_sites("sudoku", layout, odd, mine, given, targets, SIZE)
    assert (odd.kind["branch"].reshape(16, 4)[:, 3] == 4).all()
    # A group with a target and with no sites stays as it is.
    bare = {"site": {"cand": sites.site["cand"]}, "kind": {"cand": sites.kind["cand"]}}
    bare = dataclasses.replace(sites, **bare)
    bare = inner.late_sites("sudoku", layout, bare, mine, given, targets, SIZE)
    assert set(bare.site) == set(bare.kind) == {"cand"}
    # A neuron that needs a candidate with no site: no sites.
    lost = dataclasses.replace(sites, site=sites.site | {"cand": np.full(64, -1)})
    assert inner.late_sites("sudoku", layout, lost, mine, given, targets, SIZE) is None
    # The new kind of a neuron comes from the candidate that it needs. Here the first cell
    # has no neuron for the first digit, and each other cell has none for the last one:
    # the same number of new neurons, for two works. They do not get one kind.
    places = {name: value.copy() for name, value in more.site.items()}
    kinds = {name: value.copy() for name, value in more.kind.items()}
    for cell in range(16):
        gone = 4 * cell + (0 if cell == 0 else 3)
        places["branch"][gone] = kinds["branch"][gone] = -1
    uneven = dataclasses.replace(sites, site=places, kind=kinds)
    assert inner.late_sites("sudoku", layout, uneven, mine, given, targets, SIZE) is None
    # The bound of the sums of a block of `late` is the one of the outputs that it reads.
    only = {name: torch.zeros(table.shape) for name, table in hand.items()}
    only["branch"] = torch.as_tensor(hand["branch"])
    quiet = {"cand": torch.zeros(1, 64), inner.later("cand"): torch.ones(1, 64)}
    assert inner._bound(layout, only, quiet) > inner._bound(plain, only, quiet)
    # Only a block with a target and with a rule for two states can be in `late`: a name
    # that is no block of the chain would give examples of one state.
    for task, name in (("sudoku", "kinds"), ("sat", "sound"), ("sudoku", "brnach")):
        one = chain if task == "sudoku" else chain_of("sat", "conflict")
        one = dataclasses.replace(one, late=(name,))
        other = inner.Layout(task, one, inner.sizes_of(written, task))
        with pytest.raises(ValueError, match=f"The block {name} of {task} has no rule for two"):
            inner.two_states(task, other, roles[task], SIZE, seed=0)
    # The rule of `branch` takes the pick neurons from the first state: it is no rule for a
    # chain in which they are given neurons. The states come in parts of 1 state or more.
    fewer = tuple(name for name in chain.inner if name != "pick_open")
    other = dataclasses.replace(chain, inner=fewer)
    other = inner.Layout("sudoku", other, inner.sizes_of(written, "sudoku"))
    assert "pick_open" in other.given
    with pytest.raises(ValueError, match="for a chain with the given groups cand only."):
        inner.two_states("sudoku", other, mine, SIZE, seed=0)
    with pytest.raises(ValueError, match="come in parts of 1 state or more."):
        inner.two_states("sudoku", layout, mine, SIZE, seed=0, part=0)

    # `train` gives the training the examples of two states after the examples of one state
    # and the states of the search for sites, and it counts the test examples of two states.
    seen = {}

    def learn(low, given, targets, seed, **options):
        seen.update(given=given, targets=targets, sites=options["sites"])
        return seen["tables"], {"joined": 0, "rounds": [0], "loss": 0.0, "in_use": {"pair": 16}}

    monkeypatch.setattr(inner, "learn", learn)
    few = {"searches": 30, "random": 6000, "few": 2000, "spare": 2, "device": "cpu"}
    seen["tables"] = hand
    learned, (fact,) = inner.train(SIZE, written, ("sudoku",), FIRST, **few)
    count, made = fact["examples"], fact["made"]
    assert fact["two_states"] == count and set(seen["given"]) == {"cand", inner.later("cand")}
    assert (seen["sites"].kind["branch"].reshape(16, 4) == np.arange(4)).all()
    early, late = seen["given"]["cand"], seen["given"][inner.later("cand")]
    assert len(early) == len(late) == len(seen["targets"]["branch"]) == 2 * count + made
    assert (early[: count + made] == late[: count + made]).all()
    assert (early[count + made :] == early[:count]).all() and (early != late).any()
    # The targets of the examples of two states are those of the rule for two states. The
    # hand-written weights are right in each example of the training. The rule that is
    # right in each state only is wrong in examples of two states, and in no other one.
    both = (seen["given"], seen["targets"])
    head = [{name: value[: count + made] for name, value in part.items()} for part in both]
    tail = [{name: value[count + made :] for name, value in part.items()} for part in both]
    assert inner.wrong(layout, hand, *both, "cpu") == 0
    assert inner.wrong(layout, short, *head, "cpu") == 0
    assert inner.wrong(layout, short, *tail, "cpu") > 0
    assert fact["exact"] and fact["test_two_states"] == fact["test_examples"]
    assert fact["test_two_states_wrong"] == fact["test_wrong_examples"] == 0
    text = f"0 of {fact['test_examples']} test examples of two states wrong, inner neurons"
    assert text in inner._line(fact) and json.loads(json.dumps(fact)) == fact
    assert set(learned) == {("sudoku", name) for name in (*chain.inner, *chain.taught)}
    # The rule that is right in each state only: the test examples of two states show it.
    seen["tables"] = short
    _, (fact,) = inner.train(SIZE, written, ("sudoku",), FIRST, **few)
    assert fact["test_wrong_examples"] == 0 and fact["test_two_states_wrong"] > 0
    # The chain has its own number of trainings: most of them fail.
    calls = []

    def never(low, given, targets, seed, **options):
        calls.append(seed)
        seen.update(layout=low, options=options)
        facts = {"joined": 0, "rounds": [], "stopped": "the search", "mistakes": 9}
        return None, facts | {"loss": 0.5, "in_use": {}}

    monkeypatch.setattr(inner, "learn", never)
    _, (fact,) = inner.train(SIZE, written, ("sudoku",), FIRST, seed=3, **few)
    assert chain.tries == 24 and inner.SHARED["tries"] == 8
    assert calls == [3 + 1000 * number for number in range(24)] and len(fact["tried"]) == 24
    assert inner.SHARED_CHAINS["maze"][0].tries is None
    # The chain has options of its own for a training: they come after those of the
    # method, and before those of the call. In the training, its two pick blocks are one.
    own = {"late": 0.05, "ramp": 0.25, "init": 0.3, "eps": 1e-3}
    assert dict(chain.options) == own and inner.SHARED_CHAINS["maze"][0].options == ()
    assert (inner.SHARED["late"], inner.SHARED["init"]) == (0.3, 1.0)
    assert {name: seen["options"][name] for name in own} == own
    assert (seen["options"]["cost"], seen["options"]["fade"]) == (chain.cost, 0.85) == (1e-4, 0.85)
    assert [block.name for block in seen["layout"].blocks][2:] == ["pick_pair+pick_open", "branch"]
    one = {"tries": 1, "late": 0.2}
    inner.train(SIZE, written, ("sudoku",), FIRST, **few | one)
    assert (seen["options"]["late"], seen["options"]["ramp"]) == (0.2, 0.25)
    # A training with no groups of the model for its neurons has the numbers of the
    # neurons in use of the pools of the training: the line has the places of these pools.
    loose = {"pick_pair+pick_open": 32, "pair+open": 32, "two_up+three_up": 32}
    none = (None, {"rounds": [0], "in_use": loose})
    monkeypatch.setattr(inner, "learn", lambda *more, **named: none)
    _, (fact,) = inner.train(SIZE, written, ("sudoku",), FIRST, **few | one)
    assert fact["places"] == loose and not fact["exact"]
    assert "1 gave whole numbers that are right" in inner._line(fact)
    # Examples of two states that give a neuron no site: no training.
    monkeypatch.setattr(inner, "late_sites", lambda *more: None)
    monkeypatch.setattr(inner, "learn", None)
    learned, (fact,) = inner.train(SIZE, written, ("sudoku",), FIRST, **few)
    text = "A neuron with a target in examples of two states only has no site."
    assert learned == {} and fact["failed"] == text and "tried" not in fact


def test_the_spare_neurons_leave_in_the_training(written, monkeypatch):
    """With `fade`, each pool keeps as many kinds of neurons as the model has places in a
    site. Each weight of a neuron that left is 0 from then on, so the result fits. The
    neurons wait until the training is right: at the end of their time, each kind that is
    still spare leaves."""
    layout = shared_layout(written, "maze", small=None)
    given, targets = inner.examples(layout, inner.states_of("maze", SIZE, 30, 2000, 0, seed=3))
    sites = inner._grid_sites(layout, SIZE.rows, SIZE.columns)
    ties = inner._ties(layout, sites, "cpu")[0]
    seen, early, settle, units = [], [], inner._settle, inner._units

    def copy(tables):
        return {name: table.detach().clone() for name, table in tables.items()}

    def watch(layout, tables, apart=None):
        seen.append(copy(tables))
        return settle(layout, tables, apart)

    def first(layout, tables, *more, **named):
        early.append(copy(tables))
        return units(layout, tables, *more, **named)

    monkeypatch.setattr(inner, "_settle", watch)
    monkeypatch.setattr(inner, "_units", first)
    options = {name: value for name, value in inner.SHARED.items() if name != "tries"}
    options |= {"steps": 100, "calm": 10, "harden": 10, "batch": 256, "check": 20}
    options |= {"device": "cpu", "sites": sites, "give_up": 0.0, "fade": 0.9}
    reports = []
    tables, facts = inner.learn(layout, given, targets, report=reports.append, **options)
    cells = SIZE.rows * SIZE.columns

    def kinds_in_use(tables, name, columns):
        """Return the kinds of a group with an input weight or an output weight."""
        used = tables[name].abs().sum(dim=1).reshape(-1, cells).sum(dim=1) > 0
        for reader, begin in columns:
            part = tables[reader][:, begin : begin + len(tables[name])]
            used |= part.abs().sum(dim=0).reshape(-1, cells).sum(dim=1) > 0
        return int(used.sum())

    # The training has 8 kinds of option neurons and of move neurons, the model has 4.
    assert layout.width["option"] == 8 * cells and layout.narrow().width["option"] == 4 * cells
    soft, whole = early[0], seen[0]
    assert kinds_in_use(soft, "option", [("move", 0)]) == 4
    assert kinds_in_use(soft, "move", [("can_move", 0), ("enters", 0)]) == 4
    # The stages can take more neurons away: none comes back.
    assert kinds_in_use(whole, "option", [("move", 0)]) <= 4
    assert kinds_in_use(whole, "move", [("can_move", 0), ("enters", 0)]) <= 4
    for some in (soft, whole):
        assert all(torch.equal(some[name], tie.first_of(some[name])) for name, tie in ties.items())
    assert tables is not None and all(count <= 4 * cells for count in facts["in_use"].values())
    assert {fact["part"] for fact in reports} >= {"grow", "round", "leave"}
    # The training is not right in 100 steps. The neurons can leave from the step 60 on,
    # when the cost has its whole size, and they must have left at the step 90: there 4
    # kinds of option neurons and 4 kinds of move neurons leave, and no kind before it.
    forced = {"at_once": 0, "slowly": 0, "back": 0, "forced": 8, "first": 90, "last": 90}
    assert facts["left"] == forced
    out = [fact for fact in reports if fact["part"] == "leave"]
    assert collections.Counter(fact["block"] for fact in out) == {"option": 4, "move": 4}
    assert {fact["step"] for fact in out} == {90} and not any(fact["at_once"] for fact in out)
    # A fact has the error of some examples with no neuron of the kind, and the first line
    # of the kind.
    assert all(fact["error"] > 0.01 and fact["line"] % cells == 0 for fact in out)
    # With `fade` 1, the end of the time is the last step: the kinds leave there.
    last = inner.learn(layout, given, targets, **options | {"fade": 1.0})[1]["left"]
    assert last == forced | {"first": 99, "last": 99}
    # Without it, each kind has weights at the end of the steps with fractions.
    early.clear()
    inner.learn(layout, given, targets, **options | {"fade": 0.0})
    assert kinds_in_use(early[0], "option", [("move", 0)]) == 8
    # A training that is wrong in too many examples when the neurons have left stops there.
    count = len(given["here"])
    real = inner._mistakes

    def mistakes(layout, tables, *more):
        """No example is wrong before the neurons leave, and each one after it."""
        far = real(layout, tables, *more)
        gone = any(fact["part"] == "leave" for fact in reports)
        return torch.ones_like(far) if gone else torch.zeros_like(far)

    monkeypatch.setattr(inner, "_mistakes", mistakes)
    reports.clear()
    stopped, facts = inner.learn(
        layout, given, targets, report=reports.append, **options | {"give_up": 0.5, "check": 5}
    )
    assert stopped is None and facts["stopped"] == "the fade" and facts["mistakes"] == count
    assert facts["left"] == forced
    # The check is at the end of the part, and not at the step in which the neurons have
    # left (90): the training still looks for its mistakes at the step 95.
    assert max(fact["step"] for fact in reports) == 95
    # Idle neurons get no new weights from the step on at which the neurons can leave: the
    # weights of a neuron that leaves stay. Here each 10 steps before the step 60.
    fresh = []
    monkeypatch.setattr(inner, "_revive", lambda *given, **named: fresh.append(None))
    short = options | {"again": 10, "calm": 0, "harden": 0}
    inner.learn(layout, given, targets, **short)
    assert len(fresh) == 5
    # The numbers of steps of the leaving are 1 or more, and the cost grows in some steps.
    for change in ({"pace": 0}, {"patience": 0}):
        with pytest.raises(ValueError, match="`pace` and `patience` are numbers of steps"):
            inner.learn(layout, given, targets, **options | change)
    with pytest.raises(ValueError, match="The cost grows in a share of the steps above 0"):
        inner.learn(layout, given, targets, **options | {"ramp": 0.0})
    # The neurons need one step or more to leave.
    with pytest.raises(ValueError, match="too few steps for the spare neurons to leave"):
        inner.learn(layout, given, targets, **options | {"steps": 3, "fade": 0.61})
    # The neurons leave after the cost has its whole size: here after 60% of the steps.
    for share in (0.5, 0.6, 1.1):
        with pytest.raises(ValueError, match="must leave after the cost has its whole size"):
            inner.learn(layout, given, targets, **options | {"fade": share})
    # With no sites, a pool keeps as many neurons as the model has places.
    chain = chain_of("sat", "values")
    plain = inner.Layout("sat", chain, inner.sizes_of(written, "sat"), 3)
    states = inner.examples(plain, inner.states_of("sat", SIZE, 30, 2000, 300, seed=3))
    monkeypatch.undo()
    few = {"steps": 100, "calm": 10, "harden": 10, "batch": 256, "device": "cpu", "cycles": 0}
    tables, facts = inner.learn(plain, *states, fade=0.9, **few)
    assert tables is not None and facts["in_use"]["free"] <= plain.places(("free",))


# The blocks of the chain `guess` that read the same groups in a training.
LOOSE = ("pick_pair", "pick_open")


def loosened(layout, hand, places):
    """Return hand-written tables in the form of the training of a chain with `loose`.
    `places` has the group of the training and the number of the kind in it for inner groups
    of the model: each other group has the first kind of its own group. A kind with no
    group of the model has no weight."""
    narrow, cells = layout.narrow(), 16
    home = {
        part.name: block
        for block in layout.blocks
        for part in layout.parts.get(block.name, [block])
    }
    tables = {block.name: np.zeros(layout.shape(block)) for block in layout.blocks}

    def index(spans, names):
        found = []
        for name in names:
            group, kind = places.get(name, (name, 0))
            first = spans[group][0] + kind * cells
            found += range(first, first + narrow.width[name])
        return np.array(found)

    for block in narrow.blocks:
        old = home[block.name]
        lines = index(layout.rows(old), block.targets)
        columns = index(layout.columns(old), block.sources)
        if block.bias:
            columns = np.append(columns, layout.shape(old)[1] - 1)
        tables[old.name][np.ix_(lines, columns)] = hand[block.name]
    return tables


def test_blocks_can_read_the_same_groups_in_a_training(written):
    """The blocks of `loose` of a chain read each group that one of them reads in the model.
    They then learn as one block, and the groups that they read are one pool: a neuron of
    the training has no group of the model yet."""
    strict = shared_layout(written, "sudoku", loose=())
    layout = shared_layout(written, "sudoku")
    assert layout.chain.loose == LOOSE and inner.SHARED_CHAINS["maze"][0].loose == ()
    names = ["counters", "kinds", "pick_pair", "pick_open", "branch"]
    assert [block.name for block in strict.blocks] == names
    assert strict.pools["kinds"] == [("pair",), ("open",)]
    assert block_of("sudoku", "pick_pair").sources == ("pair",)
    assert block_of("sudoku", "pick_open").sources == ("open", "pair")
    picks = layout.blocks[2]
    assert [block.name for block in layout.blocks] == [*names[:2], "pick_pair+pick_open", "branch"]
    assert picks.targets == ("pick_pair", "pick_open") and picks.sources == ("pair", "open")
    assert [part.name for part in layout.parts[picks.name]] == list(LOOSE)
    assert layout.pools["kinds"] == [("pair", "open")]
    assert layout.pools[picks.name] == [("pick_pair", "pick_open")]
    assert layout.pools["counters"] == strict.pools["counters"] == [("two_up", "three_up")]
    assert layout.width == strict.width and layout.shape(picks) == (64, 64)
    # A block that learns as a part of another one keeps the settings of its name.
    assert layout.chain.wide == LOOSE and layout.among(picks, layout.chain.wide)
    assert not layout.among(picks, layout.chain.alike)
    assert layout.among(layout.blocks[0], layout.chain.alike)
    assert not layout.among(layout.blocks[0], layout.chain.wide)
    # The layout of the model has the blocks of the model, with or without spare neurons.
    for model in (layout.narrow(), layout.model()):
        assert [block.name for block in model.blocks] == names and model.pools == strict.pools
        assert model.width == strict.narrow().width and model.chain.loose == ()
    assert layout.model(2).width == strict.width and layout.model(2).pools == strict.pools
    # The obstacles of a chain are those of its blocks of the model.
    loose = inner.SHARED_CHAINS["sudoku"][0]
    chain = dataclasses.replace(loose, loose=())
    assert inner.obstacles(written, "sudoku", loose) == inner.obstacles(written, "sudoku", chain)
    # A block of `loose` is an inner block of the chain.
    for names in (("branch",), ("pick_pair", "hidden")):
        with pytest.raises(ValueError, match="`loose` of the chain guess must be inner blocks"):
            shared_layout(written, "sudoku", loose=names)


def test_the_kinds_of_a_training_get_their_groups_of_the_model(guess, written):
    """After the training of a chain with `loose`, each kind of neuron in use gets a group
    of the model. A choice of groups fits if no weight is one that the model does not have:
    the neurons then go to the places of the model."""
    layout = shared_layout(written, "sudoku", loose=LOOSE)
    narrow, cells = layout.narrow(), 16
    hand = by_hand(written, "sudoku", shared_layout(written, "sudoku", loose=()).chain)
    # The hand-written neurons in other places of their pools of the training: the open
    # cells are the first kind of the pool of `pair` and `open` and the pairs are its last
    # kind, and the two picks are the last two kinds of their pool.
    places = {"two_up": ("three_up", 1), "three_up": ("two_up", 1), "pair": ("open", 1)}
    places |= {"open": ("pair", 0), "pick_pair": ("pick_open", 0), "pick_open": ("pick_open", 1)}
    wide = loosened(layout, hand, places)
    counters, kinds, picks = ("two_up", "three_up"), ("pair", "open"), ("pick_pair", "pick_open")
    live = {counters: [1, 3], kinds: [0, 3], picks: [2, 3]}
    choices = inner._roles(layout, wide, cells, live)
    assert [one[2] for one in choices] == [0, 136, 136, 256]
    groups, bad, _ = choices[0]
    # The pool of the counters is a pool of the model: its neurons need no group.
    assert groups == {kinds: {0: "open", 3: "pair"}, picks: {2: "pick_pair", 3: "pick_open"}}
    # The masks have the places of the weights that the model does not have: those of the
    # neurons of `pick_pair` from the open cells. Each of them is 0 here.
    assert {name: int(mask.sum()) for name, mask in bad.items()} == {
        "counters": 0, "kinds": 0, "pick_pair+pick_open": 16 * 16, "branch": 0
    }
    assert all(np.abs(wide[name][mask]).sum() == 0 for name, mask in bad.items())
    # With the two picks the other way round, the neuron of `pick_pair` reads the open
    # cells: the model has no such weight.
    groups, bad, _ = choices[1]
    assert groups == {kinds: {0: "open", 3: "pair"}, picks: {2: "pick_open", 3: "pick_pair"}}
    assert [name for name, mask in bad.items() if mask.any()] == ["pick_pair+pick_open"]
    line, column = np.nonzero(bad["pick_pair+pick_open"])
    assert set(line // cells) == {3} and set(column // cells) == {0}
    assert np.abs(wide["pick_pair+pick_open"][bad["pick_pair+pick_open"]]).sum() == 136
    tables, in_use = inner._tighten(layout, wide, cells)
    one = {"pair": 16, "open": 16, "pick_pair": 16, "pick_open": 16}
    assert in_use == one | {"two_up+three_up": 32}
    assert {name: table.shape for name, table in tables.items()} == {
        name: table.shape for name, table in hand.items()
    }
    assert all((tables[name] == hand[name]).all() for name in ("pick_pair", "pick_open", "branch"))
    assert inner.wrong(narrow, tables, guess.given, guess.targets, "cpu") == 0
    # A neuron of `pick_pair` that reads the open cells of another cell: each choice of
    # groups then has a weight that the model does not have, and the tables are None.
    spoiled = {name: table.copy() for name, table in wide.items()}
    block = layout.blocks[2]
    line = layout.rows(block)["pick_open"][0]
    spoiled[block.name][line, layout.columns(block)["pair"][0] + 1] = -1
    assert [one[2] for one in inner._roles(layout, spoiled, cells, live)] == [1, 136, 136, 256]
    loose = {"two_up+three_up": 32, "pair+open": 32, "pick_pair+pick_open": 32}
    assert inner._tighten(layout, spoiled, cells) == (None, loose)
    # A third kind of pick neuron in use: the model has 2 places for them in a cell.
    third = {name: table.copy() for name, table in wide.items()}
    rows, columns = layout.rows(block), layout.columns(layout.blocks[3])
    first, other = rows["pick_open"][0], rows["pick_pair"][0]
    third[block.name][other : other + cells] = third[block.name][first : first + cells]
    first, other = columns["pick_open"][0], columns["pick_pair"][0]
    third["branch"][:, other : other + cells] = third["branch"][:, first : first + cells]
    assert inner._roles(layout, third, cells, live | {picks: [0, 2, 3]}) is None
    assert inner._tighten(layout, third, cells) == (None, loose | {"pick_pair+pick_open": 48})
    # A pool with many kinds has too many choices of groups.
    sizes = inner.sizes_of(written, "sudoku") | {"pair": 64, "open": 64}
    large = inner.Layout("sudoku", layout.chain, sizes)
    with pytest.raises(ValueError, match="too many kinds for a choice of groups"):
        inner._roles(large, None, cells, live | {kinds: list(range(8))})


def test_the_kinds_of_a_training_leave_one_after_the_other(guess, written, monkeypatch):
    """The spare kinds of neurons leave when the training is right, one after the other.
    The kind that the others miss the least is the next one. A kind that the others do not
    miss leaves at once. The output of another kind falls while the training stays right,
    and the others learn its work: a kind whose work they do not learn comes back. In a
    chain with `loose`, each kind that stays then gets its group of the model, and the
    weights that the model does not have leave in the same way."""
    layout = shared_layout(written, "sudoku", loose=LOOSE)
    narrow, cells = layout.narrow(), 16
    sites = inner._found_sites(guess.layout, guess.given, guess.targets, guess.ask)[0]
    ties = inner._ties(layout, sites, "cpu")[0]
    hand = by_hand(written, "sudoku", shared_layout(written, "sudoku", loose=()).chain)
    places = {"two_up": ("three_up", 1), "three_up": ("two_up", 1), "pair": ("open", 1)}
    places |= {"open": ("pair", 0), "pick_pair": ("pick_open", 0), "pick_open": ("pick_open", 1)}
    first = {}

    def start(layout, init, device, generator):
        """The weights of the start of a training. `learn` multiplies them by the factor of
        `_Tie.fan`."""
        return {
            name: (torch.tensor(table, dtype=torch.float32) / ties[name].fan[:, None])
            .clone()
            .requires_grad_()
            for name, table in first.items()
        }

    monkeypatch.setattr(inner, "_start", start)
    options = {name: value for name, value in inner.SHARED.items() if name != "tries"}
    options |= {"steps": 100, "calm": 10, "harden": 10, "batch": 256, "check": 20}
    options |= {"device": "cpu", "sites": sites, "give_up": 0.0, "fade": 0.9}

    counts = []

    def learn(**more):
        seen = []
        tables, facts = inner.learn(
            layout, guess.given, guess.targets, report=seen.append, **options | more
        )
        # The wrong examples at each count of the steps before the whole numbers.
        counts[:] = [fact["mistakes"] for fact in seen if fact["part"] in ("grow", "calm")]
        return tables, facts, [fact for fact in seen if fact["part"] == "leave"]

    # A training that starts with the hand-written weights, with steps so small that the
    # weights stay near them. It is right from its start, so the neurons leave at the first
    # step at which they can: when the cost has its whole size. 2 of the 4 kinds of each of
    # the 3 pools have no weight: they leave at once. The choice of the groups with no
    # weight that the model does not have costs nothing: it is done at once too.
    first |= loosened(layout, hand, places)
    tables, facts, out = learn(rate=1e-5)
    at_once = {"at_once": 7, "slowly": 0, "back": 0, "forced": 0, "first": 60, "last": 60}
    assert facts["left"] == at_once and facts["rounds"] == [0]
    blocks = ["counters"] * 2 + ["kinds"] * 2 + ["pick_pair+pick_open"] * 3
    assert [fact["block"] for fact in out] == blocks
    assert all(fact["step"] == 60 and fact["at_once"] and fact["error"] < 1e-4 for fact in out)
    # The choice of the groups has no line of a neuron.
    assert [fact.get("line") for fact in out] == [0, 32, 16, 32, 0, 16, None]
    one = {"pair": 16, "open": 16, "pick_pair": 16, "pick_open": 16}
    assert facts["in_use"] == one | {"two_up+three_up": 32}
    assert {name: table.shape for name, table in tables.items()} == {
        name: table.shape for name, table in hand.items()
    }
    assert inner.wrong(narrow, tables, guess.given, guess.targets, "cpu") == 0
    # The cost starts at the share `late` of the steps and grows in the share `ramp`: the
    # neurons can leave when it has its whole size. `eps` is the one of the optimizer, in
    # the search and in each stage of the whole numbers.
    made, adam = [], torch.optim.Adam

    def optimizer(weights, **named):
        made.append(named)
        return adam(weights, **named)

    monkeypatch.setattr(torch.optim, "Adam", optimizer)
    assert learn(rate=1e-5, late=0.05, ramp=0.25, eps=1e-3)[1]["left"] == at_once | {
        "first": 30,
        "last": 30,
    }
    assert made[0] == {"lr": 1e-5, "eps": 1e-3} and len(made) > 1
    assert {named["eps"] for named in made} == {1e-3}
    made.clear()
    assert learn(rate=1e-5, late=0.2)[1]["left"] == at_once | {"first": 40, "last": 40}
    assert made[0] == {"lr": 1e-5, "eps": 1e-8} and {named["eps"] for named in made} == {1e-8}
    monkeypatch.setattr(torch.optim, "Adam", adam)
    # A chain with `loose` needs the sites, spare neurons that leave, and tables in the
    # form of the model.
    for change in ({"sites": None}, {"fade": 0.0}, {"narrow": False}):
        with pytest.raises(ValueError, match="A chain with `loose` needs shared weights"):
            learn(rate=1e-5, **change)
    # The neuron of `pick_open` two times, each with a half of its output weights: the pool
    # of the picks then has 3 kinds in use, and 2 places in a cell.
    block, reader = layout.blocks[2], layout.blocks[3]
    rows, columns = layout.rows(block), layout.columns(reader)
    here, there = rows["pick_open"][0] + cells, rows["pick_pair"][0]
    first[block.name][there : there + cells] = first[block.name][here : here + cells]
    here, there = columns["pick_open"][0] + cells, columns["pick_pair"][0]
    first["branch"][:, here : here + cells] /= 2
    first["branch"][:, there : there + cells] = first["branch"][:, here : here + cells]
    # With the small steps, the other one does not learn the work of the one that leaves:
    # its output falls until the training is wrong, and it comes back after `patience`
    # steps. At the end of the time, the kinds that are still spare leave.
    slow = {"steps": 1000, "check": 50, "pace": 100, "patience": 100}
    tables, facts, out = learn(rate=1e-5, **slow)
    left = facts["left"]
    assert (left["at_once"], left["slowly"], left["first"], left["last"]) == (5, 0, 600, 900)
    assert left["back"] >= 1 and left["forced"] >= 1 and facts["rounds"][-1] > 0
    assert [fact["at_once"] for fact in out[:6]] == [True] * 5 + [False]
    assert out[5]["block"] == "pick_pair+pick_open" and out[5]["line"] == 0
    assert out[5]["error"] > 0.01 > out[4]["error"]
    # With larger steps it learns the work: a kind leaves slowly, none comes back, and none
    # is still spare at the end of the time. At the last count before the whole numbers, the
    # training is right with its fractions, but for a few examples.
    tables, facts, out = learn(**slow | {"steps": 3000, "patience": 300})
    left = facts["left"]
    assert left["at_once"] + left["slowly"] == 7 and left["slowly"] >= 1
    assert (left["back"], left["forced"]) == (0, 0) and len(facts["rounds"]) == 1
    assert left["first"] == 1800 < left["last"] < 2700
    assert counts[-1] <= len(guess.targets["branch"]) // 100
    assert {name: table.shape for name, table in tables.items()} == {
        name: table.shape for name, table in hand.items()
    }
    # The test asks for no more of this training: its end is not the same in each run. The
    # sums of the fractions depend on the number of the threads and on the processor, and
    # 3,000 steps make a small difference large. Of 24 such trainings with other random
    # examples (`seed`), with 4 threads, 23 had 5 kinds that left at once and 2 that left
    # slowly, and 1 had 6 and 1. The whole numbers were right in 15 of the 24: a stage has
    # 10 steps here, and the last stage rounds with no step after it. With the examples of
    # this test, the whole numbers are right with 24 threads, and with 4 threads one weight
    # of each cell in `branch` is 0 in place of 1.


def test_a_result_with_a_wrong_example_is_a_failure(guess, monkeypatch):
    """`derive` checks its tables on the examples and on the states that it made. Tables with
    a wrong example are a failure: the tables are 0 then, and the facts say why."""
    real, counts = inner.wrong, []

    def wrong(*given, **more):
        counts.append(real(*given, **more))
        return 5 if len(counts) == 1 else counts[-1]

    monkeypatch.setattr(inner, "wrong", wrong)
    tables, facts = inner.derive(
        guess.layout, guess.given, guess.targets, guess.ask, device="cpu"
    )
    assert facts["failed"] == "The weights get 5 of the examples and the made states wrong."
    # The tables were right, and the tables of 0 miss each example with a target.
    assert counts[0] == 0 and facts["rounds"] == [counts[1]] and counts[1] > 2048
    assert all(not table.any() for table in tables.values())
    assert set(facts["in_use"].values()) == {0}


def test_a_method_that_fails_solves_no_chain(written, monkeypatch):
    """With no target in an example, weights of 0 are right in each example. `derive` says
    that it found no group: the chain is not solved, and it gives no weights."""
    real = inner.examples

    def examples(layout, roles):
        given, targets = real(layout, roles)
        return given, {name: np.zeros_like(value) for name, value in targets.items()}

    monkeypatch.setattr(inner, "examples", examples)
    chains = {"sudoku": (chain_of("sudoku", "guess"),)}
    options = {"searches": 5, "random": 100, "few": 100, "device": "cpu"}
    # The tasks can be an iterator: the check of the methods does not use it up.
    learned, facts = inner.train(SIZE, written, iter(("sudoku",)), chains, **options)
    (fact,) = facts
    assert fact["failed"].startswith("No groups") and not fact["exact"] and learned == {}
    assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    line = inner._line(fact)
    assert "sudoku guess (derive): not solved, 0 of " in line
    assert line.endswith("s, the method failed: " + fact["failed"])


def test_the_training_solves_the_chain_guess_for_the_model(written):
    """`train` gives the chain its method and its teacher. The small model with the weights of
    this chain makes the guesses of the program."""
    chains = {"sudoku": (chain_of("sudoku", "guess"),)}
    options = {"searches": 60, "random": 3000, "few": 1000, "device": "cpu"}
    learned, facts = inner.train(SIZE, written, ("sudoku",), chains, **options)
    (fact,) = facts
    assert fact["method"] == "derive" and fact["exact"] and fact["rounds"] == [0]
    assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["test_examples"] > 500 and fact["groups"] == 16
    assert "cost" not in fact and "steps" not in fact
    assert fact["in_use"] == fact["places"]
    assert "sudoku guess (derive): solved, 0 of " in inner._line(fact)
    names = ("counters", "kinds", "pick_pair", "pick_open", "branch")
    assert set(learned) == {("sudoku", name) for name in names}
    assert set(fact["weights"]) == set(names)
    store = hand_store(written)
    chosen = {"sudoku-2": {name: table for (_, name), table in learned.items()}}
    model = inner.inner_model(chosen, store, 3, 4, 5, 8, order=2)
    assert (model.gx_weight.shape != written.gx_weight.shape) or (
        model.gx_source != written.gx_source
    ).any()
    fast, alone = FastKernel(model), FastKernel(circuit.build(order=2))
    clues = trained.sudoku_puzzles(100, 2, seed=51, least=0.0, most=0.4)[0]
    answers = np.stack([search(line, order=2)[0] for line in clues])
    counts = shared.compare_puzzles(fast, alone, clues, answers, 100, LIMIT)
    assert counts["puzzles"] == counts["stopped"] == counts["solved"] == 100
    assert counts["same_as_alone"] == counts["compared_guesses"] == counts["same_guesses"] == 100
    assert counts["guesses_max"] > 3


def test_the_model_with_inner_neurons_makes_the_guesses_of_the_program(lesson, written):
    model = inner.wire(written, lesson[0], SIZE)
    # The sizes that the model carries must be its own: here a maze of 4 rows and 3 columns.
    with pytest.raises(ValueError, match="The model has the sizes"):
        inner.wire(written, lesson[0], shared.Sizes(2, 4, 3, 5, 8))
    assert shared.sizes(model) == SIZE == shared.sizes(written)
    assert isinstance(model, inner.Sized) and model.sizes == SIZE == shared.sizes(model)
    assert model.count == written.count and model.groups.keys() == written.groups.keys()
    for name in ("gy_target", "gy_value", "gy_weight", "gs_value", "gs_key", "encoder", "drive"):
        assert (getattr(model, name) == getattr(written, name)).all()
    assert (model.gx_weight.shape != written.gx_weight.shape) or (
        model.gx_source != written.gx_source
    ).any()
    formulas = sat.mixed_formulas(150, 5, 0, 8, seed=53)
    formulas += sat.random_formulas(150, 5, 5, 8, seed=54)
    counts = shared.compare_formulas(FastKernel(model), formulas, LIMIT)
    assert counts["formulas"] == counts["stopped"] == 300
    assert counts["same_answer"] == counts["same_guesses"] == 300
    assert counts["satisfied"] == counts["solvable"] and 100 < counts["solvable"] < 300


def shuffled(model, task, chain, seed, swaps=None):
    """Return the hand-written tables of a chain with the inner neurons of each pool in a
    random order: one table for each block of the model. With `swaps`, a dictionary from a
    pool to two places, only the neurons in these two places of the pool swap."""
    rng = np.random.default_rng(seed)
    layout = inner.Layout(task, chain, inner.sizes_of(model, task))
    tables = by_hand(model, task, chain)
    for block in layout.blocks:
        if block.name not in layout.inner:
            continue
        for pool in layout.pools[block.name]:
            here = layout.lines_of(block, pool)
            order = rng.permutation(len(here))
            if swaps is not None:
                order = np.arange(len(here))
                order[list(swaps.get(pool, ()))] = order[list(swaps.get(pool, ()))[::-1]]
            tables[block.name][here] = tables[block.name][here[order]]
            for reader in layout.blocks:
                columns = layout.columns_of(reader, pool)
                if columns is not None:
                    tables[reader.name][:, columns] = tables[reader.name][:, columns[order]]
    return layout.split(tables)


def hand_store(model):
    return {
        trained.key(task, SIZE): {
            block.name: trained.hand(model, task, block) for block in trained.BLOCKS[task]
        }
        for task in trained.TASKS
    }


def test_inner_neurons_in_other_places_give_the_same_runs(written):
    store = {}
    for task in trained.TASKS:
        store[trained.key(task, SIZE)] = {}
        for number, chain in enumerate(inner.CHAINS[task]):
            store[trained.key(task, SIZE)] |= shuffled(written, task, chain, seed=number)
    base = hand_store(written)
    model = inner.inner_model(store, base, 3, 4, 5, 8, order=2)
    assert isinstance(model, inner.Sized) and shared.sizes(model) == SIZE
    assert len(model.gx_weight) == len(written.gx_weight)
    assert (np.sort(model.gx_weight) == np.sort(written.gx_weight)).all()
    assert (model.gx_source != written.gx_source).any()
    # Without the field, the code reads the grid of the maze from the `option` neuron for the
    # move down from the first cell. With the neuron of the second cell in this place, it
    # finds a grid of 5 columns.
    down = maze.DIRECTIONS.index((1, 0))
    swaps = {("option",): (down, len(maze.DIRECTIONS) + down)}
    moved = shuffled(written, "maze", chain_of("maze", "moves"), seed=0, swaps=swaps)
    other = inner.inner_model({"maze-3x4": moved}, base, 3, 4, 5, 8, order=2)
    assert shared.sizes(other) == SIZE
    plain = dataclasses.replace(written, gx_target=other.gx_target, gx_source=other.gx_source)
    plain = dataclasses.replace(plain, gx_weight=other.gx_weight)
    assert not isinstance(plain, inner.Sized) and shared.sizes(plain) == shared.Sizes(2, 2, 5, 5, 8)
    mazes = maze.random_mazes(100, 3, 4, seed=52)
    counts = shared.compare_mazes(FastKernel(other), mazes, LIMIT)
    assert counts["mazes"] == counts["stopped"] == counts["same_moves"] == 100
    # A model with no weights of a chain has the weights of the other store.
    same = inner.inner_model({}, base, 3, 4, 5, 8, order=2)
    assert (same.gx_source == written.gx_source).all()
    assert (same.gx_weight == written.gx_weight).all()
    # A model that carries its sizes can get weights a second time.
    again = inner.wire(model, {("sat", "free"): base["sat-5x8"]["free"]}, SIZE)
    assert isinstance(again, inner.Sized) and shared.sizes(again) == SIZE
    # A part of a chain is no store of a training: the weights of a reader fit only the places
    # of the inner neurons of the same training.
    part = {"sat-5x8": {"free": store["sat-5x8"]["free"]}}
    with pytest.raises(ValueError, match="The store has only a part of the chain values of sat."):
        inner.inner_model(part, base, 3, 4, 5, 8, order=2)
    part = {"sudoku-2": {"naked": base["sudoku-2"]["naked"]}}
    with pytest.raises(ValueError, match="the block naked of sudoku, which is in no chain"):
        inner.inner_model(part, base, 3, 4, 5, 8, order=2)
    with pytest.raises(ValueError, match="There are no trained weights with the name sudoku-2"):
        inner.inner_model(store, {}, 3, 4, 5, 8, order=2)

    fast, alone = FastKernel(model), FastKernel(circuit.build(order=2))
    clues = trained.sudoku_puzzles(60, 2, seed=51, least=0.1, most=0.4)[0]
    answers = np.stack([search(line, order=2)[0] for line in clues])
    counts = shared.compare_puzzles(fast, alone, clues, answers, 60, LIMIT)
    assert counts["puzzles"] == counts["stopped"] == counts["solved"] == 60
    assert counts["same_as_alone"] == counts["compared_guesses"] == counts["same_guesses"] == 60
    mazes = maze.random_mazes(200, 3, 4, seed=52)
    counts = shared.compare_mazes(fast, mazes, LIMIT)
    assert counts["mazes"] == counts["stopped"] == 200
    assert counts["same_answer"] == counts["same_moves"] == 200 and 30 < counts["way_out"] < 200
    formulas = sat.mixed_formulas(100, 5, 0, 8, seed=53)
    formulas += sat.random_formulas(100, 5, 5, 8, seed=54)
    counts = shared.compare_formulas(fast, formulas, LIMIT)
    assert counts["formulas"] == counts["stopped"] == counts["same_guesses"] == 200


def made_fact(task, name, exact=True, **more):
    """Return facts of the training of a chain, as `inner.train` gives them."""
    chain = chain_of(task, name)
    fact = {"task": task, "chain": name, "inner": list(chain.inner), "exact": exact}
    fact |= {"method": chain.method}
    fact |= {"taught": list(chain.taught), "examples": 1000, "rounds": [0], "seconds": 90.0}
    fact |= {"wrong_examples": 0 if exact else 37, "test_examples": 200}
    fact |= {"test_wrong_examples": 0 if exact else 9, "in_use": {"a": 3, "b": 4}}
    return fact | {"places": {"a": 4, "b": 4}} | more


def test_the_texts_of_the_notebook(written):
    text = report.parts_text(written)
    assert (
        "- **Sudoku.** 610 rule neurons in 12 blocks. 352 of them are in 7 inner blocks: they "
        "can learn with no target."
    ) in text
    assert "- **SAT.** 50 rule neurons in 7 blocks. 13 of them are in 2 inner blocks" in text
    table = report.chains_table(written).splitlines()
    assert len(table) == 2 + 6
    assert table[2].startswith("| Sudoku | `writes` | `hidden` (192) | `writes` | The hidden")
    assert "| The maze | `moves` | `option` (48), `move` (48) | `can_move`, `enters` |" in table[5]
    text = report.examples_text(written, "sudoku", "writes")
    groups = "`sudoku.cand`, `sudoku.naked`, `sudoku.recall`, `sudoku.decide`"
    assert f"the numbers of the neurons of {groups}: 256 numbers. Its targets" in text
    assert "the neurons of `writes`: 128 numbers. The chain has 192 places for inner" in text
    assert text.endswith("No example says what the inner neuron of a place must say.")
    text = report.examples_text(written, "sat", "conflict")
    assert "of `sat.tight`: 8 numbers" in text and "of `sound`: 1 number. The chain" in text

    # The learned weights next to the hand-written weights.
    store = {}
    for task in trained.TASKS:
        store[trained.key(task, SIZE)] = {}
        for number, chain in enumerate(inner.CHAINS[task]):
            store[trained.key(task, SIZE)] |= shuffled(written, task, chain, seed=number)
    learned = report.learned_of(store, SIZE)
    assert set(learned) == {
        (task, name)
        for task in trained.TASKS
        for chain in inner.CHAINS[task]
        for name in (*chain.inner, *chain.taught)
    }
    assert report.learned_of(store, shared.Sizes(3, 3, 4, 5, 8)).keys() == {
        key for key in learned if key[0] != "sudoku"
    }
    table = report.same_table(written, learned).splitlines()
    assert len(table) == 2 + 10
    assert "| Sudoku | `hidden` | 192 | 192 | 192 | 0 |" in table
    # `empty_cell` and `no_place` learn as one block: they have one line. A learned neuron in
    # a place of one of them can have the weights of a hand-written neuron of the other.
    assert any(
        line.startswith("| Sudoku | `empty_cell` and `no_place` | 64 | 64 | 64 |")
        for line in table
    )
    assert report._mates("sudoku", "no_place") == ["empty_cell", "no_place"]
    assert report._mates("sudoku", "hidden") == ["hidden"]
    assert report._mates("maze", "move") == ["move"]
    cells = learned["sudoku", "empty_cell"]
    units = trained.hand(written, "sudoku", block_of("sudoku", "no_place")).tolist()
    place = next(number for number, line in enumerate(cells.tolist()) if line in units)
    text = report.neuron_text(written, "sudoku", "empty_cell", cells, place)
    there = units.index(cells[place].tolist())
    assert f"which has the place {there} of the block `no_place`." in text
    assert "`sudoku.no_place[" in text and "weight +1 from `sudoku.on`" in text
    # The hand-written `option` neurons for a move out of the grid have no weight. The `move`
    # neurons for these moves have a weight, and they cannot fire: 34 of the 48 can.
    fires = report.working(written, "maze")
    assert [int(fires[name].sum()) for name in ("option", "move")] == [34, 34]
    assert all(fires[name].shape == (48,) for name in ("option", "move"))
    assert not fires["option"][0] and not fires["move"][0] and fires["move"][1]
    assert int(report.working(written, "sudoku")["hidden"].sum()) == 192
    assert {name: int(some.sum()) for name, some in report.working(written, "sat").items()} == {
        "free": 5,
        "empty": 8,
    }
    # A block that reads inner neurons has no fixed columns: no count.
    assert "| The maze | `move` | 34 | 48 | - | - |" in table
    assert any(line.startswith("| The maze | `option` | 34 | 34 | 34 |") for line in table)
    by_hand = {key: trained.hand(written, key[0], block_of(*key)) for key in learned}
    assert "| SAT | `free` | 5 | 5 | 5 | 5 |" in report.same_table(written, by_hand)
    other = dict(by_hand)
    other["sat", "free"] = by_hand["sat", "free"] * 2
    other["sat", "free"][0] = 0
    assert "| SAT | `free` | 5 | 4 | 0 | 0 |" in report.same_table(written, other)
    assert "`hidden`" not in report.same_table(written, {("sat", "free"): by_hand["sat", "free"]})
    # The blocks of a chain next to the hand-written ones, place by place.
    table = report.place_table(written, by_hand, "sat", "values").splitlines()
    assert table[0].startswith("| Block | Neurons | Learned neurons with a weight | Learned wei")
    assert table[0].endswith("| With each weight of the hand-written neuron of its place |")
    assert table[2:] == [
        "| `free` | 5 | 5 | 15 | 15 | 5 |",
        "| `force` | 10 | 10 | 10 | 10 | 10 |",
        "| `pick` | 5 | 5 | 15 | 15 | 5 |",
    ]
    table = report.place_table(written, other, "sat", "values").splitlines()
    assert table[2] == "| `free` | 5 | 4 | 12 | 15 | 0 |"
    table = report.place_table(written, learned, "sudoku", "guess").splitlines()
    assert [line.split(" | ")[0] for line in table[2:]] == [
        "| `counters`",
        "| `kinds`",
        "| `pick_pair`",
        "| `pick_open`",
        "| `branch`",
    ]
    assert table[2].startswith("| `counters` | 32 | 32 | 160 | 160 |")

    text = report.neuron_text(written, "sat", "empty", by_hand["sat", "empty"], 4)
    assert "The inner neuron in the place 4 of the block `empty` can read 9 numbers." in text
    assert "- weight +1 from `sat.tight[4]`\n- weight -1 from `sat.on`" in text
    assert "the hand-written neuron `sat.empty[4]`, which has the place 4." in text
    moved = np.roll(by_hand["sat", "empty"], 3, axis=0)
    text = report.neuron_text(written, "sat", "empty", moved, 4)
    assert "the hand-written neuron `sat.empty[1]`, which has the place 1." in text
    text = report.neuron_text(written, "sat", "empty", moved * 2, 4)
    assert "weight +2 from `sat.tight[1]`" in text and "No hand-written neuron of the" in text
    # A neuron with no weight: the place is not in use. A hand-written `option` neuron for a
    # move out of the grid has no weight too, and the text does not say "no such neuron".
    unused = by_hand["maze", "option"].copy()
    assert not unused[0].any()
    assert report.neuron_text(written, "maze", "option", unused, 0) == (
        "The place 0 of the block `option` is not in use: the inner neuron there has no weight."
    )

    # A source that is an inner neuron has no name: the text gives its place.
    text = report.neuron_text(written, "maze", "move", by_hand["maze", "move"], 5)
    assert "The inner neuron in the place 5 of the block `move` can read 48 numbers." in text
    assert "- weight +1 from the place 5 of `option`\n- weight -1 from the place 4 of" in text
    assert "the hand-written neuron `maze.move[1,1]`, which has the place 5." in text
    # The moves that enter the cell 2 of the grid of 3 by 4: from the cells 1, 3 and 6.
    text = report.entering_text(written, by_hand, 2)
    assert "The neuron of `enters` for the cell 2 reads 3 inner neurons of `move`: " in text
    assert "the place 5, the place 15, the place 24." in text
    # A hand-written `move` neuron reads its own option and each earlier option of its cell:
    # 2 options for the move to the right, 4 for the move to the left, and 1 for the move up.
    # 3 of these options are moves out of the grid: their neurons have no weight.
    assert text.count("The inner neuron in the place") == 3 + (2 + 4 + 1) - 3
    assert text.count("is not in use: the inner neuron there has no weight.") == 3
    assert "- weight +1 from `maze.here[1]`, `maze.free[2]`\n- weight -1 from `maze.on`" in text

    figure, caption = report.places_figure(written, learned, "sudoku", "hidden")
    assert figure.get_label() == "inner_places_sudoku_hidden"
    assert "192 of the 192 neurons of the block" in caption and "0 points are there." in caption
    assert "in this order: `hidden_row`, `hidden_column`, `hidden_box`." in caption
    points = figure.axes[0].collections[0].get_offsets()
    assert len(points) == 192 and sorted(points[:, 0].tolist()) == list(range(192))
    assert sorted(points[:, 1].tolist()) == list(range(192))
    figure, caption = report.places_figure(written, by_hand, "sat", "empty")
    assert "8 of the 8 neurons" in caption and "8 points are there." in caption
    assert "thin lines" not in caption
    moved = dict(by_hand)
    moved["sat", "empty"] = by_hand["sat", "empty"][[0, 2, 3, 4, 5, 6, 7, 1]]
    caption = report.places_figure(written, moved, "sat", "empty")[1]
    assert "8 of the 8 neurons" in caption and "hand-written one: 1 point is there." in caption
    figure, caption = report.places_figure(written, learned, "sudoku", "no_place")
    assert "The places of the neurons of the blocks `empty_cell` and `no_place`." in caption
    assert "64 of the 64 neurons of the blocks `empty_cell` and `no_place`." in caption
    assert "in this order: `empty_cell`, `no_place`." in caption
    assert len(figure.axes[0].collections[0].get_offsets()) == 64

    # The experiment with a small model.
    names = [(task, chain.name) for task in trained.TASKS for chain in inner.CHAINS[task]]
    runs = []
    for seed in range(3):
        chains = [made_fact(*name) for name in names]
        chains[1] = made_fact(*names[1], exact=False, rounds=[5, 4, 37])
        chains[3] = made_fact(*names[3], exact=seed > 0, rounds=[2, 0][: 2 - (seed == 0)])
        descent = [
            made_fact("sudoku", "conflict", exact=False, method="descent"),
            made_fact("sat", "conflict", exact=seed < 2, method="descent"),
        ]
        runs.append({"seed": seed, "chains": chains, "descent": descent})
    del runs[2]["chains"][2]["wrong_examples"]
    runs[2]["chains"][2]["exact"] = False
    result = {"runs": runs, "seeds": [0, 1, 2]}
    text = report.small_text(result)
    assert "trains each of them 3 times" in text
    assert "**3 of the 6 chains are solved with each seed**: `writes` of Sudoku, " in text
    assert "Solved with some seeds: `guess` of Sudoku, `moves` of the maze." in text
    assert "**Solved with no seed: `conflict` of Sudoku.**" in text
    assert "A solved chain gives each of its test examples exactly too." in text
    assert text.endswith(
        "The 24 trainings of the experiment need 36 minutes in all: the 18 trainings of the "
        "chains, and 6 trainings of the comparison of the methods."
    )
    alone = {"runs": [{"seed": 0, "chains": runs[0]["chains"]}], "seeds": [0]}
    assert report.small_text(alone).endswith(
        " The 6 trainings of the experiment need 9 minutes in all."
    )
    table = report.small_table(result).splitlines()
    assert len(table) == 2 + 6
    assert table[0].startswith("| Task | Chain | Method | Solved with | Wrong training")
    row = "| Sudoku | `writes` | `descent` | 3 of 3 | 0; 0; 0 | 1,000 | 7; 7; 7 | 8 | 0; 0; 0 |"
    assert table[2] == row
    row = "| Sudoku | `conflict` | `build` | 0 of 3 | 37; 37; 37 | 1,000 | 7; 7; 7 | 8 | 2; 2; 2 |"
    assert table[3] == row
    assert "| 2 of 3 | 0; 0; too many neurons |" in table[4]
    row = "| The maze | `moves` | `descent` | 2 of 3 | 37; 0; 0 | 1,000 | 7; 7; 7 | 8 | 0; 1; 1 |"
    assert row in table[5]
    # A file with no method has the facts of trainings with gradient descent.
    del runs[0]["chains"][0]["method"]
    assert report.small_table(result).splitlines()[2] == table[2]
    # The chains of the method `build`, trained with gradient descent.
    table = report.descent_table(result).splitlines()
    assert len(table) == 2 + 2
    assert table[0].startswith("| Task | Chain | Method | Solved with its method | Solved with g")
    row = "| Sudoku | `conflict` | `build` | 0 of 3 | 0 of 3 | 37; 37; 37 | 7; 7; 7 | 8 |"
    assert table[2] == row
    assert table[3] == "| SAT | `conflict` | `build` | 3 of 3 | 2 of 3 | 0; 0; 37 | 7; 7; 7 | 8 |"
    # The facts of the method `derive`.
    fact = made_fact("sudoku", "guess", groups=16, asked=4813, made=2048, settings=1)
    fact["setting"] = {"cost": 8, "counters": [[1, -2], [1, -1]], "kinds": [[-2, 1], [-1, 1]]}
    text = report.derive_text(fact, 4)
    assert "- The method found 16 groups of neurons with a target.\n" in text
    assert "of 4,813 states that it made itself: 2,765 states for the check" in text
    assert "These 2,048 states joined the 1,000 examples." in text
    assert "the counters are relu(n - 2) and relu(n - 1). The first kind reads" in text
    assert "with the weights -2 and +1: it is 1 for n = 2, and 0 for each other n." in text
    assert text.endswith("the weights -1 and +1: it is 1 for n = 2, 3, 4, and 0 for each other n.")
    assert report._counter(1, 0) == "relu(n)" and report._counter(-1, 3) == "relu(3 - n)"
    assert report._counter(1, 2) == "relu(n + 2)"
    assert report.settings_text((4, 9)) == (
        "- A group with 4 inputs: the list has 34 settings.\n"
        "- A group with 9 inputs: the list has 54 settings."
    )
    assert report.derive_text(fact | {"failed": "No groups."}, 4) == (
        "**The method failed.** No groups."
    )
    runs[0]["chains"][0]["test_wrong_examples"] = 2
    assert "does NOT give each of its test examples" in report.small_text(result)

    # The trainings of the script.
    training = {
        "weights": {
            "sudoku-3": {"chains": [made_fact("sudoku", "writes")]},
            "maze-16x16": {"chains": []},
            "sat-50x240": {"chains": [made_fact("sat", "values", rounds=[3, 0])]},
        }
    }
    text = report.training_text(training)
    assert "The script trained 2 chains for the model of the comparison." in text
    assert "**2 of them are solved**: `writes` of Sudoku (7 inner neurons), `values` of" in text
    assert "They have 14 inner neurons in all." in text and "NOT" not in text
    assert "The script trains no chain for the weights `maze-16x16`." in text
    table = report.training_table(training["weights"]["sat-50x240"]).splitlines()
    row = "| `values` | `free` | `descent` | yes | 0 of 1,000 | 0 of 200 | 7 of 8 | 1 | 1.5 |"
    assert table[2] == row
    training["weights"]["sat-50x240"]["chains"][0] = made_fact("sat", "values", exact=False)
    assert "**A chain of the script is NOT solved.**" in report.training_text(training)
    row = report.training_table(training["weights"]["sat-50x240"]).splitlines()[2]
    values = "| `values` | `free` | `descent` | NO | 37 of 1,000 | 9 of 200 | 7 of 8 | 0 | 1.5 |"
    assert row == values
    fact = made_fact("sat", "values", exact=False)
    del fact["wrong_examples"], fact["test_examples"], fact["test_wrong_examples"]
    row = report.training_table({"chains": [fact]}).splitlines()[2]
    assert row.startswith("| `values` | `free` | `descent` | NO | too many neurons of 1,000 | - |")
    fact = made_fact("sat", "conflict")
    row = report.training_table({"chains": [fact]}).splitlines()[2]
    assert row.startswith("| `conflict` | `empty` | `build` | yes | 0 of 1,000 |")


def test_the_training_makes_the_problems_of_the_trained_rules(written, monkeypatch):
    """`trained_report.overlap` counts the made-up problems of a training that are problems of
    the comparison. It makes them with the seed `seed + 10 * number of the task`, and the test
    problems with 5 more. The notebook uses this count for the training with inner neurons,
    which thus must make its problems with these seeds. A task with no chain makes no
    problem."""
    calls, real = [], trained.problems

    def problems(task, size, count, seed):
        calls.append((task, size, count, seed))
        return real(task, size, count, seed)

    monkeypatch.setattr(trained, "problems", problems)
    options = {"steps": 4, "calm": 2, "harden": 2, "mend": 2, "cycles": 0, "batch": 64}
    options |= {"device": "cpu"}
    chains = {"sudoku": (), "maze": (chain_of("maze", "moves"),), "sat": inner.CHAINS["sat"][:1]}
    inner.train(SIZE, written, chains=chains, searches=11, random=30, few=10, seed=3, **options)
    assert calls == [
        ("maze", SIZE, 11, 13),
        ("maze", SIZE, 2, 18),
        ("sat", SIZE, 11, 23),
        ("sat", SIZE, 2, 28),
    ]
    calls.clear()
    chains = {"sudoku": (chain_of("sudoku", "conflict"),), "maze": (), "sat": ()}
    inner.train(SIZE, written, chains=chains, searches=11, random=30, few=10, seed=3, **options)
    assert calls == [("sudoku", SIZE, 11, 3), ("sudoku", SIZE, 2, 8)]


def test_the_script_trains_and_compares(tmp_path, monkeypatch, capsys):
    calls = {"train": [], "compare": 0}
    written = build(SIZE)

    def train(size, model, tasks=trained.TASKS, chains=inner.CHAINS, report=None, **options):
        """In the place of a training: each chain but `guess` is solved, with the hand-written
        neurons in other places. This is not what the real training gives: it is here for the
        texts of a chain that is not solved."""
        learned, facts = {}, []
        for task in tasks:
            names = [chain.name for chain in chains[task]]
            calls["train"].append((trained.key(task, size), names, options))
            calls.setdefault("methods", []).append([chain.method for chain in chains[task]])
            calls.setdefault("sources", []).append([chain.source for chain in chains[task]])
            for number, chain in enumerate(chains[task]):
                fact = {"task": task, "chain": chain.name, "inner": list(chain.inner)}
                fact |= {"taught": list(chain.taught), "exact": chain.name != "guess"}
                fact |= {"method": chain.method, "source": chain.source}
                fact |= {"examples": 10, "wrong_examples": 0 if fact["exact"] else 3}
                fact |= {"test_examples": 2, "test_wrong_examples": 0, "in_use": {"a": 1}}
                fact |= {"places": {"a": 2}, "rounds": [0], "seconds": 1.0}
                if chain.method == "shared" and chain.name == "moves":
                    # A chain of the method "shared" has the result of each training.
                    fact["tried"] = [
                        {"seed": 0, "fits": False, "stopped": "the search"},
                        {"seed": 1000, "fits": True, "wrong": 0},
                    ]
                if fact["exact"]:
                    tables = shuffled(written, task, chain, seed=number)
                    learned |= {(task, name): table for name, table in tables.items()}
                    fact["weights"] = {n: int(np.count_nonzero(t)) for n, t in tables.items()}
                facts.append(fact)
                report(fact)
        return learned, facts

    def compare(arguments, model_of, rounds):
        calls["compare"] += 1
        calls.setdefault("sample", []).append(arguments.sample)
        model = model_of(3, 4, 5, 8, order=2)
        assert rounds == shared.ROUNDS and shared.sizes(model) == SIZE
        return {"model": int(len(model.gx_weight))}

    # The chains of the script are chains of the model: those that a training solves at the
    # full size. The test runs the script with two of them.
    script = {"sudoku": ("writes", "conflict", "guess"), "maze": (), "sat": ("values", "conflict")}
    assert inner.SCRIPT == script
    monkeypatch.setattr(inner, "SCRIPT", {"sudoku": ("writes",), "maze": (), "sat": ("values",)})
    monkeypatch.setattr(inner, "REPO_DIR", tmp_path)
    monkeypatch.setattr(inner, "train", train)
    monkeypatch.setattr(inner.shared, "compare", compare)
    names = ("weights.npz", "training.json", "summary.json", "base.npz", "small.json")
    files = types.SimpleNamespace(**{name.split(".")[0]: tmp_path / name for name in names})

    def run(*more):
        arguments = ["inner", "--weights-file", "weights.npz", "--training-file", "training.json"]
        arguments += ["--summary-file", "summary.json", "--base-file", "base.npz"]
        arguments += ["--small-file", "small.json", "--small-weights-file", "little.npz", *more]
        monkeypatch.setattr("sys.argv", arguments)
        inner.main()

    # The script needs the weights of the other training.
    with pytest.raises(SystemExit):
        run()
    assert "There is no weights file of the trained rules." in capsys.readouterr().err
    trained.save(files.base, hand_store(written))

    # The script trains the chains of `SCRIPT`: no chain of the maze.
    run()
    out = capsys.readouterr().out
    text = "sudoku writes (descent): solved, 0 of 10 examples wrong, 0 of 2 test examples wrong"
    assert text in out
    assert "inner neurons in use: 1 of 2 a, 0 repair cycles, 1.0 s" in out
    assert [call[:2] for call in calls["train"]] == [
        ("sudoku-2", ["writes"]),
        ("sat-5x8", ["values"]),
    ]
    assert calls["train"][0][2] == inner.TRAINING
    store, training = trained.load(files.weights), json.loads(files.training.read_text())
    chains = {"sudoku": ["writes"], "maze": [], "sat": ["values"]}
    assert training["options"] == inner.TRAINING | {"chains": chains}
    assert set(training["weights"]) == {"sudoku-2", "maze-3x4", "sat-5x8"}
    assert training["weights"]["maze-3x4"]["chains"] == []
    assert set(store) == {"sudoku-2", "sat-5x8"}
    assert set(store["sudoku-2"]) == {"hidden", "writes"} == inner.solved(training, "sudoku-2")
    assert inner.solved(training, "sat-5x8") == {"free", "force", "pick"}
    assert inner.solved(training, "maze-3x4") == set()
    assert json.loads(files.summary.read_text()) == {"model": len(written.gx_weight)}

    # A model with no chain that the facts do not have: the script trains nothing, writes the
    # facts, and leaves the weights file.
    del training["weights"]["maze-3x4"]
    files.training.write_text(json.dumps(training))
    stamp = files.weights.stat().st_mtime_ns
    run()
    assert files.weights.stat().st_mtime_ns == stamp
    assert json.loads(files.training.read_text())["weights"]["maze-3x4"]["chains"] == []
    # A second run has the chains: it trains nothing.
    run("--sample", "1")
    assert len(calls["train"]) == 2 and calls["compare"] == 3
    # The comparison runs a random sample of the problems, if no argument says another share.
    assert calls["sample"] == [inner.SAMPLE, inner.SAMPLE, 1.0] and inner.SAMPLE == 0.05
    # Other numbers or other chains than those of the files: the script does not compare the
    # weights of another training under these numbers, and it trains no chain in silence.
    for more in (("--seed", "5"), ("--all-chains",)):
        with pytest.raises(SystemExit):
            run(*more)
        assert "a training with other numbers or with other chains" in capsys.readouterr().err
    assert len(calls["train"]) == 2 and calls["compare"] == 3
    # A weights file with no file of facts: the script does not write over the weights.
    facts = files.training.read_text()
    files.training.unlink()
    with pytest.raises(SystemExit):
        run()
    assert "There is a weights file and no file with the facts" in capsys.readouterr().err
    assert set(trained.load(files.weights)) == {"sudoku-2", "sat-5x8"}
    assert not files.training.exists()
    files.training.write_text(facts)
    # `--train` trains each chain again. The new files replace the old ones at the end.
    run("--train", "--seed", "5", "--all-chains")
    out = capsys.readouterr().out
    assert "sudoku guess (derive): not solved, 3 of 10 examples wrong" in out
    assert "maze moves (descent): solved" in out
    assert [call[:2] for call in calls["train"][2:]] == [
        ("sudoku-2", ["writes", "conflict", "guess"]),
        ("maze-3x4", ["moves"]),
        ("sat-5x8", ["values", "conflict"]),
    ]
    assert calls["train"][2][2]["seed"] == 5
    store, training = trained.load(files.weights), json.loads(files.training.read_text())
    assert training["options"]["seed"] == 5 and training["options"]["chains"]["maze"] == ["moves"]
    assert set(store["sudoku-2"]) == {"hidden", "writes", "empty_cell", "no_place", "sound"}
    assert set(store["maze-3x4"]) == {"option", "move", "can_move", "enters"}
    assert not list(tmp_path.glob("*.new")) and not list(tmp_path.glob("*.part"))

    # A comparison that does not end leaves the old files.
    def fails(arguments, model_of, rounds):
        model_of(3, 4, 5, 8, order=2)
        raise KeyboardInterrupt

    monkeypatch.setattr(inner.shared, "compare", fails)
    with pytest.raises(KeyboardInterrupt):
        run("--train", "--seed", "6")
    assert json.loads(files.training.read_text())["options"]["seed"] == 5
    assert json.loads((tmp_path / "training.json.new").read_text())["options"]["seed"] == 6
    monkeypatch.setattr(inner.shared, "compare", compare)
    # A summary that cannot be written leaves the old weights with the old summary.
    kept = (files.weights.read_bytes(), files.training.read_text(), files.summary.read_text())
    monkeypatch.setattr(inner.shared, "compare", lambda *given: {"model": {1, 2}})
    with pytest.raises(TypeError):
        run("--train", "--seed", "7")
    assert kept == (
        files.weights.read_bytes(),
        files.training.read_text(),
        files.summary.read_text(),
    )
    monkeypatch.setattr(inner.shared, "compare", compare)

    # The experiment with a small model: each chain with each seed, and no comparison. Each
    # chain with the method `build` or `derive` trains a second time with gradient descent.
    before = (len(calls["train"]), calls["compare"])
    run("--small")
    out = capsys.readouterr().out
    assert "seed 2: sat conflict (build): solved, 0 of 10 examples wrong" in out
    assert "seed 2: sat conflict (descent): solved, 0 of 10 examples wrong" in out
    assert "seed 0: sudoku guess (derive): not solved" in out
    assert "seed 0: sudoku guess (descent): not solved" in out
    assert len(calls["train"]) == before[0] + 18 and calls["compare"] == before[1]
    assert calls["train"][-1][2] == inner.SMALL_TRAINING | {"seed": 2}
    assert [call[1] for call in calls["train"][-6:]] == [
        ["writes", "conflict", "guess"],
        ["moves"],
        ["values", "conflict"],
        ["conflict", "guess"],
        [],
        ["conflict"],
    ]
    assert calls["methods"][-6:] == [
        ["descent", "build", "derive"],
        ["descent"],
        ["descent", "build"],
        ["descent", "descent"],
        [],
        ["descent"],
    ]
    result = json.loads(files.small.read_text())
    assert result["seeds"] == [0, 1, 2] and result["options"] == inner.SMALL_TRAINING
    assert result["sizes"] == dataclasses.asdict(inner.SMALL_SIZES) == dataclasses.asdict(SIZE)
    assert [run["seed"] for run in result["runs"]] == [0, 1, 2]
    assert [len(run["chains"]) for run in result["runs"]] == [6, 6, 6]
    little = trained.load(tmp_path / "little.npz")
    assert set(little) == {"sudoku-2", "maze-3x4", "sat-5x8"}
    assert set(little["sat-5x8"]) == {"free", "force", "pick", "empty", "sound"}
    assert "counters" not in little["sudoku-2"] and "hidden" in little["sudoku-2"]
    model = inner.inner_model(little, hand_store(written), 3, 4, 5, 8, order=2)
    assert len(model.gx_weight) == len(written.gx_weight)

    # Wrong numbers, and files that do not fit.
    for more, text in (
        (("--searches", "0"), "--searches and --spare must be 1 or more."),
        (("--spare", "0"), "--searches and --spare must be 1 or more."),
        (("--few", "-1"), "--random and --few must be 0 or more."),
        # A file of the script with the name of another one, or of a file that the script
        # writes first.
        (("--summary-file", "weights.npz"), "Two files of the script have the same name"),
        (("--training-file", "weights.npz.new"), "Two files of the script have the same name"),
        (("--small-file", "summary.json.part"), "Two files of the script have the same name"),
        # With --train, the new weights are written to `weights.npz.new.part` first: this
        # must not be the file with the weights of the other training.
        (
            ("--train", "--base-file", "weights.npz.new.part"),
            "Two files of the script have the same name",
        ),
    ):
        with pytest.raises(SystemExit):
            run(*more)
        assert text in capsys.readouterr().err
    facts = files.training.read_text()

    def refused(change, text):
        """Change the facts of the file, run the script, and check why it refuses."""
        training = json.loads(facts)
        change(training["weights"])
        files.training.write_text(json.dumps(training))
        with pytest.raises(SystemExit):
            run("--seed", "5", "--all-chains")
        assert text in capsys.readouterr().err
        return training

    refused(lambda weights: weights.pop("sat-5x8"), "the file with the facts does not have")
    refused(
        lambda weights: weights.update({"sat-5x8": weights["maze-3x4"]}),
        "The facts of the weights `sat-5x8` do not have the chains of the options of the file.",
    )
    refused(
        lambda weights: weights["sat-5x8"]["chains"][0].update(exact=False),
        "The weights `sat-5x8` of the weights file are not the solved chains",
    )
    refused(
        lambda weights: weights["sat-5x8"]["chains"][0]["weights"].update(free=1),
        "The block free of `sat-5x8` does not have the number of weights of the file",
    )
    # A solved chain with no number of weights for a block: no check of this block.
    refused(
        lambda weights: weights["sat-5x8"]["chains"][0]["weights"].pop("free"),
        "The facts of the chain values of `sat-5x8` do not have the number of weights of each",
    )
    refused(
        lambda weights: weights["sat-5x8"]["chains"][0].pop("weights"),
        "The facts of the chain values of `sat-5x8` do not have the number of weights of each",
    )
    # A chain that another method trained: the chain `conflict` of SAT has the method
    # `build`. Facts with no method are facts of gradient descent.
    assert chain_of("sat", "conflict").method == "build"
    for change in (lambda fact: fact.update(method="descent"), lambda fact: fact.pop("method")):
        refused(
            lambda weights, change=change: change(weights["sat-5x8"]["chains"][1]),
            "The chain conflict of `sat-5x8` has the method `descent` in the file with the"
            " facts, and the method `build` in the code. Train again with --train.",
        )
    # The chains of a size are missing, and the run has other numbers than the file.
    training = refused(lambda weights: weights.pop("sat-5x8"), "does not have")
    store = trained.load(files.weights)
    del store["sat-5x8"]
    trained.save(files.weights, store)
    with pytest.raises(SystemExit):
        run()
    assert "a training with other numbers or with other chains" in capsys.readouterr().err
    # With the numbers and the chains of the file, the script trains the missing chains.
    run("--seed", "5", "--all-chains")
    assert calls["train"][-1][:2] == ("sat-5x8", ["values", "conflict"])
    assert set(trained.load(files.weights)) == {"sudoku-2", "maze-3x4", "sat-5x8"}

    # `--shared`: each chain of `SHARED_CHAINS`, with the method "shared", the chain of the
    # maze too. With no argument for a file, the run has files of its own, and the files of
    # the run above stay.
    kept = (files.weights.read_bytes(), files.training.read_text(), files.summary.read_text())
    before = (len(calls["train"]), calls["compare"])

    def run_shared(*more):
        monkeypatch.setattr("sys.argv", ["inner", "--shared", "--base-file", "base.npz", *more])
        inner.main()

    run_shared()
    out = capsys.readouterr().out
    assert "sudoku guess (shared): not solved, 3 of 10 examples wrong" in out
    assert "maze moves (shared): solved, 0 of 10 examples wrong" in out
    # The result of each training of a chain is under the line of the chain, in its order.
    shown = out.splitlines()
    place = next(n for n, line in enumerate(shown) if line.startswith("maze moves (shared)"))
    assert shown[place].endswith("1.0 s, 2 trainings")
    assert shown[place + 1 : place + 3] == [
        "    {'seed': 0, 'fits': False, 'stopped': 'the search'}",
        "    {'seed': 1000, 'fits': True, 'wrong': 0}",
    ]
    assert [line for line in shown if line.startswith("    ")] == shown[place + 1 : place + 3]
    names = {"sudoku": ["guess", "writes", "conflict"], "maze": ["moves"]}
    names |= {"sat": ["values", "conflict"]}
    assert names == {task: [c.name for c in inner.SHARED_CHAINS[task]] for task in trained.TASKS}
    assert [call[:2] for call in calls["train"][before[0] :]] == [
        ("sudoku-2", names["sudoku"]),
        ("maze-3x4", names["maze"]),
        ("sat-5x8", names["sat"]),
    ]
    assert calls["train"][-1][2] == inner.TRAINING
    assert calls["methods"][-3:] == [["shared"] * 3, ["shared"], ["shared"] * 2]
    mine = [inner.SHARED_WEIGHTS_FILE, inner.SHARED_TRAINING_FILE, inner.SHARED_SUMMARY_FILE]
    ends = ("weights.npz", "training.json", "summary.json")
    assert mine == [f"results/inner/shared_{end}" for end in ends]
    store = trained.load(tmp_path / mine[0])
    training = json.loads((tmp_path / mine[1]).read_text())
    assert training["options"] == inner.TRAINING | {"chains": names}
    assert set(store) == set(training["weights"]) == {"sudoku-2", "maze-3x4", "sat-5x8"}
    assert set(store["sudoku-2"]) == {"hidden", "writes", "empty_cell", "no_place", "sound"}
    assert set(store["maze-3x4"]) == {"option", "move", "can_move", "enters"}
    assert json.loads((tmp_path / mine[2]).read_text()) == {"model": len(written.gx_weight)}
    assert kept == (
        files.weights.read_bytes(),
        files.training.read_text(),
        files.summary.read_text(),
    )
    # A second run has the chains: it trains nothing. `--all-chains` changes nothing here.
    run_shared("--all-chains")
    assert (len(calls["train"]), calls["compare"]) == (before[0] + 3, before[1] + 2)
    assert all(c.method == "shared" for known in inner.SHARED_CHAINS.values() for c in known)
    assert not any(c.method == "shared" for known in inner.CHAINS.values() for c in known)

    def refused(text, *arguments, plain=True):
        with pytest.raises(SystemExit):
            (run if plain else run_shared)(*arguments)
        assert text in capsys.readouterr().err

    def content():
        """Return the bytes of each file of the folder of the test."""
        found = sorted(path for path in tmp_path.rglob("*") if path.is_file())
        return {str(path.relative_to(tmp_path)): path.read_bytes() for path in found}

    # Copies of the files of the run with `--shared` with other names, and a file that a run
    # with `--train` left beside each file with facts: no refused run takes it away.
    theirs = [(tmp_path / name).read_bytes() for name in mine]
    for name, part in zip(("copy.npz", "copy.json"), theirs, strict=False):
        (tmp_path / name).write_bytes(part)
    (tmp_path / "left.json.new").write_bytes(theirs[1])
    (tmp_path / "plain.json.new").write_bytes(files.training.read_bytes())
    for name in ("training.json.new", "copy.json.new", "weights.npz.new", "copy.npz.new"):
        (tmp_path / name).write_text("left by a run")
    whole = content()
    assert kept[1] == whole["training.json"].decode() and theirs[1] == whole[mine[1]]
    # Facts say the method of each chain. A run does not read the facts of the other kind
    # of run. With `--train` it does not replace them: each file stays, and nothing trains.
    other = ("--weights-file", "copy.npz", "--training-file", "copy.json")
    for more in ((), ("--train",), ("--seed", "5"), ("--train", "--all-chains")):
        text = "The file `training.json` has the facts of a run without --shared. A run with"
        refused(text, "--shared", *more)
        text = "The file `copy.json` has the facts of a run with --shared. A run without"
        refused(text, *other, *more)
    # Facts that a run with `--train` left, with `.new` at the end of the name.
    left = ("--weights-file", "left.npz", "--training-file", "left.json", "--train")
    refused("The file `left.json.new` has the facts of a run with --shared.", *left)
    left = ("--weights-file", "plain.npz", "--training-file", "plain.json", "--train")
    text = "The file `plain.json.new` has the facts of a run without --shared."
    refused(text, *left, plain=False)
    # Facts of the other kind of run in the place of another file that the run writes.
    text = "The file `copy.json` has the facts of a run with --shared."
    refused(text, "--summary-file", "copy.json")
    refused(text, "--weights-file", "copy.json", "--train")
    refused(text, "--small", "--small-file", "copy.json")
    refused(text, "--small", "--small-weights-file", "copy.json")
    text = "The file `training.json` has the facts of a run without --shared."
    refused(text, "--summary-file", "training.json", plain=False)
    # A file that a run writes cannot have the name of a file of the other kind of run, or
    # this name with an end that the script gives to a file that is not whole yet.
    text = "A file of this run has the name of a file of the run without --shared"
    refused(text, "--summary-file", inner.WEIGHTS_FILE, plain=False)
    refused(text, "--weights-file", inner.TRAINING_FILE + ".new", "--train", plain=False)
    refused(text, "--training-file", inner.SUMMARY_FILE + ".part", plain=False)
    text = "A file of this run has the name of a file of the run with --shared"
    refused(text, "--summary-file", mine[0])
    refused(text, "--summary-file", str(tmp_path / mine[0]))
    refused(text, "--weights-file", mine[1] + ".new.part", "--train")
    refused(text, "--small", "--small-file", mine[1] + ".new")
    refused(text, "--small", "--small-weights-file", mine[2])
    # A link to a file of the other run, and a link at a name with one of the ends.
    (tmp_path / "link.json").symlink_to(tmp_path / mine[2])
    refused(text, "--summary-file", "link.json")
    (tmp_path / "link.json").unlink()
    (tmp_path / "out.json.new").symlink_to(tmp_path / mine[0])
    refused(text, "--summary-file", "out.json")
    (tmp_path / "out.json.new").unlink()
    # The base file is only read: this name passes, and there is no such file here.
    text = "There is no weights file of the trained rules."
    refused(text, "--base-file", inner.WEIGHTS_FILE, plain=False)
    assert content() == whole and (len(calls["train"]), calls["compare"]) == (
        before[0] + 3,
        before[1] + 2,
    )
    # A file that the work of a run does not write has no such check: the comparison does
    # not write the file of the small model, and the small model has no summary.
    run("--seed", "5", "--all-chains", "--small-file", mine[1])
    run("--small", "--summary-file", mine[2])
    capsys.readouterr()
    assert (len(calls["train"]), calls["compare"]) == (before[0] + 21, before[1] + 3)
    for name in ("left.json.new", "plain.json.new", "training.json.new", "copy.json.new"):
        (tmp_path / name).unlink()
    assert {name for name in content() if name.endswith(".new")} == {
        "weights.npz.new",
        "copy.npz.new",
    }

    # Which kind of run facts are of: a part that does not have the form of facts says
    # nothing, and the other parts still count. Facts with no chain say nothing.
    empty = {"options": {}, "weights": {"maze-3x4": {"seconds": 0, "chains": []}}}
    assert inner._kind(empty) is None and inner._kind({}) is None
    assert inner._kind([1]) is None and inner._kind({"weights": [1]}) is None
    assert inner._kind(json.loads(files.training.read_text())) == "plain"
    broken = json.loads(theirs[1])
    assert inner._kind(broken) == "shared"
    del broken["weights"]["maze-3x4"]["chains"]
    broken["weights"]["sat-5x8"]["chains"][0] = "values"
    assert inner._kind(broken) == "shared"
    # Facts from before the sources have no source: they have the teacher.
    for part in broken["weights"].values():
        for fact in part.get("chains", ()):
            if isinstance(fact, dict):
                assert fact.pop("source") == "teacher"
    assert inner._kind(broken) == "shared"
    del broken["weights"]["sudoku-2"], broken["weights"]["sat-5x8"]["chains"][1]
    assert inner._kind(broken) is None
    # A chain whose method or source is no text says nothing, and the others count.
    odd = {"weights": {"a": {"chains": [{"chain": "x", "source": ["answers"]}]}}}
    assert inner._kind(odd) is None
    odd["weights"]["a"]["chains"] += [{"chain": "y", "method": {"shared": 1}}]
    assert inner._kind(odd) is None
    odd["weights"]["a"]["chains"] += [{"chain": "z", "method": "shared"}]
    assert inner._kind(odd) == "shared"
    odd["weights"]["a"]["chains"] += [{"chain": "w", "method": "shared", "source": "answers"}]
    assert inner._kind(odd) == "answers"
    for name, part in (("none.json", None), ("text.json", "no facts"), ("facts.json", empty)):
        if part is not None:
            (tmp_path / name).write_text(part if isinstance(part, str) else json.dumps(part))
        assert inner._run_of(tmp_path / name) is None
    assert inner._run_of(tmp_path) is None and inner._run_of(tmp_path / "copy.npz") is None
    assert inner._run_of(tmp_path / "copy.json") == "shared"
    assert inner._run_of(files.training) == "plain"
    # `--train` replaces facts with no chain, and a file that is no facts, as before.
    for name in ("facts.json", "text.json"):
        run_shared("--weights-file", "new.npz", "--training-file", name, "--train")
        assert inner._run_of(tmp_path / name) == "shared"
        assert json.loads((tmp_path / name).read_text())["options"]["chains"] == names
    capsys.readouterr()
    assert (len(calls["train"]), calls["compare"]) == (before[0] + 27, before[1] + 5)

    # The facts of a chain with `small` have the sizes of the small model. The model of
    # these sizes itself can have none. Other sizes, and sizes for a chain with no `small`,
    # are not the training of the code.
    low = dataclasses.asdict(inner.SMALL_SIZES)
    chain = {chain.name: chain for chain in inner.SHARED_CHAINS["maze"]}["moves"]
    assert chain.small == inner.SMALL_SIZES == SIZE
    assert {chain.name: chain for chain in inner.SHARED_CHAINS["sat"]}["values"].small is None

    def with_small(name, sizes):
        facts = json.loads(theirs[1])
        facts["weights"][name]["chains"][0]["small"] = sizes
        (tmp_path / mine[1]).write_text(json.dumps(facts))

    with_small("maze-3x4", low)
    run_shared()
    text = "The chain moves of `maze-3x4` did not train with the sizes of the small model"
    for sizes in (low | {"rows": 2}, None, {}):
        with_small("maze-3x4", sizes)
        refused(text, plain=False)
    text = "The chain values of `sat-5x8` did not train with the sizes of the small model"
    for sizes in (low, None):
        with_small("sat-5x8", sizes)
        refused(text, plain=False)
    (tmp_path / mine[1]).write_bytes(theirs[1])
    run_shared()
    capsys.readouterr()
    assert (len(calls["train"]), calls["compare"]) == (before[0] + 27, before[1] + 7)
    # The experiment with a small model has the chains of `CHAINS`.
    refused("it has no run with --shared.", "--small", plain=False)
    assert (len(calls["train"]), calls["compare"]) == (before[0] + 27, before[1] + 7)

    # `--answers`: each chain of `ANSWER_CHAINS`. The method is "shared" in each of them,
    # and puzzles with their answers are the source of the chains of Sudoku. With no
    # argument for a file, the run has files of its own, and each other file stays.
    def run_answers(*more):
        monkeypatch.setattr("sys.argv", ["inner", "--answers", "--base-file", "base.npz", *more])
        inner.main()

    def refused_answers(text, *arguments):
        with pytest.raises(SystemExit):
            run_answers(*arguments)
        assert text in capsys.readouterr().err

    whole, before = content(), (len(calls["train"]), calls["compare"])
    run_answers()
    out = capsys.readouterr().out
    assert "sudoku writes (shared, from answers): solved, 0 of 10 examples wrong" in out
    assert "sudoku conflict (shared, from answers): solved, 0 of 10 examples wrong" in out
    assert "sudoku guess (shared, from answers): not solved, 3 of 10 examples wrong" in out
    assert "maze moves (shared): solved, 0 of 10 examples wrong" in out
    assert names == {task: [c.name for c in inner.ANSWER_CHAINS[task]] for task in trained.TASKS}
    assert [call[:2] for call in calls["train"][before[0] :]] == [
        ("sudoku-2", names["sudoku"]),
        ("maze-3x4", names["maze"]),
        ("sat-5x8", names["sat"]),
    ]
    assert calls["train"][-1][2] == inner.TRAINING
    assert calls["methods"][-3:] == [["shared"] * 3, ["shared"], ["shared"] * 2]
    sources = [["answers"] * 3, ["teacher"], ["teacher"] * 2]
    assert calls["sources"][-3:] == sources
    assert not any("answers" in sources for sources in calls["sources"][:-3])
    own = [inner.ANSWERS_WEIGHTS_FILE, inner.ANSWERS_TRAINING_FILE, inner.ANSWERS_SUMMARY_FILE]
    assert own == [f"results/inner/answers_{end}" for end in ends]
    assert {kind: files for kind, (_, files) in inner.RUNS.items()} == {
        "plain": (inner.WEIGHTS_FILE, inner.TRAINING_FILE, inner.SUMMARY_FILE),
        "shared": tuple(mine),
        "answers": tuple(own),
    }
    store = trained.load(tmp_path / own[0])
    training = json.loads((tmp_path / own[1]).read_text())
    assert training["options"] == inner.TRAINING | {"chains": names}
    assert set(store) == set(training["weights"]) == {"sudoku-2", "maze-3x4", "sat-5x8"}
    assert set(store["sudoku-2"]) == {"hidden", "writes", "empty_cell", "no_place", "sound"}
    assert json.loads((tmp_path / own[2]).read_text()) == {"model": len(written.gx_weight)}
    assert inner._kind(training) == "answers" == inner._run_of(tmp_path / own[1])
    after = content()
    assert set(after) - set(whole) == set(own) and all(after[name] == whole[name] for name in whole)
    # A second run has the chains: it trains nothing. `--all-chains` changes nothing here.
    run_answers("--all-chains")
    assert (len(calls["train"]), calls["compare"]) == (before[0] + 3, before[1] + 2)
    # The run is one of its own, and the small model has none.
    refused_answers("--answers is a run of its own", "--shared")
    refused_answers("it has no run with --answers.", "--small")
    # The chains of Sudoku make their examples from these states: they need one.
    refused_answers("one of the two must be 1 or more.", "--random", "0", "--few", "0", "--train")
    text = "--searches must be 1,915,997 or less."
    refused_answers(text, "--searches", "1915998", "--train")
    # Each kind of run reads only the facts of its own kind, and replaces no other facts.
    (tmp_path / "theirs.json").write_bytes(after[own[1]])
    (tmp_path / "theirs.json.new").write_bytes(after[own[1]])
    other = ("--weights-file", "theirs.npz", "--training-file", "theirs.json")
    for more in ((), ("--train",)):
        text = "The file `theirs.json` has the facts of a run with --answers. A run without this"
        refused(f"{text} option does not read it", *other, *more)
        text = "The file `theirs.json` has the facts of a run with --answers. A run with --shared"
        refused(f"{text} does not read it", *other, *more, plain=False)
        text = "The file `copy.json` has the facts of a run with --shared. A run with --answers"
        refused_answers(text, "--weights-file", "copy.npz", "--training-file", "copy.json", *more)
        text = "The file `training.json` has the facts of a run without --answers and without"
        text += " --shared. A run with --answers does not read it"
        refused_answers(text, "--weights-file", "w.npz", "--training-file", "training.json", *more)
    left = ("--weights-file", "theirs.npz", "--training-file", "other.json", "--summary-file")
    text = "The file `theirs.json.new` has the facts of a run with --answers."
    refused(text, *left, "theirs.json.new")
    (tmp_path / "theirs.json").unlink()
    refused(text, "--weights-file", "theirs.npz", "--training-file", "theirs.json", "--train")
    (tmp_path / "theirs.json.new").unlink()
    # A run writes a file with `.part` at the end of its name first: facts of another
    # kind of run that a run left there are not replaced.
    (tmp_path / "theirs.json.part").write_bytes(after[own[1]])
    text = "The file `theirs.json.part` has the facts of a run with --answers."
    refused(text, "--weights-file", "theirs.npz", "--training-file", "theirs.json")
    (tmp_path / "theirs.json.part").rename(tmp_path / "theirs.json.new.part")
    text = "The file `theirs.json.new.part` has the facts of a run with --answers."
    left = ("--weights-file", "theirs.npz", "--training-file", "theirs.json", "--train")
    refused(text, *left, plain=False)
    (tmp_path / "theirs.json.new.part").unlink()
    # A file that a run writes cannot have the name of a file of another kind of run.
    text = "A file of this run has the name of a file of the run with --answers"
    refused(text, "--summary-file", own[0])
    refused(text, "--weights-file", own[1] + ".new", "--train", plain=False)
    refused(text, "--small", "--small-file", own[2] + ".part")
    text = "A file of this run has the name of a file of the run with --shared"
    refused_answers(text, "--summary-file", mine[0])
    text = "A file of this run has the name of a file of the run without --answers and without"
    refused_answers(f"{text} --shared", "--training-file", inner.SUMMARY_FILE + ".new")
    # The source of a chain in the facts must be its source in the code.
    kept = (tmp_path / own[1]).read_bytes()

    def with_source(chain, source, model="sudoku-2"):
        facts = json.loads(kept)
        for fact in facts["weights"][model]["chains"]:
            if fact["chain"] in chain:
                fact.pop("source") if source is None else fact.update(source=source)
        (tmp_path / own[1]).write_text(json.dumps(facts))

    for source in ("teacher", None):
        with_source(("writes",), source)
        text = "The chain writes of `sudoku-2` has the source `teacher` in the file with the"
        refused_answers(f"{text} facts, and the source `answers` in the code. Train again with")
    for source in ("teacher", None):
        with_source(("guess",), source)
        text = "The chain guess of `sudoku-2` has the source `teacher` in the file with the"
        refused_answers(f"{text} facts, and the source `answers` in the code. Train again with")
    with_source(("moves",), "answers", "maze-3x4")
    text = "The chain moves of `maze-3x4` has the source `answers` in the file with the facts"
    refused_answers(f"{text}, and the source `teacher` in the code.")
    # With no chain of the source "answers", these are the facts of a run with --shared.
    with_source(("guess", "writes", "conflict"), None)
    assert inner._run_of(tmp_path / own[1]) == "shared"
    refused_answers(f"The file `{own[1]}` has the facts of a run with --shared.")
    (tmp_path / own[1]).write_bytes(kept)
    run_answers()
    capsys.readouterr()
    assert (len(calls["train"]), calls["compare"]) == (before[0] + 3, before[1] + 3)
    assert content() == after


def weights(line):
    """Return the weights of a neuron that are not 0: a dictionary from the column."""
    return {int(place): int(line[place]) for place in np.flatnonzero(line)}


def test_the_saved_weights_of_the_script():
    """The weights file of the repository gives fresh examples exactly."""
    store = trained.load(REPO_DIR / inner.WEIGHTS_FILE)
    training = json.loads((REPO_DIR / inner.TRAINING_FILE).read_text())
    assert set(store) == {"sudoku-3", "sat-50x240"}
    guess = {"counters", "kinds", "pick_pair", "pick_open", "branch"}
    assert set(store["sudoku-3"]) == {"hidden", "writes", "empty_cell", "no_place", "sound"} | guess
    assert set(store["sat-50x240"]) == {"free", "force", "pick", "empty", "sound"}
    # The mazes of 31 by 31 of the comparison need a second model: the script trains no chain
    # for it either.
    assert set(training["weights"]) == {"sudoku-3", "maze-16x16", "maze-31x31", "sat-50x240"}
    chains = {task: list(inner.SCRIPT[task]) for task in trained.TASKS}
    assert training["options"] == inner.TRAINING | {"chains": chains}
    assert chains == {
        "sudoku": ["writes", "conflict", "guess"],
        "maze": [],
        "sat": ["values", "conflict"],
    }
    size = shared.Sizes(3, **shared.BASE)
    model = shared.build(**shared.BASE)
    for task in ("sudoku", "sat"):
        facts = training["weights"][trained.key(task, size)]["chains"]
        assert [fact["chain"] for fact in facts] == chains[task]
        blocks = store[trained.key(task, size)]
        states = inner.states_of(task, size, 10, 1500, 1500, 71)
        for fact in facts:
            chain = chain_of(task, fact["chain"])
            assert fact["method"] == chain.method
            assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
            assert fact["in_use"] == fact["places"]
            assert set(fact["weights"]) == {*chain.inner, *chain.taught}
            for name, count in fact["weights"].items():
                assert count == np.count_nonzero(blocks[name])
            layout = inner.Layout(task, chain, inner.sizes_of(model, task))
            given, targets = inner.examples(layout, states)
            assert inner.wrong(layout, layout.join(blocks), given, targets, "cpu") == 0
    methods = {
        (fact["task"], fact["chain"]): fact["method"]
        for part in training["weights"].values()
        for fact in part["chains"]
    }
    assert methods == {
        ("sudoku", "writes"): "descent",
        ("sudoku", "conflict"): "build",
        ("sudoku", "guess"): "derive",
        ("sat", "values"): "descent",
        ("sat", "conflict"): "build",
    }
    assert training["weights"]["maze-16x16"]["chains"] == []
    assert training["weights"]["maze-31x31"]["chains"] == []
    # The numbers of the README: the rule neurons of the model, and those in inner blocks.
    counts = collections.Counter()
    for task in trained.TASKS:
        inside = {name for chain in inner.CHAINS[task] for name in chain.inner}
        for block in trained.BLOCKS[task]:
            count = len(trained.neurons(model, task, block)[0])
            counts["rule"] += count
            counts["inner"] += count if block.name in inside else 0
    assert counts == {"rule": 9119, "inner": 5335}
    assert training["weights"]["maze-31x31"]["chains"] == []

    # Each learned inner neuron has the weights of a hand-written neuron, in another place.
    learned = report.learned_of(store, size)
    counts = (("sudoku", "hidden", 2187), ("sat", "free", 50), ("sat", "empty", 240))
    for task, name, count in counts:
        hand = trained.hand(model, task, block_of(task, name))
        assert learned[task, name].shape == hand.shape == (count, hand.shape[1])
        assert lines(learned[task, name]) == lines(hand)
        assert ((learned[task, name] != hand).any(axis=1)).sum() > count * 0.9
    # The places of `empty_cell` and `no_place` are one pool: the detectors of the two kinds
    # are in the places of both blocks.
    names = ("empty_cell", "no_place")
    both = np.concatenate([learned["sudoku", name] for name in names])
    hands = [trained.hand(model, "sudoku", block_of("sudoku", name)) for name in names]
    hand = np.concatenate(hands)
    assert both.shape == hand.shape == (81 + 243, 729 + 1)
    assert lines(both) == lines(hand)
    assert (both != hand).any(axis=1).sum() == 323
    cells = set(lines(hands[0]))
    assert 0 < sum(line in cells for line in lines(learned["sudoku", "no_place"])) < 81
    assert training["weights"]["sudoku-3"]["chains"][1]["detectors"] == 324
    assert training["weights"]["sat-50x240"]["chains"][1]["detectors"] == 240
    table = report.same_table(model, learned)
    assert "| Sudoku | `hidden` | 2,187 | 2,187 | 2,187 | 0 |" in table
    assert "| Sudoku | `empty_cell` and `no_place` | 324 | 324 | 324 | 1 |" in table
    assert "| SAT | `free` | 50 | 50 | 50 | 0 |" in table
    assert "| SAT | `empty` | 240 | 240 | 240 | 0 |" in table

    # The chain `guess`: the method `derive` finds the 81 cells and the setting of the small
    # model, and the rule is the hand-written one with small differences.
    fact = training["weights"]["sudoku-3"]["chains"][2]
    assert fact["chain"] == "guess" and fact["groups"] == 81 and "failed" not in fact
    assert (fact["asked"], fact["made"], fact["settings"]) == (437_548, 263_898, 1)
    setting = {"cost": 8, "counters": [[1, -2], [1, -1]], "kinds": [[-2, 1], [-1, 1]]}
    assert fact["setting"] == setting and fact["rounds"] == [0] and fact["seconds"] < 60
    assert "| Sudoku | `counters` | 162 | 162 | 162 | 0 |" in table
    assert report.place_table(model, learned, "sudoku", "guess").splitlines()[2:] == [
        "| `counters` | 162 | 162 | 1,620 | 1,620 | 0 |",
        "| `kinds` | 162 | 162 | 324 | 324 | 0 |",
        "| `pick_pair` | 81 | 81 | 3,321 | 3,321 | 81 |",
        "| `pick_open` | 81 | 81 | 7,463 | 9,882 | 2 |",
        "| `branch` | 729 | 648 | 4,941 | 5,832 | 567 |",
    ]
    names = ("counters", "kinds", "pick_open", "branch")
    hand = {name: trained.hand(model, "sudoku", block_of("sudoku", name)) for name in names}
    mine = {name: learned["sudoku", name] for name in names}
    swapped = np.concatenate([hand["counters"][81:], hand["counters"][:81]])
    assert (mine["counters"] == swapped).all()
    more = 0
    for cell in range(81):
        assert weights(mine["kinds"][cell]) == {cell: -2, 81 + cell: 1}
        assert weights(hand["kinds"][cell]) == {cell: 1, 81 + cell: -9}
        assert weights(mine["kinds"][81 + cell]) == {cell: -1, 81 + cell: 1}
        # A `pick_open` neuron has each weight that its rule needs, and a part of the other
        # weights of the hand-written neuron: from a cell with 2 candidates before its own.
        needed = {cell: 1} | {before: -1 for before in range(cell)}
        needed |= {81 + later: -1 for later in range(cell, 81)}
        line = weights(mine["pick_open"][cell])
        assert needed.items() <= line.items() <= weights(hand["pick_open"][cell]).items()
        more += len(line) - len(needed)
    assert more == 821
    for digit in range(7):
        assert (mine["branch"][digit::9] == hand["branch"][digit::9]).all()
    extra = mine["branch"][7::9] - hand["branch"][7::9]
    assert all(weights(extra[cell]) == {9 * cell + 8: 1, 891: -1} for cell in range(81))
    assert not mine["branch"][8::9].any() and hand["branch"][8::9].any(axis=1).all()

    # The model with these weights makes the guesses of the programs on some made-up problems.
    base = trained.load(REPO_DIR / trained.WEIGHTS_FILE)
    full = inner.inner_model(store, base, **shared.BASE)
    assert shared.sizes(full) == size
    other = trained.trained_model(base, **shared.BASE)
    # The chain `guess` has fewer weights than the blocks of the other training: 17,669.
    assert sum(fact["weights"].values()) == 17_669
    assert len(other.gx_weight) - len(full.gx_weight) == 1996 and edges(full) != edges(other)
    fast = FastKernel(full)
    clues = random_clues(random_solutions(4, 73), 74, smallest=24, largest=40)
    answers = np.stack([search(line)[0] for line in clues])
    counts = shared.compare_puzzles(fast, FastKernel(circuit.build()), clues, answers, 4, LIMIT)
    assert counts["solved"] == counts["same_as_alone"] == counts["same_guesses"] == 4
    counts = shared.compare_mazes(fast, maze.random_mazes(40, 16, 16, seed=75), LIMIT)
    assert counts["same_answer"] == counts["same_moves"] == 40
    formulas = sat.random_formulas(40, 20, 60, 100, seed=76)
    counts = shared.compare_formulas(fast, formulas, LIMIT)
    assert counts["same_answer"] == counts["same_guesses"] == 40 and counts["solvable"] > 5


def made_summary():
    """A made-up summary of a comparison on a sample, with no difference."""
    sudoku = {"puzzles": 8, "stopped": 8, "solved": 8, "same_as_alone": 8}
    sudoku |= {"compared_guesses": 5, "same_guesses": 5}
    mazes = {"kind": "random walls", "maze_rows": 3, "maze_columns": 4, "mazes": 12}
    mazes |= {"stopped": 12, "same_answer": 12, "same_moves": 12, "rounds_max": 300}
    formulas = {"kind": "mixed", "formula_variables": 3, "formulas": 6, "stopped": 6}
    formulas |= {"same_answer": 6, "same_guesses": 6, "satisfied": 4, "solvable": 4}
    formulas |= {"rounds_max": 500}
    whole = {"share": 0.4, "seed": 0, "puzzles": 20, "mazes": [30], "formulas": [15]}
    summary = {"sample": whole, "sudoku": sudoku, "mazes": {"sets": [mazes]}}
    return summary | {"formulas": {"sets": [formulas]}}


def test_the_texts_of_a_comparison_on_a_sample():
    summary = made_summary()
    text = report.sample_text(summary)
    assert "weights: 40% of the puzzles, and 40% of each set of mazes and of formulas." in text
    assert "- **Sudoku.** 8 of the 20 puzzles. The model stops by itself with the correct" in text
    assert "solution on **8** of them. On **8** the run ends as the run of the" in text
    assert "For 5 puzzles, each guess was compared" in text and "order on **5**." in text
    assert "- **Mazes.** 12 of the 30 mazes." in text and "same order on **12** of them" in text
    assert "- **SAT.** 6 of the 15 formulas." in text and "order on **6** of them." in text
    # A small share keeps its digits: it is not "0%".
    for share, shown in ((0.001, "0.1%"), (0.0005, "0.05%"), (1.0, "100%"), (0.125, "12.5%")):
        small = made_summary()
        small["sample"]["share"] = share
        assert f"weights: {shown} of the puzzles, and {shown} of each set" in (
            report.sample_text(small)
        )
    assert "- 18 of the 18 runs of a maze or of a formula stop by themselves." in text
    assert "The longest one has 500 rounds." in text
    assert text.endswith(
        "- The comparison finds no difference in the sample. It says nothing of a problem "
        "that is not in the sample."
    )
    assert "NOT" not in text
    table = report.sample_table(summary).splitlines()
    assert table[0] == "| Set | Number | Count |" and len(table) == 2 + 6 + 3 + 3
    assert table[2] == "| Sudoku | puzzles of `train.csv` | 20 |"
    assert table[3] == "|  | puzzles of the sample | 8 |"
    assert table[8] == "| Mazes of 3 by 4, random walls | mazes of the set | 30 |"
    assert table[9:11] == [
        "|  | mazes of the sample | 12 |",
        "|  | the moves of the program in the same order | 12 |",
    ]
    assert table[11] == "| Formulas with 3 variables, mixed | formulas of the set | 15 |"
    assert table[13] == "|  | the guesses of the program in the same order | 6 |"
    # Each difference is in the text.
    for part, name in (
        ("sudoku", "stopped"),
        ("sudoku", "solved"),
        ("sudoku", "same_as_alone"),
        ("sudoku", "same_guesses"),
        ("mazes", "stopped"),
        ("mazes", "same_answer"),
        ("mazes", "same_moves"),
        ("formulas", "stopped"),
        ("formulas", "same_answer"),
        ("formulas", "same_guesses"),
        ("formulas", "satisfied"),
    ):
        other = made_summary()
        place = other[part] if part == "sudoku" else other[part]["sets"][0]
        place[name] -= 1
        text = report.sample_text(other)
        assert text.endswith("**The comparison finds a difference: NOT each run is the run of "
                             "the program.**"), (part, name)
        assert "finds no difference" not in text


def test_the_saved_counts_of_the_script():
    """The files of the repository say what the comparison on a random sample found. On
    each maze and each formula of the sample, the model with inner neurons makes the moves
    and the guesses of the program. On each puzzle of the sample, its run ends as the run of
    the hand-written model for Sudoku alone, and on the first `shared.EVENTS` of them, each
    guess is the guess of the program."""
    summary = json.loads((REPO_DIR / inner.SUMMARY_FILE).read_text())
    by_hand = json.loads((REPO_DIR / shared.SUMMARY_FILE).read_text())
    whole = summary["sample"]
    assert whole["share"] == inner.SAMPLE and whole["seed"] == shared.SAMPLE_SEED
    # The sets before the draw are the sets of the comparison of the hand-written model.
    assert whole["puzzles"] == by_hand["sudoku"]["puzzles"] == 3_831_994
    assert whole["mazes"] == [part["mazes"] for part in by_hand["mazes"]["sets"]]
    assert whole["formulas"] == [part["formulas"] for part in by_hand["formulas"]["sets"]]
    part = summary["sudoku"]
    assert part["puzzles"] == part["stopped"] == part["solved"] == part["same_as_alone"]
    assert part["puzzles"] == len(shared.sample(whole["puzzles"], inner.SAMPLE, 0)) == 191_600
    assert part["compared_guesses"] == part["same_guesses"] == shared.EVENTS
    assert [part["mazes"] for part in summary["mazes"]["sets"]] == [5000, 5000, 1000, 100]
    for part in summary["mazes"]["sets"]:
        assert part["mazes"] == part["stopped"] == part["same_answer"] == part["same_moves"]
    counts = [part["formulas"] for part in summary["formulas"]["sets"]]
    assert counts == [5000, 2500, 500, 100, 5000]
    for part in summary["formulas"]["sets"]:
        assert part["formulas"] == part["stopped"] == part["same_answer"] == part["same_guesses"]
        assert part["satisfied"] == part["solvable"]
    # Each set is the set of the comparison of the hand-written model, with its own draw: the
    # kind and the sizes of its problems, the seed, the sizes of its model, and the count.
    number = 0
    for name, fields in (
        ("mazes", ("kind", "maze_rows", "maze_columns")),
        ("formulas", ("kind", "formula_variables", "least", "most")),
    ):
        assert summary[name]["seed"] == by_hand[name]["seed"]
        assert len(summary[name]["sets"]) == len(by_hand[name]["sets"])
        for part, other in zip(summary[name]["sets"], by_hand[name]["sets"], strict=True):
            number += 1
            for field in (*fields, "order", "rows", "columns", "variables", "clauses", "neurons"):
                assert part[field] == other[field], (name, number, field)
            assert part[name] == len(shared.sample(other[name], inner.SAMPLE, number))
    assert summary["base"]["neurons"] == by_hand["base"]["neurons"]
    # The summary is the summary of the model with the saved weights: the numbers of its
    # graphs are those of this model. The learned chain `guess` has fewer weights than the
    # hand-written one, so a summary from before this chain has another number of edges.
    store = trained.load(REPO_DIR / inner.WEIGHTS_FILE)
    base = trained.load(REPO_DIR / trained.WEIGHTS_FILE)
    model = inner.inner_model(store, base, **shared.BASE)
    assert summary["base"] == shared._facts(model)
    assert summary["base"]["gx_edges"] == len(model.gx_weight) == 270_683
    # The mazes of 31 by 31 have their own model.
    assert summary["mazes"]["sets"][3]["rows"] == 31 > summary["base"]["rows"]
    text = report.sample_text(summary)
    assert "NOT" not in text and "The comparison finds no difference in the sample." in text
    assert "weights: 5% of the puzzles, and 5% of each set of mazes and of formulas." in text
    assert "- **Sudoku.** 191,600 of the 3,831,994 puzzles." in text
    assert "- **Mazes.** 11,100 of the 222,000 mazes." in text
    assert "- **SAT.** 13,100 of the 262,000 formulas." in text
    assert "- 24,200 of the 24,200 runs of a maze or of a formula stop by themselves." in text
    table = report.sample_table(summary)
    assert "| Mazes of 31 by 31, corridors | mazes of the set | 2,000 |" in table
    assert "| Formulas with 50 variables, 3 literals | formulas of the set | 2,000 |" in table


def test_the_saved_run_of_the_method_shared(tmp_path):
    """The files of the run of the script with `--shared`. Each chain of each task has the
    method "shared" there, and the training solved each of them: in the model of this run,
    each block of a chain has the weights of this run, and each other block the weights of
    `trained.py`. The weights give fresh examples exactly, those of two states too, the
    model with them makes the guesses and the moves of the programs on some made-up
    problems, and the comparison on the random sample found no difference."""
    files = (REPO_DIR / inner.SHARED_WEIGHTS_FILE, REPO_DIR / inner.SHARED_TRAINING_FILE)
    store, training = inner._stored(*files, inner.SHARED_CHAINS)
    assert training == json.loads(files[1].read_text())
    # The chain of the maze trained with the sizes of a small model, for both of its models:
    # facts that do not say this are not the facts of this training.
    for name, sizes in (("maze-31x31", None), ("maze-16x16", {"rows": 4}), ("sudoku-3", {})):
        changed = json.loads(files[1].read_text())
        fact = changed["weights"][name]["chains"][0]
        if sizes is None:
            del fact["small"]
        else:
            fact["small"] = dataclasses.asdict(SIZE) | sizes
        (tmp_path / "facts.json").write_text(json.dumps(changed))
        with pytest.raises(shared.WrongArgument, match="the sizes of the small model"):
            inner._stored(files[0], tmp_path / "facts.json", inner.SHARED_CHAINS)
    # Without the chains of the run, the check is the one of the run without `--shared`.
    with pytest.raises(shared.WrongArgument, match="has the method `shared` in the file"):
        inner._stored(*files)
    summary = json.loads((REPO_DIR / inner.SHARED_SUMMARY_FILE).read_text())
    chains = {task: [chain.name for chain in inner.SHARED_CHAINS[task]] for task in trained.TASKS}
    assert training["options"] == inner.TRAINING | {"chains": chains}
    assert chains == {
        "sudoku": ["guess", "writes", "conflict"],
        "maze": ["moves"],
        "sat": ["values", "conflict"],
    }
    # The mazes of 31 by 31 of the comparison have a second model, with its own chain.
    assert set(store) == set(training["weights"])
    assert set(store) == {"sudoku-3", "maze-16x16", "maze-31x31", "sat-50x240"}
    size = shared.Sizes(3, **shared.BASE)
    large = dataclasses.replace(size, rows=31, columns=31)
    trainings = {}
    for task, one in (("sudoku", size), ("maze", size), ("maze", large), ("sat", size)):
        model = shared.build(one.rows, one.columns, one.variables, one.clauses, one.order)
        name = trained.key(task, one)
        facts, blocks = training["weights"][name]["chains"], store[name]
        assert [fact["chain"] for fact in facts] == chains[task]
        every = {n for chain in inner.SHARED_CHAINS[task] for n in (*chain.inner, *chain.taught)}
        assert set(blocks) == every == inner.solved(training, name)
        states = inner.states_of(task, one, 10, 1500, 1500, 71)
        for fact, chain in zip(facts, inner.SHARED_CHAINS[task], strict=True):
            assert fact["method"] == "shared" and fact["exact"] and "failed" not in fact
            assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
            assert ("test_two_states" in fact) == bool(chain.late)
            assert fact["tried"][-1]["fits"] and fact["tried"][-1]["wrong"] == 0
            earlier = fact["tried"][:-1]
            assert not any(tried.get("wrong") == 0 and tried["fits"] for tried in earlier)
            # Each training of a chain has other random weights: the seeds 0, 1000, ...
            assert [tried["seed"] for tried in fact["tried"]] == [0, 1000][: len(fact["tried"])]
            # A chain with `small` trained with the sizes of the small model.
            assert ("small" in fact) == (chain.small is not None)
            assert fact.get("small", dataclasses.asdict(SIZE)) == dataclasses.asdict(SIZE)
            assert set(fact["weights"]) == {*chain.inner, *chain.taught}
            for block, count in fact["weights"].items():
                assert count == np.count_nonzero(blocks[block])
            layout = inner.Layout(task, chain, inner.sizes_of(model, task)).narrow()
            given, targets = inner.examples(layout, states)
            assert inner.wrong(layout, layout.join(blocks), given, targets, "cpu") == 0
            count = len(next(iter(given.values())))
            if chain.late:
                # Examples of one state do not show each rule of a block of `late`: the
                # weights are right in examples of two states too, saved and fresh.
                assert fact["test_two_states"] > 0 and fact["test_two_states_wrong"] == 0
                given, targets = inner.two_states(task, layout, states, one, seed=72)
                assert len(next(iter(given.values()))) == count > 3000
                # The second state is not the first one in most of the examples.
                later = [name for name in given if name == inner.later("cand")]
                assert later and set(targets) == set(chain.late)
                equal = (given["cand"] == given[later[0]]).all(axis=1)
                assert 0 < equal.sum() < count / 2
                assert inner.wrong(layout, layout.join(blocks), given, targets, "cpu") == 0
            trainings[name, chain.name] = len(fact["tried"])
    # The trainings of each chain: the chain of the maze needed a second one, for each of
    # its two models.
    assert trainings == {
        ("sudoku-3", "guess"): 1,
        ("sudoku-3", "writes"): 1,
        ("sudoku-3", "conflict"): 1,
        ("maze-16x16", "moves"): 2,
        ("maze-31x31", "moves"): 2,
        ("sat-50x240", "values"): 1,
        ("sat-50x240", "conflict"): 1,
    }
    assert [chain.name for chain in inner.SHARED_CHAINS["sudoku"] if chain.late] == ["guess"]
    # The rule neurons of the model of the comparison: those of the blocks of a chain have
    # the weights of this run, and the others have the weights of `trained.py`.
    model = shared.build(**shared.BASE)
    counts = collections.Counter()
    for task in trained.TASKS:
        for block in trained.BLOCKS[task]:
            inside = block.name in store[trained.key(task, size)]
            counts["chain" if inside else "other"] += len(trained.neurons(model, task, block)[0])
    assert counts == {"chain": 8187, "other": 932}

    # The two models of the comparison, block by block: a block of a chain has the weights
    # of this run, and another block has the weights of `trained.py`.
    base = trained.load(REPO_DIR / trained.WEIGHTS_FILE)
    full = inner.inner_model(store, base, **shared.BASE)
    wide = inner.inner_model(store, base, **(shared.BASE | {"rows": 31, "columns": 31}))
    counts, same = collections.Counter(), set()
    for one, wired in ((size, full), (large, wide)):
        for task in trained.TASKS:
            name = trained.key(task, one)
            for block in trained.BLOCKS[task]:
                mine, other = store[name].get(block.name), base[name][block.name]
                table = other if mine is None else mine
                inside = trained.hand(wired, task, block)
                assert inside.shape == table.shape and (inside == table).all(), (name, block.name)
                counts[one.rows, "chain" if mine is not None else "other"] += len(table)
                if mine is not None and mine.shape == other.shape and (mine == other).all():
                    same.add((name, block.name))
    assert counts[16, "chain"] == 8187 and counts[16, "other"] == 932
    assert counts[31, "chain"] == 8187 - 2048 - 513 + 7688 + 1923 and counts[31, "other"] == 932
    # For 7 of the 23 tables of the run, the two trainings gave the same table: the check
    # above cannot say which store such a block is from, and both give the same model. Each
    # block of the chain `conflict` of SAT is one of them.
    assert sum(len(blocks) for blocks in store.values()) == 23
    assert same == {
        *(("sudoku-3", block) for block in ("pick_pair", "branch", "sound")),
        *(("sat-50x240", block) for block in ("free", "force", "empty", "sound")),
    }

    # The model with these weights makes the guesses of the programs on some made-up problems.
    other = inner.inner_model(trained.load(REPO_DIR / inner.WEIGHTS_FILE), base, **shared.BASE)
    assert shared.sizes(full) == size and edges(full) != edges(other)
    assert edges(full) != edges(trained.trained_model(base, **shared.BASE))
    assert summary["base"] == shared._facts(full)
    fast = FastKernel(full)
    clues = random_clues(random_solutions(4, 73), 74, smallest=24, largest=40)
    answers = np.stack([search(line)[0] for line in clues])
    counts = shared.compare_puzzles(fast, FastKernel(circuit.build()), clues, answers, 4, LIMIT)
    assert counts["solved"] == counts["same_as_alone"] == counts["same_guesses"] == 4
    counts = shared.compare_mazes(fast, maze.random_mazes(40, 16, 16, seed=75), LIMIT)
    assert counts["same_answer"] == counts["same_moves"] == 40
    formulas = sat.random_formulas(40, 20, 60, 100, seed=76)
    counts = shared.compare_formulas(fast, formulas, LIMIT)
    assert counts["same_answer"] == counts["same_guesses"] == 40 and counts["solvable"] > 5
    counts = shared.compare_mazes(FastKernel(wide), maze.corridor_mazes(4, 31, 31, seed=77), LIMIT)
    assert counts["same_answer"] == counts["same_moves"] == 4

    # The counts of the comparison: the problems are those of the run without `--shared`
    # (the sample, and for each set of mazes and of formulas the seed, the kind and the
    # sizes), and no count differs from the number of the problems. The two models are
    # not the same: the numbers of their graphs differ. Each other number of a set is
    # the number of the run without `--shared`, the largest numbers of rounds too.
    plain = json.loads((REPO_DIR / inner.SUMMARY_FILE).read_text())
    assert summary["sample"] == plain["sample"] and summary["sample"]["share"] == inner.SAMPLE
    graph = {"gx_edges", "x_active", "y_active", "seconds"}
    for name in ("mazes", "formulas"):
        assert summary[name]["seed"] == plain[name]["seed"]
        assert set(summary[name]) == set(plain[name]) == {"seed", "sets"}
        for part, other in zip(summary[name]["sets"], plain[name]["sets"], strict=True):
            differs = {field for field in part if part[field] != other[field]}
            assert set(part) == set(other) and "gx_edges" in differs and differs <= graph
    part, other = summary["sudoku"], plain["sudoku"]
    assert set(part) == set(other)
    assert {field for field in part if part[field] != other[field]} <= graph
    part = summary["sudoku"]
    assert part["puzzles"] == part["stopped"] == part["solved"] == part["same_as_alone"] == 191_600
    assert part["compared_guesses"] == part["same_guesses"] == shared.EVENTS
    assert [part["mazes"] for part in summary["mazes"]["sets"]] == [5000, 5000, 1000, 100]
    for part in summary["mazes"]["sets"]:
        assert part["mazes"] == part["stopped"] == part["same_answer"] == part["same_moves"]
    counts = [part["formulas"] for part in summary["formulas"]["sets"]]
    assert counts == [5000, 2500, 500, 100, 5000]
    for part in summary["formulas"]["sets"]:
        assert part["formulas"] == part["stopped"] == part["same_answer"] == part["same_guesses"]
        assert part["satisfied"] == part["solvable"]
    assert summary["mazes"]["sets"][3]["rows"] == 31 > summary["base"]["rows"]
    text = report.sample_text(summary)
    assert "NOT" not in text and "The comparison finds no difference in the sample." in text
    assert "- 24,200 of the 24,200 runs of a maze or of a formula stop by themselves." in text


# The count of the cost of a first guess in the saved run with `--answers`.
COST_OF_THE_SAVED_RUN = {
    "puzzles": 200,
    "guesses": 40350,
    "few_clues": False,
    "kept": 40076,
    "states": 400,
    "first_guesses": 4780,
    "capped": 0,
    "pair": 1.0776,
    "more": 1.6211,
    "gap": -0.5173,
    "error": 0.0207,
    "first": "pair",
    "check": {
        "puzzles": 200,
        "guesses": 45950,
        "few_clues": False,
        "kept": 45694,
        "states": 400,
        "first_guesses": 4785,
        "capped": 0,
        "pair": 1.0963,
        "more": 1.6151,
        "gap": -0.5014,
        "error": 0.0217,
        "first": "pair",
        "choice_states": 0,
    },
    "choice_states": 0,
}


def test_the_saved_run_with_answers_as_a_source(monkeypatch):
    """The files of the run of the script with `--answers`. Each chain has the method
    "shared", and the three chains of Sudoku have puzzles and their answers as the source
    of their examples. The training solved each chain. The three chains are right in each
    example of the teacher, which their training did not read, and in fresh examples of
    the teacher and of their own source. The weights of the two rule chains are those of
    the run with `--shared`, with the neurons for a hidden single in other places. The
    chain `guess` has other whole numbers in its two pick tables. The comparison found no
    difference in the sample."""
    files = (REPO_DIR / inner.ANSWERS_WEIGHTS_FILE, REPO_DIR / inner.ANSWERS_TRAINING_FILE)
    store, training = inner._stored(*files, inner.ANSWER_CHAINS)
    assert training == json.loads(files[1].read_text()) and inner._kind(training) == "answers"
    # The files are those of no other kind of run, and the files of the run with `--shared`
    # are not those of this run.
    with pytest.raises(shared.WrongArgument, match="guess .* has the source `answers` in the"):
        inner._stored(*files, inner.SHARED_CHAINS)
    with pytest.raises(shared.WrongArgument, match="has the method `shared` in the file"):
        inner._stored(*files)
    others = (REPO_DIR / inner.SHARED_WEIGHTS_FILE, REPO_DIR / inner.SHARED_TRAINING_FILE)
    with pytest.raises(shared.WrongArgument, match="guess .* has the source `teacher` in the"):
        inner._stored(*others, inner.ANSWER_CHAINS)
    chains = {task: [chain.name for chain in inner.ANSWER_CHAINS[task]] for task in trained.TASKS}
    assert training["options"] == inner.TRAINING | {"chains": chains}
    assert set(store) == set(training["weights"])
    assert set(store) == {"sudoku-3", "maze-16x16", "maze-31x31", "sat-50x240"}
    size = shared.Sizes(3, **shared.BASE)
    large = dataclasses.replace(size, rows=31, columns=31)
    # Fresh states of puzzles that are made up: `data/train.csv` is not there in each place
    # where the tests run. The causes are those that the inner neurons of `conflict` read.
    both = np.concatenate([store["sudoku-3"]["empty_cell"], store["sudoku-3"]["no_place"]])
    assert both.shape == (324, 730) and (both[:, 729] == 1).all()
    assert set(np.unique(both[:, :729])) == {-1, 0}
    causes = sorted(np.flatnonzero(line[:729]).tolist() for line in both)
    assert causes == answers.known_causes(3) and len(causes) == 324
    assert store["sudoku-3"]["sound"].tolist() == [[-1] * 324 + [1]]
    grids = random_solutions(30, 78)
    quiz = random_clues(grids, 79, smallest=24, largest=40)
    monkeypatch.setattr(answers, "puzzles_of", lambda *given, **named: (quiz, grids))
    own, _, check = inner.answer_states(size, 30, 1500, 1500, 80, causes=causes)
    assert check == {"answers": 30, "misfits": 0, "states": 3000}
    trainings, sources = {}, {}
    for task, one in (("sudoku", size), ("maze", size), ("maze", large), ("sat", size)):
        model = shared.build(one.rows, one.columns, one.variables, one.clauses, one.order)
        name = trained.key(task, one)
        facts, blocks = training["weights"][name]["chains"], store[name]
        assert [fact["chain"] for fact in facts] == chains[task]
        every = {n for chain in inner.ANSWER_CHAINS[task] for n in (*chain.inner, *chain.taught)}
        assert set(blocks) == every == inner.solved(training, name)
        states = inner.states_of(task, one, 10, 1500, 1500, 71)
        for fact, chain in zip(facts, inner.ANSWER_CHAINS[task], strict=True):
            assert fact["method"] == "shared" and fact["source"] == chain.source
            assert fact["exact"] and "failed" not in fact
            assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
            assert fact.get("test_two_states_wrong", 0) == 0
            assert fact["tried"][-1]["fits"] and fact["tried"][-1]["wrong"] == 0
            seeds = list(range(0, 24_000, 1000))[: len(fact["tried"])]
            assert [tried["seed"] for tried in fact["tried"]] == seeds
            assert set(fact["weights"]) == {*chain.inner, *chain.taught}
            for block, count in fact["weights"].items():
                assert count == np.count_nonzero(blocks[block])
            # Fresh examples of the teacher: the weights are right in each of them, also
            # those of a chain whose training got no example of the teacher.
            layout = inner.Layout(task, chain, inner.sizes_of(model, task)).narrow()
            given, targets = inner.examples(layout, states)
            assert len(next(iter(given.values()))) > (3000 if task == "sudoku" else 1500)
            assert inner.wrong(layout, layout.join(blocks), given, targets, "cpu") == 0
            from_answers = chain.source == "answers"
            assert ("answers" in fact) == ("teacher_examples" in fact) == from_answers
            if from_answers:
                # The search read the answers of 2,000 puzzles, each with another answer.
                # It found the 324 causes of the rules of Sudoku, and each answer of the
                # 400 puzzles of the test has exactly one candidate of each of them.
                told = dict(fact["answers"])
                cost = told.pop("guess", None)
                assert told == {
                    "answers": 2000,
                    "distinct": 2000,
                    "pairs_apart": 10206,
                    "steps": 2511,
                    "causes": 324,
                    "sizes": [9],
                    "known": True,
                    "states": 900_000,
                    "check": {"answers": 400, "misfits": 0, "states": 180_000},
                }
                # The count of the cost of a first guess is a fact of the chain `guess`
                # only: a cell with 2 candidates first, for the puzzles of the training
                # and for those of the test, and no state for the choice of a guess.
                assert (cost is not None) == (chain.name == "guess")
                if chain.name == "guess":
                    assert cost == COST_OF_THE_SAVED_RUN
                    for count in (cost, cost["check"]):
                        assert count["first"] == "pair" and count["gap"] < -20 * count["error"]
                    assert (fact["two_states"], fact["test_two_states"]) == (900_000, 180_000)
                    assert (fact["sites"], fact["made"]) == (81, 263_898) and "asked" not in fact
                    assert fact["teacher_two_states"] == fact["teacher_test_examples"]
                    assert fact["teacher_two_states_wrong"] == 0
                assert (fact["examples"], fact["test_examples"]) == (900_000, 180_000)
                # The check with the teacher, after the training.
                assert (fact["teacher_examples"], fact["teacher_test_examples"]) == (
                    965_874,
                    192_566,
                )
                assert fact["teacher_wrong_examples"] == fact["teacher_test_wrong_examples"] == 0
                # Fresh examples of the causes, from made-up puzzles. Those of the chain
                # `guess` have the guesses of the order of its count, also in two states.
                mine = own
                if chain.name == "guess":
                    mine = own | answers.guess_roles(own["cand"], 3, "pair")
                given, targets = inner.examples(layout, mine)
                assert len(next(iter(given.values()))) == 3000
                assert inner.wrong(layout, layout.join(blocks), given, targets, "cpu") == 0
                if chain.late:
                    given, targets = inner.two_states(task, layout, mine, one, seed=5)
                    assert (targets["branch"] != mine["branch"]).any(axis=1).mean() > 0.1
                    assert inner.wrong(layout, layout.join(blocks), given, targets, "cpu") == 0
            elif task == "sudoku":
                assert (fact["examples"], fact["test_examples"]) == (965_874, 192_566)
            trainings[name, chain.name] = len(fact["tried"])
            sources[name, chain.name] = fact["source"]
    assert {key for key, source in sources.items() if source == "answers"} == {
        ("sudoku-3", "guess"),
        ("sudoku-3", "writes"),
        ("sudoku-3", "conflict"),
    }
    # The first training solved each rule chain of Sudoku and each chain of SAT. The chain
    # of the maze needed a second one, for each of its two models, and the chain `guess`
    # a fifth: the four before it gave no whole numbers.
    tried = training["weights"]["sudoku-3"]["chains"][0]["tried"]
    stops = [one.get("stopped") for one in tried]
    assert stops == ["the search", "the stage of counters", "the fade", "the search", None]
    assert trainings == {
        ("sudoku-3", "guess"): 5,
        ("sudoku-3", "writes"): 1,
        ("sudoku-3", "conflict"): 1,
        ("maze-16x16", "moves"): 2,
        ("maze-31x31", "moves"): 2,
        ("sat-50x240", "values"): 1,
        ("sat-50x240", "conflict"): 1,
    }
    # The chain `conflict` asked the teacher nothing for its sites. In the run with
    # `--shared` it asked about 380,000 states.
    by_name = {fact["chain"]: fact for fact in training["weights"]["sudoku-3"]["chains"]}
    assert (by_name["conflict"]["sites"], by_name["conflict"]["asked"]) == (324, 0)
    assert by_name["conflict"]["made"] == 324 * 10 and "asked" not in by_name["writes"]
    before = json.loads(others[1].read_text())["weights"]["sudoku-3"]["chains"]
    before = {fact["chain"]: fact for fact in before}
    assert before["conflict"]["sites"] == 324 and before["conflict"]["asked"] == 380_650
    assert before["conflict"].get("source", "teacher") == "teacher"

    # The weights next to those of the run with `--shared`. The three chains of the teacher
    # are the trainings of that run again, with the same seeds: each of their tables is
    # the table of that run. So are the three tables of the chain `conflict`: its sites
    # are the same causes in the same order. The 2,187 neurons for a hidden single have
    # the weights of that run in other places, and the table of `writes` reads them there.
    # Three tables of the chain `guess` are those of that run, and its two pick tables are
    # not.
    old = trained.load(others[0])
    differ = set()
    for name, blocks in store.items():
        assert set(blocks) == set(old[name])
        for block, table in blocks.items():
            if table.shape != old[name][block].shape or (table != old[name][block]).any():
                differ.add((name, block))
    assert sum(len(blocks) for blocks in store.values()) == 23
    assert differ == {
        ("sudoku-3", "hidden"),
        ("sudoku-3", "writes"),
        ("sudoku-3", "pick_pair"),
        ("sudoku-3", "pick_open"),
    }
    mine, theirs = store["sudoku-3"], old["sudoku-3"]
    # `pick_pair` has its weights in the places of that run: 1,029 of its 3,240 weights
    # below 0 are -2 where that run has -1. `pick_open` has 81 such weights, and no weight
    # in 604 places where that run has -1.
    new, before = mine["pick_pair"], theirs["pick_pair"]
    assert ((new != 0) == (before != 0)).all() and (before < 0).sum() == 3240
    assert ((new == -2) & (before == -1)).sum() == (new != before).sum() == 1029
    new, before = mine["pick_open"], theirs["pick_open"]
    assert ((new == -2) & (before == -1)).sum() == 81
    assert ((new == 0) & (before == -1)).sum() == 604 and (new != before).sum() == 685
    rows = {tuple(row): number for number, row in enumerate(theirs["hidden"].tolist())}
    assert len(rows) == 2187
    place = np.array([rows[tuple(row)] for row in mine["hidden"].tolist()])
    assert sorted(place.tolist()) == list(range(2187))
    assert (place == np.arange(2187)).sum() == 45
    # The table of `writes` reads `naked`, then the three groups of `hidden`.
    block = block_of("sudoku", "writes")
    assert block.sources[:4] == ("naked", "hidden_row", "hidden_column", "hidden_box")
    moved = theirs["writes"].copy()
    moved[:, 729 : 729 + 2187] = theirs["writes"][:, 729 + place]
    assert (moved == mine["writes"]).all() and (theirs["writes"] != mine["writes"]).any()

    # The model with these weights makes the guesses of the program on some made-up puzzles.
    base = trained.load(REPO_DIR / trained.WEIGHTS_FILE)
    full = inner.inner_model(store, base, **shared.BASE)
    summary = json.loads((REPO_DIR / inner.ANSWERS_SUMMARY_FILE).read_text())
    assert shared.sizes(full) == size and summary["base"] == shared._facts(full)
    assert edges(full) != edges(inner.inner_model(old, base, **shared.BASE))
    clues = random_clues(random_solutions(4, 73), 74, smallest=24, largest=40)
    grids = np.stack([search(line)[0] for line in clues])
    alone = FastKernel(circuit.build())
    counts = shared.compare_puzzles(FastKernel(full), alone, clues, grids, 4, LIMIT)
    assert counts["solved"] == counts["same_as_alone"] == counts["same_guesses"] == 4

    # The counts of the comparison: the problems are those of the run with `--shared`, and
    # each count is the count of that run. The two models are not the same model: this one
    # has 604 weights fewer between its neurons, those of `pick_open`.
    first = json.loads((REPO_DIR / inner.SHARED_SUMMARY_FILE).read_text())
    assert summary["sample"] == first["sample"] and summary["sample"]["share"] == inner.SAMPLE
    base, other = summary["base"], first["base"]
    assert {field for field in base if base[field] != other[field]} == {"gx_edges"}
    assert (base["gx_edges"], other["gx_edges"]) == (270_129, 270_733)
    for name in ("mazes", "formulas"):
        assert summary[name]["seed"] == first[name]["seed"]
        for part, other in zip(summary[name]["sets"], first[name]["sets"], strict=True):
            changed = {field for field in part if part[field] != other[field]}
            # A set has the number of the weights of its model: 604 fewer than in that run.
            assert {"gx_edges"} <= changed <= {"seconds", "gx_edges"}
            assert other["gx_edges"] - part["gx_edges"] == 604
    part, other = summary["sudoku"], first["sudoku"]
    assert {field for field in part if part[field] != other[field]} <= {"seconds"}
    assert part["puzzles"] == part["stopped"] == part["solved"] == part["same_as_alone"] == 191_600
    assert part["compared_guesses"] == part["same_guesses"] == shared.EVENTS
    assert [part["mazes"] for part in summary["mazes"]["sets"]] == [5000, 5000, 1000, 100]
    for part in summary["mazes"]["sets"]:
        assert part["mazes"] == part["stopped"] == part["same_answer"] == part["same_moves"]
    counts = [part["formulas"] for part in summary["formulas"]["sets"]]
    assert counts == [5000, 2500, 500, 100, 5000]
    for part in summary["formulas"]["sets"]:
        assert part["formulas"] == part["stopped"] == part["same_answer"] == part["same_guesses"]
    text = report.sample_text(summary)
    assert "NOT" not in text and "The comparison finds no difference in the sample." in text
    # The puzzles of the training are puzzles of the first half of `data/train.csv`, and
    # the sample of the comparison is of the whole file: 96 of the 2,000 puzzles of the
    # training are in it, and 3 of them are among the 2,000 whose guesses are compared.
    # None of the 400 puzzles of the test of a chain is a puzzle of its training.
    count = answers.data.TRAIN_PUZZLES
    lesson = answers.dataset_lines(2000, 0, 0, count // 2)
    fresh = answers.dataset_lines(400, 0, count // 2, count)
    chosen = shared.sample(count, inner.SAMPLE, 0)
    assert len(chosen) == 191_600 and lesson.max() < count // 2 <= fresh.min()
    assert len(np.intersect1d(lesson, chosen)) == 96
    assert len(np.intersect1d(lesson, chosen[: shared.EVENTS])) == 3
    # The two texts have these counts.
    folder = REPO_DIR / "experiments" / "answer_targets"
    words = "96 of the 2,000 puzzles of the training are among its 191,600 puzzles, and 3 of"
    words += " them are among the 2,000 whose guesses are compared."
    assert words in " ".join((folder / "README.md").read_text().split())
    words = "96 of the 2,000 puzzles of the training are among the 191,600 of the sample."
    assert words in " ".join((REPO_DIR / "README.md").read_text().split())
    assert len(np.intersect1d(fresh, chosen)) == 18


def test_the_saved_runs_of_the_method_shared_with_other_seeds():
    """The runs of the script with `--shared` and the seeds 1 and 2: the weights, the facts
    of the trainings and the counts of each are in the folder of the experiment. With each
    seed, each chain is solved, the counts are those of the model with the saved weights,
    and each count of the comparison is the count of the seed 0."""
    logs = REPO_DIR / "experiments" / "shared_weights" / "logs"
    first = json.loads((REPO_DIR / inner.SHARED_SUMMARY_FILE).read_text())
    base = trained.load(REPO_DIR / trained.WEIGHTS_FILE)
    chains = {task: [chain.name for chain in inner.SHARED_CHAINS[task]] for task in trained.TASKS}
    graph = {"gx_edges", "x_active", "y_active", "seconds"}
    stops, edges_of, stores = {}, {0: first["base"]["gx_edges"]}, {}
    for seed in (1, 2):
        ends = ("weights.npz", "training.json", "summary.json")
        files = [logs / f"whole_model_seed{seed}_{end}" for end in ends]
        store, training = inner._stored(files[0], files[1], inner.SHARED_CHAINS)
        stores[seed] = store
        assert training["options"] == inner.TRAINING | {"seed": seed, "chains": chains}
        assert set(store) == {"sudoku-3", "maze-16x16", "maze-31x31", "sat-50x240"}
        for name, part in training["weights"].items():
            assert [fact["chain"] for fact in part["chains"]] == chains[name.split("-")[0]]
            for fact in part["chains"]:
                assert fact["method"] == "shared" and fact["exact"] and "failed" not in fact
                assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
                assert fact.get("test_two_states_wrong", 0) == 0
                assert ("test_two_states" in fact) == (fact["chain"] == "guess")
                # Each training of a chain has other first weights, and the last one fits.
                tried, seeds = fact["tried"], range(seed, seed + 8000, 1000)
                assert [one["seed"] for one in tried] == list(seeds)[: len(tried)]
                assert tried[-1]["fits"] and tried[-1]["wrong"] == 0
                stops[seed, name, fact["chain"]] = [one["stopped"] for one in tried[:-1]]
        # The counts are those of the model with these weights, on the problems of the seed 0.
        summary = json.loads(files[2].read_text())
        model = inner.inner_model(store, base, **shared.BASE)
        assert summary["base"] == shared._facts(model) and summary["sample"] == first["sample"]
        edges_of[seed] = summary["base"]["gx_edges"]
        for name in ("mazes", "formulas"):
            assert summary[name]["seed"] == first[name]["seed"]
            for part, other in zip(summary[name]["sets"], first[name]["sets"], strict=True):
                assert {field for field in part if part[field] != other[field]} <= graph
        part, other = summary["sudoku"], first["sudoku"]
        assert {field for field in part if part[field] != other[field]} <= graph
        assert part["puzzles"] == part["solved"] == part["same_as_alone"] == 191_600
    # The three models are not the same model: the numbers of their weights differ.
    assert edges_of == {0: 270_733, 1: 270_382, 2: 271_078}
    # The trainings of the table of the README: a chain that is not here was solved by its
    # first training. The chain of the maze trains for each of its two models.
    assert {key: value for key, value in stops.items() if value} == {
        (1, "maze-16x16", "moves"): ["the stage of can_move, enters", "the search"],
        (1, "maze-31x31", "moves"): ["the stage of can_move, enters", "the search"],
        (2, "sudoku-3", "guess"): ["the search"],
        (2, "sat-50x240", "values"): ["the stage of force, pick"],
    }
    # The tables of the model of the comparison that are the tables of `trained.py`: the
    # same 7 of the 19 with each seed. 13 of the 19 are the same table with each seed.
    stores[0] = trained.load(REPO_DIR / inner.SHARED_WEIGHTS_FILE)
    names = ("sudoku-3", "maze-16x16", "sat-50x240")
    tables = [(name, block) for name in names for block in stores[0][name]]
    assert len(tables) == 19

    def equal(first, second, name, block):
        one, two = first[name][block], second[name][block]
        return one.shape == two.shape and bool((one == two).all())

    as_trained = {
        *(("sudoku-3", block) for block in ("pick_pair", "branch", "sound")),
        *(("sat-50x240", block) for block in ("free", "force", "empty", "sound")),
    }
    for seed in (0, 1, 2):
        assert {key for key in tables if equal(stores[seed], base, *key)} == as_trained
    alike = {key for key in tables if all(equal(stores[0], stores[n], *key) for n in (1, 2))}
    assert as_trained < alike and alike - as_trained == {
        *(("sudoku-3", block) for block in ("counters", "kinds", "empty_cell", "no_place")),
        ("maze-16x16", "can_move"),
        ("sat-50x240", "pick"),
    }


def test_the_look_into_conflict_of_sat_prints_the_weights_of_each_kind(monkeypatch, capsys):
    """`sat_conflict_look.py`, in a short run with the small model on the CPU. A line of a
    step has the wrong examples of both targets, the sum of `sound`, and where each kind of
    `empty` neuron fires with its three weights. The last line of a training has what these
    lines say. The script puts functions of its own into the module and into torch: the
    test puts the old ones back."""
    path = REPO_DIR / "experiments" / "shared_weights" / "sat_conflict_look.py"
    spec = importlib.util.spec_from_file_location("sat_conflict_look", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    # Where a neuron with a weight for `tight` and a threshold weight fires.
    assert script.fires(1.0, -1.0) == "2" and script.fires(1.0, -0.5) == "12"
    assert script.fires(0.5, 0.5) == "012" and script.fires(-1.0, 0.5) == "0"
    assert script.fires(-1.0, 1.5) == "01" and script.fires(-1.0, -0.5) == "-"
    assert script.value_of("None") is None and script.value_of("True") is True
    assert script.value_of("3") == 3 and script.value_of("1e-3") == 0.001
    assert script.value_of("outputs") == "outputs"

    old = (inner.learn, inner._sums, inner._batch, torch.optim.Adam)

    def run(keys):
        """Run the script with the functions of the module, and return its lines."""
        for name, value in zip(("learn", "_sums", "_batch"), old):
            monkeypatch.setattr(inner, name, value)
        monkeypatch.setattr(torch.optim, "Adam", old[3])
        monkeypatch.setattr(sys, "argv", ["sat_conflict_look.py", *keys.split()])
        script.main()
        assert inner.learn is not old[0] and torch.optim.Adam is not old[3]
        return capsys.readouterr().out.splitlines()

    data = " searches=20 random=2000 few=1000 device=cpu"
    keys = "size=small seeds=0,1 trainings=2 steps=200 every=40 points=5 short=1 give_up=0"
    lines = run(keys + data)
    sizes = "{'order': 2, 'rows': 3, 'columns': 4, 'variables': 5, 'clauses': 8}"
    assert lines[0].startswith(sizes)
    assert "small=None" in lines[0] and "'calm': 0, 'harden': 1" in lines[0]
    # The examples of each seed, and the two trainings of each seed.
    examples = [ast.literal_eval(line) for line in lines if line.startswith("{'examples'")]
    results = [json.loads(line) for line in lines if line.startswith('{"seed"')]
    assert len(examples) == 2 and len(results) == 4
    assert [(one["seed"], one["training"]) for one in results] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for fact in examples:
        assert 0 < fact["with a conflict"] < fact["examples"]
        # An example with no conflict has no clause in which each literal is false.
        assert fact["clauses with tight 2, no conflict"] == 0
        assert fact["clauses with tight 2, a conflict"] >= 1
    steps = [line for line in lines if line.lstrip().startswith("step ")]
    # A line each 40 steps and at the step 5, until the last step of the search.
    assert len(steps) == 4 * 7
    assert [int(line.split()[1][:-1]) for line in steps[:7]] == [0, 5, 40, 80, 120, 160, 200]
    form = re.compile(
        r" +step +\d+: wrong +(\d+) \+ +(\d+)  sum ([-+][\d.]+)~([\d.]+) ([-+][\d.]+)~([\d.]+)  "
        r"((?:\[ *[-012]+ [-+][\d.]+ [-+][\d.]+ \| [-+][\d.]+ \* [\d.]+\] ?){4}) b=[-+][\d.]+"
    )
    for line, result in zip(steps[::7], results, strict=True):
        found = form.fullmatch(line)
        assert found, line
        count = examples[result["seed"]]
        # The first weights: `sound` has no threshold weight yet, and the result has where
        # each kind fires.
        assert line.endswith("b=+0.000")
        assert int(found[1]) <= count["examples"] - count["with a conflict"]
        assert int(found[2]) <= count["with a conflict"]
        kinds = re.findall(r"\[ *([-012]+) ([-+][\d.]+) ([-+][\d.]+) \|", found[7])
        assert result["start"] == [kind for kind, _, _ in kinds]
        assert [script.fires(float(w), float(a)) for _, w, a in kinds] == result["start"]
    fields = {
        *("seed", "training", "solved", "wrong", "stopped", "in_use", "start"),
        *("at_check", "right_from", "detector", "last_step", "seconds"),
    }
    for place, result in enumerate(results):
        assert set(result) == fields
        # No stop (`give_up=0`): each training has its 200 steps, and the check of the
        # search is at the step 120, which has a line.
        assert result["stopped"] is None and result["last_step"] == 200
        seen = [form.fullmatch(line) for line in steps[7 * place : 7 * place + 7]]
        wrong = [int(found[1]) + int(found[2]) for found in seen]
        assert result["at_check"] == wrong[4]
        # Right from a step: the first line of the last lines with fewer than 10% wrong.
        most = examples[result["seed"]]["examples"]
        good = [count < 0.1 * most for count in wrong]
        last = max((line for line, fine in enumerate(good) if not fine), default=-1)
        assert result["right_from"] == ((0, 5, 40, 80, 120, 160, 200, None)[last + 1])
        # A detector: a kind that fires for a conflict only, and its output there times v
        # is below -0.5. The lines have rounded weights, so the test leaves 0.1 around it.
        taken = []
        for number, found in zip((0, 5, 40, 80, 120, 160, 200), seen, strict=True):
            kinds = re.findall(r"\[ *([-012]+) ([-+][\d.]+) ([-+][\d.]+) \| ([-+][\d.]+)", found[7])
            for kind, (fires, w, a, v) in enumerate(kinds):
                taken.append((number, kind, fires, (2 * float(w) + float(a)) * float(v)))
        if result["detector"] is None:
            assert not any(fires == "2" and value < -0.6 for _, _, fires, value in taken)
        else:
            (value,) = [
                value
                for number, kind, fires, value in taken
                if [number, kind] == result["detector"] and fires == "2"
            ]
            assert value < -0.4
            before = [one for one in taken if (one[0], one[1]) < tuple(result["detector"])]
            assert not any(fires == "2" and value < -0.6 for _, _, fires, value in before)
    # The two trainings of a seed have other first weights, and the seeds have other examples.
    assert results[0]["start"] != results[1]["start"] and examples[0] != examples[1]

    # The step of the check as `inner.learn` has it: with `fade`, and with none.
    assert script.check_step(0.3, None, 0.0, 10_000) == 6_000
    assert script.check_step(0.1, None, 0.0, 10_000) == 2_000
    assert script.check_step(0.3, 0.1, 0.0, 10_000) == 4_000
    assert script.check_step(0.3, None, 0.8, 10_000) == 7_000
    assert script.check_step(0.0, None, 0.0, 10_000) is None
    assert script.check_step(0.5, None, 0.0, 10_000) is None
    assert script.check_step(0.3, None, 0.0, 1) == 0

    # A check at a step with no line of `every`: the step has a line, and the count is
    # the one of the same training above.
    lines = run("size=small seeds=0 trainings=1 steps=200 every=70 short=1 give_up=0" + data)
    steps = [form.fullmatch(line) for line in lines if line.lstrip().startswith("step ")]
    assert [int(found[0].split()[1][:-1]) for found in steps] == [0, 70, 120, 140]
    (result,) = [json.loads(line) for line in lines if line.startswith('{"seed"')]
    assert result["at_check"] == int(steps[2][1]) + int(steps[2][2]) == results[0]["at_check"]
    assert result["last_step"] == 140 and result["start"] == results[0]["start"]

    # A training that stops at the check before its first step has each field: the
    # count of the check is in the facts of the training, and no line was read.
    lines = run("size=small seeds=0 trainings=1 steps=1" + data)
    assert not [line for line in lines if line.lstrip().startswith("step ")]
    (result,) = [json.loads(line) for line in lines if line.startswith('{"seed"')]
    assert set(result) == fields and result["stopped"] == "the search"
    assert result["at_check"] > 0.1 * examples[0]["examples"]
    for name in ("start", "right_from", "detector", "last_step"):
        assert result[name] is None

    # Options that the script does not take.
    for key in ("narrow=2", "sites=None"):
        monkeypatch.setattr(sys, "argv", ["sat_conflict_look.py", "size=small", key])
        with pytest.raises(SystemExit, match="is no option here"):
            script.main()
    monkeypatch.undo()
    assert (inner.learn, inner._sums, inner._batch, torch.optim.Adam) == old


def test_the_saved_logs_of_the_look_into_conflict_of_sat():
    """The logs of `sat_conflict_look.py` in the experiment have the counts of its text
    (`experiments/shared_weights/README.md`): 24 trainings for a run, 8 for each of 3 seeds.
    With 240 clauses and the stop, 14 trainings solve the chain and 10 stop in the search.
    With no stop, these 10 are the trainings with more than 10% of the examples wrong at
    the step of the check, and each training with fewer clauses but 3 passes there."""
    folder = REPO_DIR / "experiments" / "shared_weights" / "logs"

    tight = {}

    def read(name):
        rows, examples, tight[name] = [], None, []
        lines = (folder / f"sat_look_{name}.log").read_text().splitlines()
        assert lines[0].startswith("$ PYTHONPATH=../../src python sat_conflict_look.py ")
        for line in lines:
            if line.startswith("{'examples'"):
                fact = ast.literal_eval(line)
                examples = fact["examples"]
                tight[name].append(fact["clauses with tight 1, no conflict"])
            elif line.startswith('{"seed"'):
                rows.append(json.loads(line) | {"examples": examples})
        assert [(row["seed"], row["training"]) for row in rows] == [
            (seed, training) for seed in range(3) for training in range(8)
        ]
        return lines[0].split()[4:], rows

    def by(rows, step):
        return sum(row["right_from"] is not None and row["right_from"] <= step for row in rows)

    def passed(rows):
        return [row["at_check"] <= 0.1 * row["examples"] for row in rows]

    # The trainings as the module runs them, and the same with no stop.
    keys, stop = read("240_stop")
    assert "give_up=0" not in keys and "short=1" not in keys
    assert [row["stopped"] for row in stop].count("the search") == 10
    assert sum(row["solved"] for row in stop) == 14
    assert all(row["solved"] or row["stopped"] == "the search" for row in stop)
    keys, free = read("240_clauses")
    assert {"give_up=0", "short=1"} <= set(keys)
    assert all(row["stopped"] is None and row["last_step"] == 10_000 for row in free)
    assert passed(free) == [row["solved"] for row in stop]
    for one, other in zip(stop, free, strict=True):
        assert one["start"] == other["start"] and one["at_check"] == other["at_check"]
    # The log with a line each 250 steps has the same trainings at the check.
    keys, steps = read("240_steps")
    assert "every=250" in keys and passed(steps) == passed(free)
    assert [row["at_check"] for row in steps] == [row["at_check"] for row in free]
    # With a line each 250 steps, a training can be right from a later step.
    assert (by(steps, 3_000), by(steps, 6_000), by(steps, 10_000)) == (5, 14, 16)

    # A training that passes the check has a detector by then, but one, and no other has.
    fine = passed(steps)
    found = [row["detector"] is not None and row["detector"][0] <= 6_000 for row in steps]
    assert sum(found) == 13 and all(a or not b for a, b in zip(fine, found, strict=True))
    assert all(row["detector"] is None for row, well in zip(steps, fine) if not well)
    (other,) = [row for row, a, b in zip(steps, fine, found, strict=True) if a and not b]
    assert (other["seed"], other["training"], other["detector"][0]) == (2, 3, 9_250)
    # With 8 clauses, 4 trainings pass with no detector in a line.
    small = read("8_clauses")[1]
    assert sum(passed(small)) == 24 and sum(row["detector"] is None for row in small) == 4
    # The lines of the 10 others: where each kind fires at the step 6,000, and the wrong
    # examples with no conflict from line to line.
    text = (folder / "sat_look_240_steps.log").read_text().splitlines()
    form = re.compile(r" +step +(\d+): wrong +(\d+) \+ +(\d+) .*?((?:\[.*?\] ?)+) b=")
    lines, plain, groups, swing, late, still = {}, None, [], [0, 0], 0, []
    for line in text:
        if line.startswith("{'examples'"):
            fact = ast.literal_eval(line)
            plain, most = fact["examples"] - fact["with a conflict"], fact["examples"]
        elif line.startswith('{"seed"'):
            row = json.loads(line)
            if row["at_check"] > 0.1 * most:
                groups.append(re.findall(r"\[ *([-012]+) ", lines[6_000][2]))
                for place, first in enumerate((5_000, 9_000)):
                    part = [lines[step][0] for step in range(first, first + 1_001, 250)]
                    moves = [b - a for a, b in zip(part, part[1:])]
                    turns = all(a * b < 0 for a, b in zip(moves, moves[1:]))
                    swing[place] += turns and all(abs(move) > plain / 2 for move in moves)
                last = [sum(lines[step][:2]) for step in range(9_000, 10_001, 250)]
                late += any(wrong > 0.1 * most for wrong in last)
                # Each example with no conflict is wrong in each line from the step 100 on.
                if all(lines[step][0] == plain for step in lines if step >= 100):
                    still.append((row["seed"], row["training"]))
            lines = {}
        elif form.match(line):
            step, none, some, kinds = form.match(line).groups()
            lines[int(step)] = (int(none), int(some), kinds)
    assert len(groups) == 10 and swing == [7, 8] and late == 9 and still == [(0, 5)]
    assert sum(set(kinds) <= {"-", "012", "0", "01"} for kinds in groups) == 6
    assert sum("12" in kinds and "2" not in kinds for kinds in groups) == 4

    # By the number of clauses: right before the cost, at the check, and at the end.
    counts = {}
    for name in ("8", "30", "60", "120", "240"):
        keys, rows = read(f"{name}_clauses")
        assert ("size=small" in keys) == (name == "8")
        assert (f"clauses={name}" in keys) == (name in ("30", "60", "120"))
        counts[name] = (by(rows, 3_000), sum(passed(rows)), by(rows, 10_000))
    assert counts == {
        "8": (12, 24, 24),
        "30": (12, 24, 24),
        "60": (16, 23, 23),
        "120": (15, 22, 22),
        "240": (6, 14, 16),
    }
    # The two tables of the text have the numbers of the logs.
    text = (REPO_DIR / "experiments" / "shared_weights" / "README.md").read_text()
    text = text.split("#### `conflict` of SAT with 240 clauses")[1]
    text = text.split("#### `conflict` of Sudoku")[0]
    table = re.findall(r"^\| (\d+) \| ([\d.]+) \| (\d+) \| (\d+) \| (\d+) \|$", text, re.M)
    assert [row[0] for row in table] == list(counts)
    for name, mean, *cells in table:
        assert tuple(map(int, cells)) == counts[name]
        # The mean number of clauses with `tight` 1 in an example with no conflict.
        assert mean == f"{sum(tight[f'{name}_clauses']) / 3:.1f}"
    table = re.findall(
        r"^\| (.+?) \| (\d+) \| (\d+) \| (\d+) \| `sat_look_(\w+)` \|$", text, re.M
    )
    assert [row[4] for row in table] == [
        *("240_clauses", "240_no_cost", "240_cost_10", "240_cost_early", "240_rate"),
        *("240_spare_8", "240_no_hard"),
    ]
    for change, *cells, name in table:
        keys, rows = read(name)
        assert tuple(map(int, cells)) == (by(rows, 3_000), by(rows, 6_000), by(rows, 10_000))
        # The key of the change is in the command of the log.
        assert set(re.findall(r"`(\w+=[\w.]+)`", change)) <= set(keys)
        assert (change == "None") == (name == "240_clauses")

    # One change at a time: right from a step up to 3,000, 6,000 and 10,000.
    changes = {
        "240_no_cost": ("cost=0", (6, 12, 13)),
        "240_cost_10": ("cost=0.01", (6, 14, 15)),
        "240_cost_early": ("late=0.1", (11, 15, 18)),
        "240_rate": ("rate=0.001", (1, 8, 11)),
        "240_spare_8": ("spare=8", (9, 17, 19)),
        "240_no_hard": ("check=100000", (10, 16, 19)),
        "8_no_cost": ("cost=0", (12, 14, 14)),
        "8_no_hard": ("check=100000", (13, 24, 24)),
    }
    assert (by(free, 3_000), by(free, 6_000), by(free, 10_000)) == (6, 14, 16)
    for name, (key, numbers) in changes.items():
        keys, rows = read(name)
        assert key in keys and {"give_up=0", "short=1"} <= set(keys)
        assert (by(rows, 3_000), by(rows, 6_000), by(rows, 10_000)) == numbers
    assert sum(passed(read("240_spare_8")[1])) == 19
    assert sum(passed(read("240_no_hard")[1])) == 17
    # With the cost from the step 1,000 on, the check is at the step 2,000.
    assert sum(passed(read("240_cost_early")[1])) == 5
    assert sum(passed(read("8_no_cost")[1])) == 14

    def pairs(name):
        """The trainings that pass the check with no change only, and with the change only."""
        well = passed(read(name)[1])
        base = passed(free)
        names = [(row["seed"], row["training"]) for row in free]
        lost = [name for name, a, b in zip(names, base, well) if a and not b]
        return lost, [name for name, a, b in zip(names, base, well) if b and not a]

    # The same number of trainings that pass is not the same trainings.
    assert pairs("240_cost_10") == ([(0, 6)], [(0, 5)])
    assert pairs("240_no_cost") == ([(0, 6), (1, 4)], [])
    lost, won = pairs("240_no_hard")
    assert lost == [(0, 6)] and len(won) == 4
    # With 8 clauses, 12 trainings are right after the start of the cost only: with no
    # cost, 2 of them are right from the same steps, and 10 are not right at the end.
    late = [
        (one["right_from"], other["right_from"])
        for one, other in zip(small, read("8_no_cost")[1], strict=True)
        if one["right_from"] > 3_000
    ]
    assert len(late) == 12 and all(3_500 <= one <= 4_500 for one, _ in late)
    assert sorted(pair for pair in late if pair[1] is not None) == [(3_500, 3_500), (4_000, 4_000)]
    # With 240 clauses, 18 trainings are not right before the cost: 8 of them pass the
    # check with the cost, and 6 of these 8 with no cost.
    slow = [not (row["right_from"] is not None and row["right_from"] <= 3_000) for row in free]
    assert sum(slow) == 18 and sum(a and b for a, b in zip(slow, passed(free))) == 8
    assert sum(a and b for a, b in zip(slow, passed(read("240_no_cost")[1]))) == 6

    # The two trainings that are right after the check, as whole trainings with no stop.
    for seed, training, wrong in ((0, 1, 188_277), (1, 0, 187_637)):
        text = (folder / f"sat_look_240_late_seed{seed}_training{training}.log").read_text()
        rows = [json.loads(line) for line in text.splitlines() if line.startswith('{"seed"')]
        assert len(rows) == 1 and (rows[0]["seed"], rows[0]["training"]) == (seed, training)
        assert "short=1" not in text.splitlines()[0] and "give_up=0" in text.splitlines()[0]
        assert not rows[0]["solved"] and rows[0]["stopped"] is None
        assert rows[0]["wrong"] == wrong


def test_the_run_of_the_method_shared_says_if_tables_are_the_hand_written_ones(written):
    """`same_as_hand` of `module_run.py`: an inner neuron is its line of weights and its
    column in each table that reads it. Tables with the inner neurons in other places are
    the hand-written ones. Tables with only the lines, or only the columns, in another
    order are not, and tables with one other weight are not."""
    path = REPO_DIR / "experiments" / "shared_weights" / "module_run.py"
    spec = importlib.util.spec_from_file_location("module_run", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rng = np.random.default_rng(0)
    for task, name in (("sudoku", "writes"), ("sat", "values"), ("sudoku", "conflict")):
        chain = shared_chain(task, name)
        layout = inner.Layout(task, chain, inner.sizes_of(written, task))
        (inside,) = [block for block in layout.blocks if block.name in layout.inner]
        hand = by_hand(written, task, chain)

        def same(tables, layout=layout, task=task, chain=chain):
            learned = {(task, part): table for part, table in layout.split(tables).items()}
            return script.same_as_hand(written, task, chain, learned)

        assert same(hand) is True
        moved = shuffled(written, task, chain, seed=3)
        learned = {(task, part): table for part, table in moved.items()}
        assert any((moved[part] != table).any() for part, table in layout.split(hand).items())
        assert script.same_as_hand(written, task, chain, learned) is True
        # Only the lines of the inner neurons, or only their columns, in another order. Each
        # inner neuron of `conflict` has the same weight in `sound`: there, each order of
        # the lines is an order of the neurons.
        for lines in (True, False):
            tables = {part: np.array(table) for part, table in hand.items()}
            for pool in layout.pools[inside.name]:
                here = layout.lines_of(inside, pool)
                order = rng.permutation(len(here))
                if lines:
                    tables[inside.name][here] = hand[inside.name][here[order]]
                for reader in layout.blocks:
                    there = layout.columns_of(reader, pool)
                    if there is not None and not lines:
                        tables[reader.name][:, there] = hand[reader.name][:, there[order]]
            assert same(tables) is (name == "conflict")
        # One other weight: of an inner neuron, and of a neuron with a target.
        for block in layout.blocks:
            tables = {part: np.array(table) for part, table in hand.items()}
            tables[block.name][0, -1] += 1
            assert same(tables) is False
    # A chain with more than one inner block in its training has no answer.
    chain = shared_chain("sudoku", "guess")
    learned = {("sudoku", part): table for part, table in by_hand(written, "sudoku", chain).items()}
    assert script.same_as_hand(written, "sudoku", chain, learned) is None


def test_the_check_of_the_method_shared_runs_the_weights_of_its_training(written, monkeypatch):
    """`module_check.py` puts the tables of its training into the model. A model with no
    weights of a chain has the weights of `trained.py`, and it solves the problems too: the
    counts of the script do not show which weights ran."""
    path = REPO_DIR / "experiments" / "shared_weights" / "module_check.py"
    spec = importlib.util.spec_from_file_location("module_check", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    # The tables of a training: the hand-written ones with the inner neurons in other places.
    moved = shuffled(written, "maze", chain_of("maze", "moves"), seed=0)
    learned = {("maze", name): table for name, table in moved.items()}
    base, calls = hand_store(written), []

    def train(size, model, tasks, chains, seed, **options):
        calls.append((size, tasks, chains, seed))
        return learned, ({},)

    monkeypatch.setattr(inner, "train", train)
    monkeypatch.setattr(inner, "_line", lambda fact: "")
    monkeypatch.setattr(trained, "load", lambda path: base)
    monkeypatch.setattr(script, "FastKernel", lambda model: model)
    model = script.kernel_of("maze", SIZE, 7)
    assert calls == [(SIZE, ("maze",), {"maze": inner.SHARED_CHAINS["maze"]}, 7)]
    same = inner.inner_model({"maze-3x4": moved}, base, 3, 4, 5, 8, order=2)
    for name in ("gx_target", "gx_source", "gx_weight"):
        assert (getattr(model, name) == getattr(same, name)).all()
    assert shared.sizes(model) == SIZE and (model.gx_source != written.gx_source).any()
    # No solved chain: no model.
    learned.clear()
    with pytest.raises(SystemExit, match="A chain is not solved"):
        script.kernel_of("maze", SIZE, 7)
    # A chain by its name: the task must have it.
    calls.clear()
    with pytest.raises(SystemExit, match="A chain is not solved"):
        script.kernel_of("sat", SIZE, 7, ["conflict"])
    assert calls == [(SIZE, ("sat",), {"sat": (shared_chain("sat", "conflict"),)}, 7)]
    with pytest.raises(SystemExit, match="The task sat has the chains values, conflict"):
        script.kernel_of("sat", SIZE, 7, ["moves"])


def test_the_saved_experiment_with_a_small_model():
    """The files of the experiment with a small model have the numbers that the README and
    the notebook name."""
    small = json.loads((REPO_DIR / inner.SMALL_FILE).read_text())
    assert small["options"] == inner.SMALL_TRAINING and small["seeds"] == list(inner.SMALL_SEEDS)
    assert small["sizes"] == dataclasses.asdict(SIZE)
    names = [(task, chain.name) for task in trained.TASKS for chain in inner.CHAINS[task]]
    solved = dict.fromkeys(names, 0)
    for seed, run in zip(small["seeds"], small["runs"], strict=True):
        assert run["seed"] == seed
        assert [(fact["task"], fact["chain"]) for fact in run["chains"]] == names
        for fact in run["chains"]:
            solved[fact["task"], fact["chain"]] += fact["exact"]
            if fact["exact"]:
                assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
                assert all(fact["in_use"][pool] <= fact["places"][pool] for pool in fact["places"])
    assert solved == dict(zip(names, (3, 3, 3, 3, 3, 3), strict=True))
    text = report.small_text(small)
    assert (
        "**6 of the 6 chains are solved with each seed**: `writes` of Sudoku, `conflict` of "
        "Sudoku, `guess` of Sudoku, `moves` of the maze, `values` of SAT, `conflict` of SAT. "
        "A solved chain gives each of its test examples exactly"
    ) in text and "NOT" not in text
    assert "The 27 trainings of the experiment need 12 minutes in all" in text
    # The chains of the methods `build` and `derive` have a second training with gradient
    # descent, on the same examples. It solves the chain `conflict` of SAT, and it does not
    # solve the two chains of Sudoku.
    setting = {"cost": 8, "counters": [[1, -2], [1, -1]], "kinds": [[-2, 1], [-1, 1]]}
    for run in small["runs"]:
        others = [fact for fact in run["chains"] if fact["method"] != "descent"]
        assert [(fact["task"], fact["chain"], fact["method"]) for fact in others] == [
            ("sudoku", "conflict", "build"),
            ("sudoku", "guess", "derive"),
            ("sat", "conflict", "build"),
        ]
        assert [fact["in_use"] == fact["places"] for fact in others] == [True, True, True]
        assert [fact.get("detectors") for fact in others] == [64, None, 8]
        for fact, other in zip(others, run["descent"], strict=True):
            assert (other["task"], other["chain"]) == (fact["task"], fact["chain"])
            assert other["method"] == "descent" and other["examples"] == fact["examples"]
            assert other["places"] == fact["places"]
        assert [other["exact"] for other in run["descent"]] == [False, False, True]
        assert run["descent"][0]["wrong_examples"] > 30_000
        assert sum(run["descent"][0]["in_use"].values()) <= 10
        # Gradient descent gives up the inner neurons of the chain `guess`.
        assert run["descent"][1]["wrong_examples"] > 230_000
        assert sum(run["descent"][1]["in_use"].values()) == 0
        # The method `derive` finds the 16 cells, and each seed finds the same setting. It
        # asks the teacher for less than 5,000 states.
        guess = others[1]
        assert guess["groups"] == 16 and guess["made"] == 2048 and guess["settings"] == 1
        assert guess["made"] < guess["asked"] < 5000 and "failed" not in guess
        assert guess["setting"] == setting and guess["rounds"] == [0]
        assert guess["seconds"] < 10
    table = report.descent_table(small)
    row = "| Sudoku | `conflict` | `build` | 3 of 3 | 0 of 3 | 38,808; 44,673; 44,431 | 10; 9; 9 |"
    assert row in table
    row = "| Sudoku | `guess` | `derive` | 3 of 3 | 0 of 3 | 233,797; 234,080; 234,884 | 0; 0; 0 |"
    assert row in table
    assert "| SAT | `conflict` | `build` | 3 of 3 | 3 of 3 | 0; 0; 0 | 8; 8; 8 | 8 |" in table
    text = report.derive_text(small["runs"][0]["chains"][2], 4)
    assert "- The method found 16 groups of neurons with a target.\n" in text
    assert "the targets of 4,815 states that it made itself: 2,767 states for the check" in text
    assert "passed the check and had a fit of the pick blocks: 1. The settings come" in text
    assert "the counters are relu(n - 2) and relu(n - 1). The first kind reads" in text
    assert "weights -2 and +1: it is 1 for n = 2, and 0 for each other n. The second" in text
    assert text.endswith("the weights -1 and +1: it is 1 for n = 2, 3, 4, and 0 for each other n.")

    # The weights of the first seed: the small model with them makes the runs of the programs.
    store = trained.load(REPO_DIR / inner.SMALL_WEIGHTS_FILE)
    first = {(fact["task"], fact["chain"]) for fact in small["runs"][0]["chains"] if fact["exact"]}
    blocks = {
        (task, name)
        for task, chain in first
        for name in (*chain_of(task, chain).inner, *chain_of(task, chain).taught)
    }
    learned = report.learned_of(store, SIZE)
    assert set(learned) == blocks
    written = build(SIZE)
    model = inner.wire(written, learned, SIZE)
    text = trained_report.small_check(model, SIZE)
    assert "stops with the correct solution on 300" in text
    assert "guesses of the normal program in the same order on 300." in text
    assert "and the same moves in the same order on 300." in text
    assert text.endswith("and the same guesses in the same order on 300.")
    table = report.same_table(written, learned)
    assert "| Sudoku | `hidden` | 192 | 192 | 192 | 0 |" in table
    assert "| Sudoku | `empty_cell` and `no_place` | 64 | 64 | 64 | 1 |" in table
    assert "| SAT | `free` | 5 | 5 | 5 |" in table and "| SAT | `empty` | 8 | 8 | 8 |" in table

    # The chain `guess` has the hand-written rule, with small differences.
    assert "| Sudoku | `counters` | 32 | 32 | 32 | 0 |" in table
    assert report.place_table(written, learned, "sudoku", "guess").splitlines()[2:] == [
        "| `counters` | 32 | 32 | 160 | 160 | 0 |",
        "| `kinds` | 32 | 32 | 64 | 64 | 0 |",
        "| `pick_pair` | 16 | 16 | 136 | 136 | 16 |",
        "| `pick_open` | 16 | 16 | 272 | 392 | 1 |",
        "| `branch` | 64 | 48 | 256 | 352 | 32 |",
    ]
    names = ("counters", "kinds", "pick_open", "branch")
    hand = {name: trained.hand(written, "sudoku", block_of("sudoku", name)) for name in names}
    mine = {name: learned["sudoku", name] for name in names}

    # The two counters of a cell have swapped their places.
    swapped = np.concatenate([hand["counters"][16:], hand["counters"][:16]])
    assert (mine["counters"] == swapped).all()
    for cell in range(16):
        # A cell with 2 candidates: the hand-written neuron has -4 in the place of the -2.
        assert weights(mine["kinds"][cell]) == {cell: -2, 16 + cell: 1}
        assert weights(hand["kinds"][cell]) == {cell: 1, 16 + cell: -4}
        # An open cell.
        assert weights(mine["kinds"][16 + cell]) == {cell: -1, 16 + cell: 1}
        assert weights(hand["kinds"][16 + cell]) == {cell: 1, 16 + cell: -1}
        # The first open cell, if no cell from this one on has 2 candidates. The hand-written
        # neuron reads the cells with 2 candidates before it too. A `pick_open` neuron reads
        # the open cells in its first 16 columns.
        line = {cell: 1} | {before: -1 for before in range(cell)}
        pairs = {16 + later: -1 for later in range(cell, 16)}
        assert weights(mine["pick_open"][cell]) == line | pairs
        assert weights(hand["pick_open"][cell]) == line | {16 + other: -1 for other in range(16)}
    # `branch`: the digits 1 and 2 as by hand, one more input for the digit 3, and no weight
    # for the digit 4.
    for digit in (0, 1):
        assert (mine["branch"][digit::4] == hand["branch"][digit::4]).all()
    more = mine["branch"][2::4] - hand["branch"][2::4]
    assert all(weights(more[cell]) == {4 * cell + 3: 1, 96: -1} for cell in range(16))
    assert not mine["branch"][3::4].any() and hand["branch"][3::4].any(axis=1).all()
    text = report.neuron_text(written, "sudoku", "counters", mine["counters"], 5)
    assert "the hand-written neuron `sudoku.three_up[5]`, which has the place 21." in text
    text = report.neuron_text(written, "sudoku", "kinds", mine["kinds"], 5)
    assert "- weight +1 from the place 21 of `counters`\n- weight -2 from the place 5 of" in text
    text = report.neuron_text(written, "sudoku", "branch", mine["branch"], 22)
    assert "- weight +1 from `sudoku.cand[5,2]`, `sudoku.cand[5,3]`, the place 5 of" in text
    assert "- weight -2 from `sudoku.on`" in text
    # `branch` is the block with a target of its chain: its neurons are no inner neurons.
    assert text.startswith("The neuron in the place 22 of the block `branch` can read ")
    assert report.neuron_text(written, "sudoku", "branch", mine["branch"], 23) == (
        "The place 23 of the block `branch` is not in use: the neuron there has no weight."
    )
    text = report.neuron_text(written, "sudoku", "kinds", mine["kinds"], 5)
    assert text.startswith("The inner neuron in the place 5 of the block `kinds` can read ")

    # The maze learned another rule than the hand-written one, with fewer neurons: one `move`
    # neuron for each cell that a move enters.
    assert "| The maze | `option` | 34 | 18 | 1 | 0 |" in table
    assert "| The maze | `move` | 34 | 12 | - | - |" in table
    move, enters = learned["maze", "move"], learned["maze", "enters"]
    cells = SIZE.rows * SIZE.columns
    used = np.flatnonzero(np.abs(move).sum(axis=1))
    assert len(used) == cells == 12
    assert sorted(np.flatnonzero(enters[cell]).tolist() for cell in range(cells)) == [
        [place] for place in used.tolist()
    ]
    text = report.entering_text(written, learned, 2)
    assert "for the cell 2 reads 1 inner neuron of `move`: the place 3." in text
    assert "- weight +1 from the place 1 of `option`\n- weight -1 from the place 17 of" in text
    assert text.count("No hand-written neuron of the block has these weights.") == 3
    text = report.neuron_text(written, "sudoku", "hidden", learned["sudoku", "hidden"], 0)
    assert "the hand-written neuron `sudoku.hidden_row[3,2]`, which has the place 14." in text
    cells = learned["sudoku", "empty_cell"]
    text = report.neuron_text(written, "sudoku", "empty_cell", cells, 0)
    assert "`sudoku.no_place[4,0]`, which has the place 16 of the block `no_place`." in text
    text = report.neuron_text(written, "sat", "free", learned["sat", "free"], 0)
    assert "the hand-written neuron `sat.free[4]`, which has the place 4." in text


def test_the_saved_notebook_of_the_inner_neurons():
    """The saved outputs of the notebook have the numbers that the README and the texts of the
    notebook name. The notebook makes them at the full size, which takes some minutes: this
    test reads them and does not make them again."""
    notebook = json.loads((REPO_DIR / "notebooks" / "inner.ipynb").read_text())
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code) == 17 and all(cell["outputs"] for cell in code)
    outputs = [output for cell in code for output in cell["outputs"]]
    assert {output["output_type"] for output in outputs} == {"display_data"}
    shown = [output["data"] for output in outputs]
    text = "\n".join("".join(data.get("text/markdown", "")) for data in shown)
    figures = ["".join(data["image/svg+xml"]) for data in shown if "image/svg+xml" in data]
    assert len(figures) == 2 and "inner_places_sudoku_hidden" in figures[0]
    assert "inner_places_sudoku_empty_cell" in figures[1]
    assert "NOT" not in text

    # The small model: each of the 6 chains, each with each seed.
    assert (
        "**6 of the 6 chains are solved with each seed**: `writes` of Sudoku, `conflict` of "
        "Sudoku, `guess` of Sudoku, `moves` of the maze, `values` of SAT, `conflict` of SAT. "
        "A solved chain gives"
    ) in text
    for row in (
        "| Sudoku | `writes` | `descent` | 3 of 3 | 0; 0; 0 | 315,483 | 192; 192; 192 | 192 |",
        "| Sudoku | `conflict` | `build` | 3 of 3 | 0; 0; 0 | 315,483 | 64; 64; 64 | 64 |",
        "| Sudoku | `guess` | `derive` | 3 of 3 | 0; 0; 0 | 315,483 | 96; 96; 96 | 96 | 0; 0; 0 |",
        "| The maze | `moves` | `descent` | 3 of 3 | 0; 0; 0 | 209,104 | 30; 31; 32 | 96 |",
        "| SAT | `values` | `descent` | 3 of 3 | 0; 0; 0 | 319,935 | 5; 5; 5 | 5 | 0; 0; 0 |",
        "| SAT | `conflict` | `build` | 3 of 3 | 0; 0; 0 | 319,935 | 8; 8; 8 | 8 | 0; 0; 0 |",
        # The chains of the methods `build` and `derive`, trained with gradient descent.
        "| Sudoku | `conflict` | `build` | 3 of 3 | 0 of 3 | 38,808; 44,673; 44,431 | 10; 9; 9 |",
        "| Sudoku | `guess` | `derive` | 3 of 3 | 0 of 3 | 233,797; 234,080; 234,884 | 0; 0; 0 |",
        "| SAT | `conflict` | `build` | 3 of 3 | 3 of 3 | 0; 0; 0 | 8; 8; 8 | 8 |",
    ):
        assert row in text, row
    assert "The 27 trainings of the experiment need 12 minutes in all" in text
    # The method `derive`: the settings, and what it did at the two sizes.
    assert "- A group with 4 inputs: the list has 34 settings." in text
    assert "- A group with 9 inputs: the list has 54 settings." in text
    assert "- The method found 16 groups of neurons with a target." in text
    assert "the targets of 4,815 states that it made itself: 2,767 states for the check" in text
    assert "These 2,048 states joined the 315,483 examples." in text
    assert "- The method found 81 groups of neurons with a target." in text
    assert "the targets of 437,548 states that it made itself: 173,650 states for the" in text
    assert "These 263,898 states joined the 965,874 examples." in text
    assert text.count("passed the check and had a fit of the pick blocks: 1. The settings") == 2
    assert text.count("the counters are relu(n - 2) and relu(n - 1). The first kind reads") == 2
    assert "it is 1 for n = 2, 3, 4, and 0 for each other n." in text
    assert "it is 1 for n = 2, 3, 4, 5, 6, 7, 8, 9, and 0 for each other n." in text
    assert "- **Sudoku of 4 by 4.** 300 puzzles. The trained model stops with the correct" in text
    assert "The same answer on 300, and the same moves in the same order on 300." in text
    assert "The same answer on 300, and the same guesses in the same order on 300." in text

    # What the inner neurons learn.
    for row in (
        "| Sudoku | `hidden` | 192 | 192 | 192 | 0 |",
        "| Sudoku | `empty_cell` and `no_place` | 64 | 64 | 64 | 1 |",
        "| The maze | `option` | 34 | 18 | 1 | 0 |",
        "| The maze | `move` | 34 | 12 | - | - |",
        "| SAT | `free` | 5 | 5 | 5 | 1 |",
        "| SAT | `empty` | 8 | 8 | 8 | 1 |",
        "| Sudoku | `hidden` | 2,187 | 2,187 | 2,187 | 0 |",
        "| Sudoku | `empty_cell` and `no_place` | 324 | 324 | 324 | 1 |",
        "| SAT | `free` | 50 | 50 | 50 | 0 |",
        "| SAT | `empty` | 240 | 240 | 240 | 0 |",
        # The chain `guess`, in the table of each inner block and place by place.
        "| Sudoku | `counters` | 32 | 32 | 32 | 0 |",
        "| Sudoku | `counters` | 162 | 162 | 162 | 0 |",
        "| `counters` | 32 | 32 | 160 | 160 | 0 |",
        "| `kinds` | 32 | 32 | 64 | 64 | 0 |",
        "| `pick_pair` | 16 | 16 | 136 | 136 | 16 |",
        "| `pick_open` | 16 | 16 | 272 | 392 | 1 |",
        "| `branch` | 64 | 48 | 256 | 352 | 32 |",
        "| `counters` | 162 | 162 | 1,620 | 1,620 | 0 |",
        "| `kinds` | 162 | 162 | 324 | 324 | 0 |",
        "| `pick_pair` | 81 | 81 | 3,321 | 3,321 | 81 |",
        "| `pick_open` | 81 | 81 | 7,463 | 9,882 | 2 |",
        "| `branch` | 729 | 648 | 4,941 | 5,832 | 567 |",
    ):
        assert row in text, row
    assert "the hand-written neuron `sudoku.three_up[5]`, which has the place 21." in text
    assert "- weight +1 from the place 21 of `counters`\n- weight -2 from the place 5 of" in text
    assert "- weight +1 from the place 21 of `counters`\n- weight -1 from the place 5 of" in text
    assert "- weight +1 from `sudoku.cand[5,2]`, `sudoku.cand[5,3]`, the place 5 of" in text
    # `branch` has a target: the text does not call its neuron an inner neuron.
    assert "The neuron in the place 22 of the block `branch` can read 97 numbers." in text
    assert "The inner neuron in the place 5 of the block `pick_open` can read" in text
    assert "the hand-written neuron `sudoku.hidden_row[3,2]`, which has the place 14." in text
    assert "`sudoku.no_place[4,0]`, which has the place 16 of the block `no_place`." in text
    assert "the hand-written neuron `sat.free[4]`, which has the place 4." in text
    assert "for the cell 2 reads 1 inner neuron of `move`: the place 3." in text
    assert "- weight +1 from the place 1 of `option`\n- weight -1 from the place 17 of" in text
    assert "- weight +1 from `maze.here[1]`, `maze.here[3]`, `maze.here[6]`, `maze.free[2]`" in text
    assert "- weight +1 from `maze.here[3]`, `maze.here[11]`, `maze.free[7]`" in text
    assert "`sudoku.hidden_column[33,0]`, which has the place 1026." in text
    assert "2,187 of the 2,187 neurons of the block `hidden`. On the dashed line" in text
    assert "hand-written one: 0 points are there." in text
    assert "324 of the 324 neurons of the blocks `empty_cell` and `no_place`. On the" in text
    assert "hand-written one: 1 point is there." in text

    # The model of the full size.
    assert "- **Sudoku.** 5,915 rule neurons in 12 blocks. 2,997 of them are in 7 inner" in text
    assert "- **The maze.** 2,562 rule neurons in 5 blocks. 2,048 of them are in 2 inner" in text
    assert "- **SAT.** 642 rule neurons in 7 blocks. 290 of them are in 2 inner blocks" in text
    assert (
        "**5 of them are solved**: `writes` of Sudoku (2,187 inner neurons), `conflict` of "
        "Sudoku (324 inner neurons), `guess` of Sudoku (486 inner neurons), `values` of SAT "
        "(50 inner neurons), `conflict` of SAT (240 inner neurons). They have 3,287 inner "
        "neurons in all."
    ) in text
    assert "The script trains no chain for the weights `maze-16x16`, `maze-31x31`." in text
    for row in (
        "| `writes` | `hidden` | `descent` | yes | 0 of 965,874 | 0 of 192,566 | 2,187 of 2,187 |",
        "| `conflict` | `empty_cell`, `no_place` | `build` | yes | 0 of 965,874 | 0 of 192,566 |",
        "| `guess` | `counters`, `kinds`, `pick_pair`, `pick_open` | `derive` | yes | 0 of 965,",
        "| `values` | `free` | `descent` | yes | 0 of 967,814 | 0 of 193,770 | 50 of 50 | 0 |",
        "| `conflict` | `empty` | `build` | yes | 0 of 967,814 | 0 of 193,770 | 240 of 240 | 0 |",
    ):
        assert row in text, row
    assert "of the neurons of `sound`: 1 number. The chain has 324 places for inner" in text
    assert "- 600,000 states with few causes, for Sudoku and for SAT." in text
    # The script made no example of the maze: it trains no chain of it.
    assert (
        "- The script makes the examples of a task only if it trains a chain of this task. "
        "Here: Sudoku and SAT. It makes no example of: the maze."
    ) in text
    assert "- 2,000 made-up problems of such a task give the states of their searches." in text

    # The comparison with the three programs, on a random sample of the problems.
    assert "weights: 5% of the puzzles, and 5% of each set of mazes and of formulas." in text
    assert (
        "- **Sudoku.** 191,600 of the 3,831,994 puzzles. The model stops by itself with the "
        "correct solution on **191,600** of them. On **191,600** the run ends as the run of "
        "the hand-written model for Sudoku alone"
    ) in text
    assert "the same guesses in the same order on **2,000**." in text
    assert (
        "- **Mazes.** 11,100 of the 222,000 mazes. The model makes the moves of the normal "
        "program in the same order on **11,100** of them."
    ) in text
    assert (
        "- **SAT.** 13,100 of the 262,000 formulas. The model makes the guesses of the normal "
        "program in the same order on **13,100** of them."
    ) in text
    assert "24,200 of the 24,200 runs of a maze or of a formula stop by themselves." in text
    assert "- The comparison finds no difference in the sample." in text
    for row in (
        "| Sudoku | puzzles of `train.csv` | 3,831,994 |",
        "|  | puzzles of the sample | 191,600 |",
        "|  | the model stops with the correct solution | 191,600 |",
        "|  | the run ends as the run of the model for Sudoku alone | 191,600 |",
        "| Mazes of 31 by 31, corridors | mazes of the set | 2,000 |",
        "| Formulas with 50 variables, 3 literals | formulas of the set | 2,000 |",
    ):
        assert row in text, row

    # The problems of the training that are problems of the comparison.
    assert (
        "- **SAT.** 24 of the 2,000 made-up formulas of the training are also formulas of the "
        "comparison. 2,498 of the 262,000 formulas of the comparison are equal to one of them. "
        "2,463 of these are the empty formula, with no clause. 8 of the 400 formulas of the "
        "test are also formulas of the training."
    ) in text
    assert (
        "- **Sudoku.** 0 of the 2,000 made-up puzzles of the training are also puzzles of the "
        "comparison. 0 of the 3,831,994 puzzles of the comparison are equal to one of them."
    ) in text

    # The texts of the notebook that name numbers of the saved files of the small model.
    words = [cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "markdown"]
    words = " ".join("".join("".join(source) for source in words).split())
    small = json.loads((REPO_DIR / inner.SMALL_FILE).read_text())
    first = next(fact for fact in small["runs"][0]["chains"] if fact["chain"] == "guess")
    assert (first["asked"], first["made"]) == (4815, 2048)
    assert "it asks for 4,815 states, and 2,048 of them join its examples." in words
    written = build(SIZE)
    learned = report.learned_of(trained.load(REPO_DIR / inner.SMALL_WEIGHTS_FILE), SIZE)
    hand = trained.hand(written, "sat", block_of("sat", "free"))
    places = [int(np.flatnonzero((hand == row).all(axis=1))[0]) for row in learned["sat", "free"]]
    assert places == [4, 3, 2, 1, 0]
    assert "in the opposite order, so only the one in the place 2 is in its place." in words
    assert "four inner blocks in three layers" in words and "blocks in a row" in words
    assert "four inner blocks in a row" not in words


# ---- The chain of the guess with the method "cost" ---------------------------------------------

# A small form of the net, and small numbers of a training: for the CPU of a test.
NET = relayed.Form(4, 12, 5)
COST_FEW = (("loss", "group"), ("puzzles", 150), ("states", 300), ("tried", 3), ("least", 10))
COST_FEW += (("turns", 2), ("steps", 400), ("batch", 64), ("bins", 64))


def net_model(form=NET):
    """Return the small model whose Sudoku has the net of `relayed.py` with a form."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, form)


def cost_chain(**options):
    return dataclasses.replace(inner.COST_GUESS, options=COST_FEW + tuple(options.items()))


def test_the_chains_of_a_model_with_the_net():
    chain = inner.COST_GUESS
    assert (chain.name, chain.method, chain.source) == ("guess", "cost", "answers")
    assert inner.METHODS[-1] == "cost" and dict(chain.options) == {"loss": "group"}
    # The blocks of the chain are those of the net: the blocks that only the net reads,
    # and the two that hand-written neurons of the guess read.
    assert (*chain.inner, *chain.taught) == tuple(relayed.BLOCKS)
    assert chain.taught == ("level", "pick")
    assert set(inner.COST_CHAINS) == set(trained.TASKS)
    for task in trained.TASKS:
        known = inner.COST_CHAINS[task]
        if task == "sudoku":
            # The Sudoku has one chain more, the last one: the block `naked` alone.
            *known, last = known
            assert last is inner.ANSWER_NAKED
        if task == "sat":
            # The formulas have the chains with the source "answers": those of the method
            # "shared" with this source, and two more.
            assert known is inner.ANSWER_FORMULAS
            values, conflict, writes, can_branch = known
            assert (writes.name, can_branch.name) == ("writes", "can_branch")
            # The sites of a chain whose sites are the variables come from the causes of
            # the answers: the chain with the teacher has the order of the neurons.
            assert (values.sites, writes.sites, conflict.sites) == ("causes", "causes", "clauses")
            values = dataclasses.replace(values, sites="variables")
            known = [dataclasses.replace(one, source="teacher") for one in (values, conflict)]
        if task == "maze":
            # The maze has its chain of the method "shared" with this source, and the
            # block `arrived` as a chain more. The sites of the chain come from the links
            # of the ways: the chain with the teacher has the rows and the columns.
            assert known is inner.ANSWER_MAZE
            moves, arrived = known
            assert (moves.sites, arrived.name) == ("links", "arrived")
            known = [dataclasses.replace(moves, source="teacher", sites=None)]
        pairs = zip(known, inner.ANSWER_CHAINS[task], strict=True)
        for mine, other in pairs:
            assert mine == (chain if (task, other.name) == ("sudoku", "guess") else other)
    # Each block of SAT is in one of the chains of such a model, with the source "answers",
    # and so is each block of the maze.
    names = [n for one in inner.COST_CHAINS["sat"] for n in (*one.inner, *one.taught)]
    assert sorted(names) == sorted(b.name for b in trained.BLOCKS["sat"]) and len(names) == 7
    assert {one.source for one in inner.COST_CHAINS["sat"]} == {"answers"}
    names = [n for one in inner.COST_CHAINS["maze"] for n in (*one.inner, *one.taught)]
    assert sorted(names) == sorted(b.name for b in trained.BLOCKS["maze"]) and len(names) == 5
    assert [one.source for one in inner.COST_CHAINS["maze"]] == ["answers", "answers"]
    assert [one.name for one in inner.COST_CHAINS["sudoku"]] == [
        "guess",
        "writes",
        "conflict",
        "naked",
    ]
    assert all(one.name != "naked" for one in inner.ANSWER_CHAINS["sudoku"])
    # Each block of the Sudoku of such a model is in one of these chains, and each has the
    # source "answers": no block of it is left to the teacher.
    names = [n for one in inner.COST_CHAINS["sudoku"] for n in (*one.inner, *one.taught)]
    blocks = [b.name for b in trained.BLOCKS["sudoku"] if b.name not in trained.NO_NET]
    assert sorted(names) == sorted((*blocks, *relayed.BLOCKS)) and len(names) == 13
    assert {one.source for one in inner.COST_CHAINS["sudoku"]} == {"answers"}
    # The form of the net of the full model: the numbers of the trainings of `costed.py`.
    numbers = costed.NUMBERS
    form = relayed.Form(numbers["sends"], numbers["marks"], numbers["classes"] - 1)
    assert inner.NET_FORM == form == relayed.Form(16, 48, 15)
    # The two other chains of Sudoku are for the same blocks in a model with the net, and
    # no hand-written neuron of the net reads their inner neurons.
    model = net_model()
    for name in ("writes", "conflict"):
        assert inner.obstacles(model, "sudoku", answer_chain(name)) == []
    # The chain `naked` has no inner neuron.
    assert inner.obstacles(model, "sudoku", inner.ANSWER_NAKED) == []


def test_the_model_with_the_net_gets_the_chains_of_sat_of_a_store(written):
    """The blocks `writes` and `can_branch` of SAT are chains of a model with the net: a
    store can have them, each alone too."""
    base, sizes, key = hand_store(written), (3, 4, 5, 8), trained.key("sat", SIZE)
    assert key == "sat-5x8"
    blocks = {name: block_of("sat", name) for name in ("writes", "can_branch")}
    hands = {name: trained.hand(written, "sat", block) for name, block in blocks.items()}
    assert all(table.any() for table in hands.values())
    plain = inner.inner_model({}, base, *sizes, order=2, form=NET)
    # Tables of their own: not the hand-written ones, and not those of the base store.
    for names in (("writes",), ("can_branch",), ("writes", "can_branch")):
        store = {key: {name: 3 * hands[name] for name in names}}
        mine = inner.inner_model(store, base, *sizes, order=2, form=NET)
        for name, block in blocks.items():
            factor = 3 if name in names else 1
            assert (trained.hand(mine, "sat", block) == factor * hands[name]).all()
        assert edges(mine) != edges(plain)
        # A model with no net has no such chain: the block is a block of no chain there.
        text = f"The store has the block {sorted(names)[0]} of sat, which is in no chain."
        with pytest.raises(ValueError, match=text):
            inner.inner_model(store, base, *sizes, order=2)
    # A part of a chain of SAT is still an error, with the net too.
    free = trained.hand(written, "sat", block_of("sat", "free"))
    with pytest.raises(ValueError, match="The store has only a part of the chain values of sat"):
        inner.inner_model({key: {"free": free}}, base, *sizes, order=2, form=NET)
    # A store with each block of SAT leaves no block of SAT to the base store.
    whole = {key: dict(base[key])}
    assert set(whole[key]) == {
        name for chain in inner.COST_CHAINS["sat"] for name in (*chain.inner, *chain.taught)
    }
    other = {name: dict(one) for name, one in base.items()}
    other[key] = {name: 0 * table for name, table in base[key].items()}
    full = inner.inner_model(whole, other, *sizes, order=2, form=NET)
    assert edges(full) == edges(plain)
    assert edges(inner.inner_model({}, other, *sizes, order=2, form=NET)) != edges(plain)


@pytest.mark.parametrize("seed", [0, 3])
def test_the_chain_guess_trains_with_a_measured_cost(seed, monkeypatch):
    """The method "cost" on the CPU: the model has the neurons of the net before the
    training, and the training gives the blocks of the net their tables. The teacher gets
    no question."""
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(inner, "states_of", no_teacher)
    empty, chain = net_model(), cost_chain()
    told, drawn, puzzles_of = [], [], answers.puzzles_of

    def spied(order, count, seed, fresh=False):
        drawn.append((order, count, seed, fresh))
        return puzzles_of(order, count, seed, fresh)

    monkeypatch.setattr(answers, "puzzles_of", spied)
    states_of, checked = inner._cost_states, []

    def searched(rule, clues, found, order, count, seeds, *given):
        checked.append((rule.score.lists(), np.array(clues), count, list(seeds)))
        return states_of(rule, clues, found, order, count, seeds, *given)

    monkeypatch.setattr(inner, "_cost_states", searched)
    chains = {"sudoku": (chain,)}
    numbers = {"searches": 300, "seed": seed, "report": told.append}
    learned, facts = inner.train(SIZE, empty, ("sudoku",), chains, **numbers)
    (fact,) = facts
    assert told == facts
    # The puzzles of the training, and a fifth as many other puzzles for the second check.
    assert drawn == [(2, 300, seed, False), (2, 60, seed, True)]
    monkeypatch.setattr(answers, "puzzles_of", puzzles_of)
    assert (fact["task"], fact["chain"], fact["method"]) == ("sudoku", "guess", "cost")
    assert (fact["source"], fact["loss"], fact["form"]) == ("answers", "group", vars(NET))
    assert fact["inner"] == list(chain.inner) and fact["taught"] == ["level", "pick"]
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["examples"] == 500 and fact["test_examples"] > 50
    found = fact["answers"]
    assert (found["answers"], found["causes"], found["known"]) == (300, 64, True)
    assert fact["kinds"] == [16, 32, 16] and fact["few_clues"] and len(fact["turns"]) == 2
    # The training is that of `costed.learned_rule` with the puzzles of a lesson from
    # answers and the causes of their answers: the same turns, number for number.
    quiz, grids = answers.puzzles_of(2, 300, seed)
    causes, _ = answers.causes(grids, 2)
    numbers = dict(COST_FEW) | {"sends": 4, "marks": 12, "classes": 6}
    loss = numbers.pop("loss")
    rule, same = costed.learned_rule(quiz, grids, causes, 2, seed, 1, None, None, loss, **numbers)
    assert same["turns"] == fact["turns"] and NET.holds(rule.score)
    # Each check searches puzzles of its own with the rule of the last turn. These puzzles
    # need too few guesses, so the puzzles of a check have few clues: made of the answers
    # of the training for the first check, and of those of the other draw for the second.
    assert [one[2:] for one in checked] == [(500, [seed, 43, 0]), (100, [seed, 43, 1])]
    fresh = answers.puzzles_of(2, 60, seed, fresh=True)[1]
    for (lists, clues, _, seeds), filled in zip(checked, (grids, fresh), strict=True):
        rng = np.random.default_rng([*seeds, 1])
        wanted = answers.few_clues(np.asarray(filled), rng, *costed.NUMBERS["clues"])
        assert lists == rule.score.lists() and np.array_equal(clues, wanted)
    assert not np.array_equal(np.asarray(grids)[:60], np.asarray(fresh))
    # The tables are those of the learned rule for the form of the model.
    tables = relayed.tables(rule, NET)
    assert set(learned) == {("sudoku", name) for name in relayed.BLOCKS}
    for name, table in tables.items():
        mine = learned["sudoku", name]
        assert isinstance(mine, graph.Sparse) and mine.shape == table.shape
        assert all(np.array_equal(getattr(mine, p), getattr(table, p)) for p in vars(table))
    assert fact["weights"] == {name: len(table.values) for name, table in tables.items()}
    line = inner._line(fact)
    start = "sudoku guess (cost, from answers): solved, 0 of 500 examples wrong, 0 of "
    weights = sum(fact["weights"].values())
    assert line.startswith(start)
    assert f" test examples wrong, 2 turns, {weights} weights in the tables of the net, " in line
    # The model with the tables makes the guesses of a plain search with the learned rule,
    # and it is the model that is built with this rule.
    wired = inner.wire(empty, learned, SIZE)
    direct = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, NET, rule)
    assert edges(wired) == edges(direct) != edges(empty)
    clues, _ = trained.sudoku_puzzles(300, 2, 1000, least=0.1, most=0.45)
    fast, flat = FastKernel(wired), FastKernel(empty)
    result, other = shared.solve(fast, clues, LIMIT), shared.solve(flat, clues, LIMIT)
    assert (result.rounds > 0).all() and np.array_equal(result.done, other.done)
    for number in range(40):
        events, full = plain_events(clues[number], 2, rule)
        assert shared.sudoku_events(fast, clues[number], int(result.rounds[number])) == events
        assert result.done[number] == full
    # The learned rule needs fewer guesses than the rule with no weight, which the model
    # has before the training. In 20 trainings, with the seeds 0 to 19, it needed 0.65 to
    # 0.73 times as many.
    assert 100 < result.pushes.sum() < 0.9 * other.pushes.sum()


def test_a_rule_that_uses_fewer_neurons_than_the_model_has(monkeypatch):
    """The tables of a chain are for the form of the model. A rule that sends fewer
    numbers and has fewer marks and levels leaves neurons of the model with no weight."""
    quiz, grids = answers.puzzles_of(2, 300, 1)
    found, _ = answers.causes(grids, 2)
    rule = relayed.Rule(relayed.Graph(found, 64), made_up_rule(2, 2, 7, 3, 5).score)
    assert relayed.Form.of(rule.score) != NET and NET.holds(rule.score)
    facts = {"few_clues": True, "kinds": [16, 32, 16], "turns": []}
    monkeypatch.setattr(costed, "learned_rule", lambda *given, **named: (rule, facts))
    empty = net_model()
    chains = {"sudoku": (cost_chain(),)}
    learned, (fact,) = inner.train(SIZE, empty, ("sudoku",), chains, searches=300, seed=1)
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["examples"] > 100 and fact["test_examples"] > 30
    tables, small = relayed.tables(rule, NET), relayed.tables(rule)
    assert {name: table.shape for name, table in tables.items()} != {
        name: table.shape for name, table in small.items()
    }
    for name, table in tables.items():
        mine = learned["sudoku", name]
        assert mine.shape == table.shape and np.array_equal(mine.values, table.values)
        assert np.array_equal(mine.rows, table.rows) and np.array_equal(mine.columns, table.columns)
    direct = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, NET, rule)
    assert edges(inner.wire(empty, learned, SIZE)) == edges(direct)


def test_the_checks_of_a_cost_search_their_own_puzzles(monkeypatch):
    """With puzzles that need guesses, as those of 81 cells do, a check searches its
    puzzles as they are: the first check the puzzles of the training, and the second the
    puzzles of the other draw."""
    quiz, grids = answers.puzzles_of(2, 300, 1)
    other, _ = answers.puzzles_of(2, 60, 1, fresh=True)
    found, _ = answers.causes(grids, 2)
    rule = relayed.Rule(relayed.Graph(found, 64), made_up_rule(2, 2, 7, 3, 5).score)
    facts = {"few_clues": False, "kinds": [16, 32, 16], "turns": []}
    monkeypatch.setattr(costed, "learned_rule", lambda *given, **named: (rule, facts))
    states_of, checked = inner._cost_states, []

    def searched(given_rule, clues, *given):
        checked.append((given_rule, np.array(clues)))
        return states_of(given_rule, clues, *given)

    monkeypatch.setattr(inner, "_cost_states", searched)
    chains = {"sudoku": (cost_chain(),)}
    learned, (fact,) = inner.train(SIZE, net_model(), ("sudoku",), chains, searches=300, seed=1)
    assert [one[0] for one in checked] == [rule, rule]
    assert np.array_equal(checked[0][1], quiz) and np.array_equal(checked[1][1], other)
    assert not np.array_equal(np.asarray(quiz)[:60], np.asarray(other))
    # A puzzle of 16 cells with one answer needs no guess: no check has a state, and the
    # chain is not solved.
    assert (fact["examples"], fact["test_examples"]) == (0, 0)
    assert learned == {} and not fact["exact"]


def test_one_run_trains_two_chains_of_a_model_with_the_net(monkeypatch):
    """The chains `conflict` and `guess` of Sudoku in one run of the module, for a model
    with the net: the first with the method "shared" and the second with the method "cost",
    both from puzzles and their answers. The teacher gives no target and gets no question."""
    monkeypatch.setattr(inner, "teacher", no_teacher)
    monkeypatch.setattr(inner, "_cause_sites", no_teacher)
    empty = net_model()
    chains = {"sudoku": (answer_chain("conflict"), cost_chain())}
    few = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
    few |= {"harden": 1500, "batch": 1024, "device": "cpu", "seed": 2}
    learned, (first, second) = inner.train(SIZE, empty, ("sudoku",), chains, **few)
    assert (first["chain"], first["method"], first["source"]) == ("conflict", "shared", "answers")
    assert (second["chain"], second["method"], second["source"]) == ("guess", "cost", "answers")
    assert first["exact"] and second["exact"] and second["wrong_examples"] == 0
    # The numbers of the run are for the other method: the chain with a cost has its own.
    assert len(second["turns"]) == 2 and second["turns"][0]["puzzles"] == 150
    names = {"empty_cell", "no_place", "sound", *relayed.BLOCKS}
    assert set(learned) == {("sudoku", name) for name in names}
    # The same puzzles and the same causes for both chains: those of the seed of the run.
    assert first["answers"]["answers"] == second["answers"]["answers"] == 300
    assert first["answers"]["causes"] == second["answers"]["causes"] == 64
    quiz, grids = answers.puzzles_of(2, 300, 2)
    causes, _ = answers.causes(grids, 2)
    numbers = dict(COST_FEW) | {"sends": 4, "marks": 12, "classes": 6}
    loss = numbers.pop("loss")
    rule, same = costed.learned_rule(quiz, grids, causes, 2, 2, 1, "cpu", None, loss, **numbers)
    assert same["turns"] == second["turns"]
    # The model with both: the guesses of the plain search with the learned rule, also on
    # puzzles with no solution, which the learned conflict ends.
    fast = FastKernel(inner.wire(empty, learned, SIZE))
    puzzles = small_puzzles(300, seed=9)
    result = shared.solve(fast, puzzles, LIMIT)
    assert (result.rounds > 0).all() and 20 < result.failed.sum() < 280
    assert result.pushes.sum() > 300
    for number, puzzle in enumerate(puzzles):
        events, full = plain_events(puzzle, 2, rule)
        assert shared.sudoku_events(fast, puzzle, int(result.rounds[number])) == events
        assert result.done[number] == full and result.failed[number] == (not full)


def test_a_chain_with_a_cost_that_gets_no_rule(monkeypatch):
    empty = net_model()
    chains = {"sudoku": (cost_chain(),)}

    def failed(**named):
        learned, (fact,) = inner.train(SIZE, empty, ("sudoku",), chains, **named)
        assert learned == {} and not fact["exact"] and "wrong_examples" not in fact
        assert inner._line(fact).startswith("sudoku guess (cost, from answers): not solved, the")
        return fact

    # Too few answers for the search for the causes.
    fact = failed(searches=5)
    assert fact["failed"].startswith("A candidate is in no answer") and "turns" not in fact
    # Answers that give other causes than those of the Sudoku of the model: the search of
    # the model is for the causes of this Sudoku. Here the search for the causes misses one.
    causes = answers.causes
    with monkeypatch.context() as patch:
        patch.setattr(answers, "causes", lambda *given: (causes(*given)[0][:-1], {"causes": 63}))
        fact = failed(searches=300)
    assert fact["answers"] == {"causes": 63, "known": False} and "turns" not in fact
    assert fact["failed"].startswith("The answers give other causes than those of the Sudoku")
    # A cause two times is one cause more than the Sudoku of the model has.
    with monkeypatch.context() as patch:
        twice = lambda *given: ([*causes(*given)[0], causes(*given)[0][3][::-1]], {})  # noqa: E731
        patch.setattr(answers, "causes", twice)
        fact = failed(searches=300)
    assert fact["answers"] == {"known": False} and "turns" not in fact
    # The causes in another order, and the candidates of a cause in another order, are the
    # causes of the Sudoku.
    with monkeypatch.context() as patch:
        turned = lambda *given: ([c[::-1] for c in causes(*given)[0][::-1]], {})  # noqa: E731
        patch.setattr(answers, "causes", turned)
        _, (fact,) = inner.train(SIZE, empty, ("sudoku",), chains, searches=300)
    assert fact["answers"] == {"known": True} and fact["exact"]
    # A turn that keeps too few states.
    chains = {"sudoku": (cost_chain(least=10**6),)}
    fact = failed(searches=300)
    assert fact["failed"] == "A turn of the training kept too few states."
    assert fact["answers"]["known"] and len(fact["turns"]) == 1
    # Tables that are not the rule in a state are no solved chain, and the model does not
    # get them.
    chains = {"sudoku": (cost_chain(),)}
    monkeypatch.setattr(inner, "cost_wrong", lambda *given: 3)
    learned, (fact,) = inner.train(SIZE, empty, ("sudoku",), chains, searches=300)
    assert learned == {} and not fact["exact"] and fact["wrong_examples"] == 3
    assert "not solved, 3 of 500 examples wrong" in inner._line(fact)
    # The same for a wrong state of one check alone: of the second, or of the first.
    for wrong in ((0, 7), (3, 0)):
        counts = iter(wrong)
        monkeypatch.setattr(inner, "cost_wrong", lambda *given, counts=counts: next(counts))
        learned, (fact,) = inner.train(SIZE, empty, ("sudoku",), chains, searches=300)
        assert learned == {} and not fact["exact"] and "failed" not in fact
        assert (fact["wrong_examples"], fact["test_wrong_examples"]) == wrong
        text = f"not solved, {wrong[0]} of 500 examples wrong, {wrong[1]} of "
        assert text in inner._line(fact)
    # A check with no state says nothing: the chain is not solved.
    monkeypatch.setattr(inner, "cost_wrong", lambda *given: 0)
    states = inner._cost_states
    for place in (0, 1):
        calls = iter(range(2))

        def few(*given, place=place, calls=calls, **named):
            found = states(*given, **named)
            return found[:0] if next(calls) == place else found

        with monkeypatch.context() as patch:
            patch.setattr(inner, "_cost_states", few)
            learned, (fact,) = inner.train(SIZE, empty, ("sudoku",), chains, searches=300)
        assert learned == {} and not fact["exact"]
        assert fact["failed"] == "A check of the tables of the rule has no state."
        assert [fact["examples"] == 0, fact["test_examples"] == 0] == [place == 0, place == 1]
        assert "not solved, " in inner._line(fact) and "has no state., " in inner._line(fact)


def test_the_check_of_the_tables_of_a_rule():
    quiz, grids = answers.puzzles_of(2, 300, 1)
    causes, _ = answers.causes(grids, 2)
    numbers = dict(COST_FEW) | {"sends": 4, "marks": 12, "classes": 6, "turns": 1}
    loss = numbers.pop("loss")
    rule, _ = costed.learned_rule(quiz, grids, causes, 2, 1, 1, None, None, loss, **numbers)
    rng = np.random.default_rng(5)
    clues = answers.few_clues(np.asarray(grids), rng, 0.1, 0.3)
    states = inner._cost_states(rule, clues, causes, 2, 80, [1, 2], 20_000)
    assert states.shape == (80, 64) and states.dtype == bool
    assert len(np.unique(states, axis=0)) > 40
    # Other seeds give other states, and the same seeds the same ones.
    again = inner._cost_states(rule, clues, causes, 2, 80, [1, 2], 20_000)
    other = inner._cost_states(rule, clues, causes, 2, 80, [1, 3], 20_000)
    assert np.array_equal(states, again) and not np.array_equal(states, other)
    tables = relayed.tables(rule, NET)
    assert inner.cost_wrong(rule, tables, NET, states, 4) == 0
    # A block with other weights: the check finds states for each block. It reads the
    # states that it gets, and no other one: a weight that no neuron uses in them can be
    # another number.
    for name, table in tables.items():
        broken = tables | {name: dataclasses.replace(table, values=-table.values)}
        assert inner.cost_wrong(rule, broken, NET, states, 4) > 40, name
    assert inner.cost_wrong(rule, tables, NET, states[:0], 4) == 0
    # The check needs the table of each block, and no other: a model keeps the weights
    # that it has for a block with no table, and the check would say nothing of them.
    less = {name: table for name, table in tables.items() if name != "pick"}
    for some in ({}, less, tables | {"naked": tables["pick"]}):
        for count in (0, 80):
            with pytest.raises(ValueError, match="needs the table of each block of the net"):
                inner.cost_wrong(rule, some, NET, states[:count], 4)
    # A table for another form of the net has no row for a neuron, or one too many.
    other_form = relayed.tables(rule, relayed.Form(NET.sends + 1, NET.marks, NET.levels))
    for name in ("sent", "mark"):
        with pytest.raises(ValueError, match=f"The table of the block {name} has a wrong form"):
            inner.cost_wrong(rule, tables | {name: other_form[name]}, NET, states, 4)
    # The tables of another rule are wrong in most states.
    other, _ = costed.learned_rule(quiz, grids, causes, 2, 2, 1, None, None, loss, **numbers)
    assert inner.cost_wrong(rule, relayed.tables(other, NET), NET, states, 4) > 40


def test_a_chain_that_cannot_have_a_cost(written, monkeypatch):
    empty, chain = net_model(), cost_chain()

    def refused(text, model=empty, task="sudoku", **changes):
        mine = dataclasses.replace(chain, **changes)
        with pytest.raises(ValueError, match=text):
            inner.train(SIZE, model, (task,), {task: (mine,)}, searches=300)

    refused("is for a chain of Sudoku with the source `answers`", task="maze")
    refused("is for a chain of Sudoku with the source `answers`", source="teacher")
    refused("its blocks are those of the net of `relayed.py`", inner=chain.inner[:-1])
    refused("its blocks are those of the net of `relayed.py`", taught=("level", "pick", "naked"))
    refused("the model has no neurons of this net", model=written)
    refused("the net of the model has no mark", model=net_model(relayed.Form(2, 0, 3)))
    refused("its loss is one of", options=(("loss", "other"),))
    # The numbers of the neurons of the net are those of the model, and not an option. The
    # number `clear` and the pair `clues` are none: this training does not read the first.
    assert set(costed.NUMBERS) - set(inner.COST_NUMBERS) == {
        "sends",
        "marks",
        "classes",
        "clear",
        "clues",
    }
    for name in ("sends", "marks", "classes", "clear", "clues", "no_such_number"):
        refused(f"it has no number `{name}`", options=((name, 3),))
    # A number of a training is a whole number, 1 or more: `puzzles` of -1 would be each
    # puzzle but the last one.
    for name in inner.COST_NUMBERS:
        for wrong in (0, -1, 2.5, True):
            text = f"its number `{name}` is a whole number, 1 or more"
            refused(text, options=((name, wrong),))
    # The puzzles of a training are those of the order of the sizes: a model with a Sudoku
    # of another order is an error, before each puzzle.
    size = shared.Sizes(3, 2, 2, 3, 4)
    large = shared.build(2, 2, 3, 4, form=relayed.Form(1, 1, 1))

    def no_puzzle(*given, **named):
        raise AssertionError("The training drew a puzzle.")

    monkeypatch.setattr(answers, "puzzles_of", no_puzzle)
    refused("the Sudoku of the model has another order than the sizes", model=large)
    with pytest.raises(ValueError, match="has another order than the sizes"):
        inner.train(size, empty, ("sudoku",), {"sudoku": (chain,)}, searches=300)
    # A Sudoku of 81 cells has the puzzles of the first half of the set at most.
    with pytest.raises(ValueError, match="puzzles at most for this size"):
        inner.train(size, large, ("sudoku",), {"sudoku": (chain,)}, searches=10**7)


def test_the_model_with_the_net_gets_the_weights_of_a_store(tmp_path, written):
    rule = made_up_rule(2, 3, 9, 4, 5)
    tables = relayed.tables(rule, NET)
    base, empty = hand_store(written), net_model()
    sizes = (3, 4, 5, 8)
    # A store with no chain: the model with the net, and the rule with no weight in it.
    same = inner.inner_model({}, base, *sizes, order=2, form=NET)
    assert isinstance(same, inner.Sized) and shared.sizes(same) == SIZE
    assert edges(same) == edges(empty)
    # A chain that the store does not have has the weights of the base store, also in a
    # model with the net: here `naked`, with other weights than the hand-written ones.
    other = {key: dict(blocks) for key, blocks in base.items()}
    other["sudoku-2"]["naked"] = 2 * base["sudoku-2"]["naked"]
    kept = inner.inner_model({}, other, *sizes, order=2, form=NET)
    wanted = trained.wire(empty, {("sudoku", "naked"): other["sudoku-2"]["naked"]})
    assert edges(kept) == edges(wanted) != edges(empty)
    # The chain `guess` of such a model is the net: with its tables, the model is the one
    # that is built with the rule.
    direct = shared.build(*sizes, 2, NET, rule)
    model = inner.inner_model({"sudoku-2": dict(tables)}, base, *sizes, order=2, form=NET)
    assert edges(model) == edges(direct) and model.count == direct.count
    # With each other chain too, with its inner neurons in other places, and from a file.
    store = {trained.key(task, SIZE): {} for task in trained.TASKS}
    for task in trained.TASKS:
        for number, chain in enumerate(inner.CHAINS[task]):
            if (task, chain.name) != ("sudoku", "guess"):
                store[trained.key(task, SIZE)] |= shuffled(written, task, chain, seed=number)
    store["sudoku-2"] |= tables
    names = {name for chain in inner.COST_CHAINS["sudoku"] for name in chain.inner + chain.taught}
    # The block `naked` is a chain of its own in such a model: the store can have it.
    assert names - set(store["sudoku-2"]) == {"naked"}
    naked = block_of("sudoku", "naked")
    hand = trained.hand(written, "sudoku", naked)
    # A table of its own: not the hand-written one, and not that of the base store.
    stored = 3 * hand
    assert (other["sudoku-2"]["naked"] == 2 * hand).all() and hand.any()
    store["sudoku-2"]["naked"] = stored
    assert set(store["sudoku-2"]) == names
    # The block then has the table of the store, and not that of the base store.
    mine = inner.inner_model(store, other, *sizes, order=2, form=NET)
    assert (trained.hand(mine, "sudoku", naked) == stored).all()
    assert edges(mine) == edges(inner.inner_model(store, base, *sizes, order=2, form=NET))
    # A store with each other table and no table of `naked`: the block has the table of
    # the base store.
    less = {key: dict(blocks) for key, blocks in store.items()}
    del less["sudoku-2"]["naked"]
    assert {key: len(blocks) for key, blocks in less.items()} == {
        key: len(blocks) - (key == "sudoku-2") for key, blocks in store.items()
    }
    without = inner.inner_model(less, other, *sizes, order=2, form=NET)
    assert (trained.hand(without, "sudoku", naked) == 2 * hand).all()
    # The runs below have the hand-written table.
    store["sudoku-2"]["naked"] = hand
    # A model with no net has no such chain: the block is a block of no chain there.
    with pytest.raises(ValueError, match="has the block naked of sudoku, which is in no chain"):
        inner.inner_model({"sudoku-2": {"naked": hand}}, base, *sizes, order=2)
    trained.save(tmp_path / "net.npz", store)
    full = inner.inner_model(trained.load(tmp_path / "net.npz"), base, *sizes, order=2, form=NET)
    assert edges(full) == edges(inner.inner_model(store, base, *sizes, order=2, form=NET))
    assert len(full.gx_weight) == len(direct.gx_weight) and edges(full) != edges(direct)
    fast = FastKernel(full)
    clues = trained.sudoku_puzzles(60, 2, seed=61, least=0.1, most=0.4)[0]
    result = shared.solve(fast, clues, LIMIT)
    assert (result.rounds > 0).all() and result.pushes.sum() > 60
    for number, puzzle in enumerate(clues):
        events, full_grid = plain_events(puzzle, 2, rule)
        assert shared.sudoku_events(fast, puzzle, int(result.rounds[number])) == events
        assert result.done[number] == full_grid
    mazes = maze.random_mazes(60, 3, 4, seed=62)
    counts = shared.compare_mazes(fast, mazes, LIMIT)
    assert counts["stopped"] == counts["same_answer"] == counts["same_moves"] == 60
    formulas = sat.mixed_formulas(60, 5, 0, 8, seed=63)
    counts = shared.compare_formulas(fast, formulas, LIMIT)
    assert counts["stopped"] == counts["same_answer"] == counts["same_guesses"] == 60
    # A part of the net is no chain, and the blocks of the other rule of a guess are in
    # no chain of such a model. The net is in no chain of a model with no form.
    part = {"sudoku-2": {"sent": tables["sent"], "mark": tables["mark"]}}
    with pytest.raises(ValueError, match="The store has only a part of the chain guess of sudoku"):
        inner.inner_model(part, base, *sizes, order=2, form=NET)
    part = {"sudoku-2": {"counters": base["sudoku-2"]["counters"]}}
    with pytest.raises(ValueError, match="the block counters of sudoku, which is in no chain"):
        inner.inner_model(part, base, *sizes, order=2, form=NET)
    with pytest.raises(ValueError, match="of sudoku, which is in no chain"):
        inner.inner_model({"sudoku-2": dict(tables)}, base, *sizes, order=2)
    # The tables are for the form of the model.
    with pytest.raises(ValueError, match="of sudoku have a wrong form"):
        inner.inner_model({"sudoku-2": dict(tables)}, base, *sizes, order=2, form=inner.NET_FORM)
