"""These tests cover the trainer. They use made-up puzzles, small settings and a small model.

On the central processing unit (CPU), a run that stops and continues is exactly the same as a run
with no stop. The tests compare all saved values, except the times, and the next random draws. They
stop a run in the middle of an epoch, before, during and after a progress score, and at each named
checkpoint. One of them uses the full model. A different test compares a branch with a run that
uses the final schedule from the start. Only the times and the record of the branch are different.
If the loss or the gradient norm is not finite, there is no update and no new checkpoint.
"""

import copy
import dataclasses
import json
import math
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from made_up import made_up_puzzles

from bdh_sudoku import checkpoint, data, model, score, split, train
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.symmetry import apply_symmetries, random_symmetries

PUZZLES = made_up_puzzles(16, seed=70)[0]
CPU = torch.device("cpu")
SCORE_BATCH = train.BATCH_SIZE  # The tests change this constant.

# The rows of the sets are in different orders. The training set has 20 puzzles.
ROWS = np.random.default_rng(71).permutation(len(PUZZLES.clues)).astype(np.int32)
ARRAYS = {
    "training": np.sort(ROWS[:20]),
    "selection": ROWS[20:30],
    "selection_random": np.arange(10) % 3 != 0,
}

# One update uses 6 puzzles. Thus the updates 4 and 7 use puzzles of two epochs.
SMALL = {
    "name": "run",
    "layers": 2,
    "p_max": 3,
    "r_steps": 4,
    "k_group": 2,
    "updates": 10,
    "decay_start": 8,
    "warmup": 3,
    "groups": 2,
    "group_size": 3,
    "gradient_limit": 0.5,
    "progress_every": 4,
    "progress_puzzles": 5,
    "progress_passes": 4,
    "log_every": 3,
}


@pytest.fixture(autouse=True)
def small_numbers(monkeypatch):
    monkeypatch.setattr(model, "NEURONS", 64)
    monkeypatch.setattr(train, "BATCH_SIZE", 2)


@pytest.fixture(autouse=True)
def signal_handlers():
    """Restore the signal handlers after each test, because the command changes them."""
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in handlers.items():
        signal.signal(number, handler)


def open_run(runs, config=SMALL, resume=False, arrays=ARRAYS, puzzles=PUZZLES):
    return train.open_run(config, runs, puzzles, arrays, CPU, resume)


def new_trainer(**changes):
    values = {name: value for name, value in SMALL.items() if name != "name"} | changes
    return train.Trainer(train.make_settings(**values), PUZZLES, ARRAYS, CPU)


def without_times(state):
    """Return a copy of the state with no times, because they are different each time."""
    return copy.deepcopy(state) | {
        "window": [(loss, norm) for loss, norm, _ in state["window"]],
        "log": [{key: line[key] for key in line if key != "seconds"} for line in state["log"]],
    }


def assert_same(first, second):
    assert type(first) is type(second)
    if isinstance(first, torch.Tensor):
        assert first.dtype == second.dtype and torch.equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_same(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for one, other in zip(first, second, strict=True):
            assert_same(one, other)
    else:
        assert first == second


def assert_same_trainers(first, second):
    """Compare all values of a checkpoint, the real weights and optimizer, and the next draws.

    If `state` has the wrong weights, the values of the two checkpoints can still be the same.
    """
    assert_same(without_times(first.state()), without_times(second.state()))
    for name in ("model", "ema", "optimizer"):
        assert_same(getattr(first, name).state_dict(), getattr(second, name).state_dict())
        assert_same(first.state()[name], getattr(first, name).state_dict())
    for _ in range(8):
        assert_same(first.draws.next_group(), second.draws.next_group())


# ---- The settings and the schedules ----


def test_loss_steps_are_the_table_of_the_recipe():
    assert train.LOSS_STEPS == {1: (32, 32, 16), 2: (16, 16, 8), 4: (8, 8, 4)}
    assert tuple(train.LOSS_STEPS) == model.LAYER_COUNTS
    for layers, (p_max, r_steps, k_group) in train.LOSS_STEPS.items():
        settings = train.make_settings(layers)
        assert (settings.p_max, settings.r_steps, settings.k_group) == (p_max, r_steps, k_group)
        assert layers * (p_max + r_steps) == 64
        assert layers * k_group == 16
        assert r_steps % k_group == 0


def test_default_settings_are_the_recipe_of_the_search_runs():
    values = dataclasses.asdict(train.make_settings(2))
    for name in ("layers", "p_max", "r_steps", "k_group"):
        del values[name]
    assert values == {
        "updates": 62_500,
        "decay_start": 50_000,
        "warmup": 1_000,
        "rate": 0.001,
        "last_rate": 0.0001,
        "beta_1": 0.9,
        "beta_2": 0.999,
        "weight_decay": 0.1,
        "gradient_limit": 1.0,
        "ema_limit": 0.999,
        "groups": 4,
        "group_size": 64,
        "progress_every": 5_000,
        "progress_puzzles": 10_000,
        "progress_passes": 512,
        "checkpoint_minutes": 30,
        "named_every": 10_000,
        "log_every": 50,
        "dropout": 0.0,
        "neurons": None,
        "flood": 0.0,
    }
    # All scores use the same batch size. It must divide the 10,000 puzzles.
    assert SCORE_BATCH == score.BATCH_SIZE == 1_000
    assert 10_000 % SCORE_BATCH == 0


def config(name):
    return json.loads((REPO_DIR / "configs" / f"{name}.json").read_text())


@pytest.mark.parametrize("layers", model.LAYER_COUNTS)
def test_configs_are_the_search_runs_and_the_final_runs(layers):
    search, final = config(f"search_{layers}"), config(f"final_{layers}")
    assert search == {"name": f"search_{layers}", "layers": layers}
    assert final.keys() == {"name", "start", "changes"} and final["name"] == f"final_{layers}"
    settings = train.make_settings(layers)
    start = f"{search['name']}/named/update_{settings.decay_start:08d}.pt"
    assert final["start"] == start == f"search_{layers}/named/update_00050000.pt"
    assert final["changes"] == {"updates": 125_000, "decay_start": 100_000}
    # The final run does not use the decay of the search run.
    final_settings = dataclasses.replace(settings, **final["changes"])
    assert all(train.learning_rate(u, final_settings) == 0.001 for u in range(50_001, 100_002))
    assert train.learning_rate(50_002, settings) < 0.001


@pytest.mark.parametrize("layers", model.LAYER_COUNTS)
def test_planned_runs_keep_a_checkpoint_each_10_000_updates(layers):
    search, final = train.make_settings(layers), config(f"final_{layers}")
    kept = [updates for updates in range(62_501) if train.is_named(updates, 0, search)]
    assert kept == [10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 62_500]
    start = checkpoint.number_of_updates(Path(final["start"]))
    settings = dataclasses.replace(search, **final["changes"])
    kept = [n for n in range(start, 125_001) if train.is_named(n, start, settings)]
    assert start == 50_000
    assert kept == [60_000, 70_000, 80_000, 90_000, 100_000, 110_000, 120_000, 125_000]


@pytest.mark.parametrize(
    "changes, last_rate",
    [({}, 0.000100072), ({"updates": 125_000, "decay_start": 100_000}, 0.000100036)],
)
def test_learning_rates(changes, last_rate):
    settings = train.make_settings(1, **changes)
    updates, start = settings.updates, settings.decay_start

    def rate(update):
        return train.learning_rate(update, settings)

    assert rate(1) == pytest.approx(0.000001, rel=1e-12)
    assert rate(999) == pytest.approx(0.000999, rel=1e-12)
    assert rate(1_000) == rate(1_001) == rate(start) == 0.001
    # In the formula of the decay, the first update has no change.
    assert rate(start + 1) == 0.001
    assert rate(start + 2) == pytest.approx(0.001 - 0.0009 / (updates - start), rel=1e-12)
    for update in (start + 3, (start + updates) // 2, updates - 1, updates):
        expected = 0.001 - 0.0009 * (update - 1 - start) / (updates - start)
        assert rate(update) == pytest.approx(expected, rel=1e-12)
    assert rate(updates) == pytest.approx(last_rate, rel=1e-12)
    rates = [rate(update) for update in range(1, updates + 1)]
    assert all(a < b for a, b in zip(rates[:999], rates[1:1_000], strict=True))
    assert all(a > b for a, b in zip(rates[start:-1], rates[start + 1 :], strict=True))


def test_ema_decay():
    settings = train.make_settings(1)
    assert train.ema_decay(0, settings) == 1 / 10
    assert train.ema_decay(1, settings) == 2 / 11
    assert train.ema_decay(8_989, settings) == 8_990 / 8_999 < 0.999
    assert train.ema_decay(8_990, settings) == train.ema_decay(10**6, settings) == 0.999


@pytest.mark.parametrize(
    "values, message",
    [
        ({"layers": 3}, "must be 1, 2 or 4, and not 3"),
        ({"layers": 1, "k_group": 5}, "r_steps must be a multiple of k_group"),
        ({"layers": 1, "warmup": 0}, "0 < warmup"),
        ({"layers": 1, "warmup": 50_001}, "0 < warmup"),
        ({"layers": 1, "updates": 50_000}, "0 < warmup"),
    ],
)
def test_wrong_settings_are_errors(values, message):
    with pytest.raises(ValueError, match=message):
        train.make_settings(**values)


def test_unknown_settings_are_errors():
    for name in ("learning_rate", "score_batch"):
        with pytest.raises(TypeError, match=name):
            train.make_settings(1, **{name: 1})


# ---- The random draws ----


def make_draws(puzzles, **values):
    return train.Draws(train.make_settings(**({"layers": 1, "group_size": 4} | values)), puzzles)


def test_each_epoch_uses_each_puzzle_one_time_in_a_new_order():
    draws = make_draws(10)
    chosen = np.concatenate([draws.next_group()[0].numpy() for _ in range(15)])
    epochs = chosen.reshape(6, 10)
    assert all(sorted(epoch) == list(range(10)) for epoch in epochs.tolist())
    assert len({tuple(epoch) for epoch in epochs.tolist()}) == 6
    assert draws.position == 60


def test_one_group_can_use_more_than_two_epochs():
    draws = make_draws(3, group_size=8)
    chosen = draws.next_group()[0].numpy()
    assert sorted(chosen[:3]) == sorted(chosen[3:6]) == [0, 1, 2]
    assert len(chosen) == draws.position == 8


def test_all_layer_counts_use_the_same_puzzles_and_symmetries():
    all_draws = [make_draws(50, layers=layers) for layers in model.LAYER_COUNTS]
    free_steps = [[], [], []]
    for _ in range(200):
        groups = [draws.next_group() for draws in all_draws]
        for place, (chosen, cells, digits, number) in enumerate(groups):
            assert_same([chosen, cells, digits], list(groups[0][:3]))
            free_steps[place].append(number)
    for numbers, (p_max, _, _) in zip(free_steps, train.LOSS_STEPS.values(), strict=True):
        assert max(numbers) == p_max and min(numbers) == 0


def test_each_number_of_free_steps_has_the_same_chance():
    draws = make_draws(4, p_max=3, group_size=1)
    numbers = [draws.next_group()[3] for _ in range(4_000)]
    counts = np.bincount(numbers, minlength=4)
    # The expected count is 1,000, and its standard deviation is about 27.
    assert len(counts) == 4 and (abs(counts - 1_000) < 130).all()


def test_all_streams_of_random_numbers_are_different(monkeypatch):
    streams = [(train.ORDER, epoch) for epoch in range(50)]
    streams += [(stream,) for stream in (train.SYMMETRIES, train.FREE_STEPS, train.WEIGHTS)]
    for seed in (0, 71001):
        monkeypatch.setattr(train, "SEED", seed)
        sequences = [train.seed_sequence(*stream) for stream in streams]
        states = {tuple(sequence.generate_state(8).tolist()) for sequence in sequences}
        assert len(states) == len(streams) == 53


def test_draws_use_the_seed_and_their_own_streams():
    """Calculate the first draws again from the seed and the numbers of the streams."""

    def sequence(*stream):
        return np.random.SeedSequence(71001, spawn_key=stream)

    def numpy_generator(*stream):
        return np.random.Generator(np.random.PCG64(sequence(*stream)))

    def torch_generator(stream):
        return torch.Generator().manual_seed(int(sequence(stream).generate_state(1, np.uint64)[0]))

    draws = make_draws(10, p_max=9)
    order = np.concatenate([numpy_generator(0, epoch).permutation(10) for epoch in range(4)])
    symmetries, free_steps = torch_generator(1), numpy_generator(2)
    for first in range(0, 40, 4):
        chosen = torch.from_numpy(order[first : first + 4])
        expected = (chosen, *random_symmetries(4, symmetries))
        assert_same(draws.next_group(), (*expected, int(free_steps.integers(0, 10))))
    assert_same(new_trainer().model.state_dict(), model.BDH(2, torch_generator(3)).state_dict())


def test_new_seed_changes_each_type_of_draw(monkeypatch):
    assert train.SEED == 71001
    groups, weights = [], []
    for seed in (71001, 71001, 71002):
        monkeypatch.setattr(train, "SEED", seed)
        draws = make_draws(50, p_max=32)
        groups.append([draws.next_group() for _ in range(20)])
        weights.append(new_trainer().model.state_dict())
    assert_same(groups[0], groups[1])
    assert_same(weights[0], weights[1])
    for place in range(4):
        first, other = ([group[place] for group in groups[k]] for k in (0, 2))
        with pytest.raises(AssertionError):
            assert_same(first, other)
    assert not torch.equal(weights[0]["E"], weights[2]["E"])


def test_first_weights_use_the_state_of_the_generator():
    generators = [train.torch_generator(train.WEIGHTS) for _ in range(2)]
    for generator in generators:
        torch.rand(5, generator=generator)
    weights = model.BDH(1, generators[0]).state_dict()
    for value in weights.values():
        expected = 0.02 * torch.randn(value.shape, generator=generators[1])
        torch.testing.assert_close(value, expected, rtol=1e-5, atol=0)


def test_state_of_the_draws_gives_the_same_next_draws():
    draws = make_draws(10)
    for _ in range(4):
        draws.next_group()
    state = copy.deepcopy(draws.state())
    expected = [draws.next_group() for _ in range(10)]
    new = make_draws(10)
    new.load_state(state)
    assert_same([new.next_group() for _ in range(10)], expected)


# ---- The data ----


def test_trainer_uses_only_the_training_rows_and_the_progress_rows():
    trainer = new_trainer()
    used = np.concatenate([ARRAYS["training"], train.progress_rows(ARRAYS, 5)])
    assert not set(used) & set(ROWS[30:])
    # Other rows have wrong values. They have no effect on the checksum or the training.
    clues, solutions = np.full_like(PUZZLES.clues, 99), np.full_like(PUZZLES.solutions, 99)
    clues[used], solutions[used] = PUZZLES.clues[used], PUZZLES.solutions[used]
    wrong = dataclasses.replace(PUZZLES, clues=clues, solutions=solutions)
    other = train.Trainer(trainer.settings, wrong, ARRAYS, CPU)
    for _ in range(4):
        trainer.update()
        other.update()
    trainer.score_progress()
    other.score_progress()
    assert_same_trainers(trainer, other)


def test_progress_puzzles_are_fixed_random_puzzles_of_the_selection_set():
    rng = np.random.default_rng(72)
    rows = rng.permutation(30_000)[:12_000].astype(np.int32)
    arrays = {"selection": rows, "selection_random": rng.random(12_000) < 0.9}
    found = train.progress_rows(arrays, 10_000)
    random_rows = np.array(sorted(rows[arrays["selection_random"]]))
    expected = np.random.Generator(np.random.PCG64(71005)).permutation(random_rows)[:10_000]
    np.testing.assert_array_equal(found, expected)
    assert len(set(found.tolist())) == 10_000
    assert set(found.tolist()) <= set(random_rows.tolist())
    # The order of the selection set has no effect.
    order = rng.permutation(12_000)
    shuffled = {name: values[order] for name, values in arrays.items()}
    np.testing.assert_array_equal(train.progress_rows(shuffled, 10_000), found)
    with pytest.raises(ValueError, match="puzzles, and not 12000 or more"):
        train.progress_rows(arrays, 12_000)


# ---- The loss and the updates ----


def group_reference(trainer, draws, weights):
    """Calculate the loss and the gradients of one group from the recipe.

    Each part starts again with no gradient. Thus no gradient can go to an earlier part.
    """
    settings = trainer.settings
    chosen, cells, digits, free_steps = draws.next_group()
    rows = ARRAYS["training"][chosen.numpy()]
    clues, solutions = (
        apply_symmetries(torch.from_numpy(grids[rows]), cells, digits)
        for grids in (PUZZLES.clues, PUZZLES.solutions)
    )
    total, gradients = 0.0, {name: torch.zeros_like(value) for name, value in weights.items()}
    for first in range(0, settings.r_steps, settings.k_group):
        reference = model.BDH(settings.layers, torch.Generator())
        reference.load_state_dict(weights)
        with torch.no_grad():
            v = v0 = reference.embed(clues)
            for _ in range(free_steps + first):
                v = reference.step(v, v0)
        v0 = reference.embed(clues)
        loss = 0.0
        for _ in range(settings.k_group):
            v = reference.step(v, v0)
            chances = reference.logits(v).log_softmax(-1)
            loss = loss - chances.gather(2, solutions[:, :, None] - 1).mean()
        loss = loss / settings.r_steps / settings.groups
        for name, value in zip(
            gradients, torch.autograd.grad(loss, list(reference.parameters())), strict=True
        ):
            gradients[name] += value
        total += loss.item()
    return total, gradients


def copy_draws(trainer):
    draws = train.Draws(trainer.settings, len(ARRAYS["training"]))
    draws.load_state(copy.deepcopy(trainer.draws.state()))
    return draws


@pytest.mark.parametrize("changes", [{}, {"layers": 1, "r_steps": 6}, {"layers": 4, "p_max": 0}])
def test_loss_and_gradient_follow_the_recipe(changes):
    trainer = new_trainer(**changes)
    for _ in range(3):
        weights = copy.deepcopy(trainer.model.state_dict())
        expected, gradients = group_reference(trainer, copy_draws(trainer), weights)
        assert trainer.group_loss().item() == pytest.approx(expected, rel=1e-5)
        for name, parameter in trainer.model.named_parameters():
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=1e-3, atol=1e-7)
            parameter.grad = None


def test_gradient_uses_only_the_steps_of_its_part(monkeypatch):
    """Count the steps with a gradient between the backward passes."""
    trainer = new_trainer(p_max=5, r_steps=6, k_group=3)
    real_step, real_backward = trainer.model.step, torch.Tensor.backward
    events = []

    def step(v, v0):
        result = real_step(v, v0)
        events.append(("step", v.requires_grad, v0.requires_grad, result.requires_grad))
        return result

    def backward(tensor, *args, **kwargs):
        events.append("backward")
        return real_backward(tensor, *args, **kwargs)

    monkeypatch.setattr(trainer.model, "step", step)
    monkeypatch.setattr(torch.Tensor, "backward", backward)
    free_steps = copy_draws(trainer).next_group()[3]
    trainer.group_loss()
    # In each part, the first state has no gradient, and the puzzle embedding has a gradient.
    part = [("step", False, True, True)] + 2 * [("step", True, True, True)] + ["backward"]
    assert events == free_steps * [("step", False, False, False)] + 2 * part


def test_update_follows_the_recipe():
    # With these values, an error of the weight decay or of beta_2 is much larger than the limit.
    trainer = new_trainer(weight_decay=5.0, beta_2=0.9)
    settings = trainer.settings
    weights = copy.deepcopy(trainer.model.state_dict())
    ema = copy.deepcopy(weights)
    first_moments = {name: torch.zeros_like(value) for name, value in weights.items()}
    second_moments = copy.deepcopy(first_moments)
    for update in range(1, 11):
        draws = copy_draws(trainer)
        groups = [group_reference(trainer, draws, weights) for _ in range(settings.groups)]
        gradients = {name: sum(group[1][name] for group in groups) for name in weights}
        norm = math.sqrt(sum(value.double().square().sum() for value in gradients.values()))
        assert norm > settings.gradient_limit  # The limit has an effect.
        rate = train.learning_rate(update, settings)
        decay = min(0.999, update / (9 + update))
        for name, gradient in gradients.items():
            gradient = gradient * settings.gradient_limit / norm
            first_moments[name] = 0.9 * first_moments[name] + 0.1 * gradient
            second_moments[name] = 0.9 * second_moments[name] + 0.1 * gradient.square()
            change = first_moments[name] / (1 - 0.9**update)
            change = change / ((second_moments[name] / (1 - 0.9**update)).sqrt() + 1e-8)
            weights[name] = weights[name] * (1 - rate * 5.0) - rate * change
            ema[name] = decay * ema[name] + (1 - decay) * weights[name]
        trainer.update()
        assert trainer.updates == update
        loss, found_norm, _ = trainer.window[-1]
        assert loss == pytest.approx(sum(group[0] for group in groups), rel=1e-4)
        assert found_norm == pytest.approx(norm, rel=1e-3)
        for found, expected in ((trainer.model, weights), (trainer.ema, ema)):
            for name, value in found.state_dict().items():
                torch.testing.assert_close(value, expected[name], rtol=0, atol=5e-6)
        # Use the exact weights again, so that small differences do not become larger.
        weights = copy.deepcopy(trainer.model.state_dict())
        ema = copy.deepcopy(trainer.ema.state_dict())


def test_flood_level_reverses_the_gradient_of_a_lower_loss():
    plain, low, flooded = new_trainer(), new_trainer(flood=1e-6), new_trainer(flood=100.0)
    first = copy.deepcopy(plain.model.state_dict())
    for trainer in (plain, low, flooded):
        trainer.update()
    settings = plain.settings
    shrink = 1 - train.learning_rate(1, settings) * settings.weight_decay
    for name, value in plain.model.state_dict().items():
        # If the loss is more than the flood level, the update has no change.
        torch.testing.assert_close(low.model.state_dict()[name], value, rtol=0, atol=0)
        # The flooded step of Adam is the opposite of the normal step. The weight decay is the same.
        total = value + flooded.model.state_dict()[name]
        torch.testing.assert_close(total, 2 * shrink * first[name], rtol=0, atol=1e-6)
    assert flooded.window[-1][0] == pytest.approx(plain.window[-1][0])  # The log has the real loss.


@pytest.mark.parametrize("problem", ["loss", "gradient"])
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_value_that_is_not_finite_stops_before_the_update(tmp_path, monkeypatch, problem, value):
    trainer, folder = open_run(tmp_path)
    real, calls = trainer.group_loss, []

    def group_loss():
        loss = real()
        calls.append(loss)
        if len(calls) == 2 * 5:  # This is the last group of update 5.
            if problem == "loss":
                return loss + value
            trainer.model.cell_emb.grad[3, 7] = value
        return loss

    monkeypatch.setattr(trainer, "group_loss", group_loss)
    saved = {}
    real_update = trainer.update

    def update():
        saved.update(copy.deepcopy(trainer.state()))
        saved["files"] = {path: path.read_bytes() for path in folder.rglob("*.pt")}
        real_update()

    monkeypatch.setattr(trainer, "update", update)
    with pytest.raises(FloatingPointError, match="Update 5"):
        train.train(trainer, folder)
    assert trainer.updates == 4 and len(calls) == 10
    for key in ("updates", "model", "ema", "optimizer", "window", "log", "progress"):
        assert_same(trainer.state()[key], saved[key])
    assert {path: path.read_bytes() for path in folder.rglob("*.pt")} == saved["files"]
    assert checkpoint.number_of_updates(checkpoint.latest(folder)) == 4


# ---- The progress scores ----


def test_progress_score_uses_the_ema_weights_and_all_cells(monkeypatch):
    trainer = new_trainer()
    trainer.updates = 4
    calls = []

    def batch_answers(*args):
        # The answers are correct, but one cell of the puzzles 1 and 4 is wrong.
        first = 2 * len(calls)
        calls.append(args)
        answers = torch.zeros(1, 2, 81, dtype=torch.uint8)
        part = trainer.data.progress_solutions[first : first + 2]
        answers[0, : len(part)] = part
        for puzzle, cell in ((1, 80), (4, 0)):
            if first <= puzzle < first + 2:
                digit = answers[0, puzzle - first, cell]
                answers[0, puzzle - first, cell] = digit % 9 + 1
        return answers, None

    monkeypatch.setattr(train, "batch_answers", batch_answers)
    assert trainer.score_progress()
    assert trainer.progress == {4: {"update": 4, "passes": 4, "solved": 3, "puzzles": 5}}
    assert len(calls) == 3
    assert all(used_model is trainer.ema and steps == [2] for used_model, _, steps in calls)
    rows = train.progress_rows(ARRAYS, 5)
    clues = np.concatenate([batch.numpy() for _, batch, _ in calls])
    np.testing.assert_array_equal(clues[:5], PUZZLES.clues[rows])
    assert not clues[5].any()
    np.testing.assert_array_equal(trainer.data.progress_solutions, PUZZLES.solutions[rows])


def test_progress_passes_must_be_complete_steps_before_the_training_starts():
    with pytest.raises(ValueError, match="With 2 layers, no number of steps does 5 layer passes"):
        new_trainer(progress_passes=5)


def test_progress_scores_do_not_change_the_training(tmp_path):
    trainers = []
    for name, every in (("often", 1), ("never", 1_000)):
        trainer, folder = open_run(tmp_path, SMALL | {"name": name, "progress_every": every})
        assert train.train(trainer, folder)
        trainers.append(trainer)
    assert list(trainers[0].progress) == list(range(1, 11)) and not trainers[1].progress
    states = [without_times(trainer.state()) for trainer in trainers]
    for state in states:
        del state["settings"], state["progress"]
    assert_same(*states)


# ---- The runs, the checkpoints and the stops ----


def names(folder):
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*.pt"))


def updates_in(folder):
    """Return the numbers of updates of the complete checkpoints in a folder."""
    return sorted(checkpoint.number_of_updates(path) for path in folder.glob("update_*.pt"))


def finished_run(runs, config=SMALL):
    trainer, folder = open_run(runs, config)
    assert train.train(trainer, folder)
    return trainer, folder


def test_run_saves_its_checkpoints_and_files(tmp_path):
    trainer, folder = finished_run(tmp_path)
    assert names(folder) == [
        "named/update_00000008.pt",
        "named/update_00000010.pt",
        "regular/update_00000004.pt",
    ]
    # Each checkpoint after a progress score has this score.
    scores = {
        name: list(checkpoint.load(folder / name)["progress"]) for name in names(folder)
    }
    assert list(scores.values()) == [[4, 8], [4, 8], [4]]
    latest = checkpoint.load(checkpoint.latest(folder))
    assert_same(without_times(latest), without_times(trainer.state()))
    assert latest["settings"]["layers"] == 2
    ema = checkpoint.load_ema(checkpoint.latest(folder))
    assert ema.layers == 2
    assert_same(ema.state_dict(), trainer.ema.state_dict())
    assert not torch.equal(ema.E, trainer.model.E)

    settings = json.loads((folder / "settings.json").read_text())
    keys = ("settings", "seed", "data", "branch")
    assert settings == {key: trainer.state()[key] for key in keys}
    assert settings["seed"] == latest["seed"] == 71001
    log, progress = (
        [json.loads(line) for line in (folder / name).read_text().splitlines()]
        for name in ("train.jsonl", "progress.jsonl")
    )
    assert log == trainer.log and [line["update"] for line in log] == [3, 6, 9, 10]
    assert progress == list(trainer.progress.values())
    assert [line["update"] for line in progress] == [4, 8]
    assert [line["rate"] for line in log] == [
        train.learning_rate(update, trainer.settings) for update in (3, 6, 9, 10)
    ]
    assert not trainer.window


@pytest.mark.parametrize("stop", [None, 0, 2, 3, 4])
def test_run_keeps_each_multiple_but_not_its_start(tmp_path, stop):
    config = SMALL | {"named_every": 3}
    trainer, folder = open_run(tmp_path, config)
    if stop is not None:
        assert not train.train(trainer, folder, stop_at(trainer, stop))
        kind = "named" if stop == 3 else "regular"
        assert checkpoint.latest(folder) == folder / kind / f"update_{stop:08d}.pt"
        trainer, folder = open_run(tmp_path, config, resume=True)
    assert train.train(trainer, folder)
    # The decay starts after update 8, and update 10 is the last update.
    assert updates_in(folder / "named") == [3, 6, 8, 9, 10]


def test_stop_during_the_score_at_a_multiple_gives_one_named_checkpoint(tmp_path):
    config = SMALL | {"named_every": 4}
    for resume, scores in ((False, []), (True, [4])):
        trainer, folder = open_run(tmp_path, config, resume)
        # The first run stops before its score, and the second run stops after it.
        assert not train.train(trainer, folder, stop_at(trainer, 4, after_score=resume))
        assert names(folder) == ["named/update_00000004.pt"]
        assert list(checkpoint.load(folder / names(folder)[0])["progress"]) == scores


def test_log_line_has_the_mean_of_its_updates():
    trainer = new_trainer()
    trainer.updates = 9
    trainer.window = [(1.0, 10.0, 0.5), (2.0, 30.0, 0.25), (6.0, 50.0, 0.25)]
    rate = train.learning_rate(9, trainer.settings)
    expected = {"update": 9, "loss": 3.0, "gradient_norm": 30.0, "rate": rate, "seconds": 1.0}
    assert trainer.add_log_line() == expected
    assert trainer.log == [expected] and trainer.window == []


@pytest.mark.parametrize(
    "updates, lines", [(9, [3, 6, 9]), (10, [3, 6, 9, 10]), (11, [3, 6, 9, 11])]
)
def test_last_line_of_the_log_has_the_last_updates(tmp_path, monkeypatch, updates, lines):
    config = SMALL | {"updates": updates, "decay_start": 5}
    control, control_folder = finished_run(tmp_path, config | {"name": "control"})
    assert [line["update"] for line in control.log] == lines and not control.window
    # A run that stops after each update has the same log. A stop does not write a line.
    trainer, folder = open_run(tmp_path, config)
    for stop in range(1, updates):
        assert not train.train(trainer, folder, stop_at(trainer, stop))
        assert [line["update"] for line in trainer.log] == [line for line in lines if line <= stop]
        assert len(trainer.window) == stop % 3
        trainer, folder = open_run(tmp_path, config, resume=True)
    assert train.train(trainer, folder)
    assert_same_trainers(trainer, control)
    logs = []
    for path in (folder, control_folder):
        values = [json.loads(line) for line in (path / "train.jsonl").read_text().splitlines()]
        logs.append([{key: line[key] for key in line if key != "seconds"} for line in values])
    assert logs[0] == logs[1] and [line["update"] for line in logs[0]] == lines


def test_time_between_checkpoints(tmp_path, monkeypatch):
    # The clock of this test goes forward by 10 minutes in each update.
    clock = [0.0]
    monkeypatch.setattr(train.time, "monotonic", lambda: clock[0])
    trainer, folder = open_run(tmp_path, SMALL | {"progress_every": 1_000, "updates": 20})
    real, saved = trainer.update, []

    def update():
        real()
        clock[0] += 600

    def save(folder, state, named):
        saved.append((state["updates"], named))

    monkeypatch.setattr(trainer, "update", update)
    monkeypatch.setattr(checkpoint, "save", save)
    assert train.train(trainer, folder)
    regular = [updates for updates, named in saved if not named]
    assert [updates for updates, named in saved if named] == [8, 20]
    # The time starts again after each checkpoint, also after a named checkpoint.
    assert regular == [3, 6, 11, 14, 17]


def test_old_regular_checkpoints_go_and_all_named_checkpoints_stay(tmp_path, monkeypatch):
    # The clock of this test goes forward by 10 minutes in each update.
    clock = [0.0]
    monkeypatch.setattr(train.time, "monotonic", lambda: clock[0])
    config = SMALL | {"progress_every": 1_000, "updates": 30, "named_every": 7}
    trainer, folder = open_run(tmp_path, config)
    real = trainer.update

    def update():
        real()
        clock[0] += 600

    monkeypatch.setattr(trainer, "update", update)
    assert train.train(trainer, folder)
    # The run also saved regular checkpoints after the updates 3, 6, 11 and 17.
    assert updates_in(folder / "regular") == [20, 24, 27]
    assert updates_in(folder / "named") == [7, 8, 14, 21, 28, 30]


def stop_at(trainer, updates, after_score=False):
    """Return a function that asks for a stop at a number of updates."""

    def should_stop():
        scored = updates in trainer.progress or not after_score
        return trainer.updates >= updates and scored

    return should_stop


# The updates 3 and 7 end in the middle of an epoch. Update 4 has a progress score. Update 8 has a
# progress score, and the decay starts after it. Update 10 is the last update.
STOPS = [(0, False), (1, False), (3, False), (4, False), (4, True), (7, False)]
STOPS += [(8, False), (8, True), (9, False), (10, False)]


@pytest.mark.parametrize("updates, after_score", STOPS)
def test_resumed_run_is_the_same_as_a_run_with_no_stop(tmp_path, updates, after_score):
    control, control_folder = finished_run(tmp_path, SMALL | {"name": "control"})
    trainer, folder = open_run(tmp_path)
    ended = train.train(trainer, folder, stop_at(trainer, updates, after_score))
    assert ended == (updates == 10)
    latest = checkpoint.latest(folder)
    assert checkpoint.number_of_updates(latest) == trainer.updates == updates
    assert (latest.parent.name == "named") == (updates in (8, 10))
    assert_same(without_times(checkpoint.load(latest)), without_times(trainer.state()))
    assert (updates in trainer.progress) == after_score
    if updates == 4:
        # The stop does not wait for the score.
        assert (4 in checkpoint.load(latest)["progress"]) == after_score

    trainer, folder = open_run(tmp_path, resume=True)
    assert trainer.updates == updates
    assert train.train(trainer, folder)
    assert_same(without_times(trainer.state()), without_times(control.state()))
    for name in ("named/update_00000008.pt", "named/update_00000010.pt"):
        one, other = (checkpoint.load(path / name) for path in (folder, control_folder))
        assert_same(without_times(one), without_times(other))
    assert_same_trainers(trainer, control)
    # A resume of a complete run does nothing.
    before = {path: path.read_bytes() for path in folder.rglob("*.pt")}
    trainer, folder = open_run(tmp_path, resume=True)
    assert train.train(trainer, folder)
    assert {path: path.read_bytes() for path in folder.rglob("*.pt")} == before


@pytest.mark.parametrize("batches", [0, 1, 2])
def test_stop_during_a_progress_score_gives_no_score(tmp_path, monkeypatch, batches):
    control, _ = finished_run(tmp_path, SMALL | {"name": "control"})
    trainer, folder = open_run(tmp_path)
    real, calls = train.batch_answers, []

    def batch_answers(*args):
        calls.append(args[1].clone())
        return real(*args)

    # Update 4 needs a score with 3 batches.
    def should_stop():
        return trainer.updates == 4 and len(calls) >= batches

    monkeypatch.setattr(train, "batch_answers", batch_answers)
    assert not train.train(trainer, folder, should_stop)
    assert trainer.updates == 4 and len(calls) == batches
    latest = checkpoint.latest(folder)
    assert checkpoint.number_of_updates(latest) == 4
    assert not trainer.progress and not checkpoint.load(latest)["progress"]
    assert (folder / "progress.jsonl").read_text() == ""

    # The score starts again from its first batch.
    calls.clear()
    trainer, folder = open_run(tmp_path, resume=True)
    assert train.train(trainer, folder)
    assert len(calls) == 6
    assert torch.equal(calls[0], trainer.data.progress_clues[:2])
    assert_same_trainers(trainer, control)


def test_stop_during_a_score_stops_the_run_also_if_the_request_ends(tmp_path):
    control, _ = finished_run(tmp_path, SMALL | {"name": "control"})
    trainer, folder = open_run(tmp_path)
    requests = []

    def should_stop():
        # At update 4, the first request comes during the score. After that, there are none.
        if trainer.updates != 4 or requests:
            return False
        requests.append(4)
        return True

    assert not train.train(trainer, folder, should_stop)
    assert trainer.updates == 4 and not trainer.progress
    assert checkpoint.number_of_updates(checkpoint.latest(folder)) == 4
    trainer, folder = open_run(tmp_path, resume=True)
    assert train.train(trainer, folder)
    assert_same_trainers(trainer, control)


def test_first_command_starts_a_run_again_if_it_has_no_checkpoint(tmp_path, monkeypatch):
    control, _ = finished_run(tmp_path, SMALL | {"name": "control"})
    trainer, folder = open_run(tmp_path)
    real = trainer.update

    def update():
        if trainer.updates == 3:
            raise RuntimeError("The power is off.")
        real()

    monkeypatch.setattr(trainer, "update", update)
    with pytest.raises(RuntimeError, match="The power is off"):
        train.train(trainer, folder)
    # The folder has files but no checkpoint.
    assert len((folder / "train.jsonl").read_text().splitlines()) == 1
    assert checkpoint.latest(folder) is None
    with pytest.raises(FileNotFoundError, match="Start the run with no --resume"):
        open_run(tmp_path, resume=True)
    trainer, folder = open_run(tmp_path)
    assert train.train(trainer, folder)
    assert len((folder / "train.jsonl").read_text().splitlines()) == 4
    assert_same_trainers(trainer, control)


@pytest.mark.parametrize("updates", [4, 8, 10])
def test_stop_during_a_save_starts_no_update(tmp_path, monkeypatch, updates):
    control, _ = finished_run(tmp_path, SMALL | {"name": "control"})
    trainer, folder = open_run(tmp_path)
    real, saves = checkpoint.save, []

    def save(folder, state, named):
        saves.append(state["updates"])
        return real(folder, state, named)

    with monkeypatch.context() as context:
        context.setattr(checkpoint, "save", save)
        ended = train.train(trainer, folder, lambda: updates in saves)
    # After the last update, the run is complete.
    assert ended == (updates == 10)
    assert trainer.updates == updates
    assert saves == [number for number in (4, 8, 10) if number <= updates]
    trainer, folder = open_run(tmp_path, resume=True)
    assert train.train(trainer, folder)
    assert_same_trainers(trainer, control)


def test_stop_before_the_score_of_the_last_update_does_not_end_the_run(tmp_path):
    config = SMALL | {"progress_every": 5}
    control, _ = finished_run(tmp_path, config | {"name": "control"})
    trainer, folder = open_run(tmp_path, config)
    assert not train.train(trainer, folder, stop_at(trainer, 10))
    assert list(trainer.progress) == [5]
    trainer, folder = open_run(tmp_path, config, resume=True)
    assert train.train(trainer, folder)
    assert list(trainer.progress) == [5, 10]
    assert list(checkpoint.load(checkpoint.latest(folder))["progress"]) == [5, 10]
    assert_same_trainers(trainer, control)


def test_run_with_many_stops_is_the_same_as_a_run_with_no_stop(tmp_path):
    control, _ = finished_run(tmp_path, SMALL | {"name": "control"})
    trainer, folder = open_run(tmp_path)
    for updates in range(1, 11):
        train.train(trainer, folder, stop_at(trainer, updates))
        trainer, folder = open_run(tmp_path, resume=True)
    assert train.train(trainer, folder)
    assert_same_trainers(trainer, control)


def test_resume_with_the_full_model_is_the_same(tmp_path, monkeypatch):
    # With many threads, the full model can show a different order of the calculations.
    monkeypatch.setattr(model, "NEURONS", 8192)
    threads = torch.get_num_threads()
    torch.set_num_threads(max(2, threads))
    try:
        changes = {"layers": 1, "updates": 4, "decay_start": 3, "warmup": 1}
        changes |= {"group_size": 4, "p_max": 1, "r_steps": 2, "k_group": 1}
        config = SMALL | changes | {"progress_every": 2}
        control, _ = finished_run(tmp_path, config | {"name": "control"})
        trainer, folder = open_run(tmp_path, config)
        assert not train.train(trainer, folder, stop_at(trainer, 2))
        trainer, folder = open_run(tmp_path, config, resume=True)
        assert train.train(trainer, folder)
        assert sum(weight.numel() for weight in trainer.model.parameters()) == 6_317_056
        assert_same_trainers(trainer, control)
    finally:
        torch.set_num_threads(threads)


def test_resume_after_a_crash_removes_the_later_results(tmp_path):
    control, _ = finished_run(tmp_path, SMALL | {"name": "control"})
    trainer, folder = open_run(tmp_path)
    assert not train.train(trainer, folder, stop_at(trainer, 4))
    # After the checkpoint, the run wrote more results, and then it stopped during a write.
    with open(folder / "train.jsonl", "a") as file:
        file.write(json.dumps({"update": 6, "loss": 99.0}) + '\n{"update": 9, "lo')
    with open(folder / "progress.jsonl", "a") as file:
        file.write(json.dumps({"update": 4, "solved": 99}) + "\n")
    trainer, folder = open_run(tmp_path, resume=True)
    # At the start, the resumed run already removes the lines of the crash.
    for stop in (lambda: True, lambda: False):
        train.train(trainer, folder, stop)
        results = {"train.jsonl": trainer.log, "progress.jsonl": trainer.progress.values()}
        for name, values in results.items():
            lines = (folder / name).read_text().splitlines()
            assert [json.loads(line) for line in lines] == list(values)
    assert trainer.updates == 10
    assert_same_trainers(trainer, control)


def test_failed_save_stops_the_run_and_a_resume_is_the_same(tmp_path, monkeypatch):
    control, _ = finished_run(tmp_path, SMALL | {"name": "control"})
    trainer, folder = open_run(tmp_path)
    real, saves = torch.save, []

    def save(*args, **kwargs):
        saves.append(args)
        if len(saves) == 2:
            args[1].write(b"a part")
            raise OSError("The disk is full.")
        real(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(torch, "save", save)
        with pytest.raises(OSError, match="The disk is full"):
            train.train(trainer, folder)
    assert names(folder) == ["regular/update_00000004.pt"]
    trainer, folder = open_run(tmp_path, resume=True)
    assert trainer.updates == 4
    assert train.train(trainer, folder)
    assert_same_trainers(trainer, control)


def test_resume_cannot_change_a_setting_the_data_or_the_run_type(tmp_path):
    trainer, folder = open_run(tmp_path)
    assert not train.train(trainer, folder, stop_at(trainer, 3))
    other = {
        "rate": 0.002,
        "weight_decay": 0.2,
        "ema_limit": 0.9,
        "updates": 11,
        "p_max": 2,
        "checkpoint_minutes": 10,
        "named_every": 5,
        "progress_puzzles": 4,
    }
    for name, value in other.items():
        with pytest.raises(ValueError, match=rf"cannot change the settings of a run: \['{name}'\]"):
            open_run(tmp_path, SMALL | {name: value}, resume=True)
    # The seed is not a setting.
    for resume, name in ((True, "run"), (False, "new")):
        with pytest.raises(TypeError, match="seed"):
            open_run(tmp_path, SMALL | {"name": name, "seed": 71002}, resume)
    layers = SMALL | {"layers": 4}
    with pytest.raises(ValueError, match=r"cannot change .*'layers'"):
        open_run(tmp_path, layers, resume=True)
    # One other digit in a used puzzle, or a different order of the rows, is different data.
    for row in (ARRAYS["training"][5], train.progress_rows(ARRAYS, 5)[2]):
        for name in ("clues", "solutions"):
            grids = getattr(PUZZLES, name).copy()
            grids[row, 7] += 1
            puzzles = dataclasses.replace(PUZZLES, **{name: grids})
            with pytest.raises(ValueError, match="The data is different"):
                open_run(tmp_path, resume=True, puzzles=puzzles)
    moved = ARRAYS | {"training": ARRAYS["training"][::-1].copy()}
    with pytest.raises(ValueError, match="The data is different"):
        open_run(tmp_path, resume=True, arrays=moved)
    with pytest.raises(FileExistsError, match="Use --resume or a new run name"):
        open_run(tmp_path)
    with pytest.raises(FileNotFoundError, match="has no checkpoint"):
        open_run(tmp_path, SMALL | {"name": "other"}, resume=True)


@pytest.mark.parametrize("layers, other", [(1, 2), (2, 4), (4, 1)])
def test_state_of_a_different_number_of_layers_is_an_error(layers, other):
    state = new_trainer(layers=layers).state()
    trainer = new_trainer(layers=other)
    before = copy.deepcopy(trainer.state())
    message = f"in the checkpoint is {layers}. The number in the settings is {other}"
    with pytest.raises(ValueError, match=message):
        trainer.load_state(state)
    assert_same(trainer.state(), before)


# ---- The branches ----

SEARCH = SMALL | {"name": "search", "updates": 9, "decay_start": 6}
CHANGES = {"updates": 14, "decay_start": 11}
BRANCH = {"name": "final", "start": "search/named/update_00000006.pt", "changes": CHANGES}


@pytest.fixture
def search(tmp_path):
    finished_run(tmp_path, SEARCH)
    return tmp_path


@pytest.mark.parametrize("updates", [None, 6, 7, 8, 12])
def test_branch_is_the_same_as_one_run_with_the_final_schedule(search, updates):
    control, _ = finished_run(search, SEARCH | CHANGES | {"name": "control"})
    before = {path: path.read_bytes() for path in (search / "search").rglob("*.pt")}
    trainer, folder = open_run(search, BRANCH)
    assert trainer.updates == 6
    trainers = [trainer, control]
    if updates is not None:
        # The branch can also stop and continue.
        assert not train.train(trainer, folder, stop_at(trainer, updates))
        trainer, folder = open_run(search, BRANCH, resume=True)
        assert trainer.updates == updates
        trainers[0] = trainer
    assert train.train(trainer, folder)
    states = [without_times(one.state()) for one in trainers]
    assert states[0].pop("branch") is not None and states[1].pop("branch") is None
    assert_same(*states)
    # The branch does not use the decay of the search run.
    assert [line["rate"] for line in trainer.log] == [0.001] * 3 + [
        train.learning_rate(update, trainer.settings) for update in (12, 14)
    ]
    for _ in range(8):
        assert_same(trainer.draws.next_group(), control.draws.next_group())
    # The branch has its own folder. It does not change the search run.
    assert "named/update_00000011.pt" in names(folder)
    assert {path: path.read_bytes() for path in (search / "search").rglob("*.pt")} == before


@pytest.mark.parametrize("stop", [None, 6, 8, 9])
def test_branch_keeps_each_multiple_but_not_its_start(tmp_path, stop):
    # There is a progress score at each multiple. Thus a stop at update 9 is before its score.
    values = {"named_every": 3, "progress_every": 3}
    _, search_folder = finished_run(tmp_path, SEARCH | values)
    assert updates_in(search_folder / "named") == [3, 6, 9]
    trainer, folder = open_run(tmp_path, BRANCH)
    if stop is not None:
        assert not train.train(trainer, folder, stop_at(trainer, stop))
        kind = "named" if stop == 9 else "regular"
        assert checkpoint.latest(folder) == folder / kind / f"update_{stop:08d}.pt"
        trainer, folder = open_run(tmp_path, BRANCH, resume=True)
    assert train.train(trainer, folder)
    # The branch starts at update 6. Its decay starts after update 11, and it ends at update 14.
    assert updates_in(folder / "named") == [9, 11, 12, 14]
    assert not set(updates_in(folder / "regular")) & {9, 11, 12, 14}
    assert 9 in checkpoint.load(folder / "named/update_00000009.pt")["progress"]


def test_branch_can_start_from_a_checkpoint_that_only_the_multiple_names(tmp_path):
    finished_run(tmp_path, SEARCH | {"named_every": 3})
    trainer, folder = open_run(tmp_path, BRANCH | {"start": "search/named/update_00000003.pt"})
    assert trainer.updates == 3
    assert train.train(trainer, folder)
    assert updates_in(folder / "named") == [6, 9, 11, 12, 14]


def test_branch_starts_before_the_first_lower_rate(search):
    source = checkpoint.load(search / BRANCH["start"])
    settings = train.Settings(**source["settings"])
    assert source["updates"] == settings.decay_start == 6
    assert train.learning_rate(source["updates"] + 1, settings) == settings.rate
    assert train.learning_rate(source["updates"] + 2, settings) < settings.rate


def test_branch_records_its_checksums(search):
    trainer, folder = open_run(search, BRANCH)
    start = search / BRANCH["start"]
    # The first 36 puzzles are the first epoch of 20 puzzles and 16 puzzles of the second epoch.
    rows = trainer.data.rows[trainer.draws.order(1)]
    settings = json.dumps(dataclasses.asdict(trainer.settings), sort_keys=True).encode()
    assert trainer.draws.position == 36
    assert trainer.branch == {
        "start": BRANCH["start"],
        "start_sha256": checkpoint.file_sha256(start),
        "changes": CHANGES,
        "settings_sha256": data.sha256(settings),
        "order_sha256": data.sha256(rows.tobytes()),
    }
    assert set(rows.tolist()) == set(ARRAYS["training"].tolist())
    assert not train.train(trainer, folder, stop_at(trainer, 7))
    assert checkpoint.load(checkpoint.latest(folder))["branch"] == trainer.branch
    assert json.loads((folder / "settings.json").read_text())["branch"] == trainer.branch


def test_branch_uses_its_changed_optimizer_settings(search):
    changes = {"weight_decay": 0.7, "beta_1": 0.5, "beta_2": 0.6, "rate": 0.01}
    trainer, _ = open_run(search, BRANCH | {"changes": CHANGES | changes})
    trainer.update()
    (group,) = trainer.optimizer.param_groups
    assert (group["weight_decay"], group["betas"], group["lr"]) == (0.7, (0.5, 0.6), 0.01)


def test_branch_needs_a_named_checkpoint_and_its_listed_changes(search):
    regular = next((search / "search" / "regular").iterdir())
    wrong = BRANCH | {"start": str(regular.relative_to(search))}
    with pytest.raises(ValueError, match="must start from a named checkpoint"):
        open_run(search, wrong)
    with pytest.raises(ValueError, match="needs only name, start and changes"):
        open_run(search, BRANCH | {"rate": 0.5})
    with pytest.raises(ValueError, match="in the checkpoint is 2. The number in the settings is 4"):
        open_run(search, BRANCH | {"changes": CHANGES | {"layers": 4}})
    for name in ("speed", "seed"):
        with pytest.raises(TypeError, match=name):
            open_run(search, BRANCH | {"changes": {name: 1}})
    with pytest.raises(FileExistsError, match="Use --resume or a new run name"):
        open_run(search, BRANCH | {"name": "search"})
    moved = ARRAYS | {"training": ARRAYS["training"][::-1].copy()}
    with pytest.raises(ValueError, match="The data is different"):
        open_run(search, BRANCH, arrays=moved)


@pytest.mark.parametrize("updates", [6, 5])
def test_branch_must_end_after_its_start(search, updates):
    changes = {"updates": updates, "decay_start": 4}
    with pytest.raises(ValueError, match="must end after its start at update 6"):
        open_run(search, BRANCH | {"changes": changes})


def test_branch_continues_after_the_first_run_changes_its_start(tmp_path):
    values = {"progress_every": 6, "named_every": 6}
    control, _ = finished_run(tmp_path, SEARCH | CHANGES | values | {"name": "control"})
    # The first run stops at its named checkpoint before its progress score.
    first, folder = open_run(tmp_path, SEARCH | values)
    assert not train.train(first, folder, stop_at(first, 6))
    trainer, folder = open_run(tmp_path, BRANCH)
    record = copy.deepcopy(trainer.branch)
    start = tmp_path / BRANCH["start"]
    assert record["start_sha256"] == checkpoint.file_sha256(start)
    assert not train.train(trainer, folder, stop_at(trainer, 6))
    trainer, folder = open_run(tmp_path, BRANCH, resume=True)
    assert not train.train(trainer, folder, stop_at(trainer, 7))
    # After a stop, the branch scores its start. The start is a multiple, but it is not named.
    assert names(folder) == ["regular/update_00000006.pt", "regular/update_00000007.pt"]
    assert 6 in checkpoint.load(folder / "regular/update_00000006.pt")["progress"]
    # When the first run continues, it adds its score to the same named checkpoint.
    first, first_folder = open_run(tmp_path, SEARCH | values, resume=True)
    assert train.train(first, first_folder)
    assert checkpoint.file_sha256(start) != record["start_sha256"]
    trainer, folder = open_run(tmp_path, BRANCH, resume=True)
    assert trainer.branch == record
    assert not train.train(trainer, folder, stop_at(trainer, 8))
    start.unlink()
    trainer, folder = open_run(tmp_path, BRANCH, resume=True)
    assert train.train(trainer, folder)
    assert checkpoint.load(checkpoint.latest(folder))["branch"] == record == trainer.branch
    states = [without_times(one.state()) for one in (trainer, control)]
    assert states[0].pop("branch") == record and states[1].pop("branch") is None
    assert_same(*states)


def test_resumed_branch_cannot_change_its_start_or_its_changes(search):
    trainer, folder = open_run(search, BRANCH)
    assert not train.train(trainer, folder, stop_at(trainer, 7))
    with pytest.raises(ValueError, match="cannot change the settings of a run: branch"):
        open_run(search, BRANCH | {"changes": CHANGES | {"updates": 15}}, resume=True)
    other = BRANCH | {"start": "search/named/update_00000009.pt"}
    with pytest.raises(ValueError, match="cannot change the settings of a run: branch"):
        open_run(search, other, resume=True)
    with pytest.raises(ValueError, match="cannot change the settings of a run: branch"):
        open_run(search, SEARCH | CHANGES | {"name": "final"}, resume=True)
    with pytest.raises(ValueError, match="cannot change the settings of a run: branch"):
        open_run(search, BRANCH | {"name": "search"}, resume=True)


# ---- The command ----


@pytest.fixture
def command(tmp_path, monkeypatch):
    """Return a function that starts the command with made-up data on the CPU."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps(SMALL))

    def load_split(folder, expected):
        assert folder == Path("split") and expected == split.PROJECT_SHA256
        return ARRAYS, {}, {}

    def load_train(path):
        assert path == Path("train.csv")
        return PUZZLES

    def start(*options):
        values = ["--train", "train.csv", "--split", "split", "--runs", str(tmp_path / "runs")]
        monkeypatch.setattr("sys.argv", ["train", str(path), *values, *options])
        train.main()

    monkeypatch.setattr(train, "DEVICE", CPU)
    monkeypatch.setattr(split, "load_split", load_split)
    monkeypatch.setattr(data, "load_train", load_train)
    return start


@pytest.mark.parametrize(
    "numbers",
    [(signal.SIGINT,), (signal.SIGTERM,), (signal.SIGTERM, signal.SIGINT, signal.SIGTERM)],
)
def test_signal_saves_a_checkpoint_and_a_resume_continues(tmp_path, monkeypatch, command, numbers):
    control, _ = finished_run(tmp_path, SMALL | {"name": "control"})
    real = train.Trainer.update
    normal = (signal.SIG_DFL, signal.default_int_handler)

    def update(trainer):
        real(trainer)
        if trainer.updates == 5:
            # With a normal handler, a signal can end the test process.
            assert all(signal.getsignal(number) not in normal for number in numbers)
            for number in numbers:
                signal.raise_signal(number)

    with monkeypatch.context() as context:
        context.setattr(train.Trainer, "update", update)
        with pytest.raises(SystemExit) as error:
            command()
    assert error.value.code == train.STOPPED == 3
    folder = tmp_path / "runs" / "run"
    assert checkpoint.number_of_updates(checkpoint.latest(folder)) == 5
    command("--resume")
    state = checkpoint.load(checkpoint.latest(folder))
    assert_same(without_times(state), without_times(control.state()))


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_signal_before_the_training_ends_the_process(tmp_path, number):
    path = REPO_DIR / "configs" / "search_1.json"
    code = f"""
import signal, sys, torch
from bdh_sudoku import data, split, train
train.DEVICE = torch.device("cpu")
split.load_split = lambda *args: (None, None, None)
data.load_train = lambda path: None
train.open_run = lambda *args: signal.raise_signal({int(number)})
sys.argv = ["train", {str(path)!r}, "--runs", {str(tmp_path)!r}]
train.main()
"""
    # The shell starts Python with ignored signals, as some shells do for a background job.
    shell = ["bash", "-c", "trap '' INT TERM; exec \"$0\" \"$@\""]
    result = subprocess.run([*shell, sys.executable, "-B", "-c", code], capture_output=True)
    # A shell shows this code as 128 + number.
    assert result.returncode == -number
    assert 128 + number == {signal.SIGINT: 130, signal.SIGTERM: 143}[number]
    assert not list(tmp_path.iterdir())


def test_command_uses_the_gpu_and_the_project_folders_by_default(monkeypatch):
    found = {}

    def load_split(folder, expected):
        found["split"] = folder, expected
        return ARRAYS, {}, {}

    def open_run(*args):
        found["run"] = args
        raise KeyboardInterrupt

    monkeypatch.setattr(split, "load_split", load_split)
    monkeypatch.setattr(data, "load_train", lambda path: path)
    monkeypatch.setattr(train, "open_run", open_run)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    path = REPO_DIR / "configs" / "final_4.json"
    monkeypatch.setattr("sys.argv", ["train", str(path)])
    with pytest.raises(KeyboardInterrupt):
        train.main()
    assert found["split"] == (REPO_DIR / "data" / "split", split.PROJECT_SHA256)
    assert found["run"] == (
        config("final_4"),
        REPO_DIR / "runs",
        REPO_DIR / "data" / "train.csv",
        ARRAYS,
        torch.device("cuda"),
        False,
    )


def test_command_stops_before_it_reads_data_if_there_is_no_gpu(monkeypatch, capsys):
    def stop(*args):
        raise AssertionError("The command must not read data.")

    monkeypatch.setattr(split, "load_split", stop)
    monkeypatch.setattr(data, "load_train", stop)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("sys.argv", ["train", str(REPO_DIR / "configs" / "search_1.json")])
    with pytest.raises(SystemExit) as error:
        train.main()
    assert error.value.code == 2
    assert "The trainer needs a graphics processing unit (GPU)." in capsys.readouterr().err


def test_log_file_changes_only_when_the_new_file_is_complete(tmp_path, monkeypatch):
    path = tmp_path / "progress.jsonl"
    lines = ['{"update": 1}\n', '{"update": 1}\n{"update": 2}\n']
    train.write_lines(path, [{"update": 1}])
    real, calls = type(path).replace, []

    def replace(new, target):
        assert path.read_text() == lines[0] and new.read_text() == lines[1]
        calls.append((new, target))
        return real(new, target)

    monkeypatch.setattr(type(path), "replace", replace)
    train.write_lines(path, [{"update": 1}, {"update": 2}])
    ((new, target),) = calls
    assert target == path != new
    assert path.read_text() == lines[1]
    assert [file.name for file in tmp_path.iterdir()] == ["progress.jsonl"]
