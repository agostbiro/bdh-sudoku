"""These tests cover the model.

`reference.npz` has made-up puzzles (4, 81) and the reference logits of the regression test. The
logits have the shape (layer counts, steps, 4, 81, 9). The tests make the random weights. For each
layer count and after each of four steps, the largest difference from the reference is at most 1e-5.
The numbers are float32. The first weights of a new model have a standard deviation of 0.02.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku.model import BDH

REFERENCE = Path(__file__).with_name("reference.npz")
LAYERS = (1, 2, 4)
STEPS = 4
WEIGHTS_SEED = 50
PUZZLES_SEED = 51

# These are the names, the order and the shapes of the weights.
SHAPES = {
    "digit_emb": (10, 256),
    "cell_emb": (81, 256),
    "D_x": (4, 256, 2048),
    "D_y": (4, 256, 2048),
    "E": (8192, 256),
    "readout": (256, 9),
}


def random_weights():
    """Make the random weights of the regression test on the CPU.

    The numbers are float64 before the code changes them to float32. If the numbers are float32
    from the start, PyTorch can give different last digits on different CPUs.
    """
    generator = torch.Generator().manual_seed(WEIGHTS_SEED)
    options = {"dtype": torch.float64, "generator": generator}
    return {name: (0.02 * torch.randn(s, **options)).float() for name, s in SHAPES.items()}


@pytest.fixture(scope="module")
def reference():
    with np.load(REFERENCE) as file:
        return {name: torch.from_numpy(file[name]) for name in file.files}


def make_model(layers):
    return BDH(layers, torch.Generator().manual_seed(60))


def test_reference_has_each_case(reference):
    assert reference.keys() == {"puzzles", "logits"}
    assert set(reference["puzzles"].flatten().tolist()) == set(range(10))
    assert reference["logits"].shape == (len(LAYERS), STEPS, 4, 81, 9)
    assert reference["logits"].dtype == torch.float32
    # All cases are very different. Thus the regression test finds a wrong number of layers or
    # steps.
    cases = reference["logits"].flatten(0, 1)
    for i in range(len(cases)):
        assert (cases[i + 1 :] - cases[i]).abs().flatten(1).amax(1).gt(0.01).all()


def test_reference_puzzles_are_made_up_puzzles(reference):
    puzzles = random_clues(random_solutions(4, PUZZLES_SEED), PUZZLES_SEED)
    np.testing.assert_array_equal(reference["puzzles"].numpy(), puzzles)


@pytest.mark.parametrize("layers", LAYERS)
def test_logits_are_the_same_as_the_reference(reference, layers):
    model = make_model(layers)
    model.load_state_dict(random_weights())
    expected = reference["logits"][LAYERS.index(layers)]
    with torch.no_grad():
        v = v0 = model.embed(reference["puzzles"])
        for step in range(STEPS):
            v = model.step(v, v0)
            logits = model.logits(v)
            assert logits.shape == expected[step].shape and logits.dtype == torch.float32
            assert (logits - expected[step]).abs().max() <= 1e-5


@pytest.mark.parametrize("layers", LAYERS)
def test_number_of_parameters(layers):
    assert sum(parameter.numel() for parameter in make_model(layers).parameters()) == 6_317_056


@pytest.mark.parametrize("layers", [0, 3])
def test_model_refuses_other_layer_counts(layers):
    with pytest.raises(ValueError, match=f"must be 1, 2 or 4, and not {layers}"):
        make_model(layers)


@pytest.mark.parametrize("layers", LAYERS)
def test_first_weights_are_normal_numbers_from_the_generator(layers):
    weights = dict(make_model(layers).named_parameters())
    assert list(weights) == list(SHAPES)
    generator = torch.Generator().manual_seed(60)
    for name, shape in SHAPES.items():
        expected = 0.02 * torch.randn(shape, generator=generator)
        torch.testing.assert_close(weights[name].detach(), expected, rtol=1e-5, atol=0)


def test_gradient_is_the_same_each_time(reference):
    # With one thread, this test cannot find a gradient that depends on the order of the threads.
    def gradients():
        model = make_model(1)
        v = v0 = model.embed(reference["puzzles"])
        model.logits(model.step(v, v0)).square().mean().backward()
        return [weight.grad for weight in model.parameters()]

    for first, second in zip(gradients(), gradients(), strict=True):
        assert torch.equal(first, second)


@pytest.mark.parametrize("layers", LAYERS)
def test_gradient_agrees_with_small_changes_of_the_weights(reference, layers):
    model = make_model(layers)
    model.load_state_dict(random_weights())
    model.double()
    puzzles = reference["puzzles"][:1]

    def loss():
        v = v0 = model.embed(puzzles)
        for _ in range(2):
            v = model.step(v, v0)
        return model.logits(v).square().mean()

    loss().backward()
    generator = torch.Generator().manual_seed(62)
    # A larger change is less accurate, because more inputs of `F.relu` change their sign.
    change = 1e-10
    for weight in model.parameters():
        direction = torch.randn(weight.shape, dtype=torch.float64, generator=generator)
        with torch.no_grad():
            weight += change * direction
            larger = loss().item()
            weight -= 2 * change * direction
            smaller = loss().item()
            weight += change * direction
        expected = (larger - smaller) / (2 * change)
        assert abs(expected) > 1e-3
        assert (weight.grad * direction).sum().item() == pytest.approx(expected, rel=1e-4)


def test_dropout_changes_only_the_training_mode():
    puzzles = torch.from_numpy(random_clues(random_solutions(3, 5), 6))
    plain = BDH(2, torch.Generator().manual_seed(1))
    dropped = BDH(2, torch.Generator().manual_seed(1), dropout=0.5)

    def logits(model):
        v = v0 = model.embed(puzzles)
        return model.logits(model.step(v, v0))

    with torch.no_grad():
        torch.manual_seed(2)
        assert not torch.equal(logits(dropped), logits(plain))
        dropped.eval()
        assert torch.equal(logits(dropped), logits(plain))


def test_model_with_fewer_neurons():
    model = BDH(2, torch.Generator().manual_seed(1), neurons=2048)
    assert sum(parameter.numel() for parameter in model.parameters()) == 1_598_464
    puzzles = torch.from_numpy(random_clues(random_solutions(3, 5), 6))
    with torch.no_grad():
        v = v0 = model.embed(puzzles)
        assert model.logits(model.step(v, v0)).shape == (3, 81, 9)
    with pytest.raises(ValueError, match="multiple of 4"):
        BDH(2, torch.Generator(), neurons=2050)
