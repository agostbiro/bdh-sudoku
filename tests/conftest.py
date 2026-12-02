"""The made-up results of all stages, for the tests of the results and of notebook 2."""

import pytest


def make(tmp_path_factory, test):
    pytest.importorskip("safetensors")  # The freeze exports the weights.
    from made_up_results import make_stages

    folder = tmp_path_factory.mktemp("made_up") / "stages"
    make_stages(folder, test)
    return folder


@pytest.fixture(scope="session")
def stages(tmp_path_factory):
    """Return the folder with the made-up runs and the results of each stage."""
    return make(tmp_path_factory, test=True)


@pytest.fixture(scope="session")
def refusal(tmp_path_factory):
    """Return the folder of the made-up stages with no test file. The owner refuses the test."""
    return make(tmp_path_factory, test=False)
