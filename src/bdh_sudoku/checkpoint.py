"""This module saves and loads the checkpoints of a run.

The folder of a run has two folders with checkpoints:

- `regular/` has the last three regular checkpoints.
- `named/` has a checkpoint at each multiple of `named_every` updates (10,000 by default). It also
  has the checkpoints of the start of the decay and of the end of the run. If the start of a run is
  a multiple, this rule does not give it a named checkpoint. The code never deletes named
  checkpoints.

A checkpoint file gets its final name only after its content is on the disk. Thus each file with a
final name is complete.
"""

import hashlib
import os

import torch

from bdh_sudoku.model import BDH

REGULAR_CHECKPOINTS = 3


def _sync_folder(folder):
    """Make sure that the changes of the names in a folder are on the disk."""
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save(folder, state, named):
    """Save a checkpoint in the folder of a run. After that, delete the old regular checkpoints."""
    path = folder / ("named" if named else "regular") / f"update_{state['updates']:08d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".tmp")
    try:
        with open(new, "wb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        new.replace(path)
    except BaseException:
        new.unlink(missing_ok=True)
        raise
    # A first save can make new folders. Their names must also be on the disk: the kind folder, the
    # run folder, the folder of all runs, and the folder that contains it.
    for changed in path.parents[:4]:
        _sync_folder(changed)
    regular = sorted((folder / "regular").glob("update_*.pt"), key=number_of_updates)
    for old in regular[:-REGULAR_CHECKPOINTS]:
        old.unlink()
    return path


def number_of_updates(path):
    """Return the number of updates in the name of a checkpoint."""
    return int(path.stem.removeprefix("update_"))


def latest(folder):
    """Return the path of the checkpoint with the most updates, or None."""
    paths = [path for kind in ("regular", "named") for path in (folder / kind).glob("update_*.pt")]
    return max(paths, key=number_of_updates, default=None)


def load(path):
    """Return the state in a checkpoint. All tensors are on the central processing unit (CPU)."""
    return torch.load(path, map_location="cpu", weights_only=True)


def load_ema(path):
    """Return a model with the averaged weights (exponential moving average, EMA) of a checkpoint.

    The checkpoint gives the number of layers, because the weights do not show it. It also gives
    the number of neurons. The checkpoints of older runs do not have it. These runs have the
    default number.
    """
    state = load(path)
    neurons = state["settings"].get("neurons")
    model = BDH(state["settings"]["layers"], torch.Generator(), neurons=neurons)
    model.load_state_dict(state["ema"])
    return model


def file_sha256(path):
    """Return the checksum of a file (Secure Hash Algorithm 256-bit, SHA-256)."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
