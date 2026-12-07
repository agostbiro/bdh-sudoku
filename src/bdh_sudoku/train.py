"""This module trains a model.

Each run has a config file (JavaScript Object Notation, JSON) with the name of the run. There are
two types of runs:

- A new run gives `layers`. It can also give other settings. `Settings` has the default values.
- A branch gives `start` and `changes`. `start` is a named checkpoint of a different run. The branch
  continues from this checkpoint. Only the settings in `changes` are different.

These commands start a run and continue it after a stop:

    python -m bdh_sudoku.train configs/search_1.json
    python -m bdh_sudoku.train configs/search_1.json --resume

If the run has no checkpoint, use the first command again. If it has a checkpoint, use `--resume`.

If the trainer gets the signal SIGTERM or SIGINT during the training, it completes its current
update, checkpoint or batch of a progress score. If the latest checkpoint is older than the last
update, it saves a new one. After that, it stops with the exit code 3. A resume does a stopped
progress score again. If the run is complete, the exit code is 0.

Before the training starts, the trainer reads the data and opens the run. If it gets one of these
signals at that time, the process ends immediately. It has nothing new to save. A shell shows the
exit code 130 for SIGINT and 143 for SIGTERM.

An update changes the weights one time. A step uses each layer of the model one time.

The folder of a run has the checkpoints (see `bdh_sudoku.checkpoint`) and these files:

- `settings.json` has the settings, the seed, the checksum of the data and the record of a branch.
- `train.jsonl` has the loss, the gradient norm, the learning rate and the time of the updates. Its
  last line has all updates after the previous line.
- `progress.jsonl` has the progress scores. They are preliminary scores.

The last two files of a branch also have the results of the run that it continues.
"""

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import signal
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bdh_sudoku import checkpoint, data, split
from bdh_sudoku.model import BDH, LAYER_COUNTS
from bdh_sudoku.paths import REPO_DIR
from bdh_sudoku.score import (
    BATCH_SIZE,
    batch_answers,
    number_format,
    passes_to_steps,
    puzzle_batches,
    solved,
)
from bdh_sudoku.symmetry import apply_symmetries, random_symmetries

DEVICE = torch.device("cuda")  # The command uses this device.
SEED = 71001  # The training seed is the same for all runs.
PROGRESS_SEED = 71005
STOPPED = 3  # The exit code after a stop before the end of the run.

# The numbers p_max, r_steps and k_group for each number of layers.
LOSS_STEPS = dict(zip(LAYER_COUNTS, ((32, 32, 16), (16, 16, 8), (8, 8, 4)), strict=True))

# Each type of random draw has its own stream of random numbers.
ORDER, SYMMETRIES, FREE_STEPS, WEIGHTS = range(4)


@dataclasses.dataclass(frozen=True)
class Settings:
    """The settings of a run. The default values are for the search runs."""

    layers: int
    p_max: int  # The largest number of steps with no gradient.
    r_steps: int  # The number of steps with a loss.
    k_group: int  # The number of steps in each gradient.
    updates: int = 62_500
    decay_start: int = 50_000  # The number of updates before the decay.
    warmup: int = 1_000
    rate: float = 0.001
    last_rate: float = 0.0001  # The decay goes toward this rate.
    beta_1: float = 0.9
    beta_2: float = 0.999
    weight_decay: float = 0.1
    gradient_limit: float = 1.0  # The largest gradient norm.
    ema_limit: float = 0.999  # The largest decay of the exponential moving average (EMA).
    groups: int = 4  # The number of puzzle groups in each update.
    group_size: int = 64
    progress_every: int = 5_000
    progress_puzzles: int = 10_000
    progress_passes: int = 512
    checkpoint_minutes: float = 30
    named_every: int = 10_000  # Each multiple after the start has a named checkpoint.
    log_every: int = 50
    dropout: float = 0.0  # The dropout of the model in training (see `bdh_sudoku.model`).
    neurons: int | None = None  # The number of neurons of all heads. None is `model.NEURONS`.
    flood: float = 0.0  # The flood level of the loss (see `Trainer.update`). 0 is no flood.

    def __post_init__(self):
        if self.r_steps % self.k_group:
            raise ValueError("r_steps must be a multiple of k_group.")
        if not 0 < self.warmup <= self.decay_start < self.updates:
            raise ValueError("The settings need 0 < warmup <= decay_start < updates.")


def make_settings(layers, **values):
    """Return the settings of a new run. `values` can replace each default value."""
    if layers not in LOSS_STEPS:
        raise ValueError(f"The number of layers must be 1, 2 or 4, and not {layers}.")
    loss_steps = dict(zip(("p_max", "r_steps", "k_group"), LOSS_STEPS[layers], strict=True))
    return Settings(layers, **(loss_steps | values))


def new_run_settings(config):
    """Return the settings in the config of a new run."""
    return make_settings(**{name: config[name] for name in config if name != "name"})


def learning_rate(update, settings):
    """Return the learning rate of an update. The number of the first update is 1."""
    if update <= settings.warmup:
        return settings.rate * update / settings.warmup
    part = max(0, update - 1 - settings.decay_start) / (settings.updates - settings.decay_start)
    return settings.rate - (settings.rate - settings.last_rate) * part


def ema_decay(complete_updates, settings):
    """Return the EMA decay of the next update after a number of complete updates."""
    return min(settings.ema_limit, (1 + complete_updates) / (10 + complete_updates))


def progress_rows(arrays, count):
    """Return the rows of the progress puzzles from the random part of the selection set."""
    rows = np.sort(arrays["selection"][arrays["selection_random"]])
    if len(rows) < count:
        raise ValueError(f"The random part has {len(rows)} puzzles, and not {count} or more.")
    return np.random.Generator(np.random.PCG64(PROGRESS_SEED)).permutation(rows)[:count]


def seed_sequence(*stream):
    """Return the seeds of one stream of random numbers."""
    return np.random.SeedSequence(SEED, spawn_key=stream)


def torch_generator(stream):
    """Return a PyTorch generator on the central processing unit (CPU) for one stream."""
    number = seed_sequence(stream).generate_state(1, np.uint64)[0]
    return torch.Generator().manual_seed(int(number))


class Draws:
    """The random draws of the training. They are on the CPU.

    The numbers of steps with no gradient have a different range for each number of layers. They
    have their own stream. Thus all runs use the same puzzles and symmetries.
    All layer counts use the same stream for the numbers of steps, each with its own range.
    """

    def __init__(self, settings, puzzles):
        self.settings = settings
        self.puzzles = puzzles  # The number of training puzzles.
        self.position = 0  # The number of puzzles that the training used.
        self.symmetries = torch_generator(SYMMETRIES)
        self.free_steps = np.random.Generator(np.random.PCG64(seed_sequence(FREE_STEPS)))
        self._epoch, self._order = None, None

    def order(self, epoch):
        """Return the order of the training puzzles in one use of all training puzzles."""
        if self._epoch != epoch:
            numbers = np.random.PCG64(seed_sequence(ORDER, epoch))
            self._epoch, self._order = epoch, np.random.Generator(numbers).permutation(self.puzzles)
        return self._order

    def next_group(self):
        """Return the draws for the next group: its puzzles, symmetries and free steps.

        The puzzles are positions in the training set. The symmetries are the tensors `cells` and
        `digits` (see `bdh_sudoku.symmetry`). The free steps have no gradient.
        """
        size = self.settings.group_size
        end, parts = self.position + size, []
        while self.position < end:
            epoch, first = divmod(self.position, self.puzzles)
            parts.append(self.order(epoch)[first : first + end - self.position])
            self.position += len(parts[-1])
        cells, digits = random_symmetries(size, self.symmetries)
        free_steps = int(self.free_steps.integers(0, self.settings.p_max, endpoint=True))
        return torch.from_numpy(np.concatenate(parts)), cells, digits, free_steps

    def state(self):
        """Return the position and the states of the two generators. Other streams need no state."""
        return {
            "position": self.position,
            "symmetries": self.symmetries.get_state(),
            "free_steps": self.free_steps.bit_generator.state,
        }

    def load_state(self, state):
        """Continue from a state of `state`."""
        self.position = state["position"]
        self.symmetries.set_state(state["symmetries"])
        self.free_steps.bit_generator.state = state["free_steps"]


class TrainingData:
    """The training puzzles and the progress puzzles on the device of the model."""

    def __init__(self, puzzles, arrays, settings, device):
        checksum = hashlib.sha256()

        def select(rows):
            grids = puzzles.clues[rows], puzzles.solutions[rows]
            for values in grids:
                checksum.update(values.tobytes())
            return [torch.from_numpy(values).to(device) for values in grids]

        self.rows = arrays["training"]  # The rows of the training puzzles in `train.csv`.
        self.clues, self.solutions = select(self.rows)
        progress = progress_rows(arrays, settings.progress_puzzles)
        self.progress_clues, self.progress_solutions = select(progress)
        self.checksum = checksum.hexdigest()


class Trainer:
    """The model, its EMA, the optimizer, the random draws and the results of a run."""

    def __init__(self, settings, puzzles, arrays, device):
        self.progress_steps = passes_to_steps(settings.progress_passes, settings.layers)
        self.settings = settings
        self.device = device
        self.data = TrainingData(puzzles, arrays, settings, device)
        self.draws = Draws(settings, len(self.data.rows))
        weights = torch_generator(WEIGHTS)
        self.model = BDH(settings.layers, weights, settings.dropout, settings.neurons).to(device)
        self.ema = copy.deepcopy(self.model).requires_grad_(False)
        self.ema.eval()  # The EMA weights do the progress scores. Thus they use no dropout.
        self.optimizer = torch.optim.AdamW(self.model.parameters(), fused=True)
        self.updates = 0  # The number of complete updates.
        self.window = []  # The loss, gradient norm and time of each update after the last log line.
        self.log = []
        self.progress = {}  # The progress score after each number of updates.
        self.branch = None
        if device.type == "cuda":
            for model in (self.model, self.ema):
                model.step = torch.compile(model.step, dynamic=False)

    def group_loss(self):
        """Add the gradient of one puzzle group. Return the part of this group in the loss."""
        settings = self.settings
        chosen, cells, digits, free_steps = self.draws.next_group()
        chosen, cells, digits = (tensor.to(self.device) for tensor in (chosen, cells, digits))
        clues = apply_symmetries(self.data.clues[chosen], cells, digits)
        solutions = apply_symmetries(self.data.solutions[chosen], cells, digits)
        target = (solutions - 1).flatten()

        with torch.no_grad(), number_format(self.device):
            v = v0 = self.model.embed(clues)
            for _ in range(free_steps):
                v = self.model.step(v, v0)
        total = torch.zeros((), device=self.device)
        for _ in range(settings.r_steps // settings.k_group):
            v = v.detach()
            with number_format(self.device):
                v0 = self.model.embed(clues)
                loss = 0
                for _ in range(settings.k_group):
                    v = self.model.step(v, v0)
                    logits = self.model.logits(v).float().flatten(0, 1)
                    loss = loss + F.cross_entropy(logits, target)
            loss = loss / (settings.r_steps * settings.groups)
            loss.backward()
            total += loss.detach()
        return total

    def update(self):
        """Do one update. If the loss or the gradient norm is not finite, raise an error first."""
        settings = self.settings
        start = time.monotonic()
        loss = sum(self.group_loss() for _ in range(settings.groups))
        parameters = list(self.model.parameters())
        if loss.item() < settings.flood:
            # Flooding (Ishida et al., 2020): if the loss is less than the flood level, the update
            # goes up the gradient. Thus the training loss stays near the flood level.
            for parameter in parameters:
                parameter.grad.neg_()
        norm = torch.nn.utils.clip_grad_norm_(parameters, settings.gradient_limit)
        loss, norm = loss.item(), norm.item()
        if not (math.isfinite(loss) and math.isfinite(norm)):
            number = self.updates + 1
            raise FloatingPointError(f"Update {number}: the loss is {loss}, the norm is {norm}.")

        # A loaded optimizer state also has these values of the other run. Thus set them each time.
        values = {
            "lr": learning_rate(self.updates + 1, settings),
            "betas": (settings.beta_1, settings.beta_2),
            "weight_decay": settings.weight_decay,
        }
        for group in self.optimizer.param_groups:
            group.update(values)
        self.optimizer.step()
        self.optimizer.zero_grad()
        with torch.no_grad():
            weight = 1 - ema_decay(self.updates, settings)
            for average, parameter in zip(self.ema.parameters(), parameters, strict=True):
                average.lerp_(parameter, weight)
        self.updates += 1
        self.window.append((loss, norm, time.monotonic() - start))

    def add_log_line(self):
        """Add one line to the log for the updates after the last line. Return the line."""
        losses, norms, seconds = zip(*self.window, strict=True)
        line = {
            "update": self.updates,
            "loss": statistics.fmean(losses),
            "gradient_norm": statistics.fmean(norms),
            "rate": learning_rate(self.updates, self.settings),
            "seconds": sum(seconds),
        }
        self.log.append(line)
        self.window = []
        return line

    def needs_progress_score(self):
        """Return True if the current number of updates needs a progress score and has none."""
        due = self.updates > 0 and self.updates % self.settings.progress_every == 0
        return due and self.updates not in self.progress

    def score_progress(self, should_stop=lambda: False):
        """Score the EMA weights on the progress puzzles. Return True if the score is complete.

        If `should_stop` returns True before a batch, there is no score.
        """
        clues, solutions = self.data.progress_clues, self.data.progress_solutions
        number = 0
        for first, count, batch in puzzle_batches(clues, BATCH_SIZE):
            if should_stop():
                return False
            answers, _ = batch_answers(self.ema, batch, [self.progress_steps])
            correct = solved(answers[0, :count], solutions[first : first + count])
            number += int(correct.sum())
        self.progress[self.updates] = {
            "update": self.updates,
            "passes": self.settings.progress_passes,
            "solved": number,
            "puzzles": len(clues),
        }
        return True

    def order_checksum(self):
        """Return the checksum of the rows in the current use of all training puzzles."""
        order = self.draws.order(self.draws.position // self.draws.puzzles)
        return data.sha256(self.data.rows[order].tobytes())

    def state(self):
        """Return all values that a checkpoint needs."""
        return {
            "settings": dataclasses.asdict(self.settings),
            "seed": SEED,
            "data": self.data.checksum,
            "branch": self.branch,
            "updates": self.updates,
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "draws": self.draws.state(),
            "window": self.window,
            "log": self.log,
            "progress": self.progress,
        }

    def load_state(self, state):
        """Continue from the state in a checkpoint with the same data and number of layers."""
        layers = state["settings"]["layers"]
        if layers != self.settings.layers:
            raise ValueError(
                f"The number of layers in the checkpoint is {layers}. "
                f"The number in the settings is {self.settings.layers}."
            )
        if state["data"] != self.data.checksum:
            raise ValueError("The data is different from the data of the checkpoint.")
        self.model.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.draws.load_state(state["draws"])
        self.updates = state["updates"]
        self.window = list(state["window"])
        self.log = list(state["log"])
        self.progress = dict(state["progress"])


def open_run(config, runs, puzzles, arrays, device, resume=False):
    """Return the trainer and the folder of a new run, a new branch or a run that continues."""
    folder = runs / config["name"]
    latest = checkpoint.latest(folder)
    if resume and latest is None:
        raise FileNotFoundError(f"{folder} has no checkpoint. Start the run with no --resume.")
    if not resume and latest is not None:
        raise FileExistsError(f"{folder} has checkpoints. Use --resume or a new run name.")

    is_branch = "start" in config
    if is_branch and config.keys() != {"name", "start", "changes"}:
        raise ValueError("The config of a branch needs only name, start and changes.")
    if is_branch and Path(config["start"]).parent.name != "named":
        raise ValueError("A branch must start from a named checkpoint.")

    if resume:
        state = checkpoint.load(latest)
        record = state["branch"]
        if is_branch:
            # The start can have a new progress score. Thus use only the checkpoint of the branch.
            settings = Settings(**state["settings"])
            same = record and all(config[key] == record[key] for key in ("start", "changes"))
        else:
            settings = new_run_settings(config)
            same = record is None
        new = dataclasses.asdict(settings)
        # The checkpoints of older runs have no dropout, no number of neurons and no flood level.
        # These runs have no dropout, the default number of neurons and no flood.
        saved = {"dropout": 0.0, "neurons": None, "flood": 0.0} | state["settings"]
        changed = [name for name in new if new[name] != saved.get(name)]
        if changed or not same:
            changed = changed or "branch"
            raise ValueError(f"A resume cannot change the settings of a run: {changed}.")
        trainer = Trainer(settings, puzzles, arrays, device)
        trainer.load_state(state)
        trainer.branch = record
    elif is_branch:
        start = runs / config["start"]
        state = checkpoint.load(start)
        settings = Settings(**(state["settings"] | config["changes"]))
        if settings.updates <= state["updates"]:
            raise ValueError(f"A branch must end after its start at update {state['updates']}.")
        trainer = Trainer(settings, puzzles, arrays, device)
        trainer.load_state(state)
        text = json.dumps(dataclasses.asdict(settings), sort_keys=True)
        trainer.branch = {
            "start": config["start"],
            "start_sha256": checkpoint.file_sha256(start),
            "changes": config["changes"],
            "settings_sha256": data.sha256(text.encode()),
            "order_sha256": trainer.order_checksum(),
        }
    else:
        trainer = Trainer(new_run_settings(config), puzzles, arrays, device)
    return trainer, folder


def is_named(updates, start, settings):
    """Return True if the checkpoint after this number of updates is a named checkpoint.

    `start` is the number of updates at the start of the run. It is 0 for a new run. If the start
    is a multiple of `named_every`, this rule does not give it a named checkpoint.
    """
    multiple = updates > start and updates % settings.named_every == 0
    return multiple or updates in (settings.decay_start, settings.updates)


def write_lines(path, values):
    """Replace a log file. Other programs can read the old or the new file, but not a part."""
    new = path.with_suffix(".tmp")
    new.write_text("".join(json.dumps(value) + "\n" for value in values))
    new.replace(path)


def train(trainer, folder, should_stop=lambda: False):
    """Train until the end of the run, or until `should_stop` returns True.

    Return True at the end of the run. The log files come from the state of the trainer. Thus they
    have no lines for updates that the training must do again.
    """
    settings = trainer.settings
    folder.mkdir(parents=True, exist_ok=True)
    state = trainer.state()
    values = {key: state[key] for key in ("settings", "seed", "data", "branch")}
    (folder / "settings.json").write_text(json.dumps(values, indent=1) + "\n")
    write_lines(folder / "train.jsonl", trainer.log)
    write_lines(folder / "progress.jsonl", trainer.progress.values())
    latest = checkpoint.latest(folder)
    saved = None if latest is None else checkpoint.number_of_updates(latest)
    branch = trainer.branch
    start = 0 if branch is None else checkpoint.number_of_updates(Path(branch["start"]))
    last_save = time.monotonic()
    while True:
        # A stop ends a progress score. The score that is due comes after the resume.
        due = trainer.needs_progress_score()
        score = due and trainer.score_progress(should_stop)
        if score:
            write_lines(folder / "progress.jsonl", trainer.progress.values())
        stop = (due and not score) or should_stop()
        named = is_named(trainer.updates, start, settings)
        late = time.monotonic() - last_save >= 60 * settings.checkpoint_minutes
        if score or (trainer.updates != saved and (stop or named or late)):
            checkpoint.save(folder, trainer.state(), named)
            saved, last_save = trainer.updates, time.monotonic()
            stop = stop or should_stop()  # There can be a stop during the save.
        if trainer.updates == settings.updates and not trainer.needs_progress_score():
            return True
        if stop:
            return False
        trainer.update()
        if trainer.updates % settings.log_every == 0 or trainer.updates == settings.updates:
            with open(folder / "train.jsonl", "a") as file:
                file.write(json.dumps(trainer.add_log_line()) + "\n")


def main():
    # A shell can start a background job with ignored signals. Use the normal handlers here.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    parser = argparse.ArgumentParser(description="Start or continue a training run.")
    parser.add_argument("config", type=Path, help="the config file of the run")
    parser.add_argument("--resume", action="store_true", help="continue the run after a stop")
    parser.add_argument("--train", type=Path, default=REPO_DIR / "data" / "train.csv")
    parser.add_argument("--split", type=Path, default=REPO_DIR / "data" / "split")
    parser.add_argument("--runs", type=Path, default=REPO_DIR / "runs")
    args = parser.parse_args()
    if DEVICE.type == "cuda" and not torch.cuda.is_available():
        parser.error("The trainer needs a graphics processing unit (GPU).")

    config = json.loads(args.config.read_text())
    arrays, _, _ = split.load_split(args.split, split.PROJECT_SHA256)
    puzzles = data.load_train(args.train)
    trainer, folder = open_run(config, args.runs, puzzles, arrays, DEVICE, args.resume)

    # Before this point, a signal ends the process immediately. A list needs no lock, so a second
    # signal in the handler of the first signal does not stop the trainer.
    stops = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stops.append(True))
    if not train(trainer, folder, lambda: bool(stops)):
        raise SystemExit(STOPPED)


if __name__ == "__main__":
    main()
