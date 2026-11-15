"""The files of a new project: tt.toml, train.py and .gitignore. Standard library only."""

from __future__ import annotations

from .. import settings
from .._tomledit import format_value

# The files a new project gets, in the order they are written.
FILES = (settings.PROJECT_FILE, "train.py", ".gitignore")

_PROJECT_LINE = '# project = "my-project"\n'

TRAIN_PY = '''\
"""A small training loop instrumented with training-tracker.

Run it directly:

    python train.py epochs=5

or through the launcher, which keeps the output and picks the environment:

    tt run -- python train.py lr=0.05

It fits a straight line with plain Python, so it runs in any environment, with
or without PyTorch. Replace the data, the model and the loop with your own. The
calls on `run` are what the tracker needs.
"""

from __future__ import annotations

import random

import training_tracker as tt

DEFAULTS = {"lr": 0.05, "epochs": 20, "samples": 64, "noise": 0.1, "seed": 0}


def make_data(samples: int, noise: float) -> list[tuple[float, float]]:
    """Points scattered around the line y = 3x + 1."""
    points = []
    for _ in range(samples):
        x = random.uniform(-1.0, 1.0)
        points.append((x, 3.0 * x + 1.0 + random.gauss(0.0, noise)))
    return points


def mean_squared_error(weight: float, bias: float, points: list[tuple[float, float]]) -> float:
    return sum((weight * x + bias - y) ** 2 for x, y in points) / len(points)


def main() -> None:
    # The project name comes from tt.toml. Arguments such as lr=0.01 override DEFAULTS.
    run = tt.init(config=DEFAULTS)
    cfg = run.config
    tt.seed_everything(cfg.seed)
    train = make_data(cfg.samples, cfg.noise)
    held_out = make_data(cfg.samples, cfg.noise)

    weight, bias, step = 0.0, 0.0, 0
    for epoch in range(cfg.epochs):
        for x, y in run.timed(train):  # times the wait for each item
            with run.phase("compute"):
                error = weight * x + bias - y
                weight -= cfg.lr * error * x
                bias -= cfg.lr * error
            if step % 16 == 0:
                run.log({"train/loss": error * error, "epoch": epoch}, step=step)
            step += 1
            if run.should_stop():  # set by `tt stop` and by the dashboard
                break
        if run.should_stop():
            print("stop requested; exiting after the current step")
            break
        loss = mean_squared_error(weight, bias, held_out)
        run.log({"val/loss": loss}, step=step)
        print(f"epoch {epoch + 1}/{cfg.epochs}  val/loss {loss:.4f}")
    print(f"fitted y = {weight:.2f}x + {bias:.2f}")
    run.finish()


if __name__ == "__main__":
    main()
'''

GITIGNORE = """\
# Settings for this machine only: where runs are stored, which interpreters to use.
tt.local.toml

# Environments, and the tracker's note that it created one.
.venv/
.conda/
.pixi/
.tt-env.json

# Python
__pycache__/
*.py[cod]
"""


def project_toml(name: str) -> str:
    """The commented starter `tt.toml`, with the project's name filled in."""
    text = settings.template("project")
    if _PROJECT_LINE not in text:
        raise ValueError("the tt.toml template has no project line to fill in")
    return text.replace(_PROJECT_LINE, f"project = {format_value(name)}\n", 1)


def file_text(name: str, project: str) -> str:
    """The whole text of one of `FILES` for a project of this name."""
    if name == settings.PROJECT_FILE:
        return project_toml(project)
    return {"train.py": TRAIN_PY, ".gitignore": GITIGNORE}[name]
