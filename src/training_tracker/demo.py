"""A tiny training run that needs nothing but Python: `tt demo`.

It fits a logistic regression to two overlapping clouds of generated points,
in plain Python, with no framework and no device. It is short on purpose, so
that you can copy it and replace the model and the data with your own.

    tt demo                    # a supervised run, then the commands to look at it
    tt demo lr=0.5 epochs=4    # the same key=value overrides as `tt run`
    python -m training_tracker.demo   # no supervision: still a recorded run
"""

from __future__ import annotations

import math
import random
import time

import training_tracker as tt

DEFAULTS = {"lr": 0.05, "epochs": 8, "batch_size": 20, "seed": 0}


def make_points(rng: random.Random, count: int) -> list[tuple[float, float, int]]:
    """Two clouds of points, centred at (-1, -1) and (1, 1), that overlap a little."""
    points = []
    for index in range(count):
        label = index % 2
        centre = 1.0 if label else -1.0
        points.append((rng.gauss(centre, 1.0), rng.gauss(centre, 1.0), label))
    rng.shuffle(points)
    return points


def predict(weights: list[float], x1: float, x2: float) -> float:
    """The model's probability that the point belongs to class 1."""
    z = weights[0] * x1 + weights[1] * x2 + weights[2]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def loss_of(p: float, label: int) -> float:
    """Cross-entropy for one point; the clamp keeps log() away from zero."""
    p = min(max(p, 1e-9), 1 - 1e-9)
    return -math.log(p if label else 1.0 - p)


def evaluate(weights: list[float], points: list[tuple[float, float, int]]) -> tuple[float, float]:
    """Mean loss and accuracy over a set of points."""
    total, correct = 0.0, 0
    for x1, x2, label in points:
        p = predict(weights, x1, x2)
        total += loss_of(p, label)
        correct += int((p >= 0.5) == bool(label))
    return total / len(points), correct / len(points)


def batches(points: list[tuple[float, float, int]], size: int):
    """Yield the points in groups of `size`. `run.timed` times the wait for each."""
    for start in range(0, len(points), size):
        yield points[start : start + size]


def main() -> None:
    # Defaults first; `key=value` words on the command line override them.
    run = tt.init(project="demo", config=DEFAULTS)
    cfg = run.config
    # The demo is plain Python and can only run on the CPU. It reports that itself
    # and runs no device check, so the run reads "cpu (reported, not checked)", not
    # "not verified", which would suggest the script never said where it ran.
    run.register_backend(
        {
            "backend": "cpu",
            "device": "cpu",
            "framework": "python",
            "selected_by": "script",
            "fallback_from": None,
            "capabilities": {},
        }
    )
    rng = random.Random(cfg.seed)
    train = make_points(rng, 400)
    val = make_points(rng, 200)

    # Say what the numbers mean, so readers know which direction is better.
    run.declare_task("classification")
    run.declare_metric("train/loss", "min", split="train")
    run.declare_metric("val/loss", "min", split="val")
    run.declare_metric("val/accuracy", "max", split="val", primary=True)

    # A random start, as in a real model, so that the first epochs are worse than the last.
    weights = [rng.gauss(0.0, 1.0) for _ in range(3)]
    stopped = False
    for epoch in range(1, cfg.epochs + 1):
        rng.shuffle(train)
        for batch in run.timed(batches(train, cfg.batch_size)):
            with run.phase("compute"):
                grad = [0.0, 0.0, 0.0]
                batch_loss = 0.0
                for x1, x2, label in batch:
                    p = predict(weights, x1, x2)
                    batch_loss += loss_of(p, label)
                    error = p - label
                    grad[0] += error * x1
                    grad[1] += error * x2
                    grad[2] += error
                for i in range(3):
                    weights[i] -= cfg.lr * grad[i] / len(batch)
                # A real step takes longer than this one; a pause makes the
                # step-time breakdown readable, and costs a few seconds in all.
                time.sleep(0.01)
            run.log({"train/loss": batch_loss / len(batch)})
            if run.should_stop():
                stopped = True
                break
        if stopped:
            break
        val_loss, val_accuracy = evaluate(weights, val)
        # The same step as the last training step, so that an epoch's numbers line up.
        run.log({"val/loss": val_loss, "val/accuracy": val_accuracy}, step=run.step - 1)
        if run.should_stop(at="epoch", epoch=epoch):
            break
    run.finish()


if __name__ == "__main__":
    main()
