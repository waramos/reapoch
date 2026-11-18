"""A small classifier on made-up data, for the experiment loop beside it to tune.

The data need no download: a fixed "teacher" network labels random inputs, and one training
label in ten is wrong. The default settings are poor on purpose (a low learning rate and a
narrow model), so that a search has something to find.

Run it directly:

    python train.py lr=0.0027

or under `tt run`:

    tt run --backend cpu -- python train.py lr=0.0027
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import training_tracker as tt
from training_tracker.torch import save_checkpoint, select_device

DEFAULTS = {
    "lr": 0.00003,
    "width": 16,
    "weight_decay": 0.0,
    "dropout": 0.0,
    "epochs": 20,
    "batch_size": 64,
    "seed": 0,
    "data_seed": 0,
    # Enough examples that a training lasts tens of seconds on a CPU: a power sensor is read
    # about every two seconds, so a run of a few seconds has almost no energy on record.
    "train_examples": 48000,
    "final_test": False,
}
HELD_OUT = 2000  # examples in each of the validation and test splits
INPUTS, CLASSES = 20, 6


def make_data(
    data_seed: int = 0,
    train_examples: int = 48000,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]:
    """Make the three splits from `data_seed` alone, so that every run sees the same data."""
    # A generator of its own: the data must not depend on the training seed, or move it.
    rng = torch.Generator().manual_seed(int(data_seed))

    def weights(rows: int, columns: int, scale: float) -> torch.Tensor:
        return torch.randn(rows, columns, generator=rng) * scale / columns**0.5

    # Two hidden layers with large weights make boundaries that a narrow student cannot
    # follow, so the width matters as well as the learning rate.
    hidden = 32
    first, second = weights(hidden, INPUTS, 2.0), weights(hidden, hidden, 2.0)
    last = weights(CLASSES, hidden, 1.0)
    x = torch.randn(train_examples + 2 * HELD_OUT, INPUTS, generator=rng)
    y = (torch.tanh(torch.tanh(x @ first.T) @ second.T) @ last.T).argmax(dim=-1)
    # One training label in ten is replaced at random; validation and test stay clean.
    noisy = torch.randperm(train_examples, generator=rng)[: train_examples // 10]
    y[noisy] = torch.randint(0, CLASSES, (len(noisy),), generator=rng)
    val_end = train_examples + HELD_OUT
    return (
        (x[:train_examples], y[:train_examples]),
        (x[train_examples:val_end], y[train_examples:val_end]),
        (x[val_end:], y[val_end:]),
    )


class MLP(nn.Module):
    """Two-hidden-layer student classifier."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUTS, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def evaluate(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: Any
) -> tuple[float, float]:
    """Compute mean cross-entropy loss and accuracy."""
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = x.size(0)
    for start in range(0, total, 256):
        xb = x[start : start + 256].to(device)
        yb = y[start : start + 256].to(device)
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
    model.train()
    return loss_sum / total, correct / total


def main() -> None:
    """Train the student MLP and record metrics and checkpoints."""
    run = tt.init(project="experiment-loop", config=DEFAULTS)
    cfg = run.config
    tt.seed_everything(int(cfg.seed))
    backend = select_device(run)
    device = backend.device

    (train_x, train_y), (val_x, val_y), (test_x, test_y) = make_data(
        int(cfg.data_seed), int(cfg.train_examples)
    )
    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=int(cfg.batch_size),
        shuffle=True,
    )

    model = MLP(int(cfg.width), float(cfg.dropout)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
    )

    run.checkpoints.configure(keep_last=1, best_metric="val/accuracy", mode="max")
    run.declare_task("classification")
    run.declare_metric("val/accuracy", "max", split="val", primary=True)
    run.declare_metric("val/loss", "min", split="val")

    step = 0
    best_val_acc = float("-inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(int(cfg.epochs)):
        loss_sum = 0.0
        seen = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * xb.size(0)
            seen += xb.size(0)
            step += 1
            if run.should_stop():
                break
        if run.should_stop():
            break

        backend.synchronize()
        val_loss, val_acc = evaluate(model, val_x, val_y, device)
        metrics = {
            "train/loss": loss_sum / max(1, seen),
            "val/loss": val_loss,
            "val/accuracy": val_acc,
        }
        run.log(metrics, step=step)
        save_checkpoint(run, step, model, optimizer, metrics=metrics, epoch=epoch + 1)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"epoch {epoch + 1}/{int(cfg.epochs)}  train/loss {metrics['train/loss']:.3f}  "
            f"val/loss {val_loss:.3f}  val/accuracy {val_acc:.3f}"
        )
        if run.should_stop(at="epoch", epoch=epoch + 1):
            break

    if bool(cfg.final_test):
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        _, test_acc = evaluate(model, test_x, test_y, device)
        run.declare_metric("test/accuracy", "max", split="test")
        run.log({"test/accuracy": test_acc})
        print(f"final test/accuracy {test_acc:.3f}")

    run.finish()


if __name__ == "__main__":
    main()
