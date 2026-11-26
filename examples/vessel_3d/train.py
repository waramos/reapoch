"""Tell a healthy vessel segment from one with an aneurysm (VesselMNIST3D).

Instrumented with training-tracker.

The network is a ResNet-18 whose 2D kernels are applied in the three planes of the volume
(ACS convolutions), so the weights of a 2D ImageNet checkpoint fit it unchanged. `weights=FILE`
starts from such a checkpoint, and without it the same network starts from random weights:

    tt run --backend cpu -- python train.py weights=data/weights/model.safetensors seed=0
    tt run --backend cpu -- python train.py seed=0
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

import training_tracker as tt
from training_tracker.torch import load_checkpoint, save_checkpoint, select_device

DEFAULTS = {
    "data": "data/vesselmnist3d/vesselmnist3d_64.npz",
    # A safetensors file of a 2D ResNet-18 with torchvision's names. Empty: random weights.
    "weights": "",
    # What the weights are, for the record: a catalogue id such as timm/resnet18.a1_in1k.
    "source": "",
    "epochs": 20,
    "batch_size": 32,
    "eval_batch_size": 128,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "warmup": 0.1,
    "flips": True,
    "seed": 0,
    # Processor threads for this run. 0 leaves PyTorch's own choice.
    "threads": 0,
    "limit": 0,
    # A checkpoint every this many epochs, and always at the last one. Each is about 135 MB,
    # so a larger value writes less to the disk; 1 keeps every epoch resumable.
    "checkpoint_every": 1,
}

DTYPES = {"F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64, "I32": np.int32}


def read_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """Read a safetensors file: a header length, a JSON header, then raw little-endian tensors.

    The format holds no code, so reading it needs no package and cannot run anything.
    """
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if length > 100_000_000:
            raise ValueError(f"{path.name}: header of {length} bytes is not a safetensors header")
        header = json.loads(handle.read(length))
        body = handle.read()
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        begin, end = entry["data_offsets"]
        array = np.frombuffer(body[begin:end], dtype=DTYPES[entry["dtype"]]).reshape(entry["shape"])
        tensors[name] = torch.from_numpy(array.copy())
    return tensors


class ACSConv(nn.Module):
    """A 2D kernel applied in the three orthogonal planes of a volume.

    The output channels are split into three groups, one per plane (Yang et al., 2021). The
    weight keeps its 2D shape, which is why a 2D checkpoint loads into it as it is.
    """

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.stride = stride
        self.pad = kernel_size // 2
        third = out_channels // 3
        self.split = (out_channels - 2 * third, third, third)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first, second, third = torch.split(self.weight, self.split, dim=0)
        pad, stride = self.pad, self.stride
        return torch.cat(
            [
                F.conv3d(x, first.unsqueeze(2), stride=stride, padding=(0, pad, pad)),
                F.conv3d(x, second.unsqueeze(3), stride=stride, padding=(pad, 0, pad)),
                F.conv3d(x, third.unsqueeze(4), stride=stride, padding=(pad, pad, 0)),
            ],
            dim=1,
        )


class Block(nn.Module):
    """ResNet's basic block, with torchvision's names so its checkpoints match."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.conv1 = ACSConv(in_channels, out_channels, 3, stride)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = ACSConv(out_channels, out_channels, 3)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                ACSConv(in_channels, out_channels, 1, stride), nn.BatchNorm3d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.downsample is None else self.downsample(x)))


class VesselNet(nn.Module):
    """ResNet-18 on one-channel volumes, ending in one logit: aneurysm or not."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = ACSConv(1, 64, 7, stride=2)
        self.bn1 = nn.BatchNorm3d(64)
        self.maxpool = nn.MaxPool3d(3, stride=2, padding=1)
        widths = (64, 128, 256, 512)
        for index, width in enumerate(widths):
            previous = widths[max(index - 1, 0)]
            stride = 1 if index == 0 else 2
            setattr(
                self,
                f"layer{index + 1}",
                nn.Sequential(Block(previous, width, stride), Block(width, width, 1)),
            )
        self.fc = nn.Linear(512, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(x.mean(dim=(2, 3, 4))).squeeze(1)

    def load_2d(self, state: dict[str, torch.Tensor]) -> dict[str, list[str]]:
        """Load a 2D ResNet-18's weights. Returns what was left out on either side."""
        state = {name: tensor for name, tensor in state.items() if not name.startswith("fc.")}
        # The checkpoint's first layer expects three colour channels and a volume has one.
        # Summing over them keeps the response to a grey image, which is what a volume slice is.
        state["conv1.weight"] = state["conv1.weight"].sum(dim=1, keepdim=True)
        result = self.load_state_dict(state, strict=False)
        return {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys)}


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve from ranks, with tied scores sharing their mean rank."""
    scores = np.asarray(scores, dtype=np.float64)
    positive = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = ((ends - counts + 1 + ends) / 2.0)[inverse]
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def to_input(volumes: torch.Tensor) -> torch.Tensor:
    """Bytes in [0, 255] to floats in [-1, 1], with a channel axis."""
    return (volumes.float() / 255.0 - 0.5).div(0.5).unsqueeze(1)


def random_flips(volumes: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Mirror each volume along each axis with probability one half: a vessel has no handedness."""
    for axis in (1, 2, 3):
        chosen = torch.rand(volumes.size(0), generator=generator) < 0.5
        if chosen.any():
            volumes = torch.where(
                chosen.view(-1, 1, 1, 1).to(volumes.device), volumes.flip(axis), volumes
            )
    return volumes


@torch.no_grad()
def evaluate(
    model: nn.Module, volumes: torch.Tensor, labels: torch.Tensor, device: Any, batch: int
) -> dict[str, Any]:
    model.eval()
    logits = []
    try:
        for start in range(0, len(volumes), batch):
            logits.append(model(to_input(volumes[start : start + batch].to(device))).float().cpu())
    finally:
        model.train()
    scores = torch.cat(logits)
    target = labels.float()
    return {
        "loss": float(F.binary_cross_entropy_with_logits(scores, target)),
        "auc": roc_auc(scores.numpy(), labels.numpy()),
        "acc": float(((scores > 0).float() == target).float().mean()),
        "scores": scores.numpy(),
    }


def learning_rate(step: int, total: int, peak: float, warmup: float) -> float:
    """A linear rise over the first `warmup` share of the steps, then a cosine fall."""
    warm = max(1, round(warmup * total))
    if step < warm:
        return peak * (0.1 + 0.9 * step / warm)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))


def main() -> None:
    run = tt.init(project="vessel-3d", config=DEFAULTS)
    cfg = run.config
    seed = int(cfg.seed)
    tt.seed_everything(seed)
    if int(cfg.threads) > 0:
        torch.set_num_threads(int(cfg.threads))
    backend = select_device(run)
    device = backend.device
    print(
        f"backend: {backend.name} on {backend.device_name} ({backend.framework}), "
        f"{torch.get_num_threads()} threads"
    )

    data_path = Path(str(cfg.data)).expanduser()
    with np.load(data_path, allow_pickle=False) as archive:
        parts = {name: torch.from_numpy(archive[name]) for name in archive.files}
    train_x, train_y = parts["train_images"], parts["train_labels"].flatten().long()
    val_x, val_y = parts["val_images"], parts["val_labels"].flatten().long()
    test_x, test_y = parts["test_images"], parts["test_labels"].flatten().long()
    if int(cfg.limit) > 0:
        train_x, train_y = train_x[: int(cfg.limit)], train_y[: int(cfg.limit)]
        run.data_selection("train", "subset", len(train_x), len(parts["train_images"]))
    run.event(
        "data",
        file=data_path.name,
        sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        size=int(train_x.shape[-1]),
        train=len(train_x),
        val=len(val_x),
        test=len(test_x),
        train_positive=int(train_y.sum()),
        val_positive=int(val_y.sum()),
        test_positive=int(test_y.sum()),
    )

    model = VesselNet()
    if str(cfg.weights):
        weights = run.use_checkpoint(Path(str(cfg.weights)).expanduser())
        left_out = model.load_2d(read_safetensors(weights))
        run.event("start_from", source=str(cfg.source) or weights.name, **left_out)
        print(f"started from {cfg.source or weights.name}; not loaded: {left_out['missing']}")
    else:
        run.event("start_from", source="random weights")
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
    )

    # The run keeps the script that made it, so a run from an uncommitted tree can still be read.
    run.log_artifact(Path(__file__), kind="source")
    run.checkpoints.configure(best_metric="val/auc", mode="max", keep_last=1)
    run.declare_task("classification")
    run.declare_metric("val/auc", "max", split="val", primary=True)
    run.declare_metric("val/loss", "min", split="val")
    run.declare_metric("val/acc", "max", split="val")
    run.declare_metric("test/auc", "max", split="test")
    run.declare_metric("test/acc", "max", split="test")

    order_rng = torch.Generator().manual_seed(seed)
    flip_rng = torch.Generator().manual_seed(seed + 1)
    step, start_epoch, best = 0, 0, {"val_auc": -1.0}
    if run.resumed and run.checkpoints.latest() is not None:
        state = load_checkpoint(run.checkpoints.latest(), restore_rng=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, start_epoch = int(state["step"]), int(state["epoch"])
        order_rng.set_state(state["order_rng"])
        flip_rng.set_state(state["flip_rng"])
        best = dict(state.get("best", best))
        print(f"resumed from step {step} (epoch {start_epoch})")

    batch, epochs = int(cfg.batch_size), int(cfg.epochs)
    steps_per_epoch = math.ceil(len(train_x) / batch)
    total_steps = epochs * steps_per_epoch
    best_scores: dict[str, np.ndarray] = {}
    model.train()
    for epoch in range(start_epoch, epochs):
        if run.should_stop():
            break
        order = torch.randperm(len(train_x), generator=order_rng)
        epoch_start, loss_sum, seen = time.perf_counter(), 0.0, 0
        for start in range(0, len(order), batch):
            index = order[start : start + batch]
            volumes, target = train_x[index], train_y[index].float()
            if bool(cfg.flips):
                volumes = random_flips(volumes, flip_rng)
            with run.phase("compute"):
                lr = learning_rate(step, total_steps, float(cfg.lr), float(cfg.warmup))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(
                    model(to_input(volumes.to(device))), target.to(device)
                )
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.item()) * len(index)
            seen += len(index)
            if step % 10 == 0:
                run.log({"train/loss": float(loss.item()), "train/lr": lr}, step=step)
            step += 1
            if run.should_stop():
                break
        if run.should_stop():
            break
        elapsed = max(time.perf_counter() - epoch_start, 1e-9)
        val = evaluate(model, val_x, val_y, device, int(cfg.eval_batch_size))
        test = evaluate(model, test_x, test_y, device, int(cfg.eval_batch_size))
        metrics = {
            "epoch": epoch + 1,
            "train/epoch_loss": loss_sum / max(seen, 1),
            "train/volumes_per_s": seen / elapsed,
            "val/loss": val["loss"],
            "val/auc": val["auc"],
            "val/acc": val["acc"],
            "test/loss": test["loss"],
            "test/auc": test["auc"],
            "test/acc": test["acc"],
        }
        run.log(metrics, step=max(0, step - 1))
        # The epoch to report is chosen on validation alone; the test figures of that epoch
        # are carried along, never used to choose.
        if val["auc"] > best["val_auc"]:
            best = {
                "val_auc": val["auc"],
                "epoch": epoch + 1,
                "test_auc": test["auc"],
                "test_acc": test["acc"],
            }
            best_scores = {"val_scores": val["scores"], "test_scores": test["scores"]}
        if (epoch + 1) % max(1, int(cfg.checkpoint_every)) == 0 or epoch + 1 == epochs:
            save_checkpoint(
                run,
                step,
                model,
                optimizer,
                metrics={k: v for k, v in metrics.items() if k != "epoch"},
                epoch=epoch + 1,
                order_rng=order_rng.get_state(),
                flip_rng=flip_rng.get_state(),
                best=best,
            )
        print(
            f"epoch {epoch + 1}/{epochs}  train {metrics['train/epoch_loss']:.4f}  "
            f"val auc {val['auc']:.4f}  "
            f"test auc {test['auc']:.4f}  {metrics['train/volumes_per_s']:.1f} volumes/s"
        )
        if run.should_stop(at="epoch", epoch=epoch + 1):
            break

    if best_scores:
        scores_file = run.dir / "predictions.npz"
        np.savez_compressed(
            scores_file, val_labels=val_y.numpy(), test_labels=test_y.numpy(), **best_scores
        )
        run.log_artifact(scores_file, kind="predictions")
        scores_file.unlink(missing_ok=True)
        run.event("result", chosen_on="val/auc", **best)
        print(
            f"best val auc {best['val_auc']:.4f} at epoch {best['epoch']}: "
            f"test auc {best['test_auc']:.4f}, "
            f"test acc {best['test_acc']:.4f}"
        )
    run.finish()


if __name__ == "__main__":
    main()
