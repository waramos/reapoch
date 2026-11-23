"""Train a small 2D U-Net for cell nuclei segmentation, instrumented with training-tracker.

Run through the launcher to compare backends on one machine:

    tt run --backend rocm -- python train.py
    tt run --backend directml -- python train.py
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import training_tracker as tt
from training_tracker.torch import load_checkpoint, save_checkpoint, select_device
from training_tracker.torch.data import ShareSampler
from training_tracker.torch.preflight import check, compare

DEFAULTS = {
    "data": "bbbc038",
    "epochs": 20,
    "batch_size": 16,
    # Evaluation holds no gradients, so it can take a larger batch than training. It can
    # also be what runs out of memory first: the pre-flight check says so, and this is the
    # setting to lower when it does.
    "eval_batch_size": 32,
    "lr": 1e-3,
    # "constant" keeps `lr` throughout. "warmup_cosine" treats `lr` as the peak: a linear
    # rise from a tenth of it over the first `warmup` share of the steps, then a cosine fall.
    # "constant_cooldown" keeps `lr` and lowers it in a straight line over the last
    # `cooldown` share of the steps. Until then it does not depend on `epochs`, so a run
    # that is stopped early trained as a shorter one would have: the schedule to search with
    # (`tt sweep --cuts`). A cosine cut early has not been annealed.
    "schedule": "constant",
    "warmup": 0.1,
    "cooldown": 0.2,
    # Below 1: every epoch trains on a fresh random share of the training images, so that
    # epochs are shorter and a search can compare candidates before one full pass.
    "data_share": 1.0,
    # "as_is" feeds the model the image as it is. "dark_background" inverts an image
    # whose background is bright, so nuclei are the bright part of every image.
    "polarity": "as_is",
    "base": 32,
    "amp": False,
    "seed": 0,
    "num_workers": 0,
    "limit": 0,
    "fingerprint": "content",
    # Above 0: save what this many validation images do to each block at the end of every
    # epoch, for the analyses that follow units through training (M-PHATE).
    "record_activations": 0,
}

# The validation set holds two kinds of image, and one mean hides the weaker kind.
# The rule is the one in analysis_spec.py: a bright background is a stained image.
BRIGHT = 0.4
KINDS = ("fluorescence", "stained")


def image_kinds(images: torch.Tensor) -> torch.Tensor:
    """0 for a dark background (fluorescence), 1 for a bright one (stained); images in [0, 1]."""
    return (images.float().mean(dim=(1, 2, 3)) > BRIGHT).long()


def to_dark_background(images: torch.Tensor) -> torch.Tensor:
    """Invert each image whose background is bright; images in [0, 1].

    A stained image has dark nuclei on a bright background and a fluorescence image
    the reverse. Inverted, the two kinds agree on which side of the contrast a nucleus
    is, so what the model learns on the many fluorescence images serves the few stained.
    """
    bright = images.mean(dim=(1, 2, 3), keepdim=True) > BRIGHT
    return torch.where(bright, 1.0 - images, images)


class DoubleConv(nn.Module):
    """Two 3x3 convolutions with batch normalisation and ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _up_concat(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    diff_h = skip.size(-2) - up.size(-2)
    diff_w = skip.size(-1) - up.size(-1)
    if diff_h != 0 or diff_w != 0:
        up = F.pad(up, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
    return torch.cat([up, skip], dim=1)


class UNet(nn.Module):
    """Four-level U-Net with channels `base`, `2*base`, `4*base`, `8*base`."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base: int = 32,
        polarity: str = "as_is",
    ) -> None:
        super().__init__()
        if polarity not in ("as_is", "dark_background"):
            raise ValueError(f"unknown polarity {polarity!r}: use as_is or dark_background")
        # Part of the model, so evaluation and the analysis spec see the same input as training.
        self.polarity = polarity
        self.enc1 = DoubleConv(in_channels, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(base, base * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(base * 4, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)

        self.head = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.polarity == "dark_background":
            x = to_dark_background(x)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        d3 = self.dec3(_up_concat(self.up3(b), e3))
        d2 = self.dec2(_up_concat(self.up2(d3), e2))
        d1 = self.dec1(_up_concat(self.up1(d2), e1))
        return self.head(d1)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits.float())
    targets_f = targets.float()
    dims = (1, 2, 3)
    intersection = (probs * targets_f).sum(dim=dims)
    denominator = probs.sum(dim=dims) + targets_f.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def segmentation_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    return bce + soft_dice_loss(logits, targets)


def learning_rate(
    step: int, total_steps: int, peak: float, schedule: str, warmup: float, cooldown: float = 0.2
) -> float:
    """The learning rate for `step`. A function of the step alone, so a resume needs no state."""
    if schedule == "constant":
        return peak
    if schedule == "constant_cooldown":
        falling = max(1, round(cooldown * total_steps))
        left = total_steps - step
        return peak if left > falling else peak * max(left, 0) / (falling + 1)
    if schedule != "warmup_cosine":
        raise ValueError(
            f"unknown schedule {schedule!r}: use constant, constant_cooldown or warmup_cosine"
        )
    warm_steps = max(1, round(warmup * total_steps))
    if step < warm_steps:
        return peak * (0.1 + 0.9 * step / warm_steps)
    progress = (step - warm_steps) / max(1, total_steps - warm_steps)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def random_flips(
    images: torch.Tensor,
    masks: torch.Tensor,
    generator: torch.Generator,
    device: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random horizontal and vertical flips applied to image and mask together on `device`."""
    batch = images.size(0)
    flip_h = torch.rand(batch, 1, 1, 1, generator=generator) < 0.5
    if flip_h.any():
        mask_h = flip_h.to(device)
        images = torch.where(mask_h, torch.flip(images, (-1,)), images)
        masks = torch.where(mask_h, torch.flip(masks, (-1,)), masks)
    flip_v = torch.rand(batch, 1, 1, 1, generator=generator) < 0.5
    if flip_v.any():
        mask_v = flip_v.to(device)
        images = torch.where(mask_v, torch.flip(images, (-2,)), images)
        masks = torch.where(mask_v, torch.flip(masks, (-2,)), masks)
    return images, masks


def resolve_data_path(run: Any, cfg: Any) -> Path:
    candidate = Path(str(cfg.data)).expanduser()
    if candidate.is_file():
        print(f"data: using {candidate} (not fingerprinted)")
        return candidate
    path = run.dataset(cfg.data, method=cfg.fingerprint)
    if path.is_dir():
        pts = sorted(path.glob("*.pt"))
        if len(pts) == 1:
            return pts[0]
        raise FileNotFoundError(
            f"dataset alias {cfg.data!r} points to directory {path}; "
            "point it at the prepared .pt file from prepare.py"
        )
    return path


def configure_amp(
    run: Any, backend: Any, enabled: bool
) -> tuple[Callable[[], AbstractContextManager[None]], Any]:
    if not enabled:
        return nullcontext, None
    supported = bool(backend.capabilities.get("amp"))
    device_type = (
        backend._backend.autocast_device_type(backend.device)
        if backend._backend is not None
        else None
    )
    if supported and device_type:
        dtype = torch.bfloat16 if device_type == "cpu" else torch.float16
        scaler = torch.amp.GradScaler("cuda") if device_type == "cuda" else None
        return (lambda: torch.autocast(device_type, dtype=dtype)), scaler
    run.event("amp_unavailable", backend=backend.name)
    print(f"amp requested but unavailable on {backend.name}; running in full precision")
    return nullcontext, None


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: Any,
    autocast_ctx: Callable[[], AbstractContextManager[None]],
) -> dict[str, float]:
    model.eval()
    loss_total = 0.0
    dice_total = 0.0
    count = 0
    kind_dice = [0.0 for _ in KINDS]
    kind_count = [0 for _ in KINDS]
    try:
        for images, masks in loader:
            images = images.to(device).float() / 255.0
            masks = masks.to(device).float()
            kinds = image_kinds(images).cpu()
            with autocast_ctx():
                logits = model(images)
                loss = segmentation_loss(logits, masks)
            batch = images.size(0)
            loss_total += float(loss.item()) * batch
            preds = (torch.sigmoid(logits.float()) > 0.5).float().flatten(1)
            targets = (masks.float() > 0.5).float().flatten(1)
            intersection = (preds * targets).sum(dim=1).cpu()
            denom = (preds.sum(dim=1) + targets.sum(dim=1)).cpu()
            dice = torch.where(
                denom == 0,
                torch.ones_like(denom),
                (2.0 * intersection) / denom.clamp(min=1.0),
            )
            dice_total += float(dice.sum().item())
            count += batch
            for index in range(len(KINDS)):
                chosen = kinds == index
                kind_dice[index] += float(dice[chosen].sum().item())
                kind_count[index] += int(chosen.sum().item())
    finally:
        model.train()
    if count == 0:
        raise ValueError("validation dataset is empty")
    metrics = {"val/loss": loss_total / count, "val/dice": dice_total / count}
    for index, kind in enumerate(KINDS):
        if kind_count[index] > 0:
            metrics[f"val/dice_{kind}"] = kind_dice[index] / kind_count[index]
    return metrics


def main() -> None:
    run = tt.init(project="nuclei-unet", config=DEFAULTS)
    cfg = run.config
    seed = int(cfg.seed)
    tt.seed_everything(seed)
    backend = select_device(run)
    device = backend.device
    print(f"backend: {backend.name} on {backend.device_name} ({backend.framework})")

    data_path = resolve_data_path(run, cfg)
    payload = torch.load(data_path, map_location="cpu", weights_only=True)
    train_images = payload["train_images"]
    train_masks = payload["train_masks"]
    val_images = payload["val_images"]
    val_masks = payload["val_masks"]
    if int(cfg.limit) > 0:
        limit = int(cfg.limit)
        train_images = train_images[:limit]
        train_masks = train_masks[:limit]
    if len(train_images) == 0 or len(val_images) == 0:
        raise ValueError("training and validation splits must both be non-empty")

    run.event(
        "data",
        source=str(payload.get("source", cfg.data)),
        train=len(train_images),
        val=len(val_images),
        size=int(payload.get("size", train_images.shape[-1])),
    )
    # How many images of each kind stand behind the per-kind Dice.
    train_kinds = image_kinds(train_images.float() / 255.0)
    val_kinds = image_kinds(val_images.float() / 255.0)
    run.event(
        "kinds",
        rule=f"mean intensity > {BRIGHT} is stained",
        **{f"train_{kind}": int((train_kinds == i).sum()) for i, kind in enumerate(KINDS)},
        **{f"val_{kind}": int((val_kinds == i).sum()) for i, kind in enumerate(KINDS)},
    )

    loader_generator = torch.Generator().manual_seed(seed)
    aug_generator = torch.Generator().manual_seed(seed)
    train_set = TensorDataset(train_images, train_masks)
    # A share of the data each epoch: the sampler draws it from the seed and the epoch, so
    # every candidate of a search sees the same images in the same order, and it writes the
    # share into the run's record.
    share_sampler = (
        ShareSampler(train_set, float(cfg.data_share), seed)
        if float(cfg.data_share) < 1.0
        else None
    )
    train_loader = DataLoader(
        train_set,
        batch_size=int(cfg.batch_size),
        shuffle=share_sampler is None,
        sampler=share_sampler,
        num_workers=int(cfg.num_workers),
        generator=loader_generator,
    )
    val_loader = DataLoader(
        TensorDataset(val_images, val_masks),
        batch_size=int(cfg.eval_batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
    )

    # Move the model to the device before creating the optimizer (DirectML replaces parameters).
    model = UNet(in_channels=3, out_channels=1, base=int(cfg.base), polarity=str(cfg.polarity))
    # A separate sequential loader leaves the training shuffle generator untouched.
    with torch.random.fork_rng(devices=[]):
        images, masks = next(iter(DataLoader(train_set, batch_size=min(4, int(cfg.batch_size)))))
    sample_batch = (images.float() / 255.0, masks.float())
    run.checkpoints.configure(best_metric="val/dice", mode="max")
    autocast_ctx, scaler = configure_amp(run, backend, bool(cfg.amp))
    report = check(
        run,
        model,
        sample_batch,
        batch_size=int(cfg.batch_size),
        eval_batch_size=val_loader.batch_size,
        optimizer="adam",
        loss_fn=lambda m, b: segmentation_loss(m(b[0]), b[1]),
        loader=train_loader,
        precision="amp" if autocast_ctx is not nullcontext else "fp32",
    )
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))
    # What the numbers mean, so `tt ls`, `tt show` and `tt compare` can name the best epoch.
    run.declare_task("segmentation")
    run.declare_metric("val/dice", "max", split="val", primary=True)
    run.declare_metric("val/loss", "min", split="val")
    recorder = None
    if int(cfg.record_activations) > 0:
        from training_tracker.analysis.activations import ActivationRecorder

        recorder = ActivationRecorder(
            run,
            model,
            ["enc1", "enc2", "enc3", "bottleneck", "dec3", "dec2", "dec1"],
            val_images[: int(cfg.record_activations)].float() / 255.0,
        )

    step, start_epoch = 0, 0
    if run.resumed and run.checkpoints.latest() is not None:
        state = load_checkpoint(run.checkpoints.latest(), scaler=scaler, restore_rng=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, start_epoch = int(state["step"]), int(state["epoch"])
        # The shuffle and the flips draw from generators of their own, which the
        # global RNG state in a checkpoint does not hold. Without theirs a
        # resumed run would replay the batches of its first epochs.
        if "loader_rng" in state:
            loader_generator.set_state(state["loader_rng"])
            aug_generator.set_state(state["aug_rng"])
        print(f"resumed from step {step} (epoch {start_epoch})")

    sync = getattr(backend, "synchronize", None)
    model.train()
    epochs = int(cfg.epochs)
    total_steps = epochs * len(train_loader)
    peak_lr, schedule, warmup = float(cfg.lr), str(cfg.schedule), float(cfg.warmup)
    cooldown = float(cfg.cooldown)
    learning_rate(0, total_steps, peak_lr, schedule, warmup)  # an unknown schedule fails here
    for epoch in range(start_epoch, epochs):
        if run.should_stop():
            print("stop requested; exiting before epoch starts")
            break
        if share_sampler is not None:
            share_sampler.set_epoch(epoch)
        seen = 0
        if callable(sync):
            sync()
        epoch_start = time.perf_counter()
        for images, masks in run.timed(train_loader):
            with run.phase("transfer"):
                images = images.to(device)
                masks = masks.to(device)
            with run.phase("compute"):
                images = images.float() / 255.0
                masks = masks.float()
                images, masks = random_flips(images, masks, aug_generator, device)
                lr = learning_rate(step, total_steps, peak_lr, schedule, warmup, cooldown)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with autocast_ctx():
                    logits = model(images)
                    loss = segmentation_loss(logits, masks)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            seen += images.size(0)
            if step % 10 == 0:
                run.log({"train/loss": loss.item(), "train/lr": lr}, step=step)
            step += 1
            if run.should_stop():
                break
        if run.should_stop():
            print("stop requested; exiting after the current step")
            break
        if callable(sync):
            sync()
        elapsed = max(time.perf_counter() - epoch_start, 1e-9)
        metrics = evaluate(model, val_loader, device, autocast_ctx)
        metrics["train/images_per_s"] = seen / elapsed
        metrics["epoch"] = epoch + 1
        run.log(metrics, step=max(0, step - 1))
        if recorder is not None:
            recorder.record(step)
        save_checkpoint(
            run,
            step,
            model,
            optimizer,
            metrics=metrics,
            scaler=scaler,
            epoch=epoch + 1,
            loader_rng=loader_generator.get_state(),
            aug_rng=aug_generator.get_state(),
        )
        print(
            f"epoch {epoch + 1}/{epochs}  val/loss {metrics['val/loss']:.4f}  "
            f"val/dice {metrics['val/dice']:.4f}  {metrics['train/images_per_s']:.1f} images/s"
        )
        # `tt stop --at epoch` is honoured here, after the epoch's checkpoint, so a
        # resume repeats nothing. (`run.should_stop()` above sees only a step stop.)
        # The epoch is given so that a run started with an epoch budget (`tt sweep --cuts`
        # trains its candidates in stages) stops when it reaches it.
        if run.should_stop(at="epoch", epoch=epoch + 1):
            print("stop requested; exiting at the end of the epoch")
            break
    if report is not None:
        compare(run, report)
    run.finish()


if __name__ == "__main__":  # required on Windows for DataLoader worker processes
    main()
