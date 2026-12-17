"""A small VAE on MNIST, instrumented with Reapoch.

Run it directly:

    python train.py epochs=2

or through the launcher, which picks the environment for a backend:

    tt run --backend rocm -- python train.py epochs=2
    tt run --backend rocm,directml,cpu -- python train.py      # same config on each

Data: the `mnist` dataset alias from the machine config, pointing at a folder
in torchvision's layout (`MNIST/raw/train-images-idx3-ubyte`). Without the
alias the script falls back to synthetic images so that it runs anywhere.
"""

from __future__ import annotations

import struct
import time
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import training_tracker as tt
from training_tracker.torch import load_checkpoint, save_checkpoint, select_device
from training_tracker.torch.preflight import check, compare

DEFAULTS = {
    "lr": 1e-3,
    "batch_size": 128,
    "eval_batch_size": 512,
    "epochs": 3,
    "latent_dim": 8,
    "hidden": 400,
    "beta": 1.0,
    "seed": 0,
    "data": "mnist",  # dataset alias, or "synthetic"
    "limit": 0,  # use only this many training images; 0 means all
    "num_workers": 0,
    "keep_checkpoints": 2,  # raise this to keep a trajectory for `tt analyze --what trajectory`
    "init_from": "",  # "model:NAME[:vN]" from the registry, or a checkpoint path
}


class VAE(nn.Module):
    def __init__(self, latent_dim: int, hidden: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, latent_dim)
        self.log_var = nn.Linear(hidden, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Linear(hidden, 784)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu, log_var = self.mu(h), self.log_var(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var)
        return self.decoder(z), mu, log_var


def vae_loss(logits, x, mu, log_var, beta):  # noqa: ANN001, ANN201
    target = x.flatten(1)
    # Mean squared error on sigmoid outputs, because binary cross-entropy with
    # logits is one of the operators DirectML runs on the CPU instead.
    recon = F.mse_loss(torch.sigmoid(logits), target, reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)
    return recon + beta * kl, recon, kl


def read_idx_images(path: Path) -> torch.Tensor:
    """Read an MNIST IDX image file into a float tensor in [0, 1]."""
    data = path.read_bytes()
    magic, count, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 2051:
        raise ValueError(f"{path} is not an IDX image file")
    images = torch.frombuffer(bytearray(data[16:]), dtype=torch.uint8)
    return images.view(count, 1, rows, cols).float() / 255.0


def read_idx_labels(path: Path) -> torch.Tensor:
    """Read an MNIST IDX label file into a long tensor."""
    data = path.read_bytes()
    magic, _count = struct.unpack(">II", data[:8])
    if magic != 2049:
        raise ValueError(f"{path} is not an IDX label file")
    return torch.frombuffer(bytearray(data[8:]), dtype=torch.uint8).long()


def load_data(run, cfg) -> tuple[torch.Tensor, torch.Tensor, str]:  # noqa: ANN001
    if cfg.data != "synthetic":
        try:
            root = run.dataset(cfg.data) / "MNIST" / "raw"
            train = read_idx_images(root / "train-images-idx3-ubyte")
            test = read_idx_images(root / "t10k-images-idx3-ubyte")
            return train, test, cfg.data
        except (KeyError, OSError, ValueError) as exc:
            print(f"dataset {cfg.data!r} unavailable ({exc}); using synthetic images")
    generator = torch.Generator().manual_seed(0)
    blobs = torch.rand(7000, 1, 7, 7, generator=generator)
    images = F.interpolate(blobs, size=28, mode="bilinear", align_corners=False)
    return images[:6000], images[6000:], "synthetic"


def write_png(path: Path, pixels: torch.Tensor) -> None:
    """Write a greyscale image (H x W, values in [0, 1]) as a PNG, with no image library."""
    data = (pixels.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    height, width = data.shape
    raw = b"".join(b"\x00" + bytes(row) for row in data.tolist())

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


@torch.no_grad()
def reconstruction_grid(model, images, device, scale: int = 3) -> torch.Tensor:  # noqa: ANN001
    """Originals on the top row, their reconstructions underneath."""
    model.eval()
    originals = images[:8].to(device)
    logits, _, _ = model(originals)
    rebuilt = torch.sigmoid(logits).view(-1, 28, 28)
    model.train()
    top = torch.cat(list(originals.view(-1, 28, 28).cpu()), dim=1)
    bottom = torch.cat(list(rebuilt.cpu()), dim=1)
    grid = torch.cat([top, bottom], dim=0)
    return grid.repeat_interleave(scale, dim=0).repeat_interleave(scale, dim=1)


@torch.no_grad()
def evaluate(model, loader, device, beta) -> dict[str, float]:  # noqa: ANN001
    model.eval()
    total, recon_total, count = 0.0, 0.0, 0
    for (x,) in loader:
        x = x.to(device)
        logits, mu, log_var = model(x)
        loss, recon, _ = vae_loss(logits, x, mu, log_var, beta)
        total += loss.item() * x.size(0)
        recon_total += recon.item() * x.size(0)
        count += x.size(0)
    model.train()
    return {"val/loss": total / count, "val/recon": recon_total / count}


def main() -> None:
    run = tt.init(project="mnist-vae", config=DEFAULTS)
    cfg = run.config
    tt.seed_everything(cfg.seed)
    backend = select_device(run)
    device = backend.device
    print(f"backend: {backend.name} on {backend.device_name} ({backend.framework})")

    train, test, source = load_data(run, cfg)
    if cfg.limit:
        train = train[: cfg.limit]
    run.event("data", source=source, train=len(train), test=len(test))
    loader = DataLoader(
        TensorDataset(train), batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
    )
    test_loader = DataLoader(TensorDataset(test), batch_size=int(cfg.eval_batch_size))

    model = VAE(cfg.latent_dim, cfg.hidden)
    with torch.random.fork_rng(devices=[]):
        sample_batch = next(iter(DataLoader(loader.dataset, batch_size=min(2, cfg.batch_size))))

    def sample_loss(model, x):
        logits, mu, log_var = model(x)
        return vae_loss(logits, x, mu, log_var, cfg.beta)[0]

    run.checkpoints.configure(keep_last=cfg.keep_checkpoints, best_metric="val/loss", mode="min")
    report = check(
        run,
        model,
        sample_batch,
        batch_size=cfg.batch_size,
        eval_batch_size=test_loader.batch_size,
        optimizer="adam",
        loss_fn=lambda m, b: sample_loss(m, b[0]),
        loader=loader,
        precision="fp32",
    )
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    # What the numbers mean, so `tt ls`, `tt show` and `tt compare` can name the best epoch.
    run.declare_task("generative modelling")
    run.declare_metric("val/loss", "min", split="val", primary=True, reduction="mean per image")

    if cfg.init_from and not run.resumed:
        # Declaring the starting point is what lets `tt trace` follow a model
        # back through every run it was built from.
        if cfg.init_from.startswith("model:"):
            name, _, version = cfg.init_from[6:].partition(":")
            source = run.use_model(name, int(version.lstrip("v")) if version else None)
        else:
            source = run.use_checkpoint(cfg.init_from)
        model.load_state_dict(load_checkpoint(source)["model"])
        print(f"initialised from {cfg.init_from}")

    step, start_epoch = 0, 0
    if run.resumed and run.checkpoints.latest() is not None:
        state = load_checkpoint(run.checkpoints.latest())
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, start_epoch = state["step"], state["epoch"]
        print(f"resumed from step {step} (epoch {start_epoch})")

    for epoch in range(start_epoch, cfg.epochs):
        seen = 0
        epoch_start = time.perf_counter()
        for (x,) in run.timed(loader):
            with run.phase("transfer"):
                x = x.to(device)
            with run.phase("compute"):
                logits, mu, log_var = model(x)
                loss, recon, kl = vae_loss(logits, x, mu, log_var, cfg.beta)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            seen += x.size(0)
            if step % 20 == 0:
                run.log(
                    {
                        "train/loss": loss.item(),
                        "train/recon": recon.item(),
                        "train/kl": kl.item(),
                        "epoch": epoch,
                    },
                    step=step,
                )
            step += 1
            if run.should_stop():
                break
        if run.should_stop():
            print("stop requested; exiting after the current step")
            break
        backend.synchronize()
        elapsed = time.perf_counter() - epoch_start
        metrics = evaluate(model, test_loader, device, cfg.beta)
        metrics["perf/samples_per_s"] = seen / elapsed
        run.log(metrics, step=step)
        save_checkpoint(run, step, model, optimizer, metrics=metrics, epoch=epoch + 1)
        image = run.dir / "artifacts" / f"reconstructions-epoch-{epoch + 1:02d}.png"
        write_png(image, reconstruction_grid(model, test, device))
        run.log_artifact(image, step=step)
        print(
            f"epoch {epoch + 1}/{cfg.epochs}  val/loss {metrics['val/loss']:.3f}  "
            f"{metrics['perf/samples_per_s']:.0f} samples/s"
        )
    if report is not None:
        compare(run, report)
    run.finish()


if __name__ == "__main__":  # required on Windows for DataLoader worker processes
    main()
