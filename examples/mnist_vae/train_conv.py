"""A convolutional VAE on MNIST: the same loop, data and metrics as `train.py`,
with convolutional encoder and decoder layers in place of the MLP.

    python train_conv.py epochs=30 beta=0.01
    tt run --backend rocm -- python train_conv.py epochs=30 beta=0.01
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from train import DEFAULTS as BASE_DEFAULTS
from train import load_data, reconstruction_grid, write_png

import training_tracker as tt
from training_tracker.torch import save_checkpoint, select_device

# recon: "mse" (summed squared error, as in train.py), "ssim" (1 - SSIM, scaled
# by the 784 pixels so it sits near the summed-MSE range), or "mix" (both,
# with ssim_weight on the SSIM term). Reported val/recon is always summed MSE.
DEFAULTS = {
    **BASE_DEFAULTS,
    "channels": 32,
    "hidden": 256,
    "latent_dim": 16,
    "beta": 0.01,
    "recon": "mse",
    "ssim_weight": 1.0,
    "schedule": "const",  # "const" or "cosine" (anneal lr to zero over the run)
}


class ConvVAE(nn.Module):
    def __init__(self, latent_dim: int, channels: int, hidden: int) -> None:
        super().__init__()
        c = channels
        self.encoder = nn.Sequential(
            nn.Conv2d(1, c, 4, 2, 1),  # 14x14
            nn.ReLU(),
            nn.Conv2d(c, 2 * c, 4, 2, 1),  # 7x7
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * c * 49, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, latent_dim)
        self.log_var = nn.Linear(hidden, latent_dim)
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2 * c * 49), nn.ReLU()
        )
        self.channels = c
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(2 * c, c, 4, 2, 1),  # 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(c, 1, 4, 2, 1),  # 28x28
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x.view(-1, 1, 28, 28)
        h = self.encoder(x)
        mu, log_var = self.mu(h), self.log_var(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var)
        d = self.fc(z).view(-1, 2 * self.channels, 7, 7)
        logits = self.decoder(d).view(-1, 784)
        return logits, mu, log_var


def gaussian_window(size: int, sigma: float, device) -> torch.Tensor:  # noqa: ANN001
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def ssim_per_image(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean SSIM per image for (B, 1, H, W) images in [0, 1], 11x11 Gaussian window."""
    c1, c2 = 0.01**2, 0.03**2
    w = gaussian_window(11, 1.5, x.device)
    mu_x, mu_y = F.conv2d(x, w), F.conv2d(y, w)
    var_x = F.conv2d(x * x, w) - mu_x**2
    var_y = F.conv2d(y * y, w) - mu_y**2
    cov = F.conv2d(x * y, w) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    )
    return s.flatten(1).mean(dim=1)


def conv_loss(logits, x, mu, log_var, beta, cfg):  # noqa: ANN001, ANN201
    """Reconstruction term (MSE, SSIM or both) plus the KL term."""
    target = x.flatten(1)
    pred = torch.sigmoid(logits)

    # Each term only when it is used: with "mse", building SSIM anyway took 8.5 to 18 % of a
    # training step on the CPU.
    def mse() -> torch.Tensor:
        return F.mse_loss(pred, target, reduction="sum") / x.size(0)

    def ssim() -> torch.Tensor:
        images = pred.view(-1, 1, 28, 28), target.view(-1, 1, 28, 28)
        return (1 - ssim_per_image(*images)).sum() / x.size(0) * 784

    if cfg.recon == "mse":
        recon = mse()
    elif cfg.recon == "ssim":
        recon = ssim()
    elif cfg.recon == "mix":
        recon = mse() + cfg.ssim_weight * ssim()
    else:
        raise ValueError(f"unknown recon {cfg.recon!r}")
    kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)
    return recon + beta * kl, recon, kl


@torch.no_grad()
def evaluate_conv(model, loader, device, cfg) -> dict[str, float]:  # noqa: ANN001
    model.eval()
    loss_total, mse_total, ssim_total, count = 0.0, 0.0, 0.0, 0
    for (x,) in loader:
        x = x.to(device)
        logits, mu, log_var = model(x)
        loss, _, _ = conv_loss(logits, x, mu, log_var, cfg.beta, cfg)
        pred = torch.sigmoid(logits)
        target = x.flatten(1)
        loss_total += loss.item() * x.size(0)
        mse_total += F.mse_loss(pred, target, reduction="sum").item()
        ssim_total += (
            ssim_per_image(pred.view(-1, 1, 28, 28), target.view(-1, 1, 28, 28)).sum().item()
        )
        count += x.size(0)
    model.train()
    return {
        "val/loss": loss_total / count,
        "val/recon": mse_total / count,
        "val/ssim": ssim_total / count,
    }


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
    # The last 5,000 training images (a twelfth of a smaller set) are held out for
    # selection. Test images are reported after each epoch but choose nothing.
    held_out = min(5000, max(1, len(train) // 12))
    val, train = train[-held_out:], train[:-held_out]
    run.event("data", source=source, train=len(train), val=len(val), test=len(test))
    loader = DataLoader(
        TensorDataset(train), batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
    )
    val_loader = DataLoader(TensorDataset(val), batch_size=int(cfg.eval_batch_size))
    test_loader = DataLoader(TensorDataset(test), batch_size=int(cfg.eval_batch_size))

    model = ConvVAE(cfg.latent_dim, cfg.channels, cfg.hidden)
    run.checkpoints.configure(keep_last=cfg.keep_checkpoints, best_metric="val/loss", mode="min")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = None
    if cfg.schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    run.declare_task("generative modelling")
    run.declare_metric("val/loss", "min", split="val", primary=True, reduction="mean per image")

    step = 0
    for epoch in range(cfg.epochs):
        seen = 0
        epoch_start = time.perf_counter()
        for (x,) in run.timed(loader):
            with run.phase("transfer"):
                x = x.to(device)
            with run.phase("compute"):
                logits, mu, log_var = model(x)
                loss, recon, kl = conv_loss(logits, x, mu, log_var, cfg.beta, cfg)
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
        metrics = evaluate_conv(model, val_loader, device, cfg)
        test_metrics = evaluate_conv(model, test_loader, device, cfg)
        metrics["test/recon"] = test_metrics["val/recon"]
        metrics["test/ssim"] = test_metrics["val/ssim"]
        metrics["perf/samples_per_s"] = seen / elapsed
        run.log(metrics, step=step)
        if scheduler is not None:
            scheduler.step()
        save_checkpoint(run, step, model, optimizer, metrics=metrics, epoch=epoch + 1)
        image = run.dir / "artifacts" / f"reconstructions-epoch-{epoch + 1:02d}.png"
        write_png(image, reconstruction_grid(model, test, device))
        run.log_artifact(image, step=step)
        print(
            f"epoch {epoch + 1}/{cfg.epochs}  val/loss {metrics['val/loss']:.3f}  "
            f"val/recon {metrics['val/recon']:.3f}  {metrics['perf/samples_per_s']:.0f} samples/s"
        )
    run.finish()


if __name__ == "__main__":  # required on Windows for DataLoader worker processes
    main()
