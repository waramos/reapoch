"""The same VAE as `train.py`, with the loop handed to `Trainer`.

    tt run --backend rocm -- python train_with_trainer.py epochs=2

`train.py` writes its loop by hand; this file shows how much of it is
boilerplate. Moving batches to the device, step timing, logging, evaluation,
checkpoints, resume and stop requests all come from the Trainer.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset
from train import DEFAULTS, VAE, load_data, vae_loss

import training_tracker as tt
from training_tracker.analysis.dynamics import GradientMonitor
from training_tracker.torch import select_device
from training_tracker.trainer import Trainer


def main() -> None:
    run = tt.init(project="mnist-vae", config={**DEFAULTS, "amp": False, "grad_accum": 1})
    cfg = run.config
    tt.seed_everything(cfg.seed)
    backend = select_device(run)
    print(f"backend: {backend.name} on {backend.device_name} ({backend.framework})")

    train, test, _ = load_data(run, cfg)
    if cfg.limit:
        train = train[: cfg.limit]
    loader = DataLoader(TensorDataset(train), batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(test), batch_size=512)

    model = VAE(cfg.latent_dim, cfg.hidden)

    # A factory, not an optimizer: the Trainer moves the model to the device
    # first. On DirectML that move replaces the parameters, and an optimizer
    # built before it would train nothing without raising any error.
    def optimizer(parameters):  # noqa: ANN001, ANN202
        return torch.optim.Adam(parameters, lr=cfg.lr)

    def step(model, batch, ctx):  # noqa: ANN001, ANN202
        (x,) = batch
        logits, mu, log_var = model(x)
        loss, recon, kl = vae_loss(logits, x, mu, log_var, cfg.beta)
        return {"loss": loss, "recon": recon, "kl": kl}

    trainer = Trainer(
        run,
        model,
        optimizer,
        step,
        backend=backend,
        amp=cfg.amp,  # used only where the backend was measured to support it
        grad_accum=cfg.grad_accum,
        monitor="val/loss",
        # Logs gradient and weight norms per layer, and flags non-finite gradients.
        callbacks=[GradientMonitor(run, model, every=50)],
    )
    result = trainer.fit(loader, test_loader, epochs=cfg.epochs)
    print(f"{result['steps']} steps, best val/loss {result['best']}")
    run.finish()


if __name__ == "__main__":  # required on Windows for DataLoader worker processes
    main()
