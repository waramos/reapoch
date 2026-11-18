"""A small supervised task with knobs that make it go wrong in known ways."""

import time

import torch
import torch.nn as nn

import training_tracker as tt
from training_tracker.torch import save_checkpoint, select_device


def make_data(n, dim, classes, noise, task, target_scale, generator):
    x = torch.randn(n, dim, generator=generator)
    teacher = torch.randn(dim, classes, generator=torch.Generator().manual_seed(1234))
    logits = x @ teacher
    if task == "classification":
        y = logits.argmax(dim=1)
        flip = torch.rand(n, generator=generator) < noise
        y[flip] = torch.randint(0, classes, (int(flip.sum()),), generator=generator)
        return x, y
    y = logits[:, :1] * target_scale + noise * torch.randn(n, 1, generator=generator)
    return x, y


def main():
    run = tt.init(
        project="agent-trial",
        config={
            "task": "classification",
            "lr": 0.05,
            "epochs": 12,
            "batch_size": 64,
            "train_size": 4096,
            "val_size": 1024,
            "hidden": 64,
            "dim": 32,
            "classes": 10,
            "label_noise": 0.1,
            "target_scale": 1.0,
            "data_delay_ms": 0,
            "break_at_epoch": 0,
            "optimizer": "sgd",
            "seed": 0,
        },
        timing_every=1,
    )
    cfg = run.config
    # What a user who has read the API page would write: say what the metrics mean.
    run.declare_task(cfg.task)
    run.declare_metric("train/loss", "min", split="train")
    run.declare_metric("val/loss", "min", split="val")
    if cfg.task == "classification":
        run.declare_metric("val/accuracy", "max", split="val", primary=True)
        run.declare_metric("train/accuracy", "max", split="train")
    else:
        run.declare_metric("val/mae", "min", split="val", primary=True)
    tt.seed_everything(cfg.seed)
    backend = select_device(run, backend="cpu")
    device = backend.device
    gen = torch.Generator().manual_seed(cfg.seed)
    xtr, ytr = make_data(
        cfg.train_size, cfg.dim, cfg.classes, cfg.label_noise, cfg.task, cfg.target_scale, gen
    )
    xva, yva = make_data(
        cfg.val_size, cfg.dim, cfg.classes, cfg.label_noise, cfg.task, cfg.target_scale, gen
    )
    out = cfg.classes if cfg.task == "classification" else 1
    model = nn.Sequential(
        nn.Linear(cfg.dim, cfg.hidden),
        nn.ReLU(),
        nn.Linear(cfg.hidden, cfg.hidden),
        nn.ReLU(),
        nn.Linear(cfg.hidden, out),
    ).to(device)
    if cfg.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss() if cfg.task == "classification" else nn.MSELoss()

    def batches():
        order = torch.randperm(cfg.train_size, generator=gen)
        for i in range(0, cfg.train_size, cfg.batch_size):
            if cfg.data_delay_ms:
                time.sleep(cfg.data_delay_ms / 1000)
            idx = order[i : i + cfg.batch_size]
            yield xtr[idx], ytr[idx]

    step = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for xb, yb in run.timed(batches()):
            with run.phase("transfer"):
                xb, yb = xb.to(device), yb.to(device)
            with run.phase("compute"):
                if cfg.break_at_epoch and epoch == cfg.break_at_epoch:
                    xb = xb[:, : cfg.dim - 4]
                loss = loss_fn(model(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
            run.log({"train/loss": loss.item()}, step=step)
            step += 1
        model.eval()
        with torch.no_grad():
            pred = model(xva.to(device))
            metrics = {"val/loss": loss_fn(pred, yva.to(device)).item()}
            if cfg.task == "classification":
                metrics["val/accuracy"] = (pred.argmax(1).cpu() == yva).float().mean().item()
                metrics["train/accuracy"] = (
                    (model(xtr[:1024].to(device)).argmax(1).cpu() == ytr[:1024])
                    .float()
                    .mean()
                    .item()
                )
            else:
                metrics["val/mae"] = (pred.cpu() - yva).abs().mean().item()
        run.log(metrics, step=step)
        print(f"epoch {epoch} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
        save_checkpoint(run, step, model, opt, metrics=metrics)
        if run.should_stop(at="epoch"):
            break
    run.finish()


if __name__ == "__main__":
    main()
