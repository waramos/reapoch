"""An optional training loop. See ARCHITECTURE.md §16.

Hand-written loops remain fully supported; nothing in the tracker requires
this class. It removes the boilerplate that every loop repeats: moving batches
to the device, step timing, logging cadence, evaluation, checkpoints, resume,
early stopping, gradient accumulation and mixed precision.

    def training_step(model, batch, ctx):
        (x,) = batch
        return loss_fn(model(x), x)          # a loss tensor, or {"loss": ..., "acc": ...}

    trainer = Trainer(run, model, optimizer, training_step)
    trainer.fit(train_loader, val_loader, epochs=3)
    run.finish()

It is a loop that emits the same events as the helpers a hand-written loop
uses (`on_epoch_start`, `on_step_end`, `on_eval_end`, `on_epoch_end`, `on_checkpoint`), so
callbacks work the same way with either.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import torch

from .._util import read_json, warn
from ..analysis import batch_size as _batch_size
from ..analysis import to_device as _to_device
from ..backends.xpu import xpu_has_fp64
from ..paths import cache_dir
from ..sdk.callbacks import Callback
from ..store.control import StopKind
from ..torch import (
    BackendInfo,
    load_checkpoint,
    register_backend,
    save_checkpoint,
    select_device,
)

__all__ = ["Trainer"]

StepFn = Callable[[torch.nn.Module, Any, dict[str, Any]], Any]


def _split(output: Any) -> tuple[torch.Tensor, dict[str, Any]]:
    """A step returns a loss tensor, or a dict with a `loss` key and extra metrics."""
    if isinstance(output, dict):
        if "loss" not in output:
            raise KeyError("a step that returns a dict must include a 'loss' key")
        return output["loss"], {k: v for k, v in output.items() if k != "loss"}
    return output, {}


def _name(prefix: str, key: str) -> str:
    return key if "/" in key else f"{prefix}/{key}"


def _working_scaler(device_type: str, device: Any) -> tuple[Any, str | None]:
    """A gradient scaler for this device, or None and the reason it cannot be used.

    A scaler that constructs is not yet one that works: on some builds its unscaling asks
    the device for float64. One scaled step of a single weight shows it.
    """
    try:
        scaler = torch.amp.GradScaler(device_type)
        if not scaler.is_enabled():
            return None, "GradScaler is disabled by this torch build"
        # A Trainer made where gradients are switched off still trains with them on.
        with torch.inference_mode(False), torch.enable_grad():
            weight = torch.nn.Parameter(torch.ones(1, device=device))
            optimizer = torch.optim.SGD([weight], lr=0.0)
            scaler.scale((weight * 1.0).sum()).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
        return torch.amp.GradScaler(device_type), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {str(exc)[:200]}"


class Trainer:
    """Owns the epoch loop for one run.

    `training_step(model, batch, ctx)` computes the loss for a batch that is
    already on the device. `eval_step` has the same signature and defaults to
    `training_step`, run without gradients.

    `optimizer` is an optimizer created after the model was moved to the
    device, or a function that takes the parameters and returns one. The
    Trainer moves the model itself, so the function form is the safe one.

    A short final accumulation is averaged over its actual batch count. A stop
    request discards pending gradients and does not save the incomplete epoch.
    Resume continues from the last saved epoch boundary, restoring model,
    optimizer, scheduler, scaler, early-stopping count and global RNG state.
    Python, torch CPU, initialized supported accelerator generators and NumPy
    (if already imported) are captured. Data order repeats only when the loader
    uses those generators and is recreated with the same data and settings;
    custom generators, sampler cursors, worker RNGs, persistent workers and
    callback state are not saved. Work after that boundary is repeated, and
    backend changes or nondeterministic operations can change results.
    """

    def __init__(
        self,
        run: Any,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | Callable[[Any], torch.optim.Optimizer],
        training_step: StepFn,
        *,
        eval_step: StepFn | None = None,
        backend: BackendInfo | None = None,
        scheduler: Any = None,
        grad_accum: int = 1,
        amp: bool = False,
        max_grad_norm: float | None = None,
        log_every: int = 20,
        eval_every: int = 1,
        checkpoint_every: int = 1,
        monitor: str = "val/loss",
        mode: str = "min",
        patience: int | None = None,
        callbacks: Iterable[Callback] = (),
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.run = run
        self.backend = backend or select_device(run)
        if (
            backend is not None
            and hasattr(run, "register_backend")
            and getattr(run, "_backend_descriptor", None) != backend.to_dict()
        ):
            # Selected before the run existed, or after another was: this is the one that
            # executes, so it is the one recorded, timed and asked for its memory.
            register_backend(run, backend)
        self.device = self.backend.device
        self.model = model.to(self.device)
        if not isinstance(optimizer, torch.optim.Optimizer):
            optimizer = optimizer(self.model.parameters())  # a factory: built after the move
        self.optimizer = optimizer
        self._check_optimizer()
        self.scheduler = scheduler
        self.training_step = training_step
        self.eval_step = eval_step or training_step
        self.grad_accum = max(1, int(grad_accum))
        self.max_grad_norm = max_grad_norm
        self.log_every = max(1, int(log_every))
        self.eval_every = max(1, int(eval_every))
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.monitor, self.mode, self.patience = monitor, mode, patience
        for callback in callbacks:
            run.add_callback(callback)
        run.checkpoints.configure(best_metric=monitor, mode=mode)
        # The Trainer names its own evaluation metrics `val/...`, so for those the
        # split is known and not guessed. Tests use fake runs that lack the call.
        declare = getattr(run, "declare_metric", None)
        if callable(declare):
            declare(
                monitor, mode, split="val" if monitor.startswith("val/") else None, primary=True
            )

        # Mixed precision is used only where it was measured to work on this
        # backend. Asking for it elsewhere is recorded, not silently ignored.
        self.autocast_type: str | None = None
        self.scaler: Any = None
        if amp:
            supported = bool(self.backend.capabilities.get("amp"))
            device_type = self.backend._backend.autocast_device_type(self.device)
            if supported and device_type:
                self.autocast_type = device_type
                if device_type == "cuda":
                    self.scaler = torch.amp.GradScaler("cuda")
                elif device_type == "xpu":
                    fp64 = xpu_has_fp64(self.device, getattr(self.backend, "details", None))
                    if fp64 is True:
                        self.scaler = torch.amp.GradScaler("xpu")
                    else:
                        reason = (
                            "XPU device does not support float64"
                            if fp64 is False
                            else "XPU float64 support is unknown"
                        )
                        # The scaler needs float64 here. Without one, float16 would
                        # be stepped unscaled, so this device trains in full
                        # precision like any other that has no working scaler.
                        self.autocast_type = None
                        run.event(
                            "amp_unavailable",
                            backend=self.backend.name,
                            grad_scaler=False,
                            grad_scaler_reason=reason,
                        )
                        warn(
                            f"mixed precision is off on {self.backend.name}: float16 needs a "
                            f"gradient scaler and none works here ({reason}); training in "
                            "full precision"
                        )
                elif device_type != "cpu":
                    # Any other device autocasts to float16 (the CPU uses bfloat16, which
                    # has float32's range). Without a scaler a small gradient rounds to
                    # zero in float16 and the step is taken with it, so float16 is used
                    # only where a scaled step was seen to work.
                    self.scaler, reason = _working_scaler(device_type, self.device)
                    if self.scaler is None:
                        self.autocast_type = None
                        run.event(
                            "amp_unavailable",
                            backend=self.backend.name,
                            grad_scaler=False,
                            grad_scaler_reason=reason,
                        )
                        warn(
                            f"mixed precision is off on {self.backend.name}: float16 needs a "
                            f"gradient scaler and none works here ({reason}); training in "
                            "full precision"
                        )
                # Working is not the same as helping. If `tt doctor --smoke`
                # measured mixed precision as slower here, say so on the run.
                measured = read_json(cache_dir() / f"smoke-{self.backend.name}.json") or {}
                speedup = (measured.get("amp") or {}).get("speedup")
                if self.autocast_type is not None and speedup is not None and speedup < 0.95:
                    run.event("amp_slower", backend=self.backend.name, speedup=speedup)
                    warn(
                        f"mixed precision measured {speedup:.2f}x the speed of full precision "
                        f"on {self.backend.name}; training with amp=True will be slower"
                    )
            else:
                run.event("amp_unavailable", backend=self.backend.name)

        self.step = 0
        self.epoch = 0
        self.best: float | None = None
        self._stale_epochs = 0
        if self.grad_accum > 1:
            run.event("grad_accumulation", every=self.grad_accum)
        self._resume()

    # --- pieces --------------------------------------------------------------

    def _check_optimizer(self) -> None:
        """Refuse an optimizer that no longer points at the model's parameters.

        Moving a module to some devices replaces its parameter objects instead
        of updating them in place. DirectML does this; CUDA and ROCm do not. An
        optimizer built before the move then holds the old CPU parameters, and
        training runs to completion without changing the model at all.
        """
        optimized = {id(p) for group in self.optimizer.param_groups for p in group["params"]}
        current = {id(p) for p in self.model.parameters()}
        if optimized and not optimized & current:
            raise ValueError(
                "the optimizer does not reference this model's parameters. Moving a model to "
                f"the {self.backend.name!r} device replaced them, so the optimizer would update "
                "nothing. Move the model first (model.to(backend.device)) and then create the "
                "optimizer, or pass a factory: Trainer(run, model, lambda p: Adam(p, lr=1e-3), ...)"
            )

    def _resume(self) -> None:
        latest = self.run.checkpoints.latest() if getattr(self.run, "resumed", False) else None
        if latest is None:
            return
        state = load_checkpoint(latest, scaler=self.scaler, restore_rng=True)
        self.model.load_state_dict(state["model"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and "scheduler" in state:
            self.scheduler.load_state_dict(state["scheduler"])
        self.step = int(state.get("step", 0))
        self.epoch = int(state.get("epoch", 0))
        self.best = state.get("best")
        self._stale_epochs = int(state.get("stale_epochs", 0))

    def _autocast(self):  # noqa: ANN202
        if self.autocast_type is None:
            return torch.autocast("cpu", enabled=False)
        dtype = torch.bfloat16 if self.autocast_type == "cpu" else torch.float16
        return torch.autocast(self.autocast_type, dtype=dtype)

    def _context(self) -> dict[str, Any]:
        return {"run": self.run, "trainer": self, "step": self.step, "epoch": self.epoch}

    def _improved(self, value: float) -> bool:
        if not math.isfinite(value):
            return False
        if self.best is None:
            return True
        return value < self.best if self.mode == "min" else value > self.best

    @torch.no_grad()
    def evaluate(self, loader: Iterable[Any]) -> dict[str, float]:
        """Mean of each metric over a loader, weighted by batch size."""
        self.model.eval()
        totals: dict[str, float] = {}
        count = 0
        for batch in loader:
            batch = _to_device(batch, self.device)
            with self._autocast():
                loss, extra = _split(self.eval_step(self.model, batch, self._context()))
            size = _batch_size(batch) or 1
            for key, value in {"loss": loss, **extra}.items():
                number = float(value.item() if hasattr(value, "item") else value)
                totals[key] = totals.get(key, 0.0) + number * size
            count += size
        self.model.train()
        return {_name("val", key): total / max(1, count) for key, total in totals.items()}

    def _optimizer_step(self, batches: int | None = None) -> None:
        if batches is not None and batches != self.grad_accum:
            # Correct even scaled gradients before unscale checks for overflow.
            factor = self.grad_accum / batches
            for group in self.optimizer.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        parameter.grad.mul_(factor)
        # The gradient scaler may be unscaled only once per step, and both
        # callbacks and gradient clipping need the true gradients.
        observed = len(self.run.callbacks) > 0
        if self.scaler is not None and (observed or self.max_grad_norm is not None):
            self.scaler.unscale_(self.optimizer)
        if observed:
            self.run.callbacks.emit("on_before_optimizer_step", self._context())
        if self.scaler is not None:
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    # --- the loop ------------------------------------------------------------

    def fit(
        self,
        train_loader: Iterable[Any],
        val_loader: Iterable[Any] | None = None,
        epochs: int = 1,
    ) -> dict[str, Any]:
        """Train for up to `epochs` epochs. Does not finish the run."""
        run = self.run
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        stopped_early = False
        stop_kind: StopKind | None = None
        last_metrics: dict[str, float] = {}

        while self.epoch < epochs:
            if self.patience is not None and self._stale_epochs >= self.patience:
                stopped_early = True
                run.event("early_stop", epoch=self.epoch, monitor=self.monitor, best=self.best)
                break
            # A sampler that draws by epoch (a distributed one, or a `ShareSampler`) is told
            # which epoch this is, so a resumed run goes on with the sequence it left.
            set_epoch = getattr(getattr(train_loader, "sampler", None), "set_epoch", None)
            if callable(set_epoch):
                set_epoch(self.epoch)
            run.callbacks.emit("on_epoch_start", self._context())
            pending = 0
            for batch in run.timed(train_loader):
                with run.phase("transfer"):
                    batch = _to_device(batch, self.device)
                with run.phase("compute"):
                    with self._autocast():
                        loss, extra = _split(self.training_step(self.model, batch, self._context()))
                    scaled = loss / self.grad_accum
                    if self.scaler is not None:
                        self.scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                    pending += 1
                    if pending == self.grad_accum:
                        self._optimizer_step()
                        pending = 0
                if self.step % self.log_every == 0:
                    metrics = {"train/loss": loss.item(), "epoch": self.epoch}
                    metrics.update({_name("train", k): v for k, v in extra.items()})
                    metrics["lr"] = self.optimizer.param_groups[0]["lr"]
                    run.log(metrics, step=self.step)
                self.step += 1
                run.callbacks.emit("on_step_end", self._context())
                if run.should_stop():
                    break
            if run.should_stop():
                self.optimizer.zero_grad(set_to_none=True)
                stop_kind = "step"
                checkpoints = getattr(run, "checkpoints", None)
                last_ckpt_step = (
                    checkpoints.latest_step() if hasattr(checkpoints, "latest_step") else None
                )
                repeated = max(0, self.step - (last_ckpt_step or 0))
                run.event(
                    "stop_discarded",
                    steps=repeated,
                    step=self.step,
                    checkpoint_step=last_ckpt_step,
                )
                print(
                    f"[tt] stop requested at step {self.step}; {repeated} step(s) since the "
                    "last checkpoint will be repeated on resume",
                    flush=True,
                )
                break
            if pending:
                self._optimizer_step(pending)
            if self.scheduler is not None:
                self.scheduler.step()
            self.epoch += 1
            epoch_stop = bool(run.should_stop(at="epoch", epoch=self.epoch))

            metrics = {}
            if val_loader is not None and self.epoch % self.eval_every == 0:
                metrics = self.evaluate(val_loader)
                run.log(metrics, step=self.step)
                last_metrics = metrics
                run.callbacks.emit("on_eval_end", {**self._context(), "metrics": metrics})
                if self.monitor in metrics:
                    if self._improved(metrics[self.monitor]):
                        self.best = metrics[self.monitor]
                        self._stale_epochs = 0
                    else:
                        self._stale_epochs += 1
            run.callbacks.emit("on_epoch_end", {**self._context(), "metrics": metrics})
            epoch_stop = epoch_stop or bool(run.should_stop(at="epoch", epoch=self.epoch))
            # The epoch that ends training is always saved, also when patience ends it:
            # otherwise the last checkpoint is an older one, or none at all.
            out_of_patience = self.patience is not None and self._stale_epochs >= self.patience
            last = self.epoch == epochs or epoch_stop or out_of_patience
            if self.epoch % self.checkpoint_every == 0 or last:
                save_checkpoint(
                    run,
                    self.step,
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    metrics=metrics,
                    scaler=self.scaler,
                    epoch=self.epoch,
                    best=self.best,
                    stale_epochs=self._stale_epochs,
                )
            if epoch_stop:
                stop_kind = getattr(run, "stop_requested", None) or "epoch"
            if self.patience is not None and self._stale_epochs >= self.patience:
                stopped_early = True
                run.event("early_stop", epoch=self.epoch, monitor=self.monitor, best=self.best)
                break
            if epoch_stop:
                break

        return {
            "steps": self.step,
            "epochs": self.epoch,
            "best": self.best,
            "stopped_early": stopped_early,
            "stop_requested": stop_kind is not None,
            "stop_kind": stop_kind,
            "metrics": last_metrics,
        }
