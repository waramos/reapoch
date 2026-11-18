"""Tracking for either Lightning package name."""

import traceback

try:
    from lightning.pytorch import Callback
except ImportError:
    try:
        from pytorch_lightning import Callback
    except ImportError as exc:
        raise ImportError("Install lightning or pytorch_lightning to use this callback") from exc

from . import _bounded, _number, _Tracker


def _name(key):
    if "/" not in key:
        for prefix in ("train_", "val_", "test_"):
            if key.startswith(prefix):
                return prefix[:-1] + "/" + key[len(prefix) :]
    return key


class TrackerCallback(_Tracker, Callback):
    """Track the global-zero process during fit."""

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            with self._guard():
                self._logged = {}
                self._before = None
                self._validation = set()
                settings = {
                    key: getattr(trainer, key, None)
                    for key in (
                        "max_epochs",
                        "max_steps",
                        "min_epochs",
                        "min_steps",
                        "precision",
                        "accumulate_grad_batches",
                        "gradient_clip_val",
                        "gradient_clip_algorithm",
                        "num_devices",
                        "num_nodes",
                        "limit_train_batches",
                        "limit_val_batches",
                        "check_val_every_n_epoch",
                        "val_check_interval",
                        "deterministic",
                    )
                }
                self._start(
                    pl_module,
                    {"hparams": _bounded(pl_module.hparams), "trainer": _bounded(settings)},
                )

    def _numbers(self, trainer):
        return {
            _name(key): number
            for key, value in trainer.callback_metrics.items()
            if (number := _number(value)) is not None
        }

    def _write(self, trainer, metrics):
        if metrics:
            self.run.log(metrics, step=trainer.global_step)
            self._logged.update(metrics)

    def _training(self, trainer):
        # `callback_metrics` keeps a validation value until the next validation, so
        # a training hook writes what changed since it was last written, whoever
        # produced it; the stale value is not written again. A name that training
        # and validation both log therefore goes on being written by training.
        self._write(
            trainer,
            {
                key: number
                for key, number in self._numbers(trainer).items()
                if self._logged.get(key) != number
            },
        )

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if trainer.is_global_zero and self.run is not None:
            with self._guard():
                self._begin()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.is_global_zero and self.run is not None:
            with self._guard():
                if self.run.should_stop():
                    trainer.should_stop = True
            with self._guard():
                self._end(trainer.global_step)
                self._training(trainer)

    def on_validation_start(self, trainer, pl_module):
        if trainer.is_global_zero and self.run is not None:
            with self._guard():
                self._before = self._numbers(trainer)

    def on_validation_end(self, trainer, pl_module):
        if trainer.is_global_zero and self.run is not None:
            with self._guard():
                now = self._numbers(trainer)
                before = self._logged if self._before is None else self._before
                self._before = None
                # What validation set or changed is validation's from now on, so a
                # value that stays the same (an accuracy of 1.0) is still written at
                # every validation.
                self._validation.update(k for k, v in now.items() if before.get(k) != v)
                # The check Lightning runs before training is not a result.
                if not getattr(trainer, "sanity_checking", False):
                    self._write(trainer, {k: now[k] for k in self._validation if k in now})

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.is_global_zero and self.run is not None:
            with self._guard():
                self._training(trainer)

    def on_exception(self, trainer, pl_module, exception):
        if trainer.is_global_zero and self.run is not None:
            if isinstance(exception, KeyboardInterrupt):
                # Ctrl+C is a stop, as it is for the SDK's own handler.
                with self._guard():
                    self._finish("stopped")
                return
            with self._guard():
                self.run.event(
                    "exception",
                    message=str(exception),
                    traceback="".join(traceback.format_exception(exception)),
                )
            with self._guard():
                self._finish("failed")

    def on_fit_end(self, trainer, pl_module):
        self.on_train_epoch_end(trainer, pl_module)
        if trainer.is_global_zero:
            with self._guard():
                self._finish()
