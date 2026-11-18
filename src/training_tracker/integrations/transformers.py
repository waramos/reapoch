"""Tracking for Transformers Trainer and trainers derived from it."""

from pathlib import Path

try:
    from transformers import TrainerCallback
except ImportError as exc:
    raise ImportError("Install transformers to use the Reapoch Transformers callback") from exc

from . import _bounded, _number, _Tracker


def _name(key):
    if "/" in key:
        return key
    renamed = {
        "loss": "train/loss",
        "learning_rate": "train/lr",
        "grad_norm": "train/grad_norm",
        "epoch": "train/epoch",
        # The Trainer's closing summary calls the mean loss of the whole training
        # `train_loss`; under `train/loss` it would land on the last step's own loss.
        "train_loss": "train/loss_mean",
        "num_input_tokens_seen": "train/input_tokens_seen",
        "total_flos": "train/total_flos",
    }
    if key in renamed:
        return renamed[key]
    for prefix in ("eval_", "test_", "train_"):
        if key.startswith(prefix):
            return prefix[:-1] + "/" + key[len(prefix) :]
    return key


class TrackerCallback(_Tracker, TrainerCallback):
    """Track the world-zero Trainer process without owning its training loop."""

    def __init__(self, project=None, name=None):
        super().__init__(project=project, name=name)
        self._declared = set()

    def _declare(self, args, metrics):
        """Say which way the losses and the chosen best-model metric improve.

        A loss falls by definition. Any other metric's direction is the user's
        own `greater_is_better`, which Transformers fills in when it was left
        unset and a metric was named; with no metric named nothing is guessed.
        Each metric is declared once, when its first value is written, and a
        declaration the script already made on the run wins.
        """
        candidates = {
            "train/loss": ("min", "train", False),
            "eval/loss": ("min", "val", False),
        }
        chosen = getattr(args, "metric_for_best_model", None)
        greater = getattr(args, "greater_is_better", None)
        if isinstance(chosen, str) and chosen and isinstance(greater, bool):
            # Transformers looks the metric up as `eval_<name>` unless it has the prefix.
            raw = chosen if chosen.startswith("eval_") else f"eval_{chosen}"
            candidates[_name(raw)] = ("max" if greater else "min", "val", True)

        pending = [
            (name, spec)
            for name, spec in candidates.items()
            if name in metrics and name not in self._declared
        ]
        if not pending:
            return
        existing = self.run.declarations
        declared_metrics = existing["metrics"]
        has_primary = existing["primary"] is not None
        for name, (direction, split, want_primary) in pending:
            self._declared.add(name)
            if name in declared_metrics:
                continue
            self.run.declare_metric(
                name,
                direction,
                split=split,
                primary=want_primary and not has_primary,
            )
            if want_primary and not has_primary:
                has_primary = True

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._close_unfinished()
            self._declared = set()
            with self._guard():
                model = kwargs["model"]
                arguments = (
                    args.to_sanitized_dict() if hasattr(args, "to_sanitized_dict") else vars(args)
                )
                self._start(
                    model,
                    {
                        "training_args": _bounded(arguments),
                        "model": _bounded(getattr(model, "config", {})),
                        "peft": _bounded(getattr(model, "peft_config", {})),
                    },
                )
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and self.run is not None:
            with self._guard():
                metrics = {
                    _name(k): n for k, v in (logs or {}).items() if (n := _number(v)) is not None
                }
                if metrics:
                    self.run.log(metrics, step=state.global_step)
                    self._declare(args, metrics)
        return control

    def on_step_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero and self.run is not None:
            with self._guard():
                self._begin()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero and self.run is not None:
            with self._guard():
                if self.run.should_stop():
                    control.should_training_stop = True
            with self._guard():
                self._end(state.global_step)
        return control

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero and self.run is not None:
            with self._guard():
                self.run.event(
                    "external_checkpoint",
                    step=state.global_step,
                    path=str(Path(args.output_dir) / f"checkpoint-{state.global_step}"),
                )
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            with self._guard():
                best = getattr(state, "best_model_checkpoint", None)
                if best and self.run is not None:
                    self.run.event(
                        "best_checkpoint",
                        path=str(best),
                        metric=_number(getattr(state, "best_metric", None)),
                    )
            with self._guard():
                self._finish()
        return control
