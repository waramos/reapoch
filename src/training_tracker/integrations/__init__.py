"""Optional callbacks for training libraries, imported only on request."""

import sys
import time
import warnings
from collections.abc import Mapping
from contextlib import contextmanager
from itertools import islice
from numbers import Real

import training_tracker as tt
from training_tracker import backends
from training_tracker.sdk.config import redact


def _bounded(value, depth=0, budget=None):
    budget = [2048] if budget is None else budget
    budget[0] -= 1
    if budget[0] < 0 or depth > 6:
        return "<truncated>"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:2048]
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if isinstance(value, Mapping):
        return {
            str(k)[:256]: _bounded(v, depth + 1, budget)
            for k, v in islice(value.items(), min(128, max(0, budget[0])))
        }
    if isinstance(value, (list, tuple)):
        return [_bounded(v, depth + 1, budget) for v in value[: min(128, max(0, budget[0]))]]
    return f"<{type(value).__name__}>"


def _number(value):
    # One odd value (an array of several numbers, a tensor on a lost device) must
    # not cost the rest of the step's metrics, so it is skipped.
    try:
        if hasattr(value, "numel") and value.numel() != 1:
            return None
        if hasattr(value, "item"):
            value = value.item()
    except Exception:
        return None
    return value if isinstance(value, Real) and not isinstance(value, bool) else None


class _Tracker:
    def __init__(self, project=None, name=None):
        self.project, self.name = project, name
        self.run = None
        self._owns_run = False
        self._warned = False
        self._started = None

    @contextmanager
    def _guard(self):
        try:
            yield
        except Exception as exc:
            if not self._warned:
                self._warned = True
                try:
                    if self.run is not None:
                        self.run.event("warning", source=type(self).__module__, message=str(exc))
                    else:
                        warnings.warn(
                            f"Reapoch callback error: {exc}", RuntimeWarning, stacklevel=2
                        )
                except Exception:
                    pass

    def _start(self, model, config):
        parameters = list(model.parameters())
        devices = sorted({str(p.device) for p in parameters})
        config.update(
            parameters=sum(p.numel() for p in parameters),
            trainable_parameters=sum(p.numel() for p in parameters if p.requires_grad),
            devices=devices,
        )
        self.run = tt.active_run()
        if self.run is None:
            self.run = tt.init(project=self.project, name=self.name, config=config, argv=[])
            self._owns_run = True
        else:
            self.run.event("integration_config", config=redact(_bounded(config)))
        if len(devices) == 1:
            from training_tracker.torch import select_device

            device = parameters[0].device
            backend = device.type
            if backend == "cuda" and getattr(sys.modules["torch"].version, "hip", None):
                backend = "rocm"
            # torch-directml presents its device under PyTorch's private-use slot.
            backend = {"privateuseone": "directml"}.get(backend, backend)
            # A device with no backend, such as "meta", stays in the config as it is.
            # A script that already chose its device, and had it checked, keeps that record:
            # registering again without a check would turn "verified" into "reported".
            already = getattr(self.run, "backend_name", None) == backend
            if backend in backends.names() and not already:
                select_device(
                    self.run, backend=backend, index=device.index or 0, strict=True, probe=False
                )

    def _begin(self):
        self._started = time.perf_counter()

    def _end(self, step):
        if self._started is None:
            return None
        elapsed = time.perf_counter() - self._started
        self._started = None
        self.run.log({"train/step_wall_seconds": elapsed}, step=step)
        return elapsed

    def _finish(self, status=None):
        if self.run is not None and self._owns_run:
            self.run.finish(status=status)

    def _close_unfinished(self):
        """Finish, as failed, a run this callback started in an earlier training that never ended.

        The Trainer has no hook for a training that raises, so the run would
        otherwise stay open, and the next training would write into it.
        """
        if self.run is not None and self._owns_run and not self.run._finished:
            with self._guard():
                self.run.event(
                    "incomplete_training",
                    message="the earlier training did not reach its end",
                )
            self._finish("failed")
        self.run, self._owns_run = None, False
