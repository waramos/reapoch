"""Training-health monitoring from inside the loop.

`GradientMonitor` logs gradient and weight norms (and optionally update ratios
and dead ReLU units) through `run.log`, so they appear next to the loss in the
dashboard. Use it by hand or as a callback:

    monitor = GradientMonitor(run, model, every=50)
    loss.backward()
    monitor.observe(step)      # after backward, before optimizer.step()
    optimizer.step()

    Trainer(run, model, optimizer, step_fn, callbacks=[GradientMonitor(run, model)])

All norms use plain float32 operations on the device and a single transfer
per call; nothing is created in float64 there.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ..sdk.callbacks import Callback

__all__ = ["GradientMonitor"]


class GradientMonitor(Callback):
    """Logs `grad/norm`, `weights/norm` and optional per-layer and health metrics.

    Every `every`-th call to `observe` (the first call counts as call 1) logs:

    - `grad/norm`: global L2 norm of the gradients.
    - `grad/<layer>`: per-layer gradient norm (`per_layer`), layers being the parameter
      names up to the last dot, dots replaced by `_`; the first `max_layers` in model order.
    - `weights/norm`: global L2 norm of the parameters.
    - `update/ratio` (`track_updates`): norm of the parameter change since the previous
      logged call over the parameter norm. Omitted on the first logged call. This keeps a
      float32 copy of every parameter in CPU memory (the size of the model), refreshed on
      each logged call.
    - `dead/<layer>` (`track_dead`): for each `nn.ReLU`, the fraction of output units that
      were zero for every example of the latest forward pass. Needs forward hooks, which
      `close()` (also called at run end) removes.

    A non-finite gradient records a `nonfinite_gradient` event and the finite metrics are
    still logged. Parameters without gradients are skipped; with none, nothing is logged.
    """

    def __init__(
        self,
        run: Any,
        model: torch.nn.Module,
        every: int = 50,
        per_layer: bool = True,
        max_layers: int = 32,
        track_updates: bool = False,
        track_dead: bool = False,
    ) -> None:
        self.run = run
        self.model = model
        self.every = max(1, int(every))
        self.per_layer = per_layer
        self.max_layers = max_layers
        self.track_updates = track_updates
        self.track_dead = track_dead
        self._calls = 0
        self._previous: list[torch.Tensor] | None = None
        self._dead: dict[str, torch.Tensor] = {}
        self._handles: list[Any] = []
        if track_dead:
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.ReLU):
                    self._handles.append(module.register_forward_hook(self._dead_hook(name)))

    def _dead_hook(self, name: str) -> Any:
        def hook(_module: Any, _args: Any, output: Any) -> None:
            out = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(out, torch.Tensor) and out.numel():
                flat = out.detach().reshape(out.shape[0] if out.dim() > 1 else 1, -1)
                self._dead[name] = (flat == 0).all(dim=0).float().mean()

        return hook

    def close(self) -> None:
        """Remove the forward hooks. Safe to call more than once."""
        for handle in self._handles:
            handle.remove()
        self._handles = []

    # --- measurement -------------------------------------------------------

    @staticmethod
    def _key(prefix: str, group: str) -> str:
        return f"{prefix}/{group.replace('.', '_')}"

    def observe(self, step: int | None = None) -> None:
        """Call after `loss.backward()` and before `optimizer.step()`."""
        self._calls += 1
        if (self._calls - 1) % self.every != 0:
            return
        groups: dict[str, list[torch.Tensor]] = {}
        for name, param in self.model.named_parameters():
            if param.grad is None:
                continue
            group = name.rsplit(".", 1)[0] if "." in name else name
            groups.setdefault(group, []).append(param.grad.detach().float().pow(2).sum())
        if not groups:
            return
        order = list(groups)
        counts = [len(groups[g]) for g in order]
        flat = torch.stack([v for g in order for v in groups[g]]).tolist()
        sums: dict[str, float] = {}
        position = 0
        for group, count in zip(order, counts, strict=True):
            sums[group] = math.fsum(flat[position : position + count])
            position += count

        metrics: dict[str, float] = {}
        bad = [g for g in order if not math.isfinite(sums[g])]
        total = math.fsum(v for v in sums.values() if math.isfinite(v))
        if bad or not math.isfinite(total):
            self.run.event("nonfinite_gradient", step=step, layers=bad[:5])
        if not bad:
            metrics["grad/norm"] = math.sqrt(total)
        if self.per_layer:
            for group in order[: self.max_layers]:
                if math.isfinite(sums[group]):
                    metrics[self._key("grad", group)] = math.sqrt(sums[group])

        params = list(self.model.parameters())
        if params:
            weights = torch.stack([p.detach().float().pow(2).sum() for p in params]).sum().item()
            weight_norm = math.sqrt(weights) if math.isfinite(weights) else None
            if weight_norm is not None:
                metrics["weights/norm"] = weight_norm
            if self.track_updates:
                self._track_update(params, weight_norm, metrics)
        if self.track_dead:
            for name, fraction in self._dead.items():
                metrics[self._key("dead", name)] = float(fraction.item())
        self.run.log(metrics, step=step)

    def _track_update(
        self, params: list[torch.nn.Parameter], weight_norm: float | None, metrics: dict[str, float]
    ) -> None:
        current = [p.detach().to("cpu", torch.float32, copy=True) for p in params]
        previous = self._previous
        self._previous = current
        if previous is None or len(previous) != len(current) or not weight_norm:
            return
        if any(a.shape != b.shape for a, b in zip(previous, current, strict=True)):
            return
        change = math.fsum(
            float((a.double() - b.double()).pow(2).sum())
            for a, b in zip(current, previous, strict=True)
        )
        if math.isfinite(change):
            metrics["update/ratio"] = math.sqrt(change) / weight_norm

    # --- Callback ------------------------------------------------------------

    def on_before_optimizer_step(self, ctx: dict[str, Any]) -> None:
        self.observe(ctx.get("step"))

    def on_run_end(self, ctx: dict[str, Any]) -> None:
        self.close()
