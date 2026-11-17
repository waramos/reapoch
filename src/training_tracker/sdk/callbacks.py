"""The event protocol shared by hand-written loops and the Trainer.

Helpers are driven through these hooks from the start, so a Trainer is only a
loop that emits the same events in a fixed order. See ARCHITECTURE.md §16.
"""

from __future__ import annotations

from typing import Any

from .._util import warn

EVENTS = (
    "on_run_start",
    "on_epoch_start",
    "on_before_optimizer_step",
    "on_step_end",
    "on_eval_end",
    "on_epoch_end",
    "on_checkpoint",
    "on_run_end",
)


class Callback:
    """Subclass and override the hooks you need. Every hook receives a context dict."""

    def on_run_start(self, ctx: dict[str, Any]) -> None: ...

    def on_epoch_start(self, ctx: dict[str, Any]) -> None: ...

    def on_before_optimizer_step(self, ctx: dict[str, Any]) -> None:
        """Gradients are populated and not yet applied or cleared."""

    def on_step_end(self, ctx: dict[str, Any]) -> None: ...

    def on_eval_end(self, ctx: dict[str, Any]) -> None: ...

    def on_epoch_end(self, ctx: dict[str, Any]) -> None:
        """The epoch's training and evaluation are done; its checkpoint is not yet written."""

    def on_checkpoint(self, ctx: dict[str, Any]) -> None: ...

    def on_run_end(self, ctx: dict[str, Any]) -> None: ...


class CallbackList:
    """Calls each registered callback in order. A failing callback is reported once."""

    def __init__(self) -> None:
        self._callbacks: list[Callback] = []
        self._reported: set[tuple[int, str]] = set()

    def add(self, callback: Callback) -> None:
        self._callbacks.append(callback)

    def __len__(self) -> int:
        return len(self._callbacks)

    def emit(self, event: str, ctx: dict[str, Any] | None = None) -> None:
        if event not in EVENTS:
            raise ValueError(f"unknown event {event!r}")
        ctx = ctx if ctx is not None else {}
        for callback in self._callbacks:
            try:
                getattr(callback, event)(ctx)
            except Exception as exc:  # noqa: BLE001 - a callback must not stop training
                key = (id(callback), event)
                if key not in self._reported:
                    self._reported.add(key)
                    warn(f"{type(callback).__name__}.{event} failed: {exc!r}")
