"""Step-time breakdown: data loading, transfer, compute, other.

Honest GPU timing needs the device synchronised before the clock is read, and
synchronising every step slows training. So only every Nth step is profiled:
on those steps each phase ends with a synchronise. See ARCHITECTURE.md §9.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any


class StepTimer:
    """Times the steps of one training loop.

    A step runs from the moment the loop starts waiting for a batch until it
    starts waiting for the next one.
    """

    def __init__(
        self,
        emit: Callable[[dict[str, Any]], None],
        every: int = 50,
        sync: Callable[[], None] | None = None,
    ) -> None:
        self._emit = emit
        self.every = max(1, int(every))
        self.sync = sync
        self.index = -1  # index of the most recent step; continues across epochs
        self._open = False  # True while a step is in progress
        self._profiled = False
        self._step_start = 0.0
        self._data = 0.0
        self._phases: dict[str, float] = {}
        # wall time of unprofiled steps since the last record
        self._plain_total = 0.0
        self._plain_count = 0

    @property
    def profiling(self) -> bool:
        """True while the current step is a profiled one."""
        return self._profiled

    def _synchronize(self) -> None:
        if self.sync is not None:
            try:
                self.sync()
            except Exception:  # noqa: BLE001 - a timing aid must not stop training
                self.sync = None

    def _close_step(self, end: float) -> None:
        total = end - self._step_start
        if not self._profiled:
            self._plain_total += total
            self._plain_count += 1
            return
        phases = dict(self._phases)
        other = max(0.0, total - self._data - sum(phases.values()))
        record: dict[str, Any] = {
            "step": self.index,
            "t": time.time(),
            "total": total,
            "data": self._data,
            "phases": phases,
            "other": other,
            "synced": self.sync is not None,
        }
        if self.index == 0:
            record["warmup"] = True
        if self._plain_count:
            record["mean_total"] = self._plain_total / self._plain_count
            record["n"] = self._plain_count
            self._plain_total, self._plain_count = 0.0, 0
        self._emit(record)

    def timed(self, iterable: Iterable[Any]) -> Iterator[Any]:
        """Iterate, attributing the wait for each item to data loading."""
        iterator = iter(iterable)
        try:
            while True:
                # Unprofiled steps never synchronise, so the device may still be
                # running the previous step's work. A profiled step starts with
                # an idle device; otherwise its first phase's synchronise waits
                # for that work, outside every phase, and "other" absorbs about
                # a whole step on a GPU-bound model.
                if (self.index + 1) % self.every == 0:
                    self._synchronize()
                start = time.perf_counter()
                try:
                    item = next(iterator)
                except StopIteration:
                    return
                self.index += 1
                self._profiled = self.index % self.every == 0
                self._step_start = start
                self._data = time.perf_counter() - start
                self._phases = {}
                self._open = True
                yield item
                self._finish_step()
        finally:
            # Reached with a step still open when the loop body used `break`.
            if self._open:
                self._finish_step()

    def _finish_step(self) -> None:
        if self._profiled:
            self._synchronize()  # work queued by the step body belongs to that step
        self._close_step(time.perf_counter())
        self._open = False

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time a named part of the step body. Only recorded on profiled steps."""
        if not self._profiled:
            yield
            return
        self._synchronize()  # do not charge earlier queued work to this phase
        start = time.perf_counter()
        try:
            yield
        finally:
            self._synchronize()
            elapsed = time.perf_counter() - start
            self._phases[name] = self._phases.get(name, 0.0) + elapsed
