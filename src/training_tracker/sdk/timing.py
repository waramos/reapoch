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
        # One entry for each phase that is open: the time of the phases inside it.
        self._inside: list[float] = []
        # The names of the open phases, and for each name the time from the start to the
        # end of its outermost uses: its own time and that of the phases inside it.
        self._names: list[str] = []
        self._whole: dict[str, float] = {}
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
                # A backend that catches its own failure says so by answering False.
                if self.sync() is False:
                    self.sync = None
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
        inclusive = {
            name: whole
            for name, whole in self._whole.items()
            if whole > phases.get(name, 0.0) + 1e-12
        }
        if inclusive:
            # Only for a phase that had others inside it: `phases` holds its own time, and a
            # reader that asks how long all of it took (the time outside compute) reads this.
            record["inclusive"] = inclusive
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
                    waited = time.perf_counter()
                    self._synchronize()
                    if self._plain_count:
                        # That work was queued by the unprofiled steps before, and their
                        # clocks stopped without waiting for it.
                        self._plain_total += time.perf_counter() - waited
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
                self._inside = []
                self._names = []
                self._whole = {}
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
        # Between steps nothing is profiled: a phase timed there (an evaluation, say)
        # is not synchronised and not charged to a step.
        self._profiled = False

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time a named part of the step body. Only recorded on profiled steps."""
        if not self._profiled:
            yield
            return
        self._synchronize()  # do not charge earlier queued work to this phase
        start = time.perf_counter()
        self._inside.append(0.0)
        self._names.append(name)
        try:
            yield
        finally:
            self._synchronize()
            elapsed = time.perf_counter() - start
            within = self._inside.pop() if self._inside else 0.0
            if self._names:
                self._names.pop()
            if name not in self._names:
                self._whole[name] = self._whole.get(name, 0.0) + elapsed
            if self._inside:
                self._inside[-1] += elapsed
            # A phase inside another is counted once: the outer one keeps what is its own,
            # so the phases of a step never add up to more than the step.
            own = max(0.0, elapsed - within)
            self._phases[name] = self._phases.get(name, 0.0) + own
