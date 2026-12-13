"""Telemetry probes and the sampler that drives them. See ARCHITECTURE.md §9."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from typing import Any

from .._util import now, warn
from .base import Probe

__all__ = ["Probe", "Sampler", "default_probes", "probe_candidates", "sample_once"]


def probe_candidates() -> list[Probe]:
    """Initialise platform probes, including unavailable ones for diagnostics."""
    candidates: list[Callable[[], Probe]] = []
    try:
        if sys.platform == "darwin":
            from .darwin import DarwinProbe

            candidates.append(DarwinProbe)
        else:
            from .cpu import CpuProbe

            candidates.append(CpuProbe)
    except Exception as exc:  # noqa: BLE001
        warn(f"cpu probe unavailable: {exc!r}")
    if sys.platform == "win32":
        try:
            from .gpu_adl import AdlGpuProbe
            from .gpu_nvml import NvmlGpuProbe
            from .gpu_windows import WindowsGpuProbe

            # Later probes win shared keys: PDH owns utilisation and memory.
            candidates.extend([AdlGpuProbe, NvmlGpuProbe, WindowsGpuProbe])
        except Exception as exc:  # noqa: BLE001
            warn(f"windows gpu probe unavailable: {exc!r}")
    elif sys.platform.startswith("linux"):
        try:
            from .gpu_linux import LinuxAmdGpuProbe
            from .gpu_nvml import NvmlGpuProbe

            candidates.extend([LinuxAmdGpuProbe, NvmlGpuProbe])
        except Exception as exc:  # noqa: BLE001
            warn(f"linux gpu probe unavailable: {exc!r}")

    probes: list[Probe] = []
    for factory in candidates:
        try:
            probe = factory()
            probes.append(probe)
        except Exception as exc:  # noqa: BLE001
            warn(f"probe {getattr(factory, '__name__', factory)} failed to start: {exc!r}")
    return probes


def default_probes() -> list[Probe]:
    """Active probes in precedence order; later values win.

    When NVML is active it owns vendor GPU sensors as a group: AMD readings
    are omitted, even if an NVML call fails, to avoid mixing physical cards.
    Windows PDH still wins utilisation/memory conflicts. Its process-selected
    adapter can differ from the vendor probe's fixed selection.
    """
    active = []
    for probe in probe_candidates():
        try:
            if probe.available():
                active.append(probe)
            else:
                probe.close()
        except Exception:
            try:
                probe.close()
            except Exception:
                pass
    return active


def sample_once(
    probes: list[Probe], pid: int | None = None, *, sources: dict[str, str] | None = None
) -> dict[str, float]:
    """Merge readings using the source/precedence rules in `default_probes`."""
    merged: dict[str, float] = {}
    nvml_active = False
    for probe in probes:
        try:
            nvml_active |= probe.name == "gpu_nvml" and probe.available()
        except Exception:
            pass
    for probe in probes:
        try:
            if nvml_active and probe.name in ("gpu_adl", "gpu_linux_amd"):
                continue
            values = probe.sample(pid)
            merged.update(values)
            if sources is not None:
                sources.update(dict.fromkeys(values, probe.name))
        except Exception:  # noqa: BLE001 - probes promise not to raise; do not trust it
            continue
    return merged


class Sampler:
    """Samples telemetry on a daemon thread and hands each reading to `emit`.

    `pid` may be an int or a callable returning the PID to track. The callable
    form lets a supervisor follow the training process once it is known, since
    under `pixi run` the direct child is not the Python process.
    """

    def __init__(
        self,
        emit: Callable[[dict[str, Any]], None],
        pid: int | Callable[[], int | None] | None = None,
        interval: float = 2.0,
        extra: Callable[[], dict[str, float]] | None = None,
        on_tick: Callable[[], None] | None = None,
    ) -> None:
        self._emit = emit
        self._pid = pid
        self.interval = max(0.2, float(interval))
        self._extra = extra
        self._on_tick = on_tick
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # True after `stop()` if the thread had not ended when the wait for it did.
        self.lingering = False
        # How long `stop()` waits for the thread: for a sample under way, the last one and
        # the closing of the probes together.
        self.stop_wait = self.interval + 2.0
        self.probes: list[Probe] = []
        self.peaks: dict[str, float] = {}

    def _current_pid(self) -> int | None:
        return self._pid() if callable(self._pid) else self._pid

    def sample(self) -> dict[str, float]:
        self._sources: dict[str, str] = {}
        reading = sample_once(self.probes, self._current_pid(), sources=self._sources)
        if self._extra is not None:
            try:
                reading.update(self._extra())
            except Exception:  # noqa: BLE001
                self._extra = None
        peaks = dict(self.peaks)
        for key in (
            "proc/vram_mb",
            "gpu/vram_used_mb",
            "proc/rss_mb",
            "gpu/torch_peak_mb",
            "gpu/temp_c",
            "gpu/temp_hotspot_c",
            "gpu/temp_mem_c",
            "gpu/power_w",
        ):
            if key in reading:
                peaks[key] = max(peaks.get(key, reading[key]), reading[key])
        # Replaced whole, never changed in place: a caller whose wait for a stuck sample
        # ran out may be reading the peaks when that sample comes back.
        self.peaks = peaks
        return reading

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._tick()
        # The last sample and the closing are done here and not by whoever stops the
        # sampler: a driver call that never returns then holds up this thread alone, and
        # probes a slow sample was using are still closed once it comes back.
        self._tick()
        self._close()

    def _close(self) -> None:
        for probe in self.probes:
            try:
                probe.close()
            except Exception:  # noqa: BLE001
                pass

    def _tick(self) -> None:
        try:
            reading = self.sample()
            if reading:
                record = {"t": now(), "m": reading}
                if "gpu/power_w" in reading:
                    record["sensor"] = self._sources.get("gpu/power_w", "not recorded")
                self._emit(record)
            if self._on_tick is not None:
                self._on_tick()
        except Exception as exc:  # noqa: BLE001 - telemetry must never stop a run
            warn(f"telemetry sample failed: {exc!r}")

    def start(self, probes: list[Probe] | None = None) -> None:
        """Start sampling. Pass `probes=[]` to emit only the `extra` readings.

        A sampler is started once: after `stop()` its thread may still be at work with
        its probes, and a second thread would share them.
        """
        if self._thread is not None:
            return
        if self._stop.is_set():
            raise RuntimeError("a sampler that was stopped is not started again; make a new one")
        self.probes = default_probes() if probes is None else probes
        self._thread = threading.Thread(target=self._loop, name="tt-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the thread after one final sample, so short runs still record something.

        The wait is bounded. `lingering` says afterwards whether the thread was still at
        work: it may yet write a sample, and it closes the probes itself when it is done.
        """
        if self._thread is None:
            return
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread.ident is None:
            # A thread that could not be started took no sample and will close nothing.
            # The closing gets a thread of its own, so that a probe that does not close
            # is waited for no longer than a sample would be.
            thread = threading.Thread(target=self._close, name="tt-sampler-close", daemon=True)
            try:
                thread.start()
            except RuntimeError:
                return  # no thread can be had: the probes end with the process
        # Kept before the wait: if the wait itself fails, `ended` still has the thread to ask.
        self._worker = thread
        thread.join(timeout=self.stop_wait)
        self.lingering = thread.is_alive()

    def ended(self) -> bool:
        """Whether nothing of a stopped sampler can still write: asked again after `stop()`."""
        worker = getattr(self, "_worker", None)
        return worker is None or not worker.is_alive()
