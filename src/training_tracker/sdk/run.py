"""The `Run` object and `init()`. See ARCHITECTURE.md §7.

Nothing here talks to a server. A run is a directory of files, and a tracker
failure is reported on stderr rather than raised into the training loop.
"""

from __future__ import annotations

import atexit
import functools
import math
import multiprocessing
import os
import shutil
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from .. import settings
from .._util import (
    atomic_write_json,
    atomic_write_text,
    encode_number,
    new_run_id,
    now,
    private_mkdir,
    read_for_change,
    read_json,
    safe_join,
    sha256_file,
    warn,
)
from ..paths import runs_dir
from ..probes import Sampler
from ..probes import provenance as prov
from ..store.control import StopKind, cancel_stop, read_stop
from ..store.layout import SCHEMA_VERSION, RunPaths
from ..store.reader import find_run, run_being_written
from ..store.trash import StoreBusy, _try_lock, _unlock, run_lock_if_free, store_lock
from ..store.writer import JsonlWriter
from .callbacks import Callback, CallbackList
from .checkpoints import CheckpointManager
from .config import Config, flatten, record_value, redact, resolve_config
from .datasets import dataset_fingerprint, resolve_alias
from .timing import StepTimer

_ARTIFACT_KINDS = {
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".gif": "image", ".webp": "image",
    ".svg": "image", ".wav": "audio", ".flac": "audio", ".mp3": "audio", ".ogg": "audio",
    ".onnx": "model", ".pt": "model", ".pth": "model", ".safetensors": "model",
    ".html": "report", ".md": "report", ".json": "data", ".csv": "data", ".patch": "patch",
}  # fmt: skip

_active: Run | None = None
# The status file of a run this process has claimed and not yet finished starting.
_starting: Path | None = None
# The run object of that start, once there is one: it may have threads to stop.
_starting_run: Run | None = None
_worker_warned = False


def active_run() -> Run | None:
    """The run started by `init()` in this process, if any."""
    return _active


def _empty_declarations() -> dict[str, Any]:
    return {"schema": 1, "task": None, "primary": None, "metrics": {}}


def _read_declarations(path: Path) -> dict[str, Any]:
    """Read `declarations.json` back on resume, ignoring malformed fields."""
    data = _empty_declarations()
    existing = read_json(path)
    if not isinstance(existing, dict):
        return data
    if isinstance(existing.get("task"), str):
        data["task"] = existing["task"][:80]
    if isinstance(existing.get("primary"), str):
        data["primary"] = existing["primary"]
    raw_metrics = existing.get("metrics")
    if isinstance(raw_metrics, dict):
        metrics: dict[str, dict[str, Any]] = {}
        for key, entry in raw_metrics.items():
            if not isinstance(key, str) or not key or not isinstance(entry, dict):
                continue
            direction = entry.get("direction")
            if direction not in ("min", "max"):
                continue
            split = entry.get("split")
            reduction = entry.get("reduction")
            unit = entry.get("unit")
            metrics[key] = {
                "direction": direction,
                "split": split if split in ("train", "val", "test") else None,
                "reduction": reduction[:200] if isinstance(reduction, str) else None,
                "unit": unit[:200] if isinstance(unit, str) else None,
            }
        data["metrics"] = metrics
    return data


def _scalar(value: Any) -> float | int | None:
    """Convert a loggable value to a number, or None if it is not one."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            result = item()
        except Exception:  # noqa: BLE001 - e.g. a tensor with more than one element
            return None
        if isinstance(result, bool):
            return int(result)
        if isinstance(result, (int, float)):
            return result
    return None


class NullRun:
    """Stands in for a run inside worker processes, where logging is a no-op."""

    config = Config()
    id = None
    resumed = False
    resume_step = None

    def timed(self, iterable: Iterable[Any]) -> Iterable[Any]:
        return iterable

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        yield

    @property
    def stop_requested(self) -> StopKind | None:
        return None

    def should_stop(self, at: StopKind = "step", epoch: int | None = None) -> bool:
        if at not in ("step", "epoch"):
            raise ValueError("stop point must be step or epoch")
        return False

    @property
    def declarations(self) -> dict[str, Any]:
        """Nothing is declared in a worker: a value, not the no-op the other names get."""
        return _empty_declarations()

    def __getattr__(self, name: str) -> Callable[..., None]:
        return lambda *args, **kwargs: None


class Run:
    """One training run. Create it with `training_tracker.init()`."""

    def __init__(
        self,
        paths: RunPaths,
        meta: dict[str, Any],
        config: dict[str, Any],
        *,
        supervised: bool,
        resumed: bool,
        timing_every: int,
        telemetry_interval: float,
        capture: dict[str, Any] | None = None,
        checkpoints: dict[str, Any] | None = None,
    ) -> None:
        self.paths = paths
        self.meta = meta
        self.config = Config(config)
        self.supervised = supervised
        self.resumed = resumed
        previous_status = read_json(paths.status_json, {}) or {}
        self.session = previous_status.get("resumes", 0) + int(resumed)
        self.resume_step: int | None = None

        self._owner_pid = os.getpid()
        self._finished = False
        # True once the last status is written. Until then the status holds the run
        # for this process, through the callbacks that `finish()` calls.
        self._closed = False
        self._failure: dict[str, str] | None = None
        self._interrupted = False
        # The code of a `sys.exit` the main thread asked for, if it was not zero.
        self._exit_code: int | None = None
        # Set when the interpreter starts running its exit handlers after a failed
        # `sys.exit`: from then on nothing the script does is carrying on.
        self._leaving = False
        # Whether this session has written its `resume` event.
        self._resume_logged = False
        self._step = 0
        # The step of the last point this session wrote, or None while it has written none.
        self._last_logged: int | None = None
        # Given back at the end by a session that logged nothing of its own.
        self._earlier_step = previous_status.get("last_step") if resumed else None
        self._warned: set[str] = set()
        self._stop_checked_at = 0.0
        self._stop_requested: StopKind | None = None
        self._stop_acted_step = False
        self._stop_acted_epoch = False
        # How many epochs this launch may reach, set by a search that trains its candidates
        # in stages (`tt sweep --cuts`). The run stops at the end of that epoch, to be resumed.
        self._epoch_budget = _epoch_budget(os.environ.get("TT_EPOCH_BUDGET"))
        self._epochs: int | None = previous_status.get("epochs") if resumed else None
        self._telemetry_interval = telemetry_interval
        self._capture = capture if capture is not None else settings.load().section("capture")

        self._scalars = JsonlWriter(paths.scalars)
        self._system = JsonlWriter(paths.system)
        self._telemetry_ended = False
        self._telemetry_gate = threading.Lock()
        self._timing = JsonlWriter(paths.timing)
        self._events = JsonlWriter(paths.events)
        self._artifacts = JsonlWriter(paths.artifact_manifest)
        self._declarations = (
            _read_declarations(paths.declarations_json) if resumed else _empty_declarations()
        )

        self.callbacks = CallbackList()
        self.checkpoints = CheckpointManager(
            paths.checkpoints_dir, on_event=self._on_checkpoint, **(checkpoints or {})
        )
        self._timer = StepTimer(self._record_timing, every=timing_every)
        self._backend_name: str | None = None
        # What `register_backend` was last given, so the same one is not recorded twice.
        self._backend_descriptor: dict[str, Any] | None = None
        self._memory_stats: Callable[[], dict[str, float]] | None = None
        self._sampler: Sampler | None = None
        self._flush_stop = threading.Event()
        self._flusher: threading.Thread | None = None

    # --- identity ------------------------------------------------------------

    @property
    def backend_name(self) -> str | None:
        """The backend this run has registered so far, or None before any was."""
        return self._backend_name

    @property
    def id(self) -> str:
        return self.paths.run_id

    @property
    def dir(self) -> Path:
        return self.paths.root

    @property
    def step(self) -> int:
        """Index the next `log()` call will use if no step is given."""
        return self._step

    def _is_owner(self) -> bool:
        return os.getpid() == self._owner_pid

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warn(message)

    def _record_value(self, value: Any) -> Any:
        return record_value(value, self._warned)

    # --- logging -------------------------------------------------------------

    def _record_timing(self, record: dict[str, Any]) -> None:
        self._timing.append({**record, "session": self.session})

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Append scalar metrics. Never raises into the training loop."""
        if self._finished or not self._is_owner():
            return
        if self._exit_code is not None:
            self._went_on()
        try:
            if step is None:
                step = self._step
            step = int(step)
            self._step = step + 1
            values: dict[str, Any] = {}
            for key, raw in metrics.items():
                number = _scalar(raw)
                if number is None:
                    self._warn_once(f"nonscalar:{key}", f"metric {key!r} is not a scalar; skipped")
                    continue
                if isinstance(number, float) and not math.isfinite(number):
                    if f"nonfinite:{key}" not in self._warned:
                        self._warned.add(f"nonfinite:{key}")
                        self.event("nonfinite_metric", key=str(key), step=step, value=str(number))
                values[str(key)] = encode_number(number)
            if values:
                self._scalars.append({"step": step, "t": now(), "m": values})
                self._last_logged = step
        except Exception as exc:  # noqa: BLE001
            self._warn_once("log", f"log() failed and the record was dropped: {exc!r}")

    def event(self, type: str, **fields: Any) -> None:  # noqa: A002 - mirrors the file format
        """Append a structured event."""
        if not self._is_owner():
            return
        try:
            self._events.write(
                {
                    "t": now(),
                    "type": self._record_value(type),
                    **{key: self._record_value(value) for key, value in fields.items()},
                }
            )
        except Exception as exc:  # noqa: BLE001
            self._warn_once("event", f"event() failed: {exc!r}")

    def _went_on(self) -> None:
        """Forget a `sys.exit` that the script caught and carried on from.

        While the exit is still on its way out, in a `finally` block or a closing
        context manager, the exception is in flight and the code is kept.
        """
        if (
            not self._leaving
            and sys.exc_info()[1] is None
            and threading.current_thread() is threading.main_thread()
        ):
            self._exit_code = None

    def log_artifact(
        self,
        path: str | Path,
        kind: str | None = None,
        step: int | None = None,
        name: str | None = None,
    ) -> Path | None:
        """Copy a file into the run's `artifacts/` directory and record it."""
        if self._finished or not self._is_owner():
            return None
        try:
            source = Path(path)
            # The name is joined as given, so `../run.json` or an absolute path would write
            # over the run's own record or a file elsewhere.
            target = safe_join(self.paths.artifacts_dir, str(name or source.name))
            if (
                target is None
                # Windows and a default macOS volume ignore letter case, and Windows drops
                # a trailing dot or space: all of these are the manifest's own file.
                or target.name.rstrip(". ").casefold() == "manifest.jsonl"
                and target.parent == self.paths.artifacts_dir
            ):
                warn(f"log_artifact({path}) refused: {name or source.name!r} is outside artifacts/")
                return None
            private_mkdir(target.parent)
            if source.resolve() != target.resolve():
                shutil.copy2(source, target)
            self._artifacts.write(
                self._record_value(
                    {
                        "file": target.relative_to(self.paths.artifacts_dir).as_posix(),
                        "kind": kind or _ARTIFACT_KINDS.get(target.suffix.lower(), "file"),
                        "step": step,
                        "size": target.stat().st_size,
                        "sha256": sha256_file(target),
                        "t": now(),
                    }
                )
            )
            return target
        except Exception as exc:  # noqa: BLE001
            warn(f"log_artifact({path}) failed: {exc!r}")
            return None

    # --- declarations --------------------------------------------------------

    def _write_declarations(self, payload: dict[str, Any]) -> bool:
        try:
            atomic_write_json(self.paths.declarations_json, payload)
            self._declarations = payload
            return True
        except OSError as exc:
            warn(f"could not write declarations: {exc!r}")
            return False

    @property
    def declarations(self) -> dict[str, Any]:
        """Copy of the metric and task declarations recorded for this run."""
        return _read_declarations(self.paths.declarations_json)

    def declare_metric(
        self,
        name: str,
        direction: str,
        *,
        split: str | None = None,
        primary: bool = False,
        reduction: str | None = None,
        unit: str | None = None,
    ) -> None:
        """Declare how a metric is interpreted, e.g. 'min' or 'max'."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("metric name must be a non-empty string")
        if direction not in ("min", "max"):
            raise ValueError("direction must be 'min' or 'max'")
        if split not in (None, "train", "val", "test"):
            raise ValueError("split must be 'train', 'val', 'test', or None")
        if self._finished or not self._is_owner():
            return
        entry = {
            "direction": direction,
            "split": split,
            "reduction": None if reduction is None else str(reduction)[:200],
            "unit": None if unit is None else str(unit)[:200],
        }
        try:
            with store_lock(self.paths.root.parent.parent):
                self._declarations = _read_declarations(self.paths.declarations_json)
                metrics = self._declarations["metrics"]
                previous = metrics.get(name)
                new_primary = name if primary else self._declarations["primary"]
                if previous == entry and new_primary == self._declarations["primary"]:
                    return
                old_direction = previous.get("direction") if previous is not None else None
                updated = {
                    **self._declarations,
                    "primary": new_primary,
                    "metrics": {**metrics, name: entry},
                }
                if (
                    self._write_declarations(updated)
                    and old_direction is not None
                    and old_direction != direction
                ):
                    self.event(
                        "metric_redeclared", key=name, previous=old_direction, current=direction
                    )
        except (OSError, StoreBusy) as exc:
            warn(f"could not write declarations: {exc!r}")

    def declare_task(self, task: str) -> None:
        """Declare the kind of task this run performs, such as 'classification'."""
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        if self._finished or not self._is_owner():
            return
        text = task.strip()[:80]
        try:
            with store_lock(self.paths.root.parent.parent):
                self._declarations = _read_declarations(self.paths.declarations_json)
                if self._declarations["task"] == text:
                    return
                updated = {**self._declarations, "task": text}
                self._write_declarations(updated)
        except (OSError, StoreBusy) as exc:
            warn(f"could not write declarations: {exc!r}")

    # --- timing --------------------------------------------------------------

    def timed(self, iterable: Iterable[Any]) -> Iterator[Any]:
        """Iterate while timing the wait for each item (data loading)."""
        if not self._is_owner() or not self._capture["step_timing"]:
            return iter(iterable)
        return self._timer.timed(iterable)

    def phase(self, name: str):
        """Context manager timing a named part of a step, e.g. `transfer` or `compute`."""
        return self._timer.phase(name) if self._capture["step_timing"] else nullcontext()

    # --- control -------------------------------------------------------------

    def _refresh_stop_state(self) -> None:
        if self._stop_acted_step:
            return
        now = time.monotonic()
        if now - self._stop_checked_at < 0.5:
            return
        self._stop_checked_at = now
        kind = read_stop(self.paths.stop_file)
        if kind is None:
            # Keep an already acted epoch stop even if the control file is later removed.
            if self._stop_acted_epoch:
                return
            if self._stop_requested is not None:
                self._stop_requested = None
                self.event("stop_cancelled")
            return
        if kind != self._stop_requested:
            self._stop_requested = kind
            self.event("stop_requested", kind=kind)

    @property
    def stop_requested(self) -> StopKind | None:
        """Kind of pending stop request observed for this run, or None."""
        self._refresh_stop_state()
        return self._stop_requested

    def should_stop(self, at: StopKind = "step", epoch: int | None = None) -> bool:
        """True once a stop request applies at ``at`` (``'step'`` or ``'epoch'``).

        At the end of an epoch, give ``epoch``: how many epochs are complete, counting those
        before a resume. The run records it, and it is how a run that was given an epoch
        budget (``tt sweep --cuts`` trains its candidates in stages) knows to stop there.
        """
        if at not in ("step", "epoch"):
            raise ValueError("stop point must be step or epoch")
        if at == "step" and self._stop_acted_step:
            return True
        if at == "epoch" and epoch is not None:
            self._epochs = int(epoch)
            if self._epoch_budget is not None and self._epochs >= self._epoch_budget:
                if not self._stop_acted_epoch:
                    self.event("budget_reached", epoch=self._epochs, budget=self._epoch_budget)
                self._stop_acted_epoch = True
                return True
        elif at == "epoch" and self._epoch_budget is not None:
            self._warn_once(
                "epoch_budget",
                f"this run was given a budget of {self._epoch_budget} epoch(s) and cannot "
                "tell when it is reached: pass epoch= to should_stop(at='epoch'), the number "
                "of epochs completed",
            )
        if at == "epoch" and (self._stop_acted_epoch or self._stop_acted_step):
            return True
        self._refresh_stop_state()
        matched = (
            self._stop_requested == "step" if at == "step" else self._stop_requested is not None
        )
        if not matched:
            return False
        if at == "step":
            self._stop_acted_step = True
        else:
            self._stop_acted_epoch = True
        return True

    def add_callback(self, callback: Callback) -> None:
        self.callbacks.add(callback)

    def _on_checkpoint(self, type: str, **fields: Any) -> None:  # noqa: A002
        self.event(type, **fields)
        self.callbacks.emit("on_checkpoint", {"run": self, **fields})

    # --- provenance amendments -----------------------------------------------

    def _amend_provenance(self, key: str, value: Any, *, clip: bool = True) -> None:
        try:
            current = read_for_change(self.paths.provenance_json)
            current[key] = self._record_value(value) if clip else value
            atomic_write_json(self.paths.provenance_json, current)
        except Exception as exc:  # noqa: BLE001
            warn(f"could not update provenance.{key}: {exc!r}")

    def dataset(self, alias: str, *, method: str | None = None, refresh: bool = False) -> Path:
        """Resolve an alias and record a stat or content fingerprint.

        Defaults to `capture.dataset_fingerprint`; `refresh=True` bypasses the
        one-day cache, including for content hashes after data changes.
        """
        method = method if method is not None else self._capture.get("dataset_fingerprint", "stat")
        if method not in ("stat", "content"):
            raise ValueError("dataset fingerprint method must be 'stat' or 'content'")
        path = resolve_alias(alias)
        try:
            fingerprint = dataset_fingerprint(alias, path, refresh=refresh, method=method)
            datasets = (read_json(self.paths.provenance_json, {}) or {}).get("datasets") or {}
            datasets[alias] = fingerprint
            self._amend_provenance("datasets", datasets)
        except Exception as exc:  # noqa: BLE001
            warn(f"could not fingerprint dataset {alias!r}: {exc!r}")
        return path

    # --- lineage: what this run was built from ---------------------------------

    def _record_input(self, record: dict[str, Any]) -> None:
        JsonlWriter(self.paths.lineage).write(self._record_value({"t": now(), **record}))

    def use_checkpoint(self, path: str | Path) -> Path:
        """Declare that this run starts from a checkpoint file, and return its path.

        The file's hash is recorded, along with the run or registered model it
        came from when that can be worked out, so the lineage survives the
        file being moved or renamed.
        """
        from ..store.lineage import source_of_file

        path = Path(path)
        try:
            # Hashed and written down under the lock a cleanup holds while it decides and
            # deletes: either the cleanup sees this declaration, or the file was gone
            # before this run could be said to have started from it.
            # The hashing can take long and is done first. The lock is for the moment
            # the declaration is written: the file is looked at again under it.
            seen = path.stat()
            record = source_of_file(path)
            with run_lock_if_free(self.paths.root):
                found = path.stat()
                if (found.st_size, found.st_mtime_ns) != (seen.st_size, seen.st_mtime_ns):
                    record = source_of_file(path)
                self._record_input({"type": "checkpoint", **record})
        except Exception as exc:  # noqa: BLE001
            warn(f"could not record checkpoint lineage for {path.name}: {exc!r}")
        return path

    def use_model(self, name: str, version: int | None = None) -> Path:
        """Declare that this run starts from a registered model. Returns the checkpoint path."""
        from ..store import registry

        with run_lock_if_free(self.paths.root):
            model = registry.get_model(name, version)
            self._record_input(
                {
                    "type": "model",
                    "name": model["name"],
                    "version": model["version"],
                    "sha256": model.get("sha256"),
                    "source_run": model.get("run_id"),
                }
            )
        return Path(model["path"])

    def use_run(self, run_ref: str, role: str = "parent") -> str:
        """Declare another run as an input, for example a teacher or a pretraining run."""
        run_id = find_run(run_ref).id
        self._record_input({"type": "run", "run_id": run_id, "role": role})
        return run_id

    def record_seed(self, seed: int, generators: list[str]) -> None:
        self._amend_provenance("seed", {"value": seed, "generators": generators})

    def data_selection(self, name: str, kind: str, examples: int, of: int, **details: Any) -> None:
        """Record that the run trains on a part of its data, so comparisons can tell.

        `name` says which data (``"train"``), `kind` how the part is chosen (``"subset"``
        for a fixed one, ``"share"`` for a fresh one each epoch), `examples` how many
        examples it holds out of `of`, and `details` whatever identifies the choice: a
        seed, what it was stratified by, a digest of the indices. Without this record, a
        run on a tenth of a dataset looks like a run on all of it: the dataset's own
        fingerprint is the same.
        """
        selections = (read_json(self.paths.provenance_json, {}) or {}).get("data_selection") or {}
        selections[str(name)] = {
            "kind": str(kind),
            "examples": int(examples),
            "of": int(of),
            **{key: self._record_value(value) for key, value in details.items()},
        }
        self._amend_provenance("data_selection", selections, clip=False)

    def register_backend(
        self,
        descriptor: dict[str, Any],
        sync: Callable[[], None] | None = None,
        memory_stats: Callable[[], dict[str, float]] | None = None,
    ) -> None:
        """Record the compute backend and hook up its synchronise and memory calls."""
        descriptor = self._record_value(descriptor)
        provenance = read_json(self.paths.provenance_json, {}) or {}
        previous = provenance.get("backend")
        if previous and (
            previous.get("backend") != descriptor.get("backend")
            or previous.get("framework") != descriptor.get("framework")
        ):
            # A resumed run may continue on a different backend. Keep what it
            # started on instead of silently overwriting it.
            history = list(provenance.get("backend_history") or [])
            history.append({**previous, "until": now()})
            provenance["backend_history"] = history
            self.event(
                "backend_changed",
                previous=previous.get("backend"),
                current=descriptor.get("backend"),
            )
        provenance["backend"] = descriptor
        for session in provenance.get("backend_sessions") or []:
            if session["session"] == self.session:
                session["backend"] = descriptor
        atomic_write_json(self.paths.provenance_json, provenance)
        self._backend_name = descriptor.get("backend")
        self._backend_descriptor = descriptor
        self._timer.sync = sync
        self._memory_stats = memory_stats
        if memory_stats is not None and self._sampler is None and self.supervised:
            # The supervisor samples the system from outside; only the
            # framework's own memory counters have to come from in here.
            self._start_sampler(probes=[])

    # --- background work -----------------------------------------------------

    def _extra_telemetry(self) -> dict[str, float]:
        return self._memory_stats() if self._memory_stats is not None else {}

    def _telemetry(self, record: dict[str, Any]) -> None:
        # A sample that comes back after the run was ended is dropped: the last flush has
        # been made, and nothing is written into a run that has been called finished.
        with self._telemetry_gate:
            if not self._telemetry_ended:
                self._system.append(record)

    def _end_telemetry(self) -> None:
        # Under the lock an append holds, so that none lands after the last flush.
        with self._telemetry_gate:
            self._telemetry_ended = True

    def _start_sampler(self, probes: list | None = None) -> None:
        if not self._capture["telemetry"]:
            return
        self._sampler = Sampler(
            self._telemetry,
            pid=self._owner_pid,
            interval=self._telemetry_interval,
            extra=self._extra_telemetry,
        )
        self._sampler.start(probes)

    def flush(self) -> None:
        for writer in (self._scalars, self._timing, self._system):
            writer.flush()

    def _flush_loop(self) -> None:
        while not self._flush_stop.wait(1.0):
            self.flush()

    def _start(self) -> None:
        self._flusher = threading.Thread(target=self._flush_loop, name="tt-flush", daemon=True)
        self._flusher.start()
        if not self.supervised:
            self._start_sampler()

    # --- lifecycle -----------------------------------------------------------

    def _write_status(self, **changes: Any) -> None:
        status = read_for_change(self.paths.status_json)
        status.update(changes)
        atomic_write_json(self.paths.status_json, status)

    def _abort_start(self, failure: dict[str, Any], record: bool) -> None:
        """Close a run whose start did not finish: stop its threads and let go of it.

        With `record`, the status says the run failed. What an earlier session of a
        resumed run recorded is left as it was: its last step is not replaced, and the
        resume this session announced is withdrawn so that it hides no earlier point.
        """
        if self._finished or not self._is_owner():
            return
        self._finished = True
        self._failure = failure
        self._flush_stop.set()
        for stop in (
            lambda: self._sampler is not None and self._sampler.stop(),
            self._end_telemetry,
            lambda: (
                self._flusher is not None
                and self._flusher.ident is not None
                and self._flusher.join(timeout=3.0)
            ),
            self.flush,
        ):
            try:
                stop()
            except Exception as exc:  # noqa: BLE001 - each is tried whatever the other did
                warn(f"a run that did not start could not be closed cleanly: {exc!r}")
        if self._resume_logged:
            self.event("resume_aborted")
        earlier = {} if self._earlier_step is None else {"last_step": self._earlier_step}
        try:
            if record:
                self.event("run_end", status="failed", failure=failure)
                self._write_status(state="failed", ended_at=now(), failure=failure, **earlier)
            elif earlier:  # the rest is the supervisor's to write
                self._write_status(**earlier)
        finally:
            self._closed = True

    def _finish_at_exit(self) -> None:
        """Close a run its script left open, as the interpreter exits."""
        if not self._finished and self._failure is None and self._exit_code is not None:
            self._failure = {
                "type": "SystemExit",
                "message": f"the script exited with code {self._exit_code}",
            }
        self.finish()

    def finish(self, status: str | None = None) -> None:
        """Close the run. Safe to call more than once; also runs at interpreter exit."""
        global _active
        if self._finished or not self._is_owner():
            return
        self._finished = True
        if status is None:
            if self._failure is not None:
                status = "failed"
            elif (
                self._interrupted
                or self._stop_acted_step
                or self._stop_acted_epoch
                or read_stop(self.paths.stop_file) is not None
            ):
                status = "stopped"
            else:
                status = "finished"
        try:
            self.callbacks.emit("on_run_end", {"run": self, "status": status})
            peaks: dict[str, float] = {}
            if self._sampler is not None:
                self._sampler.stop()
                self._end_telemetry()
                peaks = dict(self._sampler.peaks)
            self._flush_stop.set()
            if self._flusher is not None and self._flusher.ident is not None:
                self._flusher.join(timeout=3.0)
            self.flush()
            # The event keeps the type and message only; status.json holds the traceback.
            failure = (
                {k: v for k, v in self._failure.items() if k != "traceback"}
                if self._failure
                else None
            )
            self.event("run_end", status=status, failure=failure)
            changes: dict[str, Any] = {
                "state": status,
                "ended_at": now(),
                "failure": self._failure,
            }
            # The step of the last point logged, not the index the next one would have had:
            # a script that numbers its steps from 1 was listed with one step more than it
            # logged, and a running run with one fewer than the same run once finished. A
            # session that logged nothing leaves what an earlier one recorded.
            last = self._earlier_step if self._last_logged is None else self._last_logged
            if last is not None:
                changes["last_step"] = last
            if self._epochs is not None:
                changes["epochs"] = self._epochs
            if peaks:
                changes["peaks"] = peaks
            self._write_status(**changes)
        except Exception as exc:  # noqa: BLE001
            warn(f"finish() could not write the final state: {exc!r}")
        finally:
            # Also when a callback is interrupted: the run is this process's no longer,
            # whatever of its ending was written.
            self._closed = True
            if _active is self:
                _active = None


def _epoch_budget(text: str | None) -> int | None:
    """The epoch budget an environment variable gives, or None when it gives none."""
    try:
        value = int(text) if text else 0
    except ValueError:
        return None
    return value if value > 0 else None


# A traceback of a deep call stack can be long; the end of it, where the error is, is kept.
TRACEBACK_LIMIT = 8000


def _format_traceback(exc_type, exc, tb) -> str:  # noqa: ANN001
    """The traceback as Python prints it, cut from the front to a bounded size."""
    try:
        import traceback

        text = "".join(traceback.format_exception(exc_type, exc, tb)).rstrip("\n")
    except Exception:  # noqa: BLE001 - a failure report must not fail
        return ""
    if len(text) > TRACEBACK_LIMIT:
        text = "[truncated]\n" + text[-TRACEBACK_LIMIT:]
    return text


def _install_excepthook() -> None:
    previous = sys.excepthook

    def hook(exc_type, exc, tb):  # noqa: ANN001
        run = _active
        if run is not None and not run._finished:
            if issubclass(exc_type, KeyboardInterrupt):
                run._interrupted = True
            else:
                message = str(exc)[:2000]
                trace = _format_traceback(exc_type, exc, tb)
                if not run._capture["host_details"]:
                    from ..store.shareable import shareable_text

                    message = shareable_text(message)
                    trace = shareable_text(trace)
                run._failure = {"type": exc_type.__name__, "message": message}
                if trace:
                    run._failure["traceback"] = trace
        previous(exc_type, exc, tb)

    hook._tt_hook = True  # type: ignore[attr-defined]
    if not getattr(sys.excepthook, "_tt_hook", False):
        sys.excepthook = hook
    _install_exit_watch()


def _install_exit_watch() -> None:
    """Note a non-zero `sys.exit`, which never reaches the exception hook.

    A script that catches its error, prints it and calls `sys.exit(1)` has failed, but the
    interpreter then runs the exit handlers as for a clean end. Under the launcher the exit
    code corrects the record; a script started with plain `python` has only this. A bare
    `raise SystemExit(1)` does not pass through `sys.exit` and is not seen.

    Calling `sys.exit` is not yet leaving: the exception can be caught and the script go on.
    So the code is only remembered here, and it counts when the interpreter's exit handler
    is what closes the run. A run the script closes itself with `finish()` is unaffected,
    and so is an exit asked for in a thread other than the main one.

    A script that caught the exit and logged afterwards has gone on, and the code is
    forgotten. Once the interpreter runs its exit handlers nothing counts as going on: a
    handler that logs cannot be told from one that runs after an exit nobody caught, and
    of the two mistakes a clean run recorded as failed is the one that is looked at.
    """
    if getattr(sys.exit, "_tt_exit", False):
        return
    leave = sys.exit

    def exit(code=None):  # noqa: ANN001, A001
        run = _active
        failed = code not in (None, 0, False)
        if run is not None and threading.current_thread() is threading.main_thread():
            numbered = isinstance(code, int) and not isinstance(code, bool)
            run._exit_code = (code if numbered else 1) if failed else None
            if failed:
                # Exit handlers run last registered first, so this one runs before any the
                # script registered: a handler of its own that logs is then not taken for
                # the script having caught the exit.
                atexit.register(setattr, run, "_leaving", True)
        leave(code)

    exit._tt_exit = True  # type: ignore[attr-defined]
    sys.exit = exit


def _default_name(launch: dict[str, Any], run_id: str) -> str:
    if launch.get("name"):
        return launch["name"]
    entry = Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else "run"
    return f"{entry or 'run'}-{run_id[-4:]}"


def _refuse_if_held(status: dict[str, Any], run_id: str) -> None:
    """Raise if another live process is recorded as writing this run.

    Two writers of one run save over each other's checkpoints. The launcher refuses
    this itself; a script started without it is refused here.
    """
    if status.get("pid") == os.getpid() or not run_being_written(status):
        return
    raise RuntimeError(
        f"run {run_id} is being written by another process on this machine; stop it "
        "(tt stop) or wait for it to end before starting or resuming the run here"
    )


# How long a start waits for another start in the same run directory.
CLAIM_WAIT_S = 10.0


@contextmanager
def _start_claim(root: Path) -> Iterator[None]:
    """One start at a time in a run directory, whether or not it is in a store.

    Two processes that both read "nobody writes this run" would both go on to write it.
    The few lines between reading the status and writing the claim are done holding the
    operating system's lock on a file in the directory. The lock goes when its process
    does, so a start that was killed leaves nothing to wait for or to judge by its age.
    """
    mark = root / ".starting"
    deadline = time.monotonic() + CLAIM_WAIT_S
    fd = None
    while True:
        try:
            fd = os.open(mark, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            # Windows refuses for a moment while another start removes the file. A start
            # that went on without the lock then would be a second writer, so it waits,
            # and gives up when the file cannot be had at all: a directory that takes no
            # file could not hold a run either.
            fd, taken = None, False
        else:
            taken = _try_lock(fd)
        if taken is None:
            break  # a file system without locks: the file is still removed afterwards
        if taken:
            # The holder before removed the file as it let go. A lock had on that removed
            # file excludes nobody who comes later and makes a new one, so it is given up.
            # Windows does not remove a file that is open, so there it is always the same.
            try:
                current = os.name == "nt" or os.path.samestat(os.fstat(fd), os.stat(mark))
            except OSError:
                current = False
            if current:
                break
            _unlock(fd)
        if fd is not None:
            os.close(fd)
            fd = None
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"another process is starting a run in {root.name}, or the directory "
                "cannot be written; try again shortly"
            )
        time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            if os.name == "nt":
                os.close(fd)
                fd = None
            try:
                mark.unlink()
            except OSError:
                pass  # another start has it open by now, and removes it in its turn
            if fd is not None:
                os.close(fd)


def init(*args: Any, **kwargs: Any) -> Run | NullRun:
    global _active, _starting, _starting_run
    try:
        return _init(*args, **kwargs)
    except BaseException as exc:
        # Stopped half-way, by an error or by a cell being interrupted: the process may
        # live on (a notebook's does), and the run it claimed must not stay held by it.
        claimed, _starting = _starting, None
        run, _starting_run = _starting_run, None
        failure = {"type": type(exc).__name__, "message": "the run did not finish starting"}
        if run is not None:
            # It may have threads running and files open. Closed, it lets go of them, and it
            # is no longer the run a second `init` would hand back. Under the launcher the
            # status is the supervisor's to write, and only the closing is done here.
            try:
                run._abort_start(failure, record=claimed is not None)
            except Exception:  # noqa: BLE001 - the error that stopped the start is the one raised
                pass
            if _active is run:
                _active = None
        if claimed is not None:
            status = read_json(claimed, {}) or {}
            if status.get("pid") == os.getpid() and status.get("state") in ("created", "running"):
                try:
                    atomic_write_json(
                        claimed,
                        {
                            **status,
                            "state": "failed",
                            "ended_at": now(),
                            "failure": failure,
                        },
                    )
                except OSError:
                    pass
        raise


def _init(
    project: str | None = None,
    config: Any = None,
    *,
    name: str | None = None,
    tags: Iterable[str] = (),
    group: str | None = None,
    question: str | None = None,
    prediction: str | None = None,
    baseline: str | None = None,
    argv: list[str] | None = None,
    timing_every: int | None = None,
    telemetry_interval: float | None = None,
) -> Run | NullRun:
    """Create a run, attach to one prepared by `tt run`, or resume one.

    `config` is a dict or dataclass of defaults. A `--config FILE` argument and
    `key=value` arguments on the command line override it; pass `argv=[]` to
    ignore the command line.
    """
    global _active, _starting, _starting_run, _worker_warned
    if multiprocessing.parent_process() is not None:
        if not _worker_warned:
            _worker_warned = True
            warn("init() called in a worker process; tracking is disabled there")
        return NullRun()
    if _active is not None and not _active._finished:
        warn("init() called twice; returning the run that is already active")
        return _active

    effective = settings.load()
    capture_settings = effective.section("capture")
    if timing_every is not None:
        capture_settings["timing_every"] = timing_every
    if telemetry_interval is not None:
        capture_settings["telemetry_interval"] = telemetry_interval
    env = os.environ
    resumed = False
    if env.get("TT_RUN_DIR"):
        root = Path(env["TT_RUN_DIR"])
        resumed = env.get("TT_RESUME") == "1"
    elif env.get("TT_RESUME_FROM"):
        root = find_run(env["TT_RESUME_FROM"]).paths.root
        resumed = True
    else:
        root = runs_dir() / new_run_id()
    paths = RunPaths(root)
    paths.ensure()
    launch = read_json(paths.launch_json, {}) or {}
    supervised = env.get("TT_SUPERVISED") == "1"
    if not supervised:
        # Asked and claimed in one step, and under the lock a cleanup holds while it reads
        # a run's state: of two processes started on one run, one is refused, and a run
        # that is resumed is seen as running from here on. Written before the file that
        # makes a new directory a run: gathering the provenance takes seconds, and until
        # the status is there nothing would say that a process is writing here. A status
        # left by a process that died is taken over.
        with run_lock_if_free(root), _start_claim(root):
            left = read_json(paths.status_json, {}) or {}
            _refuse_if_held(left, paths.run_id)
            _starting = paths.status_json
            resuming = resumed and bool(read_json(paths.run_json))
            atomic_write_json(
                paths.status_json,
                {
                    # Not an earlier session's host: with host details off none is written
                    # here, and the old name would say the run is another machine's.
                    **{key: value for key, value in left.items() if key != "host"},
                    "state": "running" if resuming else "created",
                    "pid": os.getpid(),
                    # There is no supervisor now, whatever an earlier session had. Its id
                    # beside this session's time could pass for a program given it since.
                    "supervisor_pid": None,
                    "session_started_at": now(),
                    **({"host": socket.gethostname()} if capture_settings["host_details"] else {}),
                },
            )

    warned: set[str] = set()
    default_config = effective.get("run.config")
    if default_config:
        try:
            config, _ = resolve_config(config, ["--config", default_config], warned=warned)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            warn(f"run.config could not be loaded ({type(exc).__name__}); ignored")
            default_config = None
    resolved, sources = resolve_config(
        config, sys.argv[1:] if argv is None else argv, warned=warned
    )
    if default_config:
        sources["project_config"] = prov.bare_name(default_config)
    if not capture_settings["host_details"]:
        sources["config_file"] = prov.bare_name(sources["config_file"])

    existing = read_json(paths.run_json) if resumed else None
    if existing:
        meta = existing
    else:
        meta = {
            "schema_version": SCHEMA_VERSION,
            "id": paths.run_id,
            "name": name or _default_name(launch, paths.run_id),
            # An explicit `tt run --project` wins over the script's own choice.
            "project": launch.get("project")
            or project
            or effective.get("project")
            or Path.cwd().name,
            "group": launch.get("group") or group,
            "tags": sorted({*tags, *launch.get("tags", [])}),
            "created": launch.get("created") or now(),
            "question": launch.get("question") or question,
            "prediction": launch.get("prediction") or prediction,
            "baseline": launch.get("baseline") or baseline,
            "instrumented": True,
            "launcher": bool(launch),
        }
        meta = record_value(meta, warned)
        atomic_write_json(paths.run_json, meta)
        recorded_config = redact(resolved)
        if not capture_settings["host_details"]:
            # A dataset's location says as much about a machine as its user name.
            from ..store.shareable import without_paths

            recorded_config = without_paths(recorded_config)
            sources = without_paths(sources)
        atomic_write_json(paths.config_json, recorded_config)
        # `capture()` records the command line with credential values replaced,
        # and `redact()` does the same for the overrides taken from it.
        provenance, patch = prov.capture(effective=effective)
        provenance["settings"]["capture"] = capture_settings
        provenance["config_sources"] = redact(sources)
        if launch.get("environment"):
            # The kind and name are fit to share. The directory, interpreter or
            # manifest behind them is a local path and stays in the `local` block.
            provenance["environment"]["launched_as"] = prov.launched_as(launch["environment"])
            if "local" in provenance:
                provenance["local"]["launched_as"] = launch["environment"]
        atomic_write_json(paths.provenance_json, provenance)
        try:
            from ..store.regions import snapshot

            grid = snapshot(effective.section("energy"), now())
            if grid is not None and not paths.grid_json.exists():
                if grid["settings"].get("live"):
                    from ..store.grid import cached_start

                    at_start = cached_start(grid, grid["created_at"])
                    if at_start is not None:
                        grid["mix"]["at_start"] = at_start
                atomic_write_json(paths.grid_json, grid)
        except Exception as exc:
            warn(f"could not record grid: {type(exc).__name__}")
        if patch:
            atomic_write_text(paths.artifacts_dir / "dirty.patch", patch)

    settings.register_project(meta["project"], effective)
    run = Run(
        paths,
        meta,
        resolved,
        supervised=supervised,
        resumed=bool(existing),
        timing_every=capture_settings["timing_every"],
        telemetry_interval=capture_settings["telemetry_interval"],
        capture=capture_settings,
        checkpoints=effective.section("checkpoints"),
    )
    run._warned.update(warned)
    # Under the lock a cleanup holds while it reads a run's state and deletes from it: a
    # run that is resumed is either seen as running or not touched until it is.
    with run_lock_if_free(root):
        previous = read_json(paths.status_json, {}) or {}
        if not supervised:
            # The claim was made above; this holds only if something wrote over it since.
            _refuse_if_held(previous, paths.run_id)
        # Under the launcher too: the threads and the place as the active run are this
        # process's own to give up, whoever writes the status.
        _starting_run = run
        run._write_status(
            state="running",
            pid=os.getpid(),
            **({"host": socket.gethostname()} if capture_settings["host_details"] else {}),
            started_at=previous.get("started_at") or now(),
            session_started_at=now(),
            # Without the launcher there is no supervisor now, whatever an earlier session had,
            # and nothing else would replace that session's exit code. Under the launcher the
            # exit code is the supervisor's to write: a reader waits for it to appear.
            **({} if supervised else {"supervisor_pid": None}),
            **({"exit_code": None} if not supervised and "exit_code" in previous else {}),
            # The earlier session's, and only this one's own ending would replace it: a
            # resumed run that was killed was listed at the step it had been resumed from.
            # Where none is recorded, readers take the last point logged.
            **({"last_step": None} if "last_step" in previous else {}),
            ended_at=None,
            failure=None,
            supervised=supervised,
            resumes=run.session,
        )
        if existing:
            # The checkpoints were listed before the lock was had, and a cleanup that held
            # it may have removed some. From here on the run is seen as running.
            run.checkpoints.reload()
    # Persist the counter before emitting any timing, including after a crash.
    stored = read_json(paths.provenance_json, {}) or {}
    sessions = list(stored.get("backend_sessions") or [])
    sessions.append(
        {
            "session": run.session,
            "backend": None,
            "requested": env.get("TT_BACKEND") or launch.get("backend"),
        }
    )
    run._amend_provenance("backend_sessions", sessions)
    if existing:
        # A stop request left over from the previous session must not stop this one. Under
        # the launcher it has been removed already, before this process began, and one that
        # is here now was made for this session: a time limit that ran out during imports.
        if not supervised:
            cancel_stop(paths.stop_file)
        latest = run.checkpoints.latest_step()
        run.resume_step = latest
        from_step = latest if latest is not None else 0
        run._step = from_step
        checkpoint_fields = {}
        if latest is not None:
            checkpoint_fields["checkpoint_t"] = run.checkpoints.entries()[-1]["t"]
        run.event("resume", from_step=from_step, checkpoint=latest is not None, **checkpoint_fields)
        run._resume_logged = True
        stored = read_json(paths.provenance_json, {}) or {}
        original = stored.get("environment") or {}
        current = prov.environment_info()
        if original.get("fingerprint") and current["fingerprint"] != original["fingerprint"]:
            history = list(stored.get("environment_history") or [])
            history.append(
                {k: current.get(k) for k in ("kind", "name", "python", "fingerprint")}
                | {"t": now()}
            )
            run._amend_provenance("environment_history", history)
            run.event("environment_changed", previous=original.get("name"), current=current["name"])
        original_config = read_json(paths.config_json)
        compared = redact(resolved)
        if not capture_settings["host_details"]:
            # As it was stored. Compared with its paths, every path in the config would
            # read as a change, and the event would carry the directories the setting
            # is there to keep out.
            from ..store.shareable import without_paths

            compared = without_paths(compared)
        if isinstance(original_config, dict):
            original_config = flatten(original_config)
            current_config = flatten(compared)
            changes = {
                key: {"stored": original_config.get(key), "new": current_config.get(key)}
                for key in sorted(original_config.keys() | current_config.keys())
                if key not in original_config
                or key not in current_config
                or original_config[key] != current_config[key]
            }
            if changes:
                run.event("config_changed_on_resume", changes=changes, from_step=from_step)
    else:
        run.event("run_start", name=meta["name"], project=meta["project"])
    if sources["unknown_keys"]:
        run.event("config_unknown_keys", keys=sources["unknown_keys"])

    _active = run
    _install_excepthook()
    atexit.register(run._finish_at_exit)
    run._start()
    run.callbacks.emit("on_run_start", {"run": run})
    # Only now has it started: a failure up to here closes the run as failed.
    _starting = _starting_run = None
    return run


def _xpu_in_use() -> bool:
    """True when the active run uses XPU or explicitly requests it."""
    if _active is not None:
        backend_name = getattr(_active, "_backend_name", None)
        if backend_name is None:
            provenance = read_json(_active.paths.provenance_json, {}) or {}
            backend_name = (provenance.get("backend") or {}).get("backend")
        if backend_name is not None:
            return backend_name == "xpu"
    config = (getattr(_active, "config", None) or {}) if _active is not None else {}
    requested = os.environ.get("TT_BACKEND") or config.get("backend")
    if requested and requested != "auto":
        return requested == "xpu"
    return False


def seed_everything(seed: int) -> list[str]:
    """Seed Python, and NumPy and PyTorch if they are installed. Records it on the run."""
    import random

    random.seed(seed)
    seeded = ["random"]
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        numpy.random.seed(seed)
        seeded.append("numpy")
    torch = sys.modules.get("torch")
    if torch is not None:
        # torch.manual_seed also dispatches to XPU, even for a CPU run.
        torch.random.default_generator.manual_seed(seed)
        seeded.append("torch")
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            seeded.append("torch.cuda")
        try:
            xpu = getattr(torch, "xpu", None) if _xpu_in_use() else None
            if xpu is not None and xpu.is_available():
                seed_xpu = getattr(xpu, "manual_seed_all", None) or getattr(
                    xpu, "manual_seed", None
                )
                if callable(seed_xpu):
                    seed_xpu(seed)
                    seeded.append("torch.xpu")
        except Exception:  # noqa: BLE001 - seeding the rest must not be lost to this
            warn("could not seed torch.xpu random generator")
        try:
            backends_mps = getattr(getattr(torch, "backends", None), "mps", None)
            if backends_mps is not None and backends_mps.is_available():
                torch.mps.manual_seed(seed)
                seeded.append("torch.mps")
        except Exception:  # noqa: BLE001 - seeding the rest must not be lost to this
            warn("could not seed torch.mps random generator")
    if _active is not None:
        _active.record_seed(seed, seeded)
    return seeded


# The public name keeps the signature and the words of the function that does the work,
# and its own name: pickle finds a function by it.
init = functools.update_wrapper(init, _init, assigned=("__module__", "__doc__", "__annotations__"))
