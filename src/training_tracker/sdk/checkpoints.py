"""Checkpoint files, their manifest, and the retention policy.

This module handles files and policy only. How a state object is turned into
bytes is a pluggable `saver`; by default `torch.save` is used when torch is
already loaded in the process, and `pickle` otherwise. See ARCHITECTURE.md §15.
"""

from __future__ import annotations

import math
import os
import pickle
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._util import (
    durable_replace,
    now,
    private_mkdir,
    read_jsonl,
    safe_join,
    sha256_file,
    sync_not_offered,
    warn,
)
from ..store import retention
from ..store.writer import JsonlWriter

Saver = Callable[[Any, Path], None]


def _default_saver() -> tuple[Saver, str]:
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "save"):
        return (lambda state, path: torch.save(state, path)), ".pt"

    def save_pickle(state: Any, path: Path) -> None:
        with open(path, "wb") as handle:
            pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return save_pickle, ".pkl"


def _replace(tmp: Path, final: Path, retries: int = 40, delay: float = 0.05) -> None:
    for attempt in range(retries):
        try:
            os.replace(tmp, final)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


class CheckpointManager:
    """Writes checkpoints atomically and keeps disk use bounded.

    Retention keeps the last `keep_last` checkpoints plus the best one by
    `best_metric`, if a metric is named. `keep_every=N` also keeps every Nth
    save, and `keep_improved` each checkpoint that was the best so far when it
    was saved. `keep_last=0` keeps everything. The rule is in `store/retention.py`.
    """

    def __init__(
        self,
        directory: Path,
        on_event: Callable[..., None] | None = None,
        keep_last: int = 3,
        best_metric: str | None = None,
        mode: str = "min",
        keep_every: int = 0,
        keep_improved: bool = False,
    ) -> None:
        self.directory = Path(directory)
        self.manifest_path = self.directory / "manifest.jsonl"
        self._warned_unsynced = False
        self._manifest = JsonlWriter(self.manifest_path, durable=True, mend=True)
        self._on_event = on_event
        self.keep_last = keep_last
        self.best_metric = best_metric
        self.mode = mode
        self.keep_every = max(0, int(keep_every))
        self.keep_improved = bool(keep_improved)
        # Every save the manifest records, deleted ones included: which save was the Nth and
        # which improved on the ones before it is read from this. A long run's manifest has
        # thousands of lines, so the three uses here share one reading of it.
        records = read_jsonl(self.manifest_path)
        self._history: list[dict[str, Any]] = retention.saves(records)
        self._damaged: list[dict[str, Any]] = []
        self._entries: list[dict[str, Any]] = self._load(records)
        self._sync_warned = False
        for entry in self._damaged:
            latest = self.latest()
            continuation = latest.name if latest else "no intact checkpoint"
            warn(
                f"checkpoint {entry['file']} is {entry['size_found']} bytes, recorded as "
                f"{entry['size']}: skipped (the machine may have stopped while it was being "
                f"written); continuing from {continuation}"
            )
            if self._on_event is not None:
                self._on_event(
                    "checkpoint_damaged",
                    file=entry["file"],
                    step=entry.get("step"),
                    recorded_size=entry["size"],
                    size_found=entry["size_found"],
                )
        self._recorded_policy: dict[str, Any] | None = None
        self._recency_warned = any(r.get("recency_warning") for r in records if isinstance(r, dict))

    def configure(
        self,
        keep_last: int | None = None,
        best_metric: str | None = None,
        mode: str | None = None,
        keep_every: int | None = None,
        keep_improved: bool | None = None,
    ) -> CheckpointManager:
        """Change the retention policy. Returns self so calls can be chained."""
        if keep_last is not None:
            self.keep_last = keep_last
        if keep_every is not None:
            if keep_every < 0:
                raise ValueError("keep_every must be 0 or more")
            self.keep_every = int(keep_every)
        if keep_improved is not None:
            self.keep_improved = bool(keep_improved)
        if best_metric is not None:
            self.best_metric = best_metric
        if mode is not None:
            if mode not in ("min", "max"):
                raise ValueError("mode must be 'min' or 'max'")
            self.mode = mode
        return self

    # --- reading -------------------------------------------------------------

    def _load(self, records: list[Any] | None = None) -> list[dict[str, Any]]:
        # A resumed run may have been imported, so the manifest is not trusted:
        # an entry is kept only if its file is inside this directory.
        entries: dict[str, dict[str, Any]] = {}
        for record in read_jsonl(self.manifest_path) if records is None else records:
            if not isinstance(record, dict):
                continue
            if "deleted" in record:
                if isinstance(record["deleted"], str):
                    entries.pop(record["deleted"], None)
                continue
            path = safe_join(self.directory, record.get("file"))
            if path is not None and path.is_file():
                entries[record["file"]] = record
        intact = []
        for entry in entries.values():
            path = safe_join(self.directory, entry["file"])
            if path is None:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue  # removed since it was seen, by a cleanup for one
            if "size" in entry and size != entry["size"]:
                self._damaged.append({**entry, "size_found": size})
            else:
                intact.append(entry)
        return sorted(intact, key=lambda r: (r.get("step", 0), r.get("t", 0.0)))

    def reload(self) -> None:
        """Look at the directory again: a cleanup may have removed files since the first look."""
        self._damaged = []
        self._entries = self._load()

    def damaged(self) -> list[dict[str, Any]]:
        """Recorded checkpoints excluded because their sizes differ, with size_found."""
        return list(self._damaged)

    def entries(self) -> list[dict[str, Any]]:
        """Existing checkpoints, oldest first."""
        return list(self._entries)

    def latest(self) -> Path | None:
        """Path of the newest checkpoint, or None."""
        return self.directory / self._entries[-1]["file"] if self._entries else None

    def latest_step(self) -> int | None:
        return self._entries[-1]["step"] if self._entries else None

    def _best_entry(self) -> dict[str, Any] | None:
        scored = [(retention.score(e, self.best_metric), e) for e in self._entries]
        scored = [(s, e) for s, e in scored if s is not None]
        if not scored:
            return None
        pick = min if self.mode == "min" else max
        return pick(scored, key=lambda pair: pair[0])[1]

    def best(self) -> Path | None:
        """Path of the best checkpoint by `best_metric`, or None."""
        entry = self._best_entry()
        return self.directory / entry["file"] if entry else None

    # --- writing -------------------------------------------------------------

    def save(
        self,
        state: Any,
        step: int,
        metrics: dict[str, float] | None = None,
        saver: Saver | None = None,
        suffix: str | None = None,
    ) -> Path:
        """Write a checkpoint for `step` and apply the retention policy.

        The file is written under a temporary name and renamed into place, so
        a process crash leaves no truncated file under the final name. File data
        and, on POSIX, the directory entry are synced before recording the save
        to protect against a machine stop where the file system supports it.
        """
        default_saver, default_suffix = _default_saver()
        saver = saver or default_saver
        suffix = suffix or default_suffix
        name = f"step-{int(step):09d}{suffix}"
        if "/" in name or "\\" in name or safe_join(self.directory, name) is None:
            # Readers refuse such a name (a path, or an ending Windows drops), so the
            # checkpoint would be written and never found.
            raise ValueError(f"checkpoint suffix {suffix!r} does not make a plain file name")
        private_mkdir(self.directory)
        final = self.directory / name
        tmp = self.directory / f".{name}.{os.getpid()}.tmp"
        try:
            saver(state, tmp)
            error = durable_replace(tmp, final, _replace)
            if error is not None and not self._sync_warned:
                self._sync_warned = True
                warn(f"checkpoint sync failed; may not survive a power cut: {error}")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

        clean = {}
        for key, value in (metrics or {}).items():
            # A script passes the same values it logs: a 0-d tensor or a NumPy scalar is a
            # number. Dropped, the best checkpoint could not be told and would be pruned.
            if not isinstance(value, (int, float)) and hasattr(value, "item"):
                try:
                    value = value.item()
                except (TypeError, ValueError, RuntimeError):
                    continue
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                clean[str(key)] = float(value)
        entry = {
            "file": name,
            "step": int(step),
            "t": now(),
            "size": final.stat().st_size,
            "sha256": sha256_file(final),
            "metrics": clean,
        }
        self._record_policy()
        self._manifest.write(entry)
        if self._manifest.written:
            # Counted only once the manifest names it. Counted regardless, a checkpoint no
            # reader can find could be the one kept as best while a real one is removed.
            self._entries = [e for e in self._entries if e["file"] != name] + [entry]
            self._entries.sort(key=lambda r: (r["step"], r["t"]))
            self._history.append(entry)
            # The new file must be known to be on the disk as well as its line: an older
            # checkpoint removed on the strength of either alone could be the last one.
            if self._manifest.synced and (error is None or sync_not_offered(error)):
                self._prune()
            elif not self._warned_unsynced:
                # Written but not known to be on the disk: after a power cut the line could
                # be gone while a deletion made on its strength is not.
                self._warned_unsynced = True
                warn(
                    "the new checkpoint is not known to be on the disk; older checkpoints are "
                    "kept until a save is"
                )
        else:
            # The new file is on disk but the manifest does not name it, so a later reader
            # cannot find it. Removing older checkpoints now could leave none it can use.
            warn("the checkpoint manifest could not be written; older checkpoints are kept")
        if self._on_event is not None:
            self._on_event("checkpoint", step=int(step), file=name, size=entry["size"])
        return final

    def _record_policy(self) -> None:
        """Note in the manifest how this run chooses the checkpoints it keeps.

        A script can change the policy with `configure()` after the run's
        settings were recorded. `tt gc` reads the last such note, so that the
        checkpoint it treats as best is the one the script treated as best.
        """
        policy = self._policy()
        if policy != self._recorded_policy:
            self._manifest.write({"policy": policy, "t": now()})
            if self._manifest.written:
                self._recorded_policy = policy

    def _policy(self) -> dict[str, Any]:
        return {
            "keep_last": self.keep_last,
            "best_metric": self.best_metric,
            "mode": self.mode,
            "keep_every": self.keep_every,
            "keep_improved": self.keep_improved,
        }

    def _prune(self) -> None:
        if self.keep_last is None or self.keep_last <= 0:
            return
        keep = retention.kept(self._entries, self._history, **self._policy())
        for entry in list(self._entries):
            if entry["file"] in keep:
                continue
            # Only ever delete inside the checkpoint directory, whatever the entry says.
            path = safe_join(self.directory, entry["file"])
            try:
                if path is not None:
                    path.unlink(missing_ok=True)
            except OSError as exc:
                warn(f"could not delete old checkpoint {entry['file']}: {exc}")
                continue
            if not self.best_metric and entry.get("metrics") and not self._recency_warned:
                message = (
                    "Checkpoints are being kept by recency only; set checkpoints.best_metric "
                    "to keep the best checkpoint as well."
                )
                # Persist the notice so resuming the run cannot repeat it.
                self._manifest.write({"recency_warning": True, "t": now()})
                self._recency_warned = True
                if self._on_event is not None:
                    self._on_event("checkpoint_recency_only", message=message)
                warn(message)
            self._entries.remove(entry)
            self._manifest.write({"deleted": entry["file"], "t": now()})
