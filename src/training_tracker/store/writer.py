"""Append-only JSONL writing."""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path
from typing import Any

from .._util import json_line, private_mkdir, sync_not_offered, warn


class JsonlWriter:
    """Buffered, thread-safe appends to one JSONL file.

    The file is opened for each flush and closed again. That keeps no handle
    open between flushes, which matters on Windows where an open handle blocks
    renaming or deleting the run directory. Each flush is a single `write`
    call in append mode, so a supervisor and a training process can both add
    lines to the same file without interleaving partial lines.
    """

    def __init__(self, path: Path, *, durable: bool = False, mend: bool = False) -> None:
        self.path = Path(path)
        # Whether a piece a crash left after the last line break is cut off before the
        # first append, instead of being closed into a line that is not a record.
        self.mend = mend
        # Whether each flush waits for the disk. For a file whose lines license a deletion:
        # after a power cut the line must be there if the deletion is.
        self.durable = durable
        self._buffer: list[str] = []
        self._lock = threading.Lock()
        self._failed = False
        # Whether the latest flush reached the file. A caller that deletes on the strength
        # of a record reads this first.
        self.written = True
        # Whether the latest flush is known to be on the disk. Always true for a writer that
        # is not durable: it never asked.
        self.synced = True
        self._first_append = True

    def append(self, obj: Any) -> None:
        try:
            line = json_line(obj)
        except (TypeError, ValueError) as exc:
            warn(f"dropped a record for {self.path.name}: {exc}")
            # Nothing of it will reach the file, and a caller about to delete on its
            # strength must be able to tell.
            self.written = self.synced = False
            return
        with self._lock:
            self._buffer.append(line)

    def flush(self) -> None:
        with self._lock:
            if not self._buffer:
                return
            payload = "\n".join(self._buffer) + "\n"
            self._buffer.clear()
        try:
            private_mkdir(self.path.parent)
            if self._first_append:
                if self.mend:
                    _cut_torn_tail(self.path)
                try:
                    with open(self.path, "rb") as existing:
                        existing.seek(0, 2)
                        if existing.tell():
                            existing.seek(-1, 2)
                            if existing.read(1) != b"\n":
                                payload = "\n" + payload
                except FileNotFoundError:
                    pass
                self._first_append = False
            with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                if self.durable:
                    handle.flush()
                    try:
                        os.fsync(handle.fileno())
                        self.synced = True
                    except OSError as exc:
                        # The line is written all the same, so it counts as written; what
                        # may not be done is to delete on its strength, and `synced` says
                        # so. A filesystem that offers no sync at all is another matter:
                        # there nothing is ever more certain than this.
                        self.synced = sync_not_offered(exc)
            self.written = True
        except OSError as exc:
            self.written = False
            self.synced = False
            # Part of the line may be in the file. The next flush looks at the file's end
            # again and starts on a new line, or its record would be joined to the broken one.
            self._first_append = True
            if not self._failed:
                self._failed = True
                warn(f"cannot write {self.path}: {exc}")

    def write(self, obj: Any) -> None:
        """Append and flush immediately. For rare records such as events."""
        self.append(obj)
        self.flush()


def _cut_torn_tail(path: Path) -> None:
    """Cut off what a crash left after a file's last line break, if it is not a record.

    Every reader passes such a piece over. Writing after it would close it with a line
    break and make it a whole line that is not JSON, which a strict reader (the cleanup
    of checkpoints) refuses to read past. A last piece that does read as a record stays.
    """
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return
        with open(path, "r+b") as handle:
            data = handle.read()
            tail = data[data.rfind(b"\n") + 1 :]
            if not tail.strip():
                return
            try:
                json.loads(tail.strip())
            except (ValueError, RecursionError):
                handle.truncate(len(data) - len(tail))
    except OSError:
        return
