"""The index database: a rebuildable cache over run directories.

Run directories are the source of truth. This module tails them by polling
byte offsets, which behaves the same on Windows and Linux and restarts
cleanly, and keeps a SQLite database for the queries the dashboard needs at
scale: the run list and metric series. `tt reindex` deletes and rebuilds it.
See ARCHITECTURE.md §12.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .._util import decode_number, private_mkdir, read_jsonl_from, when_free
from ..paths import ensure_store, index_path, runs_dir
from ..sdk.config import flatten
from ..store.compare import SUMMARY_VERSION
from ..store.layout import TERMINAL_STATES
from ..store.reader import RunReader, drop_superseded, is_run_dir
from ..store.summary import summarize
from .dashboard import DashboardReader

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, project TEXT, name TEXT, state TEXT, created REAL,
    archived INTEGER, signature TEXT, row_json TEXT
);
CREATE TABLE IF NOT EXISTS points (run_id TEXT, key TEXT, step INTEGER, t REAL, value REAL);
CREATE INDEX IF NOT EXISTS points_idx ON points(run_id, key, step);
CREATE TABLE IF NOT EXISTS system_points (run_id TEXT, key TEXT, t REAL, value REAL);
CREATE INDEX IF NOT EXISTS system_idx ON system_points(run_id, key, t);
CREATE TABLE IF NOT EXISTS offsets (
    run_id TEXT, file TEXT, offset INTEGER, PRIMARY KEY (run_id, file)
);
"""

_FINITE = "value BETWEEN -1e308 AND 1e308"


def _number(raw: Any) -> float | None:
    """A stored metric value as a float, or None if it is not a number."""
    value = decode_number(raw)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except OverflowError:  # an integer too large for a float, from a crafted record
        return None


def _records_before(path: Path, end: int) -> list[Any]:
    """The complete records in the first `end` bytes of a JSON-lines file.

    `end` is an offset that `read_jsonl_from` returned, so it falls on a line
    boundary. Lines that do not parse are skipped, as that function skips them.
    Only the scalars file is read here, at any depth, as `RunReader.scalars()`
    reads it: a point's numbers are all that is kept.
    """
    if end <= 0:
        return []
    try:
        with when_free(open, path, "rb") as handle:
            data = handle.read(end)
    except OSError:
        return []
    records = []
    for raw in data.split(b"\n"):
        raw = raw.strip()
        if not raw:
            continue
        try:
            records.append(json.loads(raw))
        except (ValueError, RecursionError):
            continue
    return records


def _json_safe(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def downsample(xs: list[float], ys: list[float | None], max_points: int) -> tuple[list, list]:
    """Reduce a series by keeping the minimum and maximum of each bucket.

    Unlike averaging or striding, this keeps spikes and divergences visible.
    Buckets that contain a gap (None) keep one None so lines still break there.
    """
    count = len(xs)
    if max_points <= 0 or count <= max_points:
        return xs, ys
    buckets = max(1, max_points // 2)
    size = count / buckets
    out_x: list[float] = []
    out_y: list[float | None] = []
    for index in range(buckets):
        start, end = int(index * size), min(count, int((index + 1) * size))
        if start >= end:
            continue
        chunk = [(ys[i], i) for i in range(start, end)]
        present = [(y, i) for y, i in chunk if y is not None]
        if not present:
            out_x.append(xs[start])
            out_y.append(None)
            continue
        low, high = min(present), max(present)
        picks = sorted({low[1], high[1]})
        if len(present) < len(chunk):
            gap = next(i for y, i in chunk if y is None)
            picks = sorted({*picks, gap})
        for i in picks:
            out_x.append(xs[i])
            out_y.append(ys[i])
    return out_x, out_y


# SQLite stores a 64-bit integer; a step beyond that cannot be a training step.
_MAX_STEP = 2**62


def _step_time_metrics(record: Any, *, system: bool = False) -> tuple[int, float, dict] | None:
    """A scalar or system record as (step, time, metrics), or None if it is not one."""
    if not isinstance(record, dict):
        return None
    metrics = record.get("m")
    if not isinstance(metrics, dict):
        return None
    step = 0 if system else record.get("step")
    t = _json_safe(_number(record.get("t")))
    # int(True) and float("1") would turn unrecorded coordinates into real points.
    if type(step) is not int or abs(step) > _MAX_STEP or t is None:
        return None
    return step, t, metrics


class Indexer:
    """Keeps the SQLite index in step with the run directories."""

    def __init__(self, home: Path | None = None, db_path: Path | None = None) -> None:
        self.home = home
        self.db_path = Path(db_path) if db_path else index_path(home)
        ensure_store(home)
        private_mkdir(self.db_path.parent)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)
        self._db.commit()
        self._polls = 0

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # --- ingestion -----------------------------------------------------------

    def rebuild(self) -> int:
        """Drop everything and re-read every run directory."""
        with self._lock:
            for table in ("runs", "points", "system_points", "offsets"):
                self._db.execute(f"DELETE FROM {table}")
            self._db.commit()
        self.poll(full=True)
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]

    def _signature(self, reader: RunReader) -> str:
        paths = reader.paths
        parts = []
        for path in (
            paths.status_json,
            paths.declarations_json,
            paths.run_json,
            paths.scalars,
            paths.system,
            paths.events,
            paths.annotations,
            paths.timing,
            paths.provenance_json,
            paths.checkpoint_manifest,
            paths.artifact_manifest,
            paths.stop_file,
        ):
            try:
                stat = path.stat()
                parts.append(f"{stat.st_size}:{stat.st_mtime_ns}")
            except OSError:
                parts.append("-")
        # The summary version is part of the signature, so a row summarised by
        # older code is built again even though the run's files are unchanged.
        return f"v{SUMMARY_VERSION}|" + "|".join(parts)

    def _offset(self, run_id: str, name: str) -> int:
        row = self._db.execute(
            "SELECT offset FROM offsets WHERE run_id=? AND file=?", (run_id, name)
        ).fetchone()
        return row[0] if row else 0

    def _set_offset(self, run_id: str, name: str, offset: int) -> None:
        self._db.execute(
            "INSERT INTO offsets(run_id, file, offset) VALUES(?,?,?) "
            "ON CONFLICT(run_id, file) DO UPDATE SET offset=excluded.offset",
            (run_id, name, offset),
        )

    def _ingest(self, reader: RunReader, known: tuple | None) -> list[dict[str, Any]]:
        """Read whatever is new for one run. Returns messages for live clients."""
        run_id = reader.id
        signature = self._signature(reader)
        state = reader.state()
        if (
            known is not None
            and known[0] == signature
            and known[1] == state
            and state in TERMINAL_STATES
        ):
            return []
        messages: list[dict[str, Any]] = []

        truncated = set()
        for name, path, table in (
            ("events", reader.paths.events, None),
            ("scalars", reader.paths.scalars, "points"),
            ("system", reader.paths.system, "system_points"),
        ):
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                size = 0
            if size < self._offset(run_id, name):
                truncated.add(name)
                self._set_offset(run_id, name, 0)
                if table:
                    self._db.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))

        events, offset = read_jsonl_from(reader.paths.events, self._offset(run_id, "events"))
        events = [event for event in events if isinstance(event, dict)]
        self._set_offset(run_id, "events", offset)
        if events:
            messages.append({"type": "events", "run": run_id, "records": events})

        scalar_offset = self._offset(run_id, "scalars")
        scalars, offset = read_jsonl_from(reader.paths.scalars, scalar_offset, any_depth=True)
        self._set_offset(run_id, "scalars", offset)
        # Live clients are sent only what this ingest read for the first time.
        fresh = {id(record) for record in scalars}
        if truncated & {"events", "scalars"} or any(
            event.get("type") in ("resume", "resume_aborted") for event in events
        ):
            # A resume decides which earlier points still count, and that rule
            # is the reader's (`drop_superseded`), not a second copy in SQL. The
            # run's points are built again from the bytes up to the offset
            # stored above: the index then holds what `RunReader.scalars()`
            # returns, and a point that arrives meanwhile is not counted twice.
            self._db.execute("DELETE FROM points WHERE run_id=?", (run_id,))
            earlier = _records_before(reader.paths.scalars, scalar_offset)
            scalars = drop_superseded(
                [record for record in earlier + scalars if isinstance(record, dict)],
                reader.events(),
            )
        if scalars:
            rows, clean = [], []
            for record in scalars:
                shaped = _step_time_metrics(record)
                if shaped is None:
                    continue  # not a point: an imported or pulled file can hold anything
                step, t, metrics = shaped
                values = {}
                for key, raw in metrics.items():
                    value = _number(raw)
                    if value is None:
                        continue
                    stored = None if math.isnan(value) else value
                    rows.append((run_id, key, step, t, stored))
                    values[key] = _json_safe(value)
                if id(record) in fresh:
                    clean.append({"step": step, "t": t, "m": values})
            self._db.executemany("INSERT INTO points VALUES(?,?,?,?,?)", rows)
            if clean:
                messages.append({"type": "scalars", "run": run_id, "records": clean})

        system, offset = read_jsonl_from(reader.paths.system, self._offset(run_id, "system"))
        self._set_offset(run_id, "system", offset)
        if system:
            rows, clean = [], []
            for record in system:
                shaped = _step_time_metrics(record, system=True)
                if shaped is None:
                    continue
                _, t, metrics = shaped
                values = {}
                for key, raw in metrics.items():
                    value = _number(raw)
                    if value is not None and math.isfinite(value):
                        rows.append((run_id, key, t, value))
                        values[key] = value
                clean.append({"t": t, "m": values})
            self._db.executemany("INSERT INTO system_points VALUES(?,?,?,?)", rows)
            messages.append({"type": "system", "run": run_id, "records": clean})

        row = self._build_row(reader, state)
        # SQLite cannot hold a list or a whole number of 400 digits, and a bundle's run.json can
        # put either where the project or the name belongs: the index keeps text or nothing.
        project, name = (
            value if isinstance(value, str) else None
            for value in (row.get("project"), row.get("name"))
        )
        self._db.execute(
            "INSERT INTO runs(id, project, name, state, created, archived, signature, row_json) "
            "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET project=excluded.project, "
            "name=excluded.name, state=excluded.state, created=excluded.created, "
            "archived=excluded.archived, signature=excluded.signature, row_json=excluded.row_json",
            (
                run_id,
                project,
                name,
                state,
                # Runs are listed in this order; anything but a finite number sorts last.
                _json_safe(_number(row.get("created"))),
                int(bool(row.get("archived"))),
                signature,
                json.dumps(row, default=str),
            ),
        )
        messages.append({"type": "run", "run": run_id, "row": row})
        return messages

    def _metric_summaries(self, run_id: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for key, count, low, high, mean in self._db.execute(
            f"SELECT key, COUNT(*), MIN(value), MAX(value), AVG(value) FROM points "
            f"WHERE run_id=? AND {_FINITE} GROUP BY key",
            (run_id,),
        ):
            out[key] = {"count": count, "min": low, "max": high, "mean": mean}
        for key, value, step in self._db.execute(
            "SELECT key, value, step FROM points WHERE rowid IN "
            "(SELECT MAX(rowid) FROM points WHERE run_id=? GROUP BY key)",
            (run_id,),
        ):
            entry = out.setdefault(key, {"count": 0})
            entry["last"] = _json_safe(value)
            entry["last_step"] = step
        return out

    def _build_row(self, reader: RunReader, state: str) -> dict[str, Any]:
        row = summarize(reader)
        row["state"] = state
        row["params"] = flatten(reader.config())
        row["metrics"] = self._metric_summaries(reader.id)
        return row

    def poll(self, full: bool = False) -> list[dict[str, Any]]:
        """Pick up changes. Finished runs are re-checked less often than live ones."""
        self._polls += 1
        check_all = full or self._polls % 5 == 1
        messages: list[dict[str, Any]] = []
        root = runs_dir(self.home)
        with self._lock:
            known = {
                row[0]: (row[1], row[2])
                for row in self._db.execute("SELECT id, signature, state FROM runs")
            }
            present: set[str] = set()
            if root.is_dir():
                for entry in sorted(root.iterdir()):
                    if not is_run_dir(entry):
                        continue
                    present.add(entry.name)
                    previous = known.get(entry.name)
                    if previous and previous[1] in TERMINAL_STATES and not check_all:
                        continue
                    # A run that fails part of the way in keeps nothing from this poll: its
                    # file offsets would otherwise move past points that were never stored.
                    self._db.execute("SAVEPOINT one_run")
                    try:
                        messages += self._ingest(DashboardReader(entry), previous)
                        self._db.execute("RELEASE one_run")
                    except (
                        OSError,
                        ValueError,
                        TypeError,
                        AttributeError,
                        OverflowError,
                        LookupError,
                        RecursionError,
                        sqlite3.Error,
                    ) as exc:
                        # One run's files were not written by this program alone: a bundle or
                        # a pull can bring any JSON, nested as deep as it likes. A run that
                        # cannot be read is reported and the rest are still indexed, so the
                        # server always starts.
                        self._db.execute("ROLLBACK TO one_run")
                        self._db.execute("RELEASE one_run")
                        messages.append({"type": "error", "run": entry.name, "error": repr(exc)})
            if check_all:
                for run_id in set(known) - present:
                    for table in ("points", "system_points", "offsets"):
                        self._db.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))
                    self._db.execute("DELETE FROM runs WHERE id=?", (run_id,))
                    messages.append({"type": "removed", "run": run_id})
            self._db.commit()
        return messages

    # --- queries -------------------------------------------------------------

    def rows(
        self,
        project: str | None = None,
        state: str | None = None,
        query: str | None = None,
        include_archived: bool = False,
        limit: int = 200,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """One page of run rows, newest first, and the number of rows that match.

        Runs are ordered by the time they recorded as `created`. A run id has
        a resolution of one second and ends in random characters, so it only
        decides between runs created at the same instant, or with no time.
        """
        where, params = [], []
        if project:
            where.append("project=?")
            params.append(project)
        if state:
            where.append("state=?")
            params.append(state)
        if not include_archived:
            where.append("archived=0")
        if query:
            where.append("(id LIKE ? OR name LIKE ? OR row_json LIKE ?)")
            params += [f"%{query}%"] * 3
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        with self._lock:
            total = self._db.execute(f"SELECT COUNT(*) FROM runs{clause}", params).fetchone()[0]
            found = self._db.execute(
                f"SELECT row_json FROM runs{clause} "
                "ORDER BY created DESC, id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [json.loads(row[0]) for row in found], total

    def row(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            found = self._db.execute("SELECT row_json FROM runs WHERE id=?", (run_id,)).fetchone()
        return json.loads(found[0]) if found else None

    def projects(self) -> list[dict[str, Any]]:
        with self._lock:
            found = self._db.execute(
                "SELECT project, COUNT(*), SUM(state='running'), MAX(created) FROM runs "
                "WHERE archived=0 GROUP BY project ORDER BY MAX(created) DESC"
            ).fetchall()
        return [
            {"project": p, "runs": n, "running": running or 0, "last_created": last}
            for p, n, running, last in found
        ]

    def metric_keys(self, run_id: str) -> list[str]:
        with self._lock:
            found = self._db.execute(
                "SELECT DISTINCT key FROM points WHERE run_id=? ORDER BY key", (run_id,)
            ).fetchall()
        return [row[0] for row in found]

    def series(
        self, run_id: str, keys: list[str] | None = None, max_points: int = 2000
    ) -> dict[str, dict[str, list]]:
        """`{key: {"step": [...], "t": [...], "value": [...]}}`; gaps are None."""
        out: dict[str, dict[str, list]] = {}
        with self._lock:
            for key in keys or self.metric_keys(run_id):
                found = self._db.execute(
                    "SELECT step, t, value FROM points WHERE run_id=? AND key=? "
                    "ORDER BY step, rowid",
                    (run_id, key),
                ).fetchall()
                if not found:
                    continue
                steps = [row[0] for row in found]
                values = [_json_safe(row[2]) for row in found]
                times = {row[0]: row[1] for row in found}
                steps, values = downsample(steps, values, max_points)
                out[key] = {"step": steps, "t": [times[s] for s in steps], "value": values}
        return out

    def system_series(self, run_id: str, max_points: int = 1000) -> dict[str, dict[str, list]]:
        out: dict[str, dict[str, list]] = {}
        with self._lock:
            keys = [
                row[0]
                for row in self._db.execute(
                    "SELECT DISTINCT key FROM system_points WHERE run_id=? ORDER BY key", (run_id,)
                )
            ]
            for key in keys:
                found = self._db.execute(
                    "SELECT t, value FROM system_points WHERE run_id=? AND key=? ORDER BY t",
                    (run_id, key),
                ).fetchall()
                times, values = downsample(
                    [row[0] for row in found], [row[1] for row in found], max_points
                )
                out[key] = {"t": times, "value": values}
        return out
