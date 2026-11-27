"""The program `tt pull` runs on a remote machine. Standard library only.

It is not imported there. Its source travels on the command's standard input,
behind one line of JSON that says what to send, and a short fixed bootstrap
runs it (see `transport.BOOTSTRAP`). So the remote machine needs Python 3.8
or newer and nothing of the tracker.

What it writes to standard output is a tar stream of the changes in the
store's run directories since the last pull:

- An append-only file (`*.jsonl`, `*.log`) that grew is sent from the offset
  the request says was already copied. Metrics, events and logs are of this
  kind, so a live run costs only the bytes it added.
- Any other file is sent whole when its size or modification time changed.
- `control/` (stop requests) and symbolic links are never sent, and neither
  are checkpoints unless asked for. A request that sets `report_skipped` gets
  a last member, `tt-checkpoints-left`, counting the checkpoint files that
  stayed behind or are too big to send; an older puller never asks, so it never sees one.

Each tar member is named `RUN_ID/PATH` and carries its offset, the file's
size and its modification time in PAX headers. The request's limits bound
how much one pull may send.
"""

import io
import json
import os
import sys
import tarfile

APPEND_ONLY = (".jsonl", ".log")
NEVER_SENT = ("control",)
LEFT_MEMBER = "tt-checkpoints-left"


def _changes(run_dir, known, checkpoints, max_file_bytes, left=None):
    """`(relative path, path, offset, size, mtime_ns)` for each file to send."""
    out = []
    for dirpath, dirnames, filenames in os.walk(run_dir, followlinks=False):
        rel_dir = os.path.relpath(dirpath, run_dir)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not os.path.islink(os.path.join(dirpath, name))
            and not (rel_dir == "." and name in NEVER_SENT)
        )
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            rel = name if rel_dir == "." else rel_dir.replace(os.sep, "/") + "/" + name
            if os.path.islink(path):
                continue
            is_checkpoint = rel.startswith("checkpoints/") and not rel.endswith(".jsonl")
            if is_checkpoint and not checkpoints and left is None:
                continue
            try:
                stat = os.stat(path)
            except OSError:
                continue
            size, mtime = stat.st_size, stat.st_mtime_ns
            if is_checkpoint and left is not None:
                if size > max_file_bytes:  # even `--checkpoints` cannot bring this one home
                    left["too_big"] += 1
                elif not checkpoints and rel not in known:  # a copy made earlier is not left
                    left["bytes"] += size
                    left["files"] += 1
            if is_checkpoint and not checkpoints:
                continue
            if size > max_file_bytes:
                continue
            previous = known.get(rel)
            if previous and previous[0] == size and previous[1] == mtime:
                continue
            offset = 0
            if previous and rel.endswith(APPEND_ONLY) and size >= previous[0]:
                offset = previous[0]
            out.append((rel, path, offset, size, mtime))
    return out


def main(request):
    store = os.path.expanduser(request["store"])
    runs_root = os.path.join(store, "runs")
    known_runs = request.get("known") or {}
    wanted = set(request.get("runs") or [])
    excluded = set(request.get("exclude") or [])
    checkpoints = bool(request.get("checkpoints"))
    max_file_bytes = int(request.get("max_file_bytes", 256 * 1024**2))
    budget = int(request.get("max_bytes", 1024**3))
    left = {"files": 0, "bytes": 0, "too_big": 0} if request.get("report_skipped") else None
    out = tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.PAX_FORMAT)
    try:
        names = sorted(os.listdir(runs_root)) if os.path.isdir(runs_root) else []
        for run in names:
            run_dir = os.path.join(runs_root, run)
            if (wanted and run not in wanted) or run in excluded:
                continue
            if os.path.islink(run_dir) or not os.path.isfile(os.path.join(run_dir, "run.json")):
                continue
            for rel, path, offset, size, mtime in _changes(
                run_dir, known_runs.get(run) or {}, checkpoints, max_file_bytes, left
            ):
                length = size - offset
                if length > budget:
                    return  # the rest comes with the next pull
                try:
                    with open(path, "rb") as handle:
                        handle.seek(offset)
                        data = handle.read(length)
                except OSError:
                    continue
                if len(data) != length:
                    continue  # changed while reading; the next pull sees it settled
                info = tarfile.TarInfo(run + "/" + rel)
                info.size = length
                info.mtime = mtime // 1_000_000_000
                info.pax_headers = {
                    "tt.offset": str(offset),
                    "tt.size": str(size),
                    "tt.mtime_ns": str(mtime),
                }
                out.addfile(info, io.BytesIO(data))
                budget -= length
    finally:
        if left is not None:
            data = json.dumps(left).encode("utf-8")
            info = tarfile.TarInfo(LEFT_MEMBER)
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))
        out.close()
        sys.stdout.buffer.flush()


if __name__ == "__main__":  # run locally, as tests do: `python agent.py < request`
    main(json.loads(sys.stdin.buffer.readline()))
