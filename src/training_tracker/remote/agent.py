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
  stayed behind or are too big to send.

Each tar member is named `RUN_ID/PATH` and carries its offset, the file's
size and its modification time in PAX headers. The request's limits bound
how much one pull may send. A file with more to send than one file's limit, or
with a name the receiver refuses, is left out and named on standard error, in one
line that starts `tt-pull-skipped: `.
"""

import io
import json
import os
import re
import sys
import tarfile

# As `store.layout.valid_run_id`: this file runs alone on the remote machine. A directory
# named otherwise is no run, and its name would not be believed by the receiver.
_RUN_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-z]{4}(-[0-9]+)?")

APPEND_ONLY = (".jsonl", ".log")
NEVER_SENT = ("control",)
LEFT_MEMBER = "tt-checkpoints-left"


_DEVICE = re.compile(
    r"(con|prn|aux|nul|conin\$|conout\$|(com|lpt)[0-9\u00b9\u00b2\u00b3]) *(\..*)?"
)
_SHORT_NAME = re.compile(r"[^.~]{1,6}~[0-9]")
_HIDDEN = re.compile("[\x00-\x1f\x7f-\x9f\u200c-\u200f\u202a-\u202e\u206a-\u206f\ufeff]")


def _refused(rel):
    """Whether the receiver takes no file of this name.

    The rules are those of `_unsafe_path` in `store/bundle.py` and `_apply` in `pull.py`. One
    such file would end the pull, and every pull after it, with the rest unsent.
    """
    parts = rel.split("/")
    folded = rel.lower()
    if folded != rel and (
        folded in ("launch.json", "status.json") or folded.split("/")[0] in NEVER_SENT
    ):
        return True
    return parts[-1].lower() == "head" or any(
        ":" in part
        or "\\" in part
        or part != part.rstrip(". ")
        or _HIDDEN.search(part) is not None
        or _SHORT_NAME.match(part) is not None
        or _DEVICE.fullmatch(part.lower()) is not None
        or part.lower() in (".git", "git~1")
        for part in parts
    )


def _is_link(path):
    """A symbolic link, or on Windows a junction or other redirection."""
    try:
        found = os.lstat(path)
    except OSError:
        return False
    return os.path.islink(path) or bool(getattr(found, "st_file_attributes", 0) & 0x400)


def _changes(run_dir, known, checkpoints, max_file_bytes, skipped, left=None):
    """`(relative path, path, offset, size, mtime_ns)` for each file to send.

    One too large to send, or whose name the receiver refuses, is added to `skipped` as
    `(relative path, size)`. `left`, when given, counts the checkpoint files that stay behind.
    """
    out = []
    for dirpath, dirnames, filenames in os.walk(run_dir, followlinks=False):
        rel_dir = os.path.relpath(dirpath, run_dir)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not _is_link(os.path.join(dirpath, name))
            and not (rel_dir == "." and name in NEVER_SENT)
        )
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            rel = name if rel_dir == "." else rel_dir.replace(os.sep, "/") + "/" + name
            if _is_link(path):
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
            previous = known.get(rel)
            if previous and previous[0] == size and previous[1] == mtime:
                continue
            offset = 0
            if previous and rel.endswith(APPEND_ONLY) and size >= previous[0]:
                offset = previous[0]
            # The limit is on what is sent, not on the file: a log that has grown past it
            # still sends its new lines.
            if size - offset > max_file_bytes or _refused(rel):
                skipped.append((rel, size))
                continue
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
    skipped = []
    more = None
    try:
        names = sorted(os.listdir(runs_root)) if os.path.isdir(runs_root) else []
        for run in names:
            run_dir = os.path.join(runs_root, run)
            if (wanted and run not in wanted) or run in excluded:
                continue
            if _RUN_ID.fullmatch(run) is None:
                continue
            if _is_link(run_dir) or not os.path.isfile(os.path.join(run_dir, "run.json")):
                continue
            too_large = []
            changes = _changes(
                run_dir, known_runs.get(run) or {}, checkpoints, max_file_bytes, too_large, left
            )
            skipped.extend([run + "/" + rel, size] for rel, size in too_large)
            for rel, path, offset, size, mtime in changes:
                length = size - offset
                if length > budget:
                    # The first run that is not whole: one before it may have had a file
                    # that could not be read.
                    more = more or run
                    return  # the rest comes with the next pull
                try:
                    with open(path, "rb") as handle:
                        handle.seek(offset)
                        data = handle.read(length)
                except OSError:
                    more = more or run  # not read this time: said, and tried again next time
                    continue
                if len(data) != length:
                    # Changed while reading; the next pull sees it settled.
                    more = more or run
                    continue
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
        if skipped:
            sys.stderr.write("tt-pull-skipped: " + json.dumps(skipped[:100]) + "\n")
            sys.stderr.flush()
        if more is not None:
            # Said, so that a pull that stopped at its limit is not taken for a whole copy.
            sys.stderr.write("tt-pull-more: " + json.dumps(more) + "\n")
            sys.stderr.flush()


if __name__ == "__main__":  # run locally, as tests do: `python agent.py < request`
    main(json.loads(sys.stdin.buffer.readline()))
