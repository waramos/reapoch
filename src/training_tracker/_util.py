"""Small shared helpers. Standard library only."""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import math
import os
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

_T = TypeVar("_T")

_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


_clock = threading.Lock()
_last_time = 0.0


def now() -> float:
    """Unix time in seconds, never the same twice in one process.

    The order of a run's records is read from their times, and Windows' clock
    ticks every 15.6 ms before Python 3.13: without this, a point logged in the
    same tick as a checkpoint cannot be told from one logged before it.
    """
    global _last_time
    with _clock:
        _last_time = max(time.time(), math.nextafter(_last_time, math.inf))
        return _last_time


def new_run_id() -> str:
    """`YYYYMMDD-HHMMSS-xxxx`: ordered to the second, safe as a directory name."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = "".join(secrets.choice(_ALPHABET) for _ in range(4))
    return f"{stamp}-{suffix}"


# --- JSON ------------------------------------------------------------------

_NONFINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def encode_number(value: float) -> float | str:
    """JSON has no NaN or infinity literals, so those are written as strings."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    return value


def decode_number(value: Any) -> Any:
    """Inverse of `encode_number`."""
    if isinstance(value, str):
        return _NONFINITE.get(value, value)
    return value


def json_safe(value: Any) -> Any:
    """A copy a strict JSON parser accepts: non-finite floats become None, tuples become lists."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def json_line(obj: Any) -> str:
    """One compact JSON line, without the trailing newline."""
    return json.dumps(obj, separators=(",", ":"), allow_nan=False, default=str)


# The deepest a value read from a run's files may nest. The parser itself stops near 50,000
# levels, but what walks a value afterwards (the export's scrubber, the share filter, the
# config flattener, the encoders behind `--json` and the dashboard) recurses, and fails a few
# hundred levels down. The SDK clips user values lower, leaving room for the records
# that embed them, such as a registered model's lineage.
MAX_DEPTH = 100
MAX_SDK_DEPTH = 64


def clip_depth(
    value: Any,
    max_depth: int,
    *,
    include_dataclasses: bool = False,
    include_mappings: bool = False,
) -> Any:
    """Replace containers beyond max_depth, preserving the original if none are too deep."""

    def shallow(item: Any) -> Any:
        if isinstance(item, dict):
            return dict(item)
        if include_mappings and isinstance(item, Mapping):
            try:
                return dict(item.items())
            except Exception:
                # A mapping whose items cannot be read (such as Config with a dotted key)
                # stays a leaf so the caller's own handling runs unchanged.
                return item
        if isinstance(item, (list, tuple)):
            return list(item)
        if include_dataclasses and dataclasses.is_dataclass(item) and not isinstance(item, type):
            try:
                return {field.name: getattr(item, field.name) for field in dataclasses.fields(item)}
            except AttributeError:
                return item
        return item

    result = shallow(value)
    if result is value:
        return value
    if max_depth < 1:
        return "[nested too deeply]"
    stack = [(result, 1)]
    clipped = False
    while stack:
        copy, depth = stack.pop()
        children = copy.items() if isinstance(copy, dict) else enumerate(copy)
        for key, child in children:
            child_copy = shallow(child)
            if child_copy is child:
                continue
            if depth == max_depth:
                copy[key] = "[nested too deeply]"
                clipped = True
            else:
                copy[key] = child_copy
                stack.append((child_copy, depth + 1))
    return result if clipped else value


class TooDeep(ValueError):
    """A JSON value nested deeper than MAX_DEPTH, or than the parser's own stack."""


def loads(raw: str | bytes) -> Any:
    """`json.loads` for a run's files, which a crafted bundle can fill with anything.

    A value nested deeper than MAX_DEPTH raises TooDeep, a ValueError, as one that does not
    parse raises ValueError.
    """
    try:
        value = json.loads(raw)
    except RecursionError:
        raise TooDeep("nested deeper than the parser's stack") from None
    # Nesting past MAX_DEPTH takes more than twice as many brackets: most lines are too short
    # to hold that many, and counting them is quicker than walking the value.
    if len(raw) > 2 * MAX_DEPTH and _brackets(raw) > MAX_DEPTH:
        stack = [(value, 1)]
        while stack:
            item, depth = stack.pop()
            if isinstance(item, dict):
                children = item.values()
            elif isinstance(item, list):
                children = item
            else:
                continue
            if depth > MAX_DEPTH:
                raise TooDeep(f"nested more than {MAX_DEPTH} levels deep")
            stack.extend(
                (child, depth + 1) for child in children if isinstance(child, (dict, list))
            )
    return value


def _brackets(raw: str | bytes) -> int:
    if isinstance(raw, bytes):
        return raw.count(b"[") + raw.count(b"{")
    return raw.count("[") + raw.count("{")


# Windows refuses to open a file while another process replaces or deletes it, and to
# replace or delete one that another process has open. Either lasts milliseconds, so a
# refusal is asked about again: 40 times over a fifth of a second. Elsewhere a refusal is
# about permissions and stays.
_REFUSED_TRIES = 40 if os.name == "nt" else 1
_REFUSED_DELAY_S = 0.005


def when_free(
    action: Callable[..., _T], *args: Any, tries: int | None = None, delay: float | None = None
) -> _T:
    """Do `action(*args)`, again for a short while if it raises PermissionError."""
    for _ in range((_REFUSED_TRIES if tries is None else tries) - 1):
        try:
            return action(*args)
        except PermissionError:
            time.sleep(_REFUSED_DELAY_S if delay is None else delay)
    return action(*args)


def read_text(path: Path, encoding: str = "utf-8", delay: float | None = None) -> str:
    """The text of a file that another process may be replacing at this moment."""
    path = Path(path)

    def read() -> str:
        try:
            return path.read_text(encoding=encoding)
        except PermissionError:
            # Windows says the same of a directory, which no waiting makes a file.
            if path.is_dir():
                raise IsADirectoryError(errno.EISDIR, "is a directory", str(path)) from None
            raise

    return when_free(read, delay=delay)


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON file, returning `default` if it is missing, unreadable or too deep."""
    try:
        return loads(read_text(path))
    except (OSError, ValueError):
        return default


def read_for_change(path: Path) -> dict[str, Any]:
    """The JSON object in a file that is about to be changed and written back.

    Empty if the file is missing or is not JSON. A file Windows refuses is neither: written
    back as an empty one it would lose every field but those being changed. So this waits as
    long as `atomic_write_text` does, and then raises PermissionError as that would.
    """
    try:
        return loads(read_text(path, delay=0.05)) or {}
    except (OSError, ValueError) as exc:
        if isinstance(exc, PermissionError) and _REFUSED_TRIES > 1:
            raise
        return {}


# --- paths -----------------------------------------------------------------

# Directories of the store are created for their owner only where the platform
# has permission bits. Windows keeps its default behaviour.
_PRIVATE_DIRS = os.name != "nt"

# Names Windows treats as devices whatever directory they appear in, with or
# without an extension: opening `nul.txt` opens the null device.
_WINDOWS_DEVICES = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$"}
    | {f"{port}{n}" for port in ("com", "lpt") for n in "0123456789\u00b9\u00b2\u00b3"}
)


# Windows marks symbolic links, junctions and other redirections with this attribute.
_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)


def private_mkdir(path: Path) -> None:
    """Create a directory and any missing parents, readable by their owner only.

    The store holds command lines, uncommitted diffs, logs and checkpoints, so
    on a shared machine other accounts should not be able to read it. Each
    directory this call creates gets mode 0700 on POSIX; directories that
    already exist are left as they are. On Windows this is a plain `mkdir`.
    """
    path = Path(path)
    if not _PRIVATE_DIRS:
        path.mkdir(parents=True, exist_ok=True)
        return
    missing = []
    current = path
    while not current.is_dir():
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    for directory in reversed(missing):
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            if not directory.is_dir():
                raise


def is_windows_device(name: str) -> bool:
    """True if Windows would open a device instead of a file called `name`."""
    return name.split(".")[0].rstrip(" ").lower() in _WINDOWS_DEVICES


def is_link(info: os.stat_result) -> bool:
    """True for a symbolic link, and on Windows for a junction or other redirection.

    `info` must come from `os.lstat`, which looks at the entry itself.
    """
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _REPARSE_POINT
    )


def safe_join(base: Path, name: str) -> Path | None:
    """`base / name`, or None unless `name` is a relative path that stays inside `base`.

    Use this wherever a name read from a file becomes a path: the `file` value
    of a manifest, a run id in a lineage record. Such files can come from
    another person's bundle, so the name is not trusted. Refused: anything that
    is not a non-empty string, NUL characters, absolute paths, drive letters
    (any colon), `.` and `..` components, components that end in a dot or a
    space (Windows drops those, so `a.pt.` names the file `a.pt`), Windows device
    names, and any name whose resolved location is not below `base`, which covers
    symbolic links.
    Both `/` and `\\` count as separators on every platform.
    """
    if not isinstance(name, str) or not name or "\x00" in name or ":" in name:
        return None
    parts = name.replace("\\", "/").split("/")
    # A part of only dots and spaces is empty (an absolute path or a doubled
    # slash), `.`, `..`, or something Windows reads as one of those.
    if any(not part.strip(". ") or is_windows_device(part) for part in parts):
        return None
    # Two spellings of one file would let a record of the second undo what was
    # decided about the first.
    if any(part != part.rstrip(". ") for part in parts):
        return None
    base = Path(base)
    candidate = base.joinpath(*parts)
    # The name itself stays inside `base`, so it can only lead elsewhere through
    # a link below `base`. Looking for one costs far less than resolving every
    # name, and manifests are read often.
    current = base
    for part in parts:
        current = current / part
        try:
            info = os.lstat(current)
        except (FileNotFoundError, NotADirectoryError):
            break  # nothing exists from here on, so nothing from here on is a link
        except OSError:
            return None
        reparse_point = getattr(info, "st_file_attributes", 0) & _REPARSE_POINT
        if stat.S_ISLNK(info.st_mode) or reparse_point:
            return candidate if _resolves_inside(base, candidate) else None
    return candidate


def _resolves_inside(base: Path, candidate: Path) -> bool:
    try:
        root = base.resolve()
        resolved = candidate.resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return resolved != root and resolved.is_relative_to(root)


def sync_not_offered(error: OSError) -> bool:
    """Whether a failed sync means the filesystem has no such operation at all.

    Some network and user-space filesystems refuse to sync a file or a directory. That is
    how the person's disk is, every time, and holding back on its account would never end.
    Any other failure (an input/output error, a full disk) is news about this one write.
    """
    codes = {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", None)}
    return error.errno in codes


def durable_replace(tmp: Path, final: Path, replace=None) -> OSError | None:
    """Sync file data and rename, then sync the POSIX directory; return sync failures."""
    error = None
    try:
        with open(tmp, "r+b") as handle:
            os.fsync(handle.fileno())
    except OSError as exc:
        error = exc
    if replace is None:
        when_free(os.replace, tmp, final, delay=0.05)
    else:
        replace(tmp, final)
    if os.name != "nt":
        try:
            descriptor = os.open(final.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError as exc:
            # The file's own failure is the graver news. A directory that cannot be synced
            # at all must not take its place.
            if error is None or (sync_not_offered(error) and not sync_not_offered(exc)):
                error = exc
    return error


def atomic_write_text(path: Path, text: str, retries: int = 40, delay: float = 0.05) -> None:
    """Write to a temporary file, then rename over the target.

    On Windows `os.replace` raises PermissionError while another process holds
    the target open, so the rename is retried for a short while.
    """
    path = Path(path)
    private_mkdir(path.parent)
    # Named for the thread as well as the process: two threads writing one file, as two
    # requests to the server can, must not write over each other's unfinished copy.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    try:
        when_free(os.replace, tmp, path, tries=retries, delay=delay)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str) + "\n")


def read_jsonl_from(
    path: Path, offset: int = 0, *, any_depth: bool = False
) -> tuple[list[Any], int]:
    """Read complete JSON lines starting at a byte offset.

    Returns the parsed objects and the offset just past the last complete line.
    A trailing partial line, which is what a crash or an in-progress write
    leaves behind, is not consumed. Lines that fail to parse are skipped, and so
    are lines nested more than MAX_DEPTH levels deep unless `any_depth` is set.
    """
    # A reader that keeps only a record's numbers walks nothing, and the check
    # adds a tenth to the time it takes to read a long line of metrics.
    parse = json.loads if any_depth else loads
    try:
        with when_free(open, path, "rb") as handle:
            handle.seek(offset)
            data = handle.read()
    except OSError:
        return [], offset
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    records = []
    for raw in data[:end].split(b"\n"):
        raw = raw.strip()
        if not raw:
            continue
        try:
            records.append(parse(raw))
        except (ValueError, RecursionError):  # TooDeep is a ValueError
            continue
    return records, offset + end + 1


def unreadable_jsonl_tail(path: Path) -> int:
    """Count trailing bytes after the last complete parseable JSON line.

    Scan backwards in blocks, stopping at the first valid line rather than
    reading the run's whole history.
    """
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            end = position = handle.tell()
            fragments = []
            line_end = None
            while position:
                size = min(position, 8192)
                position -= size
                handle.seek(position)
                block = handle.read(size)
                lines = block.split(b"\n")
                offset = position + len(block)
                for piece in reversed(lines[1:]):
                    if line_end is not None:
                        fragments.append(piece)
                        try:
                            json.loads(b"".join(reversed(fragments)))
                        except (ValueError, RecursionError):
                            pass
                        else:
                            return end - line_end
                    fragments.clear()
                    offset -= len(piece) + 1
                    line_end = offset + 1
                # Join only once the whole line is available, even across many blocks.
                if line_end is not None:
                    fragments.append(lines[0])
            if line_end is not None:
                try:
                    json.loads(b"".join(reversed(fragments)))
                except (ValueError, RecursionError):
                    pass
                else:
                    return end - line_end
            return end
    except OSError:
        return 0


def read_jsonl(path: Path, *, any_depth: bool = False) -> list[Any]:
    return read_jsonl_from(path, 0, any_depth=any_depth)[0]


# --- hashing ---------------------------------------------------------------


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


# --- processes -------------------------------------------------------------


def pid_alive(pid: int | None) -> bool:
    """True if a process with this PID exists on this machine."""
    if not pid or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        process_query_limited_information = 0x1000
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if sys.platform.startswith("linux"):
        # A process that has ended and was not reaped still answers a signal. It will
        # write nothing more, and must not hold a run for as long as its parent lives.
        try:
            stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
            return stat.rsplit(")", 1)[1].split()[0] != "Z"
        except (OSError, IndexError):
            return True
    return True


def own_process_group() -> dict[str, Any]:
    """Arguments for `subprocess.Popen` that give a child a process group of its own.

    That is what lets `kill_process_tree` stop the child together with
    everything it started. On Windows it also keeps Ctrl+C in this console from
    reaching the child directly.
    """
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def detached_process() -> dict[str, Any]:
    """Arguments for `subprocess.Popen` that detach a child from this terminal.

    On POSIX the child gets a session of its own, so it has no controlling
    terminal and a hang-up sent when the terminal or SSH connection closes never
    reaches it. On Windows it gets a hidden console of its own, not this one, and
    its own process group, so closing this console does not end it. (A process
    with no console at all would make every console program it starts open a
    window.) The caller still has to give it null standard input.
    """
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def _taskkill() -> str:
    """Windows' own taskkill by its full path.

    Asked for by name alone, Windows would look in the working directory
    before its own, and that may be a project that arrived from elsewhere.
    """
    root = os.environ.get("SystemRoot") or os.environ.get("windir") or "C:\\Windows"
    return os.path.join(root, "System32", "taskkill.exe")


def windows_powershell() -> str:
    """Windows PowerShell by its full path, for the same reason as `_taskkill`."""
    root = os.environ.get("SystemRoot") or os.environ.get("windir") or "C:\\Windows"
    return os.path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")


@contextmanager
def windows_kill_event(pid: int, *, create: bool = False):
    """A local event lets even a supervisor without a console receive a kill request."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateEventW.restype = wintypes.HANDLE
    kernel.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenEventW.restype = wintypes.HANDLE
    kernel.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.SetEvent.argtypes = [wintypes.HANDLE]
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    name = f"Local\\reapoch-kill-{pid}"
    handle = (
        kernel.CreateEventW(None, False, False, name)
        if create
        else kernel.OpenEventW(0x0002, False, name)
    )
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield kernel, handle
    finally:
        kernel.CloseHandle(handle)


def request_supervisor_kill(pid: int) -> None:
    """Notify the supervisor; POSIX supervisors escalate on a repeated signal."""
    if sys.platform.startswith("linux"):
        # A dead supervisor may remain unreaped; signalling it succeeds but does nothing.
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            if stat.rsplit(")", 1)[1].split()[0] == "Z":
                raise ProcessLookupError(pid)
        except FileNotFoundError:
            raise ProcessLookupError(pid) from None
    if sys.platform == "win32":
        with windows_kill_event(pid) as (kernel, handle):
            if not kernel.SetEvent(handle):
                raise OSError("could not notify the supervisor")
    else:
        os.kill(pid, signal.SIGTERM)


def kill_pid_tree(pid: int) -> None:
    """End a recorded process and its descendants without signalling the caller's group."""
    if sys.platform == "win32":
        result = subprocess.run(
            [_taskkill(), "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=30
        )
        if result.returncode and pid_alive(pid):
            raise OSError("could not end the run's process tree")
        deadline = time.monotonic() + 10
        while pid_alive(pid):
            if time.monotonic() >= deadline:
                raise OSError("the run's process has not ended")
            time.sleep(0.05)
        return
    # An SDK-only run need not lead a session; killing its group could kill unrelated work.
    # Freeze the root first so it cannot keep creating children during termination.
    try:
        os.kill(pid, signal.SIGSTOP)
    except ProcessLookupError:
        return
    try:
        result = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid="],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        children: dict[int, list[int]] = {}
        for line in result.stdout.splitlines():
            child, parent = map(int, line.split())
            children.setdefault(parent, []).append(child)
        tree = [pid]
        for parent in tree:
            tree.extend(children.get(parent, []))
        for child in reversed(tree):
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
    except BaseException:
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
        raise
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = subprocess.run(
            ["ps", "-A", "-o", "pid=,stat="],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        live = {
            int(fields[0])
            for line in result.stdout.splitlines()
            if (fields := line.split()) and not fields[1].startswith("Z")
        }
        if not live.intersection(tree):
            return
        time.sleep(0.05)
    raise OSError("the run's process tree has not ended")


def kill_process_tree(proc: subprocess.Popen, grace: float = 10.0) -> None:
    """Stop a child started with `own_process_group()` and every process below it."""
    if sys.platform == "win32":
        if proc.poll() is not None:
            return
        try:
            subprocess.run(
                [_taskkill(), "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            proc.kill()
        # Wait as the POSIX branch does, so the caller can remove files the
        # process held open. Not run on Windows here.
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        return

    try:
        os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            proc.poll()  # reap the leader so it cannot keep the group alive
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except (OSError, subprocess.SubprocessError):
        proc.kill()
    finally:
        proc.wait()


def program_on_path(name: str) -> str | None:
    """How to start a tool the tracker itself calls, such as git or ssh.

    The full path of the program in an absolute directory of `PATH`, or None when there is
    none. The bare name is never handed on: Windows would look for it in the directory `tt`
    was started in, which may be a project that arrived from someone else, and elsewhere an
    empty or relative entry of `PATH` means that same directory.
    """
    windows = sys.platform == "win32"
    # Only a program is started this way, never a script or a batch file that happens to
    # lie earlier on `PATH`: on Windows the name must be, or become, an `.exe`.
    suffixes = ("",) if not windows or name.lower().endswith(".exe") else (".exe",)
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if windows:
            directory = directory.strip('"')  # an entry with a space in it is often quoted
        if not os.path.isabs(directory):
            continue
        for suffix in suffixes:
            candidate = os.path.join(directory, name + suffix)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return os.path.abspath(candidate)
    return None


def run_git(
    args: list[str], cwd: Path, timeout: float = 20.0
) -> subprocess.CompletedProcess[str] | None:
    """Ask git a read-only question in a directory whose repository is not trusted.

    A repository's own configuration can name programs for git to run. The
    tracker asks git about directories that may have arrived as someone else's
    archive, so git is told to start none of them: no file-system monitor, no
    fetching of objects the repository says it is missing (which would run the
    transport its configuration names), no transport of any kind, no prompt. A
    directory that is itself laid out as a repository, with no `.git`, is not
    taken for one (git 2.38 and later).

    One way is left: a command that compares files, such as `status` or `diff`,
    runs the `clean` or `process` filter the configuration names for them. Only
    a caller about to run the directory's own code may ask for one of those;
    `provenance.read_only_git_info` is for the others.
    Returns None if git is missing or does not finish.
    """
    env = dict(os.environ)
    env.update(
        GIT_NO_LAZY_FETCH="1",
        GIT_ALLOW_PROTOCOL="",
        GIT_TERMINAL_PROMPT="0",
        GIT_OPTIONAL_LOCKS="0",
        # What git says is read, so it is asked to say it in one language.
        LC_ALL="C",
        LANGUAGE="C",
    )
    git = program_on_path("git")
    if git is None:
        return None
    command = [git]
    for setting in ("core.fsmonitor=false", "protocol.allow=never", "safe.bareRepository=explicit"):
        command += ["-c", setting]
    command += args
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def warn(message: str) -> None:
    """Tracker problems are reported on stderr and never raised into training."""
    try:
        print(f"[tt] warning: {message}", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        # Nothing reads stderr any more: a killed supervisor leaves a broken pipe, and a
        # closed stream raises ValueError. The warning is lost; the training goes on.
        pass
