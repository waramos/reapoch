"""Bounded reading of captured text; log contents are never executed."""

from __future__ import annotations

import re
import time
from collections import deque
from pathlib import Path

from .layout import TERMINAL_STATES

MARKER = "[truncated]"
LINE_BYTES = 4096

# Every C0 and C1 control character except newline and tab, and DEL. Text a run
# wrote must not be able to move the cursor, clear the screen, set the window
# title or hide other text on the terminal that shows it.
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def safe_text(text: str) -> str:
    """The text with each control character but newline and tab written as `\\x1b`."""
    return _CONTROL.sub(lambda match: f"\\x{ord(match.group()):02x}", text)


def safe_json(document: str) -> str:
    """A JSON document with the same characters escaped as JSON escapes them."""
    return _CONTROL.sub(lambda match: f"\\u{ord(match.group()):04x}", document)


class SafeStream:
    """A text stream that writes `safe_text` of everything it is given."""

    def __init__(self, stream) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        self._stream.write(safe_text(text))
        return len(text)

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def clip(text: str, budget: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text
    marker = MARKER.encode()[:budget]
    return raw[: max(0, budget - len(marker))].decode("utf-8", errors="ignore") + marker.decode()


def lines_from(handle, end: int):
    """Yield logical lines without retaining unbounded lines or progress updates."""
    line = bytearray()
    cut = False
    carriage = False
    while handle.tell() < end:
        chunk = handle.read(min(65536, end - handle.tell()))
        if not chunk:
            break
        for byte in chunk:
            if byte == 10:
                text = line.decode("utf-8", errors="replace")
                yield clip(text + (MARKER if cut else ""), LINE_BYTES)
                line.clear()
                cut = carriage = False
            elif byte == 13:
                carriage = True
            else:
                if carriage:
                    line.clear()
                    cut = carriage = False
                if len(line) < LINE_BYTES:
                    line.append(byte)
                else:
                    cut = True
    if line or cut:
        yield clip(line.decode("utf-8", errors="replace") + (MARKER if cut else ""), LINE_BYTES)


def read_logs(
    reader,
    streams,
    count: int,
    head: bool,
    budget: int,
    traceback: bool = False,
    follow: bool = False,
):
    output, offsets, modified = {}, {}, {}
    remaining = budget
    for index, stream in enumerate(streams):
        stream_budget = remaining // (len(streams) - index)
        # A traceback candidate gets its own budget; only the latest is emitted.
        limit = budget if traceback else stream_budget
        path = getattr(reader.paths, stream)
        kept: deque[str] = deque()
        used = 0
        truncated = False
        in_trace = False
        try:
            with path.open("rb") as handle:
                stat = path.stat()
                end = stat.st_size
                if follow:
                    # Leave the incomplete last line for the follower to assemble.
                    while end:
                        start = max(0, end - 65536)
                        handle.seek(start)
                        block = handle.read(end - start)
                        newline = block.rfind(b"\n")
                        if newline >= 0:
                            end = start + newline + 1
                            break
                        end = start
                    handle.seek(0)
                offsets[stream], modified[stream] = end, stat.st_mtime
                for line in lines_from(handle, end):
                    if traceback:
                        if line == "Traceback (most recent call last):":
                            kept.clear()
                            used = 0
                            truncated = False
                            in_trace = True
                        if not in_trace:
                            continue
                    elif head and len(kept) >= count:
                        break
                    kept.append(line)
                    used += len(line.encode("utf-8")) + 1
                    if not traceback and not head and len(kept) > count:
                        used -= len(kept.popleft().encode("utf-8")) + 1
                    if head and not traceback and used > limit:
                        break
                    while used > limit and len(kept) > 1:
                        used -= len(kept.popleft().encode("utf-8")) + 1
                        truncated = True
                    if (
                        traceback
                        and line
                        and not line[0].isspace()
                        and not line.startswith("Traceback ")
                    ):
                        in_trace = False
        except FileNotFoundError:
            offsets[stream], modified[stream] = 0, 0
        # The marker counts against the budget, and the oldest lines make room for
        # it: clipping keeps the start of a text, and the newest lines are the ones
        # that matter in a tail and in a traceback.
        while True:
            text = "\n".join(kept)
            if truncated:
                text = MARKER + "\n" + text
            if head and not traceback:
                break
            if len(text.encode("utf-8")) <= limit or len(kept) <= 1:
                break
            kept.popleft()
            truncated = True
        output[stream] = clip(text, limit)
        if not traceback:
            remaining -= len(output[stream].encode("utf-8"))
    return {"streams": output, "offsets": offsets, "modified": modified}


def traceback_info(result: dict, command=None) -> dict:
    candidates = [(result["modified"][s], s, text) for s, text in result["streams"].items() if text]
    if not candidates:
        return {"traceback": None, "stream": None, "frame": None, "frame_basis": None}
    _, stream, text = max(candidates)
    return {"traceback": text, "stream": stream, **frame_info(text, command)}


_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+), in (.*)$', re.MULTILINE)


def _is_library(file: str) -> bool:
    normal = file.replace("\\", "/")
    return bool(
        file.startswith("<")
        or "/site-packages/" in normal
        or "/dist-packages/" in normal
        or re.search(r"/(?:lib(?:64)?/python\d[^/]*|Lib)/", normal)
    )


def _frame(match) -> dict:
    file, line, function = match.groups()
    return {"file": file, "line": int(line), "function": function}


def _script_name(command) -> str | None:
    """The file name of the first `.py` argument of a recorded command, if there is one."""
    if not isinstance(command, (list, tuple)):
        return None
    for part in command:
        if isinstance(part, str) and part.lower().endswith(".py"):
            return re.split(r"[\\/]", part)[-1]
    return None


def frame_info(text: str, command=None) -> dict:
    """The frame to show for a traceback, and what makes it that frame.

    `frame_basis` is `path` (the innermost frame whose path is not a library's),
    `script` (paths were shortened to bare file names, so the innermost frame in
    the file the recorded command runs), `outermost` (shortened paths and no
    frame in that file, so the outermost frame, which is not claimed to be the
    user's), or None when there is no frame to show.
    """
    matches = list(_FRAME.finditer(text))
    named = [m for m in matches if not m.group(1).startswith("<")]
    if named and not any(re.search(r"[\\/]", m.group(1)) for m in named):
        # Without a directory the path cannot say whose code a frame is.
        script = _script_name(command)
        for match in reversed(named):
            if script and match.group(1) == script:
                return {"frame": _frame(match), "frame_basis": "script"}
        return {"frame": _frame(named[0]), "frame_basis": "outermost"}
    frame = user_frame(text)
    return {"frame": frame, "frame_basis": "path" if frame else None}


def user_frame(text: str) -> dict | None:
    """The innermost frame of a traceback that is in the user's own code, or None."""
    frame = None
    for match in _FRAME.finditer(text):
        if not _is_library(match.group(1)):
            frame = _frame(match)
    return frame


def recorded_traceback(reader) -> tuple[str, str] | None:
    """A traceback the run itself recorded, and where: status.json, then events.jsonl.

    The SDK's own hook records only the exception type and message, so this is
    for runs whose code wrote a `traceback` into its failure or an `exception` event.
    """
    failure = reader.status().get("failure")
    if isinstance(failure, dict) and isinstance(failure.get("traceback"), str):
        if failure["traceback"].strip():
            return failure["traceback"], "status.json"
    for event in reversed(reader.events()):
        text = event.get("traceback") if event.get("type") == "exception" else None
        if isinstance(text, str) and text.strip():
            return text, "events.jsonl"
    return None


def follow_logs(reader, streams, budget: int, offsets: dict) -> int:
    """Follow from a snapshot, retaining incomplete lines until a newline or final state."""
    pending = {s: bytearray() for s in streams}
    cut = {s: False for s in streams}
    carriage = {s: False for s in streams}
    while True:
        state = reader.state()
        final = state in (*TERMINAL_STATES, "stale")
        remaining = budget
        for index, stream in enumerate(streams):
            stream_budget = remaining // (len(streams) - index)
            used = 0
            dropped = False
            path: Path = getattr(reader.paths, stream)
            messages = []
            try:
                with path.open("rb") as handle:
                    size = path.stat().st_size
                    if size < offsets[stream]:
                        offsets[stream] = 0
                        pending[stream].clear()
                        cut[stream] = carriage[stream] = False
                    handle.seek(offsets[stream])
                    while handle.tell() < size:
                        chunk = handle.read(min(65536, size - handle.tell()))
                        if not chunk:
                            break
                        for byte in chunk:
                            if byte == 10:
                                line = pending[stream].decode("utf-8", errors="replace")
                                line = clip(line + (MARKER if cut[stream] else ""), LINE_BYTES)
                                if used <= stream_budget:
                                    messages.append(line)
                                    used += len(line.encode("utf-8")) + 1
                                else:
                                    dropped = True
                                pending[stream].clear()
                                cut[stream] = carriage[stream] = False
                            elif byte == 13:
                                carriage[stream] = True
                            else:
                                if carriage[stream]:
                                    pending[stream].clear()
                                    cut[stream] = carriage[stream] = False
                                if len(pending[stream]) < LINE_BYTES:
                                    pending[stream].append(byte)
                                else:
                                    cut[stream] = True
                    offsets[stream] = handle.tell()
            except FileNotFoundError:
                pass
            if final and pending[stream]:
                messages.append(
                    clip(
                        pending[stream].decode("utf-8", errors="replace")
                        + (MARKER if cut[stream] else ""),
                        LINE_BYTES,
                    )
                )
            if messages:
                text = "\n".join(messages) + ("\n" + MARKER if dropped else "")
                text = clip(text, stream_budget)
                remaining -= len(text.encode("utf-8"))
                print(f"[{stream}]\n" + text, flush=True)
        if final:
            return 5 if state in ("failed", "stale") else 6 if state == "stopped" else 0
        time.sleep(0.2)
