"""Analysis results stored with a run. Standard library only.

An analysis (a loss-landscape slice, an attribution map, a representation
probe) is computed in a training environment, but it is read by the CLI and
the dashboard, which have no torch. So results are plain files in the run
directory:

    <run>/analysis/<name>.json          one record per result
    <run>/analysis/manifest.jsonl       one line per result, for listing
    <run>/artifacts/analysis/<name>/    images belonging to a result

Record format:

    {
      "schema": 1,
      "kind": "landscape_2d",          what kind of result; selects the renderer
      "name": "landscape-2d-step938",  unique within the run; file name stem
      "title": "Loss surface around step 938",
      "created": <unix seconds>,
      "step": 938 | null,              training step the analysed weights are from
      "checkpoint": "step-000000938.pt" | null,
      "params": {...},                 the settings the analysis ran with
      "data": {...},                   kind-specific payload, JSON only
      "images": ["analysis/<name>/overlay-0.png", ...],   relative to artifacts/
      "seconds": 12.3 | null,
      "backend": "rocm" | null
    }

Non-finite numbers in `data` are stored as null.

These files can arrive in a bundle that someone else made. A name read from the
manifest, from a record or from a URL is checked before it becomes a path, so
it cannot lead out of the run directory.
"""

from __future__ import annotations

import math
import re
import struct
import zlib
from pathlib import Path
from typing import Any

from .._util import (
    atomic_write_json,
    json_line,
    now,
    private_mkdir,
    read_json,
    read_jsonl,
    safe_join,
)
from .layout import RunPaths

SCHEMA = 1
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")


def analysis_dir(run_dir: Path) -> Path:
    return Path(run_dir) / "analysis"


def _result_path(run_dir: Path, name: Any) -> Path | None:
    """Where the record of the result called `name` is kept, or None if `name` is not a name.

    Only a name of the shape `save_result` accepts is joined to the run
    directory, and only through `safe_join`. So a name cannot hold `..` or a
    separator, be an absolute path or a drive letter, name another machine
    (`\\\\server\\share` on Windows) or name a device such as `nul`.
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        return None
    return safe_join(Path(run_dir), f"analysis/{name}.json")


def _clean(value: Any) -> Any:
    """JSON-safe copy: non-finite floats become None, tuples become lists."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def encode_png(width: int, height: int, pixels: bytes) -> bytes:
    """Encode raw 8-bit pixels as a PNG.

    `pixels` holds `width * height` bytes for greyscale or three times that
    for RGB, in row order.
    """
    channels = len(pixels) // (width * height) if width and height else 0
    if channels not in (1, 3) or len(pixels) != width * height * channels:
        raise ValueError("pixels must be width*height (grey) or width*height*3 (RGB) bytes")
    stride = width * channels
    raw = b"".join(b"\x00" + pixels[i : i + stride] for i in range(0, len(pixels), stride))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 0 if channels == 1 else 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def unique_name(run_dir: Path, name: str) -> str:
    """`name`, or `name-2`, `name-3`, ... if a result with that name already exists."""
    if _result_path(run_dir, name) is None:
        raise ValueError(f"invalid analysis name {name!r}")
    candidate, index = name, 1
    while (analysis_dir(run_dir) / f"{candidate}.json").exists():
        index += 1
        candidate = f"{name}-{index}"
    return candidate


def save_result(
    run_dir: Path,
    kind: str,
    name: str,
    data: dict[str, Any],
    *,
    title: str | None = None,
    step: int | None = None,
    checkpoint: str | None = None,
    params: dict[str, Any] | None = None,
    images: dict[str, bytes] | None = None,
    seconds: float | None = None,
    backend: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write one result and return its record.

    `images` maps a short key to PNG bytes. Each is written under
    `artifacts/analysis/<name>/<key>.png` and listed in the record. Unless
    `overwrite` is set, an existing name gets a numeric suffix.

    Raises ValueError for a name or an image key that is not a plain file
    name, or that Windows would read as a device (`nul`, `con`, `com1`).
    """
    run_dir = Path(run_dir)
    paths = RunPaths(run_dir)
    if not overwrite:
        name = unique_name(run_dir, name)
    record_path = _result_path(run_dir, name)
    if record_path is None:
        raise ValueError(f"invalid analysis name {name!r}")
    stored_images = []
    for key, payload in (images or {}).items():
        stored = f"analysis/{name}/{key}.png"
        target = safe_join(paths.artifacts_dir, stored) if _NAME.fullmatch(key) else None
        if target is None:
            raise ValueError(f"invalid image key {key!r}")
        private_mkdir(target.parent)
        target.write_bytes(payload)
        stored_images.append(stored)
    record = {
        "schema": SCHEMA,
        "kind": kind,
        "name": name,
        "title": title or name,
        "created": now(),
        "step": step,
        "checkpoint": checkpoint,
        "params": _clean(params or {}),
        "data": _clean(data),
        "images": stored_images,
        "seconds": seconds,
        "backend": backend,
    }
    directory = analysis_dir(run_dir)
    private_mkdir(directory)
    atomic_write_json(record_path, record)
    summary = {k: record[k] for k in ("name", "kind", "title", "step", "created")}
    with open(directory / "manifest.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json_line(summary) + "\n")
    with open(paths.events, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json_line({"t": now(), "type": "analysis", "kind": kind, "name": name}) + "\n")
    return record


def _created(entry: dict[str, Any]) -> float:
    value = entry.get("created")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return float(value)


def list_results(run_dir: Path) -> list[dict[str, Any]]:
    """Summaries of the results that still exist, oldest first, one per name.

    A manifest line is skipped if it is not an object, or if its `name` is not
    a result name: the manifest of an imported run was written by someone
    else, and no path is built from, or looked for under, such a name.
    """
    latest: dict[str, dict[str, Any]] = {}
    for entry in read_jsonl(analysis_dir(run_dir) / "manifest.jsonl"):
        if not isinstance(entry, dict):
            continue
        path = _result_path(run_dir, entry.get("name"))
        if path is not None and path.is_file():
            latest[entry["name"]] = entry
    return sorted(latest.values(), key=_created)


def load_result(run_dir: Path, name: str) -> dict[str, Any] | None:
    """The record of one result, or None if there is no result of that name.

    Entries of `images` that would lead outside `artifacts/` are left out, for
    the same reason `list_results` skips a manifest line.
    """
    path = _result_path(run_dir, name)
    record = read_json(path) if path is not None else None
    if not isinstance(record, dict):
        return None
    if "images" in record:
        artifacts = RunPaths(Path(run_dir)).artifacts_dir
        images = record["images"] if isinstance(record["images"], list) else []
        record["images"] = [image for image in images if safe_join(artifacts, image) is not None]
    return record
