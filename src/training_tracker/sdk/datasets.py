"""Dataset aliases and fingerprints. See ARCHITECTURE.md §10.

Runs store an alias, never a path, so the same training script works on
Windows and Linux. The alias-to-path mapping lives in the machine config.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .._util import atomic_write_json, now, read_json, sha256_text
from ..paths import cache_dir, load_machine_config

_CACHE_TTL_S = 24 * 3600


def resolve_alias(alias: str) -> Path:
    """Path for a dataset alias from `[datasets]` in the machine config."""
    datasets = load_machine_config().get("datasets") or {}
    if alias not in datasets:
        known = ", ".join(sorted(datasets)) or "none defined"
        raise KeyError(
            f"unknown dataset alias {alias!r} (known: {known}). "
            "Add it with `tt config set datasets.NAME PATH`"
        )
    return Path(str(datasets[alias])).expanduser()


def _files(
    path: Path, onerror: Callable[[OSError], None] | None = None
) -> Iterator[tuple[str, str]]:
    """Each file below a directory: its name relative to it, with `/`, and its full path."""
    for directory, _, names in os.walk(path, onerror=onerror):
        # Path objects for each of a million files cost more than their stat calls.
        prefix = Path(directory).relative_to(path).as_posix()
        prefix = "" if prefix == "." else prefix + "/"
        for name in names:
            yield prefix + name, os.path.join(directory, name)


def fingerprint_path(path: Path, method: str = "stat") -> dict[str, Any]:
    """Hash relative paths plus metadata (`stat`) or chunked file bytes (`content`).

    `stat` is cheap but cannot detect changes that preserve sizes and mtimes.
    """
    if method not in ("stat", "content"):
        raise ValueError("dataset fingerprint method must be 'stat' or 'content'")
    path = Path(path)
    digest = hashlib.sha256()
    count, total = 0, 0
    if method == "content":

        def failed(error: OSError) -> None:
            raise error

        if path.is_file():
            files = [(path.name, os.fspath(path))]
        elif path.is_dir():
            files = list(_files(path, failed))
        else:
            raise FileNotFoundError("dataset path is not a file or directory")
        for relative, full in sorted(files):
            content = hashlib.sha256()
            with open(full, "rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    content.update(chunk)
                    total += len(chunk)
            # Frame each name and digest so filename delimiters cannot make
            # different trees produce the same sequence of hashed records.
            digest.update(json.dumps([relative, content.hexdigest()], ensure_ascii=True).encode())
            count += 1
        return {"sha256": digest.hexdigest(), "files": count, "bytes": total, "method": method}
    # A Linux name can be any bytes, and Python keeps those that are not UTF-8 as lone
    # surrogates; a Windows name can hold a lone surrogate itself. Strict UTF-8 refuses both.
    # The error handler Python reads file names with here gives back what the file system
    # holds, and every other name is encoded as before.
    errors = sys.getfilesystemencodeerrors()
    if path.is_file():
        stat = path.stat()
        line = f"{path.name}|{stat.st_size}|{stat.st_mtime_ns}\n"
        digest.update(line.encode("utf-8", errors))
        count, total = 1, stat.st_size
    else:
        entries = []
        for relative, full in _files(path):
            try:
                stat = os.stat(full)
            except OSError:
                continue
            entries.append((relative, stat.st_size, stat.st_mtime_ns))
        for rel, size, mtime in sorted(entries):
            digest.update(f"{rel}|{size}|{mtime}\n".encode("utf-8", errors))
            count += 1
            total += size
    return {"sha256": digest.hexdigest(), "files": count, "bytes": total, "method": "stat"}


def dataset_fingerprint(
    alias: str,
    path: Path,
    refresh: bool = False,
    *,
    method: str = "stat",
) -> dict[str, Any]:
    """Cache each alias, path and method for a day; `refresh=True` rereads it."""
    if method not in ("stat", "content"):
        raise ValueError("dataset fingerprint method must be 'stat' or 'content'")
    key = json.dumps([alias, str(path), method], ensure_ascii=True)
    cache = cache_dir() / "datasets" / f"{sha256_text(key)[:16]}.json"
    if not refresh:
        cached = read_json(cache)
        if (
            cached
            and cached.get("method") == method
            and now() - cached.get("_cached_at", 0) < _CACHE_TTL_S
        ):
            return {k: v for k, v in cached.items() if k != "_cached_at"}
    result = fingerprint_path(path, method=method)
    try:
        atomic_write_json(cache, {**result, "_cached_at": now()})
    except OSError:
        pass
    return result
