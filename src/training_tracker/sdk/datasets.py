"""Dataset aliases and fingerprints. See ARCHITECTURE.md §10.

Runs store an alias, never a path, so the same training script works on
Windows and Linux. The alias-to-path mapping lives in the machine config.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from .._util import atomic_write_json, now, read_json, sha256_text
from ..paths import cache_dir, load_machine_config, machine_config_path

_CACHE_TTL_S = 24 * 3600


def resolve_alias(alias: str) -> Path:
    """Path for a dataset alias from `[datasets]` in the machine config."""
    datasets = load_machine_config().get("datasets") or {}
    if alias not in datasets:
        known = ", ".join(sorted(datasets)) or "none defined"
        raise KeyError(
            f"unknown dataset alias {alias!r} (known: {known}). "
            f"Add it under [datasets] in {machine_config_path()}"
        )
    return Path(str(datasets[alias])).expanduser()


def fingerprint_path(path: Path) -> dict[str, Any]:
    """Cheap fingerprint: hash over relative paths, sizes and modification times.

    It catches accidental changes without reading file contents.
    """
    path = Path(path)
    digest = hashlib.sha256()
    count, total = 0, 0
    if path.is_file():
        stat = path.stat()
        digest.update(f"{path.name}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
        count, total = 1, stat.st_size
    else:
        entries = []
        for directory, _, files in os.walk(path):
            for name in files:
                full = Path(directory) / name
                try:
                    stat = full.stat()
                except OSError:
                    continue
                entries.append((full.relative_to(path).as_posix(), stat.st_size, stat.st_mtime_ns))
        for rel, size, mtime in sorted(entries):
            digest.update(f"{rel}|{size}|{mtime}\n".encode())
            count += 1
            total += size
    return {"sha256": digest.hexdigest(), "files": count, "bytes": total, "method": "stat"}


def dataset_fingerprint(alias: str, path: Path, refresh: bool = False) -> dict[str, Any]:
    """Fingerprint for an alias, cached for a day because large trees are slow to walk."""
    cache = cache_dir() / "datasets" / f"{sha256_text(alias + '|' + str(path))[:16]}.json"
    if not refresh:
        cached = read_json(cache)
        if cached and now() - cached.get("_cached_at", 0) < _CACHE_TTL_S:
            return {k: v for k, v in cached.items() if k != "_cached_at"}
    result = fingerprint_path(path)
    try:
        atomic_write_json(cache, {**result, "_cached_at": now()})
    except OSError:
        pass
    return result
