"""A small model registry: named, versioned copies of a run's checkpoint plus lineage.

Layout under `models_dir()`:

    <name>/v1/model.json
    <name>/v1/<checkpoint file, original name>
    <name>/v2/...

The checkpoint is copied, so a registered model survives the run's retention
policy and the run being deleted. Nothing from `provenance["local"]` (paths,
user name, host name) is copied into the registry.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any

from .._util import (
    MAX_DEPTH,
    atomic_write_json,
    clip_depth,
    json_line,
    now,
    private_mkdir,
    read_json,
    safe_join,
    warn,
)
from ..paths import models_dir
from .compare import provenance_section
from .reader import RunReader

_NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_VERSION_RE = re.compile(r"v(\d+)")
_MODES = ("min", "max")
_COPY_CHUNK = 1 << 20


# Names Windows treats as devices, with or without an extension. A model named
# `nul` would work on Linux and fail on Windows, so it is refused everywhere.
_RESERVED = {"con", "prn", "aux", "nul"} | {f"{p}{n}" for p in ("com", "lpt") for n in range(1, 10)}


def valid_name(name: str) -> bool:
    """Lowercase letters, digits, `.`, `_`, `-`; starts with a letter or digit; 1 to 64 chars.

    Also refuses names that are not portable: Windows device names, and names
    ending in a dot, which Windows silently strips.
    """
    if not isinstance(name, str) or _NAME_RE.fullmatch(name) is None or ".." in name:
        return False
    return not name.endswith(".") and name.split(".")[0] not in _RESERVED


# --- selecting a checkpoint ---------------------------------------------------


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def select_checkpoint(
    reader: RunReader,
    checkpoint: str = "latest",
    metric: str | None = None,
    mode: str = "min",
) -> tuple[dict, str]:
    """Pick one manifest entry. Returns `(entry, selected_by)`."""
    if mode not in _MODES:
        raise ValueError("mode must be 'min' or 'max'")
    entries = reader.checkpoints()
    if not entries:
        raise LookupError(f"run {reader.id} has no checkpoints")

    if metric is not None:
        scored = [
            (score, entry)
            for entry in entries
            if (score := _finite((entry.get("metrics") or {}).get(metric))) is not None
        ]
        if not scored:
            raise LookupError(f"no checkpoint of run {reader.id} has the metric {metric!r}")
        pick = min if mode == "min" else max
        entry = pick(scored, key=lambda pair: pair[0])[1]
        selected_by = f"best:{metric}:{mode}"
    elif checkpoint == "latest":
        entry = max(entries, key=lambda e: (e.get("step", 0), e.get("t", 0.0)))
        selected_by = "latest"
    elif checkpoint.isascii() and checkpoint.isdigit():
        step = int(checkpoint)
        matches = [e for e in entries if e.get("step") == step]
        if not matches:
            have = ", ".join(str(e.get("step")) for e in entries)
            raise LookupError(f"run {reader.id} has no checkpoint at step {step} (have: {have})")
        entry = matches[-1]
        selected_by = "step"
    else:
        matches = [e for e in entries if e.get("file") == checkpoint]
        if not matches:
            raise LookupError(f"run {reader.id} has no checkpoint file {checkpoint!r}")
        entry = matches[-1]
        selected_by = "file"

    # The name comes from a manifest, which may have arrived in a bundle.
    path = safe_join(reader.paths.checkpoints_dir, entry["file"])
    if path is None or not path.is_file():
        raise LookupError(f"checkpoint file {entry['file']} of run {reader.id} is missing on disk")
    return entry, selected_by


# --- version bookkeeping ------------------------------------------------------


def _version_dirs(model_dir: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    if not model_dir.is_dir():
        return found
    for child in model_dir.iterdir():
        match = _VERSION_RE.fullmatch(child.name)
        if match and child.is_dir():
            found[int(match.group(1))] = child
    return found


def _load_version(vdir: Path) -> dict | None:
    data = read_json(vdir / "model.json")
    return data if isinstance(data, dict) else None


def _lineage(reader: RunReader) -> dict[str, Any]:
    provenance = reader.provenance()
    # An imported run's provenance can hold anything where an object belongs.
    code = provenance_section(provenance, "code")
    env = provenance_section(provenance, "environment")
    backend = provenance_section(provenance, "backend")
    hardware = provenance_section(provenance, "hardware")
    return {
        "commit": code.get("commit"),
        "dirty": code.get("dirty"),
        "environment": {key: env.get(key) for key in ("kind", "name", "python", "fingerprint")},
        "backend": backend.get("backend"),
        "framework": backend.get("framework"),
        "hardware_fingerprint": hardware.get("fingerprint"),
        "gpu": hardware.get("gpu"),
        "datasets": provenance_section(provenance, "datasets"),
        "config": reader.config(),
    }


def _copy_hashing(source: Path, dest: Path) -> str:
    """Copy `source` to `dest`, returning the SHA-256 of the bytes read from `source`."""
    digest = hashlib.sha256()
    with open(source, "rb") as src, open(dest, "wb") as dst:
        while block := src.read(_COPY_CHUNK):
            digest.update(block)
            dst.write(block)
    try:
        shutil.copystat(source, dest)
    except OSError:
        pass
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(_COPY_CHUNK):
            digest.update(block)
    return digest.hexdigest()


# --- public API ---------------------------------------------------------------


def promote(
    reader: RunReader,
    name: str,
    checkpoint: str = "latest",
    metric: str | None = None,
    mode: str = "min",
    note: str = "",
    home: Path | None = None,
) -> dict:
    """Register a checkpoint of `reader`'s run as the next version of model `name`."""
    if not valid_name(name):
        raise ValueError(
            f"invalid model name {name!r}: use 1 to 64 lowercase letters, digits, '.', '_' or "
            "'-', starting with a letter or digit"
        )
    if mode not in _MODES:
        raise ValueError("mode must be 'min' or 'max'")
    entry, selected_by = select_checkpoint(reader, checkpoint, metric, mode)
    source = safe_join(reader.paths.checkpoints_dir, entry["file"])
    if source is None:
        raise LookupError(f"checkpoint file {entry['file']} of run {reader.id} is missing on disk")
    # The registry copy is always a plain file name directly inside the version directory.
    file_name = source.name

    model_dir = models_dir(home) / name
    created_dir = not model_dir.exists()
    private_mkdir(model_dir)
    tmp = model_dir / f".tmp-{os.getpid()}-{os.urandom(4).hex()}"
    private_mkdir(tmp)
    try:
        copy = tmp / file_name
        try:
            source_hash = _copy_hashing(source, copy)
        except FileNotFoundError:
            raise LookupError(
                f"checkpoint file {file_name} of run {reader.id} is missing on disk"
            ) from None
        recorded = entry.get("sha256")
        if recorded and recorded != source_hash:
            raise ValueError(
                f"checkpoint {file_name} of run {reader.id} is corrupt: its hash does not match "
                "the manifest"
            )
        if _sha256(copy) != source_hash:
            raise ValueError(f"copy of {file_name} does not match its source; nothing registered")

        meta = reader.meta()
        record: dict[str, Any] = {
            "name": name,
            "version": 0,
            "created": now(),
            "note": note or "",
            "file": file_name,
            "size": copy.stat().st_size,
            "sha256": source_hash,
            "run_id": reader.id,
            "run_name": meta.get("name"),
            "project": meta.get("project"),
            "step": entry.get("step"),
            "metrics": entry.get("metrics") or {},
            "selected_by": selected_by,
            "lineage": _lineage(reader),
        }
        clipped = clip_depth(record, MAX_DEPTH)
        if clipped is not record:
            warn(f"values nested more than {MAX_DEPTH} levels deep replaced by [nested too deeply]")
        record = clipped
        for _ in range(10):
            version = max(_version_dirs(model_dir), default=0) + 1
            record["version"] = version
            atomic_write_json(tmp / "model.json", record)
            try:
                os.rename(tmp, model_dir / f"v{version}")
                break
            except (FileExistsError, PermissionError):
                if not (model_dir / f"v{version}").exists():
                    raise
        else:
            raise OSError(f"could not allocate a version for model {name!r}")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        if created_dir:
            try:
                model_dir.rmdir()
            except OSError:
                pass
        raise

    try:
        with open(reader.paths.events, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(
                json_line(
                    {
                        "t": now(),
                        "type": "promoted",
                        "model": name,
                        "version": record["version"],
                        "file": file_name,
                    }
                )
                + "\n"
            )
    except OSError as exc:
        warn(f"registered {name} v{record['version']} but could not record the event: {exc}")
    return record


def list_models(home: Path | None = None) -> list[dict]:
    """One summary per model: `{"name", "versions", "latest"}`, sorted by name."""
    root = models_dir(home)
    if not root.is_dir():
        return []
    out = []
    for model_dir in sorted(root.iterdir(), key=lambda p: p.name):
        if not model_dir.is_dir() or not valid_name(model_dir.name):
            continue
        loaded = {}
        for version, vdir in _version_dirs(model_dir).items():
            data = _load_version(vdir)
            if data is not None:
                loaded[version] = data
        if not loaded:
            continue
        versions = sorted(loaded)
        out.append({"name": model_dir.name, "versions": versions, "latest": loaded[versions[-1]]})
    return out


def get_model(name: str, version: int | None = None, home: Path | None = None) -> dict:
    """A version's `model.json` plus `"path"`, the absolute path of the checkpoint file."""
    if not valid_name(name):
        raise LookupError(f"no model named {name!r}")
    model_dir = models_dir(home) / name
    versions = _version_dirs(model_dir)
    if not versions:
        raise LookupError(f"no model named {name!r}")
    if version is None:
        for candidate in sorted(versions, reverse=True):
            data = _load_version(versions[candidate])
            if data is not None:
                version = candidate
                break
        else:
            raise LookupError(f"model {name!r} has no readable versions")
    else:
        if version not in versions:
            have = ", ".join(f"v{v}" for v in sorted(versions))
            raise LookupError(f"model {name!r} has no version v{version} (have: {have})")
        data = _load_version(versions[version])
        if data is None:
            raise LookupError(f"model.json of {name!r} v{version} is missing or unreadable")
    path = (versions[version] / Path(str(data.get("file", ""))).name).absolute()
    return {**data, "path": str(path)}


def remove_model(name: str, version: int | None = None, home: Path | None = None) -> int:
    """Delete one version, or all of them. Returns the number of versions removed."""
    if not valid_name(name):
        raise LookupError(f"no model named {name!r}")
    model_dir = models_dir(home) / name
    versions = _version_dirs(model_dir)
    if not versions:
        raise LookupError(f"no model named {name!r}")
    if version is None:
        targets = sorted(versions)
    elif version in versions:
        targets = [version]
    else:
        have = ", ".join(f"v{v}" for v in sorted(versions))
        raise LookupError(f"model {name!r} has no version v{version} (have: {have})")
    for v in targets:
        shutil.rmtree(versions[v])
    if not _version_dirs(model_dir):
        try:
            model_dir.rmdir()
        except OSError:
            pass
    return len(targets)
