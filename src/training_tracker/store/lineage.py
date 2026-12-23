"""Traceability: where a run's inputs came from and where its outputs went.

Three questions this answers, each from files already on disk:

- **Trace.** Given a run, a registered model, a file, or a file hash: what
  produced it, what was it built from, and what was built from it?
- **Verify.** Do the checkpoints and artifacts of a run still match the hashes
  recorded when they were written?
- **Reproduce.** What would differ if this run were started again now: the
  code, the environment, the hardware, the data?

A run declares what it consumed with `run.use_checkpoint()`, `run.use_model()`
and `run.use_run()`, which append to `lineage.jsonl`. Outputs need no
declaration: checkpoint and artifact manifests already record every file with
its SHA-256, and the registry records which run each model version came from.

Standard library only.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .._util import read_jsonl, safe_join, sha256_file, unreadable_jsonl_tail
from ..paths import models_dir, runs_dir
from . import registry
from .analysis import list_results
from .compare import _object, provenance_section
from .reader import RunReader, find_run, is_run_dir, list_runs

_SHA256 = re.compile(r"[0-9a-f]{64}")
_MODEL_REF = re.compile(r"model:([a-z0-9][a-z0-9._-]*)(?::v?(\d+))?")


# --- nodes -----------------------------------------------------------------


def run_node(reader: RunReader) -> dict[str, Any]:
    meta = reader.meta()
    provenance = reader.provenance()
    backend = provenance_section(provenance, "backend")
    code = provenance_section(provenance, "code")
    return {
        "type": "run",
        "id": reader.id,
        "name": meta.get("name"),
        "project": meta.get("project"),
        "state": reader.state(),
        "backend": backend.get("backend"),
        "framework": backend.get("framework"),
        "commit": code.get("commit"),
        "dirty": code.get("dirty"),
    }


def model_node(version: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "model",
        "name": version["name"],
        "version": version["version"],
        "file": version.get("file"),
        "sha256": version.get("sha256"),
        "step": version.get("step"),
        "run_id": version.get("run_id"),
    }


def _used_model(name: Any, version: Any, home: Path | None = None) -> dict[str, Any]:
    """`registry.get_model` for the name and version a lineage record gives.

    A record from someone else's bundle can give a version that is not a whole number,
    such as a list, which the registry cannot look up: it names no version.
    """
    if version is not None and (isinstance(version, bool) or not isinstance(version, int)):
        raise LookupError("a model version is a whole number")
    return registry.get_model(name, version, home)


def _all_model_versions(home: Path | None) -> list[dict[str, Any]]:
    versions = []
    for model in registry.list_models(home):
        for number in model["versions"]:
            try:
                versions.append(registry.get_model(model["name"], number, home))
            except LookupError:
                continue
    return versions


def _run_root(run_id: Any, home: Path | None) -> Path | None:
    """Directory of the run a lineage record names, or None if the id is not a plain name.

    Lineage records can arrive in an imported bundle, so an id is never joined
    to the runs directory unchecked.
    """
    if not isinstance(run_id, str) or "/" in run_id or "\\" in run_id:
        return None
    return safe_join(runs_dir(home), run_id)


# --- what a run consumed and produced ---------------------------------------


def declared_inputs(reader: RunReader) -> list[dict[str, Any]]:
    """Inputs the run declared through `use_checkpoint`, `use_model` and `use_run`."""
    return [r for r in read_jsonl(reader.paths.lineage) if isinstance(r, dict) and r.get("type")]


def inputs(reader: RunReader) -> dict[str, Any]:
    provenance = reader.provenance()
    environment = provenance_section(provenance, "environment")
    return {
        "datasets": [
            {"alias": alias, **_object(fingerprint)}
            for alias, fingerprint in provenance_section(provenance, "datasets").items()
        ],
        "declared": declared_inputs(reader),
        "code": provenance_section(provenance, "code"),
        "environment": {k: v for k, v in environment.items() if k != "packages"},
    }


def outputs(reader: RunReader, home: Path | None = None) -> dict[str, Any]:
    models = [model_node(v) for v in _all_model_versions(home) if v.get("run_id") == reader.id]
    return {
        "checkpoints": reader.checkpoints(),
        "artifacts": reader.artifacts(),
        "analyses": list_results(reader.paths.root),
        "models": models,
    }


def parents(reader: RunReader, home: Path | None = None) -> list[dict[str, Any]]:
    """Runs and models this run was built from, resolved to nodes where they still exist."""
    found: list[dict[str, Any]] = []
    # A list, not a set: a record from someone else's bundle can name a model with a list.
    seen: list[tuple[Any, ...]] = []

    def add(node: dict[str, Any], via: str) -> None:
        key = (node["type"], node.get("id") or (node.get("name"), node.get("version")))
        if key not in seen:
            seen.append(key)
            found.append({**node, "via": via})

    for record in declared_inputs(reader):
        if record["type"] == "model" and record.get("name"):
            try:
                add(model_node(_used_model(record["name"], record.get("version"), home)),
                    "used model")  # fmt: skip
            except LookupError:
                add({"type": "model", "name": record["name"], "version": record.get("version"),
                     "missing": True}, "used model")  # fmt: skip
            continue  # the model node already leads to the run it came from
        if record["type"] == "run":
            source, via = record.get("run_id"), record.get("role") or "declared parent"
        else:
            source, via = record.get("source_run"), "used checkpoint"
        if source and source != reader.id:
            root = _run_root(source, home)
            if root is not None and is_run_dir(root):
                add(run_node(RunReader(root)), via)
            else:
                add({"type": "run", "id": str(source), "missing": True}, via)
    return found


def children(reader: RunReader, home: Path | None = None) -> list[dict[str, Any]]:
    """Runs that declared this run, one of its checkpoints, or one of its models as an input."""
    # A list, not a set: another run's record, from someone else's bundle, can name a list.
    my_models = [
        (v["name"], v["version"]) for v in _all_model_versions(home) if v.get("run_id") == reader.id
    ]
    found = []
    for other in list_runs(home):
        if other.id == reader.id:
            continue
        for record in declared_inputs(other):
            direct = reader.id in (record.get("source_run"), record.get("run_id"))
            through_model = (record.get("name"), record.get("version")) in my_models
            if direct or through_model:
                found.append({**run_node(other), "via": record["type"]})
                break
    return found


def lineage(reader: RunReader, home: Path | None = None) -> dict[str, Any]:
    """Everything one hop upstream and downstream of a run."""
    return {
        "run": run_node(reader),
        "inputs": inputs(reader),
        "parents": parents(reader, home),
        "outputs": outputs(reader, home),
        "children": children(reader, home),
    }


def ancestry(reader: RunReader, home: Path | None = None, depth: int = 5) -> dict[str, Any]:
    """The run and, recursively, the runs it was built from."""
    node = run_node(reader)
    node["datasets"] = [d["alias"] for d in inputs(reader)["datasets"]]
    node["parents"] = []
    if depth <= 0:
        return node
    for parent in parents(reader, home):
        root = _run_root(parent.get("id") or parent.get("run_id"), home)
        if parent["type"] == "run" and not parent.get("missing") and root is not None:
            upstream = ancestry(RunReader(root), home, depth - 1)
            node["parents"].append({**upstream, "via": parent["via"]})
        elif parent["type"] == "model" and parent.get("run_id") and not parent.get("missing"):
            entry = dict(parent)
            if root is not None and is_run_dir(root):
                entry["from_run"] = ancestry(RunReader(root), home, depth - 1)
            node["parents"].append(entry)
        else:
            node["parents"].append(parent)
    return node


# --- finding things by hash -------------------------------------------------


def find_hash(sha256: str, home: Path | None = None) -> list[dict[str, Any]]:
    """Every place a file with this SHA-256 is recorded: checkpoints, artifacts, models."""
    sha256 = sha256.lower()
    hits: list[dict[str, Any]] = []
    for reader in list_runs(home):
        for entry in reader.checkpoints():
            if entry.get("sha256") == sha256:
                hits.append({"where": "checkpoint", "run_id": reader.id, "file": entry["file"],
                             "step": entry.get("step")})  # fmt: skip
        for entry in reader.artifacts():
            if entry.get("sha256") == sha256:
                hits.append({"where": "artifact", "run_id": reader.id, "file": entry["file"],
                             "kind": entry.get("kind")})  # fmt: skip
    for version in _all_model_versions(home):
        if version.get("sha256") == sha256:
            hits.append({"where": "model", "name": version["name"], "version": version["version"],
                         "run_id": version.get("run_id"), "file": version.get("file")})  # fmt: skip
    return hits


def source_of_file(path: Path, home: Path | None = None) -> dict[str, Any]:
    """Describe a file for a lineage record: its hash, and the run or model it belongs to."""
    path = Path(path)
    record: dict[str, Any] = {
        "file": path.name,
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    resolved = path.resolve()
    runs_root = runs_dir(home).resolve()
    models_root = models_dir(home).resolve()
    if runs_root in resolved.parents:
        # Only a real run directory counts: the id goes into a lineage record
        # that is later joined to the runs directory again.
        run_id = resolved.relative_to(runs_root).parts[0]
        root = safe_join(runs_root, run_id)
        if root is not None and is_run_dir(root):
            record["source_run"] = run_id
    elif models_root in resolved.parents:
        parts = resolved.relative_to(models_root).parts
        if len(parts) >= 2 and parts[1].startswith("v") and parts[1][1:].isdigit():
            record["name"], record["version"] = parts[0], int(parts[1][1:])
    if "source_run" not in record:
        for hit in find_hash(record["sha256"], home):
            if hit.get("run_id"):
                record["source_run"] = hit["run_id"]
                break
    return record


def resolve(ref: str, home: Path | None = None) -> dict[str, Any]:
    """Turn a reference into what it denotes.

    Accepts a run id, name or `latest`; `model:NAME` or `model:NAME:vN`; a path
    to an existing file; or a SHA-256 hash. Returns `{"kind": ..., ...}` with
    `kind` one of `run`, `model`, `file`.
    """
    match = _MODEL_REF.fullmatch(ref)
    if match:
        version = registry.get_model(
            match.group(1), int(match.group(2)) if match.group(2) else None, home
        )  # noqa: E501
        return {"kind": "model", "model": version}
    if _SHA256.fullmatch(ref.lower()):
        return {"kind": "file", "sha256": ref.lower(), "hits": find_hash(ref, home)}
    path = Path(ref)
    if path.is_file():
        digest = sha256_file(path)
        return {
            "kind": "file",
            "sha256": digest,
            "file": path.name,
            "hits": find_hash(digest, home),
        }
    return {"kind": "run", "reader": find_run(ref, home)}


# --- verification -----------------------------------------------------------


def verify(reader: RunReader, home: Path | None = None) -> dict[str, Any]:
    """Check a run's files against the hashes recorded when they were written."""
    problems: list[str] = []
    checked = 0
    manifest_tail = unreadable_jsonl_tail(reader.paths.checkpoint_manifest)
    record_files = [
        reader.paths.checkpoint_manifest,
        reader.paths.events,
        *sorted((reader.paths.root / "metrics").glob("*.jsonl")),
    ]
    for path in record_files:
        count = unreadable_jsonl_tail(path)
        if count:
            problems.append(
                f"{path.relative_to(reader.paths.root).as_posix()}: last {count} bytes are "
                "unreadable; this is what a machine that stopped while writing leaves behind"
            )
    launch = reader.launch()
    # A pull leaves checkpoints on the machine that trained unless it is asked for them,
    # so their absence here is not damage.
    pulled_from = (
        launch.get("pulled_from") if isinstance(launch, dict) and launch.get("imported") else None
    )
    not_pulled: list[str] = []
    recorded = {e["file"] for e in reader.checkpoints()}
    for path in sorted(reader.paths.checkpoints_dir.glob("*")):
        if (
            safe_join(reader.paths.checkpoints_dir, path.name) is not None
            and path.is_file()
            and path.name != "manifest.jsonl"
            and path.name not in recorded
        ):
            problems.append(
                f"checkpoint {path.name}: not recorded in the manifest "
                f"({path.stat().st_size} bytes)"
            )
    for label, entries, base in (
        ("checkpoint", reader.checkpoints(), reader.paths.checkpoints_dir),
        ("artifact", reader.artifacts(), reader.paths.artifacts_dir),
    ):
        latest: dict[str, dict[str, Any]] = {}
        for entry in entries:
            latest[entry["file"]] = entry  # a file logged twice: the last record describes it
        for name, entry in latest.items():
            path = safe_join(base, name)
            if path is None:
                continue  # a name that leads outside the run is ignored, never followed
            if not path.is_file():
                if label == "checkpoint" and pulled_from:
                    not_pulled.append(name)
                    continue
                message = f"{label} {name}: recorded but missing"
                if label == "checkpoint" and manifest_tail:
                    message += "; retention may have removed it and its deletion line may be lost"
                problems.append(message)
                continue
            checked += 1
            size = path.stat().st_size
            if "size" in entry and size != entry["size"]:
                problems.append(
                    f"{label} {name}: size is {size} bytes, recorded as {entry['size']}"
                )
                continue
            if entry.get("sha256") and sha256_file(path) != entry["sha256"]:
                problems.append(f"{label} {name}: contents differ from the recorded hash")
    for version in _all_model_versions(home):
        if version.get("run_id") != reader.id:
            continue
        label = f"model {version['name']} v{version['version']}"
        path = Path(version["path"])
        if not path.is_file():
            problems.append(f"{label}: registry copy is missing")
            continue
        checked += 1
        if sha256_file(path) != version.get("sha256"):
            problems.append(f"{label}: registry copy differs from the recorded hash")
    result = {
        "run_id": reader.id,
        "files_checked": checked,
        "problems": problems,
        "ok": not problems,
    }
    if pulled_from:
        result["pulled_from"] = pulled_from
        result["not_pulled"] = not_pulled
    return result


# --- reproduction -----------------------------------------------------------


def patch_saved(reader: RunReader) -> bool:
    """Whether the run holds `artifacts/dirty.patch`, which a dirty run need not.

    There is none when the only changes were untracked files, the patch was over 5 MB,
    `capture.git_patch` was off, the run was imported without `--include-patch`, or the
    launcher reported the changes.
    """
    path = safe_join(reader.paths.artifacts_dir, "dirty.patch")
    return path is not None and path.is_file()


def reproduce(reader: RunReader, cwd: Path | None = None) -> dict[str, Any]:
    """Compare what a run recorded with the present state of code, hardware and data.

    The training environment itself is not inspected, because that would mean
    starting it. For a pixi environment the lockfile hash is compared instead.
    """
    from ..probes.hardware import system_info
    from ..probes.provenance import read_only_git_info
    from ..sdk.config import REDACTED, redact_argv
    from ..sdk.datasets import fingerprint_path, resolve_alias

    provenance = reader.provenance()
    launch = reader.launch()
    code = provenance_section(provenance, "code")
    environment = provenance_section(provenance, "environment")
    checks: list[dict[str, Any]] = []
    # The directory and environment an imported run recorded were written by
    # someone else. Following them would run git in, or read a lock file from,
    # a location of their choosing, so only this machine's own state is used.
    imported = reader.is_imported()
    recorded_cwd = None if imported else launch.get("cwd")

    def check(name: str, recorded: Any, current: Any, note: str | None = None) -> None:
        if recorded is None or current is None:
            status = "unknown"
        else:
            status = "same" if recorded == current else "differs"
        checks.append({"name": name, "recorded": recorded, "current": current, "status": status,
                       "note": note})  # fmt: skip

    if cwd is None and isinstance(recorded_cwd, str) and recorded_cwd:
        cwd = Path(recorded_cwd)
    now_code = read_only_git_info(cwd)
    changed_now = now_code.get("dirty")
    clean_now = None if changed_now is None else not changed_now
    check("commit", code.get("commit"), now_code.get("commit"))
    if code.get("dirty"):
        if patch_saved(reader):
            note = "the run had uncommitted changes; they are saved as artifacts/dirty.patch"
        elif code.get("source") == "launcher":
            note = "the launching machine reported uncommitted changes; no patch of them was saved"
        else:
            note = "the run had uncommitted changes; no patch of them was saved"
        checks.append({
            "name": "uncommitted changes", "recorded": True, "current": changed_now,
            "status": "differs" if changed_now is False else "unknown",
            "note": note,
        })  # fmt: skip
    elif code.get("dirty") is False and code.get("available") is not False:
        unread = now_code.get("available") and clean_now is None
        check(
            "working tree clean",
            True,
            clean_now,
            "not compared: git would run any program that this repository's configuration, "
            "or a submodule's, names for its files"
            if unread
            else None,
        )
    else:
        # Outside a repository there was no working tree to be clean, and a run killed early
        # recorded nothing at all. Listed as recorded clean, such a run read as one whose
        # code is known.
        outside = code.get("available") is False
        check(
            "working tree clean",
            None,
            clean_now,
            "the run was started outside a git repository and recorded nothing about its code"
            if outside
            else "the run recorded nothing about its code",
        )

    hardware = provenance_section(provenance, "hardware")
    current_hardware = system_info()
    check("hardware fingerprint", hardware.get("fingerprint"), current_hardware.get("fingerprint"))
    check("gpu driver", hardware.get("gpu_driver"), current_hardware.get("gpu_driver"))

    spec = (
        {}
        if imported
        else _object(
            provenance_section(provenance, "local").get("launched_as")
            or environment.get("launched_as")
            or launch.get("environment")
        )
    )
    manifest = spec.get("manifest")
    if environment.get("kind") == "pixi" and isinstance(manifest, str) and manifest:
        lock = Path(manifest).parent / "pixi.lock"
        check("environment lockfile", environment.get("lock_sha256"),
              sha256_file(lock) if lock.is_file() else None)  # fmt: skip
    else:
        check("environment", environment.get("fingerprint"), None,
              "not inspected: compare `pip freeze` inside the environment with the recorded "
              "package list")  # fmt: skip

    for alias, recorded in provenance_section(provenance, "datasets").items():
        recorded = _object(recorded)
        try:
            current = fingerprint_path(
                resolve_alias(alias),
                method=recorded.get("method", "stat"),
            )["sha256"]
        except (KeyError, OSError, ValueError):
            current = None
        check(f"dataset {alias}", recorded.get("sha256"), current)

    for record in declared_inputs(reader):
        if record["type"] == "model" and record.get("name"):
            name, used = record["name"], record.get("version")
            try:
                current_hash = _used_model(name, used).get("sha256")
            except LookupError:
                current_hash = None
            check(f"model {name} v{used}", record.get("sha256"), current_hash)
            try:
                latest = registry.get_model(name)["version"]
            except LookupError:
                latest = None
            if latest is not None and latest != used:
                check(f"latest version of {name}", used, latest,
                      f"a command naming {name} without a version would now load v{latest}; "
                      f"pin it with model:{name}:v{used}")  # fmt: skip
        elif record["type"] == "checkpoint" and record.get("sha256"):
            # A hash that is not text, as someone else's bundle can hold, names no file.
            still_known = isinstance(record["sha256"], str) and bool(find_hash(record["sha256"]))
            note = None if still_known else "no file with this hash is recorded in the store"
            check(f"checkpoint {record.get('file')}", True, still_known or None, note)

    command = (
        launch.get("command")
        or launch.get("recorded_command")  # where `tt import` moves it
        or provenance_section(provenance, "command").get("argv")
    )
    # A bundle can hold anything where the command belongs; only a list is a command line.
    command = redact_argv(command if isinstance(command, list) else [])
    command_note = None
    if any(REDACTED in arg for arg in command if isinstance(arg, str)):
        command_note = "This command contains <redacted> and cannot be rerun as printed."
    backend = provenance_section(provenance, "backend").get("backend") or launch.get("backend")
    seed = provenance_section(provenance, "seed").get("value")
    rerun = ["tt", "run"] + (["--backend", backend] if backend else []) + ["--"] + list(command)
    return {
        "run_id": reader.id,
        "command": rerun,
        "command_note": command_note,
        "seed": seed,
        "checks": checks,
        "reproducible": command_note is None and all(c["status"] == "same" for c in checks),
    }
