"""Comparing runs: what differs in config, code, data, environment, hardware and backend."""

from __future__ import annotations

from typing import Any

from ..sdk.config import flatten
from .reader import RunReader
from .shareable import shareable_name

_MISSING = None


def summarize(reader: RunReader) -> dict[str, Any]:
    """The fields of a run that every listing and comparison needs."""
    meta = reader.meta()
    status = reader.status()
    provenance = reader.provenance()
    backend = provenance.get("backend") or {}
    hardware = provenance.get("hardware") or {}
    environment = provenance.get("environment") or {}
    code = provenance.get("code") or {}
    annotations = reader.annotations()
    started, ended = status.get("started_at"), status.get("ended_at")
    events = reader.events()
    flags = sorted(
        {
            e["type"]
            for e in events
            if e.get("type")
            in (
                "backend_fallback",
                "op_cpu_fallback",
                "oom",
                "nonfinite_metric",
                "stop_forced",
                "backend_changed",
                "onnx_fidelity_failed",
            )
        }
    )
    return {
        "id": reader.id,
        "name": meta.get("name"),
        "project": meta.get("project"),
        "group": meta.get("group"),
        "tags": annotations["tags"],
        "note": annotations["note"],
        "archived": annotations["archived"],
        "created": meta.get("created"),
        "state": reader.state(),
        "started_at": started,
        "ended_at": ended,
        "duration_s": (ended - started) if started and ended else None,
        "exit_code": status.get("exit_code"),
        "failure": status.get("failure"),
        "last_step": status.get("last_step"),
        "peaks": status.get("peaks") or {},
        "question": meta.get("question"),
        "prediction": meta.get("prediction"),
        "baseline": meta.get("baseline"),
        "instrumented": meta.get("instrumented", True),
        "backend": backend.get("backend"),
        "backend_requested": backend.get("requested"),
        "fallback_from": backend.get("fallback_from"),
        "device_name": backend.get("device_name"),
        "framework": backend.get("framework"),
        "gpu": hardware.get("gpu"),
        "hardware_fingerprint": hardware.get("fingerprint"),
        "environment": shareable_name(environment.get("name")),
        "environment_kind": environment.get("kind"),
        "environment_fingerprint": environment.get("fingerprint"),
        "commit": code.get("commit"),
        "dirty": code.get("dirty"),
        "flags": flags,
    }


def timing_breakdown(reader: RunReader) -> dict[str, Any]:
    """Mean seconds per phase over profiled steps, excluding the warm-up step."""
    records = [r for r in reader.timing() if not r.get("warmup")]
    if not records:
        return {}
    count = len(records)
    phases: dict[str, float] = {}
    for record in records:
        for name, seconds in (record.get("phases") or {}).items():
            phases[name] = phases.get(name, 0.0) + seconds
    total = sum(r.get("total", 0.0) for r in records) / count
    data = sum(r.get("data", 0.0) for r in records) / count
    other = sum(r.get("other", 0.0) for r in records) / count
    means = {name: value / count for name, value in phases.items()}
    compute = means.get("compute")
    return {
        "profiled_steps": count,
        "total": total,
        "data": data,
        "phases": means,
        "other": other,
        "outside_compute": (1.0 - compute / total) if compute is not None and total > 0 else None,
        "synced": all(r.get("synced") for r in records),
    }


def _differing(values: list[Any]) -> bool:
    return any(v != values[0] for v in values[1:])


def _provenance_cautions(readers: list[RunReader], provenances: list[dict]) -> list[dict]:
    cautions = []
    for reader, provenance in zip(readers, provenances, strict=True):
        code = provenance.get("code") or {}
        if code.get("dirty") and not code.get("patch_sha256"):
            cautions.append({
                "run": reader.id, "section": "code", "kind": "missing_patch_hash",
                "text": "This run is dirty without a recorded patch hash, so matching code cannot be established.",
            })
        if code.get("untracked_count", 0):
            cautions.append({
                "run": reader.id, "section": "code", "kind": "untracked_files",
                "text": "This run has untracked files whose contents were not read, so matching code cannot be established.",
            })
        datasets = provenance.get("datasets") or {}
        if any((record or {}).get("method", "stat") == "stat" for record in datasets.values()):
            cautions.append({
                "run": reader.id, "section": "data", "kind": "stat_fingerprint",
                "text": "This run used stat dataset fingerprints, so sizes and times were compared but contents were not read.",
            })
    return cautions


def compare(readers: list[RunReader]) -> dict[str, Any]:
    """Side-by-side comparison of two or more runs.

    `what_changed` lists which of config, code, data, environment, hardware and
    backend differ, which is the question to answer before reading any chart.
    """
    summaries = [summarize(r) for r in readers]
    configs = [flatten(r.config()) for r in readers]
    keys = sorted({k for c in configs for k in c})
    config_rows = []
    for key in keys:
        values = [c.get(key, _MISSING) for c in configs]
        config_rows.append({"key": key, "values": values, "differs": _differing(values)})

    provenances = [r.provenance() for r in readers]
    datasets = [p.get("datasets") or {} for p in provenances]
    aliases = sorted({alias for records in datasets for alias in records})
    data_fields = {}
    for alias in aliases:
        data_fields[f"{alias}.present"] = [alias in records for records in datasets]
        data_fields[f"{alias}.sha256"] = [(records.get(alias) or {}).get("sha256") for records in datasets]
        data_fields[f"{alias}.method"] = [
            (records.get(alias) or {}).get("method", "stat") if alias in records else None
            for records in datasets
        ]

    def field(section: str, name: str) -> list[Any]:
        return [(p.get(section) or {}).get(name) for p in provenances]

    sections = {
        "code": {
            "commit": field("code", "commit"),
            "dirty": field("code", "dirty"),
            "patch_sha256": field("code", "patch_sha256"),
            "untracked_count": field("code", "untracked_count"),
            "untracked_sha256": field("code", "untracked_sha256"),
        },
        "data": data_fields,
        "environment": {
            "kind": field("environment", "kind"),
            "name": [shareable_name(name) for name in field("environment", "name")],
            "python": field("environment", "python"),
            "fingerprint": field("environment", "fingerprint"),
        },
        "hardware": {
            "gpu": field("hardware", "gpu"),
            "gpu_driver": field("hardware", "gpu_driver"),
            "cpu": field("hardware", "cpu"),
            "os": field("hardware", "os"),
            "fingerprint": field("hardware", "fingerprint"),
        },
        "backend": {
            "backend": field("backend", "backend"),
            "framework": field("backend", "framework"),
            "device_name": field("backend", "device_name"),
            "fallback_from": field("backend", "fallback_from"),
        },
    }
    provenance_rows = {
        section: [
            {"key": name, "values": values, "differs": _differing(values)}
            for name, values in fields.items()
        ]
        for section, fields in sections.items()
    }
    what_changed = [s for s, rows in provenance_rows.items() if any(r["differs"] for r in rows)]
    if any(row["differs"] for row in config_rows):
        what_changed.insert(0, "config")

    summaries_by_run = [r.summary() for r in readers]
    metric_keys = sorted({k for s in summaries_by_run for k in s})
    metrics = [
        {"key": key, "values": [s.get(key) for s in summaries_by_run]} for key in metric_keys
    ]
    return {
        "runs": summaries,
        "config": config_rows,
        "provenance": provenance_rows,
        "what_changed": what_changed,
        "cautions": _provenance_cautions(readers, provenances),
        "metrics": metrics,
        "timing": [timing_breakdown(r) for r in readers],
    }
