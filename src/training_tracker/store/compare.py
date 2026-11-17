"""Comparing runs: what differs in config, code, data, environment, hardware and backend."""

from __future__ import annotations

from typing import Any

from .._util import sha256_text
from ..sdk.config import flatten
from .control import read_stop
from .reader import RunReader
from .shareable import shareable_name

_MISSING = None

# Raise this when `summarize` changes what it computes from files a finished
# run will never rewrite, so rows cached in the index are computed again.
# 2: the `failed` backend status and the backend hazard flags.
# 3: `remote`, the remote a pulled run came from.
SUMMARY_VERSION = 4


def current_backend(provenance: dict[str, Any]) -> dict[str, Any]:
    """The backend the run's latest session registered, or `{}` if it registered none.

    A run that was resumed by a script which never reported a device has no
    current backend, whatever an earlier session recorded.
    """
    sessions = provenance.get("backend_sessions") or []
    return (sessions[-1].get("backend") if sessions else provenance.get("backend")) or {}


def _backend_status(provenance: dict[str, Any], backend: dict[str, Any]) -> str:
    if provenance.get("backend_history"):
        return "mixed"
    if not backend.get("backend"):
        return "unverified"
    if backend.get("fallback_from"):
        return "fallback"
    caps = backend.get("capabilities") or {}
    # The probe ran and its FP32 check did not pass: the operation raised, or
    # its result did not match the CPU. A missing flag means no probe ran.
    if caps.get("fp32") is False:
        return "failed"
    checked = caps.get("device_checked")
    if caps.get("fp32") is True and checked is not None and checked == backend.get("device"):
        return "confirmed"
    return "reported"


_STATUS_NOTES = {
    "failed": "failed its device check",
    "reported": "reported, not checked",
    "fallback": "fallback",
    "mixed": "changed during the run",
}


def backend_label(summary: dict[str, Any], short: bool = False) -> str:
    """The backend of a run in words, with how far it can be trusted.

    A confirmed backend is shown by its name alone. `short` is for a table
    column; the long form explains an unverified backend in a sentence.
    """
    status = summary.get("backend_status", "unverified")
    name = summary.get("backend")
    if not name:
        if short:
            return "not verified"
        requested = summary.get("backend_requested") or "not recorded"
        return (
            "backend not verified: the script never reported which device it used "
            f"(requested: {requested})"
        )
    note = _STATUS_NOTES.get(status)
    if status == "fallback" and summary.get("fallback_from"):
        note = f"fallback from {summary['fallback_from']}"
    return f"{name} ({note})" if note else name


def _pulled_from(reader: RunReader) -> str | None:
    """The remote a pulled run came from: its name in the settings, or `ssh` or `colab`."""
    launch = reader.launch()
    value = (
        launch.get("pulled_from") if isinstance(launch, dict) and launch.get("imported") else None
    )
    return value if isinstance(value, str) and value else None


def summarize(reader: RunReader) -> dict[str, Any]:
    """The fields of a run that every listing and comparison needs.

    Confirmed means the capability probe executed a 64-by-64 FP32 linear
    forward pass on the selected device and its CPU-reference cosine exceeded
    0.999 (possibly cached for that device, driver and torch build). It does
    not verify the training workload or exclude framework CPU fallbacks.
    Older capability flags without device execution evidence are reported.
    Failed means that probe ran and its FP32 check raised or did not match.
    """
    meta = reader.meta()
    status = reader.status()
    provenance = reader.provenance()
    backend = current_backend(provenance)
    sessions = provenance.get("backend_sessions") or []
    requested = sessions[-1].get("requested") if sessions else None
    hardware = provenance.get("hardware") or {}
    environment = provenance.get("environment") or {}
    code = provenance.get("code") or {}
    annotations = reader.annotations()
    started, ended = status.get("started_at"), status.get("ended_at")
    events = reader.events()
    peaks = status.get("peaks") or {}
    if backend.get("backend") == "cpu" and not provenance.get("backend_history"):
        # The GPU's readings are the machine's, such as a desktop drawing on the
        # card. Listed as this run's peaks they read as its own use.
        peaks = {key: value for key, value in peaks.items() if not key.startswith("gpu/")}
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
                "backend_arch_unsupported",
                "hsa_override",
            )
        }
    )
    return {
        "summary_version": SUMMARY_VERSION,
        "id": reader.id,
        "name": meta.get("name"),
        "project": meta.get("project"),
        "group": meta.get("group"),
        "tags": annotations["tags"],
        "note": annotations["note"],
        "archived": annotations["archived"],
        "created": meta.get("created"),
        "state": reader.state(),
        "stop_requested": read_stop(reader.paths.stop_file),
        "started_at": started,
        "ended_at": ended,
        "duration_s": (ended - started) if started and ended else None,
        "exit_code": status.get("exit_code"),
        "failure": status.get("failure"),
        "last_step": status.get("last_step"),
        "peaks": peaks,
        "question": meta.get("question"),
        "prediction": meta.get("prediction"),
        "baseline": meta.get("baseline"),
        "instrumented": meta.get("instrumented", True),
        "remote": _pulled_from(reader),
        "backend": backend.get("backend"),
        "backend_requested": backend.get("requested")
        or requested
        or reader.launch().get("backend"),
        "backend_status": _backend_status(provenance, backend),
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
    """Seconds per step, separated by consecutive backend/framework sessions.

    Profiled means exclude warm-up. Unprofiled means weight mean_total by n
    and include no added synchronisation. Legacy records use history cutoffs.
    The top level includes only the current backend and framework.
    """
    records = reader.timing()
    if not records:
        return {}
    provenance = reader.provenance()
    current = current_backend(provenance)
    history = provenance.get("backend_history") or []
    sessions = provenance.get("backend_sessions") or []
    legacy = [dict(backend=b, sessions=[], records=[]) for b in [*history, current]]
    modern = [
        dict(backend=s.get("backend") or {}, sessions=[s["session"]], records=[]) for s in sessions
    ]
    by_session = {s["sessions"][0]: s for s in modern}
    for record in records:
        if record.get("session") in by_session:
            by_session[record["session"]]["records"].append(record)
        else:
            index = next(
                (i for i, b in enumerate(history) if record.get("t", 0) < b.get("until", 0)),
                len(history),
            )
            legacy[index]["records"].append(record)
            if "session" in record and record["session"] not in legacy[index]["sessions"]:
                legacy[index]["sessions"].append(record["session"])

    def identity(backend: dict[str, Any]) -> tuple[Any, Any]:
        return backend.get("backend"), backend.get("framework")

    stretches: list[dict[str, Any]] = []
    for part in [*[s for s in legacy if s["records"]], *modern]:
        if stretches and identity(stretches[-1]["backend"]) == identity(part["backend"]):
            stretches[-1]["records"].extend(part["records"])
            stretches[-1]["sessions"].extend(part["sessions"])
        else:
            stretches.append(part)
    if not stretches or identity(stretches[-1]["backend"]) != identity(current):
        stretches.append(dict(backend=current, sessions=[], records=[]))
    segments = [
        {
            **{key: s["backend"].get(key) for key in ("backend", "framework", "device_name")},
            "sessions": sorted(set(s["sessions"])),
            **_timing_figures(s["records"]),
        }
        for s in stretches
    ]
    selected = [
        r for s in stretches if identity(s["backend"]) == identity(current) for r in s["records"]
    ]
    return {**_timing_figures(selected), "segments": segments, "mixed_backends": len(segments) > 1}


def _timing_figures(records: list[dict[str, Any]]) -> dict[str, Any]:
    plain = [r for r in records if r.get("n", 0) > 0 and r.get("mean_total") is not None]
    unprofiled_steps = sum(r["n"] for r in plain)
    unprofiled = (
        sum(r["mean_total"] * r["n"] for r in plain) / unprofiled_steps
        if unprofiled_steps
        else None
    )
    records = [r for r in records if not r.get("warmup")]
    count = len(records)
    phases: dict[str, float] = {}
    for record in records:
        for name, seconds in (record.get("phases") or {}).items():
            phases[name] = phases.get(name, 0.0) + seconds
    total = sum(r.get("total", 0.0) for r in records) / count if count else None
    data = sum(r.get("data", 0.0) for r in records) / count if count else None
    other = sum(r.get("other", 0.0) for r in records) / count if count else None
    means = {name: value / count for name, value in phases.items()}
    compute = means.get("compute")
    return {
        "profiled_steps": count,
        "total": total,
        "data": data,
        "phases": means,
        "other": other,
        "outside_compute": (1.0 - compute / total)
        if compute is not None and total and total > 0
        else None,
        "synced": bool(records) and all(bool(r.get("synced")) for r in records),
        "step_time_unprofiled": unprofiled,
        "unprofiled_steps": unprofiled_steps,
    }


def _backend_cautions(summaries: list[dict[str, Any]]) -> list[dict[str, str]]:
    cautions = []
    for summary in summaries:
        status = summary["backend_status"]
        if status == "unverified":
            label = backend_label(summary)
            text = label[0].upper() + label[1:] + "."
        elif status == "mixed":
            text = (
                "This run changed backend or framework part-way; "
                "its step timings are listed per backend."
            )
        elif status == "fallback":
            text = (
                f"The requested backend {summary['fallback_from']} was unavailable; "
                f"{summary['backend']} was used."
            )
        elif status == "failed":
            text = (
                f"Backend {summary['backend']} failed its device check: a small FP32 "
                "computation on the device raised an error or did not match the CPU."
            )
        else:
            continue
        cautions.append({"run": summary["id"], "section": "backend", "kind": status, "text": text})
    return cautions


def _differing(values: list[Any]) -> bool:
    return any(v != values[0] for v in values[1:])


def _differing_known(values: list[Any]) -> bool:
    """Whether the recorded values differ, leaving out runs that recorded none.

    A missing value is not a difference: it is something that cannot be
    compared, and `_provenance_cautions` says so for the run concerned.
    """
    known = [v for v in values if v is not None]
    return _differing(known) if known else False


# What a run with no uncommitted changes and no untracked files records.
_NO_PATCH = sha256_text("")
_NO_UNTRACKED = sha256_text("[]")
_CODE_IDENTITY = ("patch_sha256", "untracked_count", "untracked_sha256")


def _code_identity(code: dict[str, Any]) -> dict[str, Any]:
    """The patch hash and untracked-file figures of a run, filled in where they are certain.

    Runs from before these were recorded have only the `dirty` flag, which
    any uncommitted change or untracked file set. A run that was not dirty
    therefore had neither, and compares equal to a clean run of today.
    """
    known = {name: code.get(name) for name in _CODE_IDENTITY}
    if code.get("dirty") is False:
        for name, clean in zip(_CODE_IDENTITY, (_NO_PATCH, 0, _NO_UNTRACKED), strict=True):
            if known[name] is None:
                known[name] = clean
    return known


def _provenance_cautions(readers: list[RunReader], provenances: list[dict]) -> list[dict]:
    cautions = []
    for reader, provenance in zip(readers, provenances, strict=True):
        code = provenance.get("code") or {}
        found = []
        if code.get("dirty") and not code.get("patch_sha256"):
            found.append(
                (
                    "code",
                    "missing_patch_hash",
                    "This run had uncommitted changes and recorded no hash of them, "
                    "so it cannot be shown to have run the same code as another run.",
                )
            )
        if code.get("untracked_count", 0):
            found.append(
                (
                    "code",
                    "untracked_files",
                    "This run's repository held untracked files, whose contents are not read, "
                    "so it cannot be shown to have run the same code as another run.",
                )
            )
        datasets = provenance.get("datasets") or {}
        if any((record or {}).get("method", "stat") == "stat" for record in datasets.values()):
            found.append(
                (
                    "data",
                    "stat_fingerprint",
                    "This run's dataset fingerprint covers file names, sizes and times; "
                    "file contents were not read.",
                )
            )
        cautions += [
            {"run": reader.id, "section": section, "kind": kind, "text": text}
            for section, kind, text in found
        ]
    return cautions


def _history_cautions(readers: list[RunReader]) -> list[dict[str, str]]:
    cautions = []
    for reader in readers:
        changed = set()
        config_changed = False
        nonfinite = {}
        for event in reader.events():
            if event.get("type") == "config_changed_on_resume":
                config_changed = True
                changed.update(event.get("changes") or {})
            elif event.get("type") == "nonfinite_metric":
                key = event.get("key", "unknown")
                nonfinite.setdefault(key, event.get("step"))
        if config_changed:
            keys = ", ".join(sorted(changed)) or "keys not recorded"
            cautions.append(
                {
                    "run": reader.id,
                    "section": "config",
                    "kind": "config_changed_on_resume",
                    "text": f"Config changed on resume ({keys}); config.json keeps initial values.",
                }
            )
        if nonfinite:
            metrics = ", ".join(f"{key} at step {step}" for key, step in sorted(nonfinite.items()))
            cautions.append(
                {
                    "run": reader.id,
                    "section": "metrics",
                    "kind": "nonfinite_metric",
                    "text": f"Non-finite metrics first recorded: {metrics}.",
                }
            )
    return cautions


def _selection_text(selection: Any) -> str | None:
    """One line for a recorded data selection, the same for the same choice."""
    if not isinstance(selection, dict):
        return None
    head = f"{selection.get('kind')}: {selection.get('examples')} of {selection.get('of')}"
    rest = sorted((k, v) for k, v in selection.items() if k not in ("kind", "examples", "of"))
    return head + "".join(f", {key} {value}" for key, value in rest)


def _difference_rows(
    readers: list[RunReader], provenances: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Each config key and each provenance field of the runs, with whether it differs."""
    configs = [flatten(r.config()) for r in readers]
    keys = sorted({k for c in configs for k in c})
    config_rows = []
    for key in keys:
        values = [c.get(key, _MISSING) for c in configs]
        config_rows.append({"key": key, "values": values, "differs": _differing(values)})

    datasets = [p.get("datasets") or {} for p in provenances]
    aliases = sorted({alias for records in datasets for alias in records})
    data_fields = {}
    for alias in aliases:
        data_fields[f"{alias}.present"] = [alias in records for records in datasets]
        data_fields[f"{alias}.sha256"] = [
            (records.get(alias) or {}).get("sha256") for records in datasets
        ]
        data_fields[f"{alias}.method"] = [
            (records.get(alias) or {}).get("method", "stat") if alias in records else None
            for records in datasets
        ]

    # A run that trained on a part of its data recorded which (`Run.data_selection`). The
    # dataset's own fingerprint cannot tell: it is the same for a tenth as for the whole.
    selections = [p.get("data_selection") or {} for p in provenances]
    for name in sorted({name for records in selections for name in records}):
        data_fields[f"{name}.selection"] = [
            _selection_text(records[name]) if name in records else None for records in selections
        ]

    def field(section: str, name: str) -> list[Any]:
        return [(p.get(section) or {}).get(name) for p in provenances]

    identities = [_code_identity(p.get("code") or {}) for p in provenances]
    backends = [current_backend(p) for p in provenances]
    sections = {
        "code": {
            "commit": field("code", "commit"),
            "dirty": field("code", "dirty"),
            **{name: [i[name] for i in identities] for name in _CODE_IDENTITY},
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
            name: [b.get(name) for b in backends]
            for name in ("backend", "framework", "device_name", "fallback_from")
        },
    }

    # The GPU's name and driver are shown as recorded, but whether they differ
    # is decided by what the hardware fingerprint hashes: on Linux the PCI ID
    # and kernel release, which older records stored in `gpu` and
    # `gpu_driver` themselves. A readable name alone is not a new GPU.
    hardwares = [p.get("hardware") or {} for p in provenances]
    hardware_identity = {
        "gpu": [h.get("gpu_pci_id") or h.get("gpu") for h in hardwares],
        "gpu_driver": [h.get("gpu_driver_fingerprint") or h.get("gpu_driver") for h in hardwares],
    }

    def differs(section: str, name: str, values: list[Any]) -> bool:
        if section == "hardware" and name in hardware_identity:
            return _differing(hardware_identity[name])
        # A run from before the code identity was recorded has nothing to compare.
        unknowable = section == "code" and name in _CODE_IDENTITY
        return _differing_known(values) if unknowable else _differing(values)

    provenance_rows = {
        section: [
            {"key": name, "values": values, "differs": differs(section, name, values)}
            for name, values in fields.items()
        ]
        for section, fields in sections.items()
    }
    return config_rows, provenance_rows


# What two runs can be asked to share: where they are filed, or a whole section
# of what `compare` sets side by side. One config key is written `config.KEY`.
SHARED_FIELDS = (
    "project",
    "group",
    "config",
    "code",
    "data",
    "environment",
    "hardware",
    "backend",
)


def runs_sharing(
    reference: RunReader, others: list[RunReader], fields: list[str]
) -> list[RunReader]:
    """The runs among `others` that recorded the same as `reference` in every one of `fields`.

    This is how a set of runs is chosen for a controlled comparison: hold the
    data and the code fixed, say, and what `compare` then lists as differing
    is what was varied.

    A section is the same when `compare` would list no difference in it, so
    the two never disagree. That includes a section in which neither run
    recorded anything. Raises ValueError for a field that is not in
    `SHARED_FIELDS` and not `config.KEY`, and for a config key the reference
    run does not have.
    """
    reference_config = flatten(reference.config())
    for field in fields:
        if field.startswith("config."):
            key = field[len("config.") :]
            if key not in reference_config:
                known = ", ".join(sorted(reference_config)) or "none"
                raise ValueError(f"{reference.id} has no config key {key!r} (its keys: {known})")
        elif field not in SHARED_FIELDS:
            raise ValueError(
                f"{field!r} is not something runs can be matched on; "
                f"use {', '.join(SHARED_FIELDS)} or config.KEY"
            )
    reference_meta, reference_provenance = reference.meta(), reference.provenance()
    found = []
    for other in others:
        config_rows, provenance_rows = _difference_rows(
            [reference, other], [reference_provenance, other.provenance()]
        )
        changed = {row["key"] for row in config_rows if row["differs"]}
        filed = {
            name: other.meta().get(name) == reference_meta.get(name)
            for name in ("project", "group")
        }
        if all(_shares(field, filed, changed, provenance_rows) for field in fields):
            found.append(other)
    return found


def _shares(
    field: str,
    filed: dict[str, bool],
    changed: set[str],
    provenance_rows: dict[str, list[dict[str, Any]]],
) -> bool:
    if field in filed:
        return filed[field]
    if field == "config":
        return not changed
    if field.startswith("config."):
        return field[len("config.") :] not in changed
    return not any(row["differs"] for row in provenance_rows[field])


def compare(readers: list[RunReader]) -> dict[str, Any]:
    """Side-by-side comparison of two or more runs.

    `what_changed` lists which of config, code, data, environment, hardware and
    backend differ, which is the question to answer before reading any chart.
    """
    summaries = [summarize(r) for r in readers]
    provenances = [r.provenance() for r in readers]
    config_rows, provenance_rows = _difference_rows(readers, provenances)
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
        "cautions": (
            _backend_cautions(summaries)
            + _provenance_cautions(readers, provenances)
            + _history_cautions(readers)
        ),
        "metrics": metrics,
        "timing": [timing_breakdown(r) for r in readers],
    }
