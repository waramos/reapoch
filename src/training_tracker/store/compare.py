"""Comparing runs: what differs in config, code, data, environment, hardware and backend."""

from __future__ import annotations

import math
from typing import Any

from .._util import sha256_text
from ..sdk.config import flatten
from .control import read_stop
from .declarations import best as best_declared
from .declarations import load as load_declarations
from .declarations import primary_result
from .energy import configured_energy_settings, run_energy
from .layout import TERMINAL_STATES
from .reader import RunReader, _number
from .shareable import shareable_name

_MISSING = None

# Raise this when `summarize` changes what it computes from files a finished
# run will never rewrite, so rows cached in the index are computed again.
# 2: the `failed` backend status and the backend hazard flags.
# 3: `remote`, the remote a pulled run came from.
# 5: `untrusted_text` and `untrusted_source` for imported/pulled runs.
# 6: `result`, the declared primary metric's best value, for the run list.
SUMMARY_VERSION = 6


def _latest_session(provenance: dict[str, Any]) -> dict[str, Any] | None:
    """The last backend session a run recorded, or None if it recorded none.

    A bundle can hold anything here: a value that is not a list counts as no
    sessions, and a last session that is not an object as one that registered nothing.
    """
    sessions = provenance.get("backend_sessions")
    if not isinstance(sessions, list) or not sessions:
        return None
    return sessions[-1] if isinstance(sessions[-1], dict) else {}


def provenance_section(provenance: dict[str, Any], name: str) -> dict[str, Any]:
    """One part of a run's provenance, or `{}` if it is missing or not an object."""
    value = provenance.get(name)
    return value if isinstance(value, dict) else {}


def _object(value: Any) -> dict[str, Any]:
    """The value if it is an object, else `{}`: a bundle can hold anything where one belongs."""
    return value if isinstance(value, dict) else {}


def _session_number(value: Any) -> int | None:
    """A session's number, a whole number as the SDK writes it; None for anything else."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def current_backend(provenance: dict[str, Any]) -> dict[str, Any]:
    """The backend the run's latest session registered, or `{}` if it registered none.

    A run that was resumed by a script which never reported a device has no
    current backend, whatever an earlier session recorded.
    """
    session = _latest_session(provenance)
    backend = provenance.get("backend") if session is None else session.get("backend")
    return (backend if isinstance(backend, dict) else None) or {}


def _backend_status(provenance: dict[str, Any], backend: dict[str, Any]) -> str:
    if provenance.get("backend_history"):
        return "mixed"
    if not backend.get("backend"):
        return "unverified"
    if backend.get("fallback_from"):
        return "fallback"
    caps = _object(backend.get("capabilities"))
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


def _failure_summary(failure: Any) -> Any:
    if isinstance(failure, dict) and "traceback" in failure:
        return {key: value for key, value in failure.items() if key != "traceback"}
    return failure


def _last_step(reader: RunReader, state: str, recorded: Any) -> Any:
    """The step a run ended on: the one recorded at its end, or else that of its last point.

    Only the script's own ending records one. A run that is still going, or that was
    killed, has none or an old one, and the points it logged are there.
    """
    if recorded is not None and state in TERMINAL_STATES:
        return recorded
    points = reader.scalars()
    step = points[-1].get("step") if points else None
    return step if isinstance(step, int) and not isinstance(step, bool) else recorded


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
    session = _latest_session(provenance)
    requested = session.get("requested") if session else None
    hardware = provenance_section(provenance, "hardware")
    environment = provenance_section(provenance, "environment")
    code = provenance_section(provenance, "code")
    annotations = reader.annotations()
    # A time that is not a finite number cannot be shown or subtracted: it counts as not recorded.
    started, ended = _number(status.get("started_at")), _number(status.get("ended_at"))
    events = reader.events()
    # Peaks that are not an object, as a bundle's can be, are not recorded.
    peaks = _object(status.get("peaks"))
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
    source = reader.untrusted_source()
    state = reader.state()
    summary = {
        "summary_version": SUMMARY_VERSION,
        "result": primary_result(reader),
        "id": reader.id,
        "name": meta.get("name"),
        "project": meta.get("project"),
        "group": meta.get("group"),
        "tags": annotations["tags"],
        "note": annotations["note"],
        "archived": annotations["archived"],
        "created": meta.get("created"),
        "state": state,
        "stop_requested": read_stop(reader.paths.stop_file),
        "started_at": started,
        "ended_at": ended,
        "duration_s": (ended - started) if started and ended else None,
        "exit_code": status.get("exit_code"),
        # The traceback stays in status.json: listings and the index need only the summary.
        "failure": _failure_summary(status.get("failure")),
        "last_step": _last_step(reader, state, status.get("last_step")),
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
    if source is not None:
        summary["untrusted_text"] = True
        summary["untrusted_source"] = source
    return summary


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
    # A bundle can bring any JSON. A history or sessions that are not a list count as none,
    # an entry or a backend that is not an object as one that recorded nothing, and a
    # session number that is not a whole number or a time that is not a number as not recorded.
    history = provenance.get("backend_history")
    history = [_object(b) for b in history] if isinstance(history, list) else []
    sessions = provenance.get("backend_sessions")
    sessions = [_object(s) for s in sessions] if isinstance(sessions, list) else []
    untils = [_number(b.get("until")) or 0.0 for b in history]
    legacy = [dict(backend=b, sessions=[], records=[]) for b in [*history, current]]
    modern = []
    for s in sessions:
        number = _session_number(s.get("session"))
        modern.append(
            dict(
                backend=_object(s.get("backend")),
                sessions=[] if number is None else [number],
                records=[],
            )
        )
    by_session = {s["sessions"][0]: s for s in modern if s["sessions"]}
    for record in records:
        number = _session_number(record.get("session"))
        if number in by_session:
            by_session[number]["records"].append(record)
        else:
            t = _number(record.get("t")) or 0.0
            index = next((i for i, until in enumerate(untils) if t < until), len(untils))
            legacy[index]["records"].append(record)
            if number is not None and number not in legacy[index]["sessions"]:
                legacy[index]["sessions"].append(number)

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


def _figures(record: dict[str, Any]) -> dict[str, Any]:
    """The figures of one timing record, leaving out those that are not what they should be.

    A bundle can bring any JSON: a time that is not a finite number, phases that are not
    an object and a count of steps that is not a whole number count as not recorded.
    """
    figures = {key: record.get(key) for key in ("warmup", "synced")}
    for key in ("total", "data", "other", "mean_total"):
        if (value := _number(record.get(key))) is not None:
            figures[key] = value
    n = record.get("n")
    # No run takes 2**53 steps, and the sum of the counts, which the mean is divided by,
    # must stay small enough to become a float.
    if isinstance(n, int) and not isinstance(n, bool) and n < 2**53:
        figures["n"] = n
    for key in ("phases", "inclusive"):
        times = record.get(key)
        figures[key] = {
            name: value
            for name, seconds in (times.items() if isinstance(times, dict) else ())
            if (value := _number(seconds)) is not None
        }
    return figures


def _timing_figures(records: list[dict[str, Any]]) -> dict[str, Any]:
    records = [_figures(r) for r in records]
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
    if compute is not None:
        # All of the compute phase, with the phases timed inside it: `phases` holds each
        # one's own time, and a record without nesting has no `inclusive`.
        compute = (
            sum(
                (r.get("inclusive") or {}).get(
                    "compute", (r.get("phases") or {}).get("compute", 0.0)
                )
                for r in records
            )
            / count
        )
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


def _environment_identity(environments: list[dict[str, Any]]) -> list[Any]:
    """What decides whether the runs' environments differ: one value for each run.

    A pixi environment's fingerprint hashes the whole lockfile, which covers every
    environment of the project: adding a second one changed the fingerprint of the first,
    and two runs with the same packages were listed as differing in their environment
    (2026-12-21). Where every run recorded the lockfile's entry for its own environment,
    that entry and the environment's name decide. Otherwise the fingerprint does, as before.
    """
    parts = [e.get("lock_environment_sha256") for e in environments]
    if all(isinstance(part, str) and part for part in parts):
        return [
            [e.get("kind"), e.get("name"), part]
            for e, part in zip(environments, parts, strict=True)
        ]
    return [e.get("fingerprint") for e in environments]


def _lockfile_caution(readers: list[RunReader], provenances: list[dict]) -> list[dict]:
    """Said once when the fingerprints differ and the recorded Python packages do not.

    Runs from before the lockfile's entry was recorded cannot be told apart any better:
    the lockfile may have changed for another environment, or in a package that is not a
    Python one. The difference stays listed, with what is known about it.
    """
    environments = [provenance_section(p, "environment") for p in provenances]
    identity = _environment_identity(environments)
    frozen = [e.get("freeze_sha256") for e in environments]
    if (
        not _differing(identity)
        or identity != [e.get("fingerprint") for e in environments]
        or any(e.get("kind") != "pixi" for e in environments)
        or not all(isinstance(value, str) and value for value in frozen)
        or _differing(frozen)
        or _differing([e.get("name") for e in environments])
    ):
        return []
    text = (
        "The environment fingerprints differ, but these runs recorded the same list of "
        "installed Python packages. A pixi lockfile covers every environment of its project, "
        "so a change to another environment changes this fingerprint too. A package that is "
        "not a Python package may still differ."
    )
    # One for each run, as every caution names the run it is about.
    return [
        {"run": reader.id, "section": "environment", "kind": "lockfile_only", "text": text}
        for reader in readers
    ]


def _provenance_cautions(readers: list[RunReader], provenances: list[dict]) -> list[dict]:
    cautions = _lockfile_caution(readers, provenances)
    for reader, provenance in zip(readers, provenances, strict=True):
        code = provenance_section(provenance, "code")
        found = []
        if code.get("available") is False:
            # Every field of the code is empty for such a run, and two runs with nothing
            # recorded "do not differ". Runs unpacked on a rented machine, outside any
            # repository, were compared that way and shown as the same code (2026-11-18).
            found.append(
                (
                    "code",
                    "code_not_recorded",
                    "This run was started outside a git repository and recorded nothing about "
                    "its code, so it cannot be shown to have run the same code as another run.",
                )
            )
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
        datasets = provenance_section(provenance, "datasets")
        if any(_object(record).get("method", "stat") == "stat" for record in datasets.values()):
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
                changed.update(_object(event.get("changes")))
            elif event.get("type") == "nonfinite_metric":
                key = event.get("key")
                nonfinite.setdefault(key if isinstance(key, str) else "unknown", event.get("step"))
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

    datasets = [provenance_section(p, "datasets") for p in provenances]
    aliases = sorted({alias for records in datasets for alias in records})
    data_fields = {}
    for alias in aliases:
        data_fields[f"{alias}.present"] = [alias in records for records in datasets]
        data_fields[f"{alias}.sha256"] = [
            _object(records.get(alias)).get("sha256") for records in datasets
        ]
        data_fields[f"{alias}.method"] = [
            _object(records.get(alias)).get("method", "stat") if alias in records else None
            for records in datasets
        ]

    # A run that trained on a part of its data recorded which (`Run.data_selection`). The
    # dataset's own fingerprint cannot tell: it is the same for a tenth as for the whole.
    selections = [provenance_section(p, "data_selection") for p in provenances]
    for name in sorted({name for records in selections for name in records}):
        data_fields[f"{name}.selection"] = [
            _selection_text(records[name]) if name in records else None for records in selections
        ]

    def field(section: str, name: str) -> list[Any]:
        return [provenance_section(p, section).get(name) for p in provenances]

    identities = [_code_identity(provenance_section(p, "code")) for p in provenances]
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
    hardwares = [provenance_section(p, "hardware") for p in provenances]
    hardware_identity = {
        "gpu": [h.get("gpu_pci_id") or h.get("gpu") for h in hardwares],
        "gpu_driver": [h.get("gpu_driver_fingerprint") or h.get("gpu_driver") for h in hardwares],
    }

    environment_identity = _environment_identity(
        [provenance_section(p, "environment") for p in provenances]
    )

    def differs(section: str, name: str, values: list[Any]) -> bool:
        if section == "hardware" and name in hardware_identity:
            return _differing(hardware_identity[name])
        if section == "environment" and name == "fingerprint":
            return _differing(environment_identity)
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


_ELIGIBLE_BEST_STATES = ("finished", "stopped")


def _exclusion_reason(reader: RunReader, state: str) -> dict[str, str]:
    """Machine-readable kind and plain-English reason for leaving a run out of best_run."""
    if state == "failed":
        return {"run": reader.id, "kind": "failed", "reason": "run failed"}
    if state == "stale":
        recorded = reader.status().get("state")
        reason = (
            "never started (no live process)"
            if recorded == "created"
            else "recorded as running with no live process"
        )
        return {"run": reader.id, "kind": "stale", "reason": reason}
    if state == "running":
        return {"run": reader.id, "kind": "running", "reason": "run is still running"}
    if state == "created":
        return {"run": reader.id, "kind": "created", "reason": "run has not finished"}
    return {"run": reader.id, "kind": "not_finished", "reason": f"run state is {state}"}


def _state_cautions(summaries: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Caution when a compared run was stopped on request and did not finish."""
    return [
        {
            "run": summary["id"],
            "section": "state",
            "kind": "stopped",
            "text": "This run was stopped on request and did not run to its end.",
        }
        for summary in summaries
        if summary["state"] == "stopped"
    ]


def _declared_comparison(
    readers: list[RunReader],
    states: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Build the `declared` comparison block and cautions for disagreements or gaps."""
    if states is None:
        states = [reader.state() for reader in readers]
    decls = [load_declarations(reader) for reader in readers]
    tasks = [d["task"] for d in decls]
    primaries = [d["primary"] for d in decls]
    cautions: list[dict[str, str]] = []
    all_ids = ", ".join(reader.id for reader in readers)

    if _differing(tasks):
        labels = ", ".join(
            f"{reader.id}: {task or 'undeclared'}"
            for reader, task in zip(readers, tasks, strict=True)
        )
        cautions.append(
            {
                "run": all_ids,
                "section": "declared",
                "kind": "task_differs",
                "text": f"Runs declare different tasks ({labels}).",
            }
        )
    if _differing(primaries):
        labels = ", ".join(
            f"{reader.id}: {primary or 'undeclared'}"
            for reader, primary in zip(readers, primaries, strict=True)
        )
        cautions.append(
            {
                "run": all_ids,
                "section": "declared",
                "kind": "primary_differs",
                "text": f"Runs declare different primary metrics ({labels}).",
            }
        )

    excluded = [
        _exclusion_reason(reader, state)
        for reader, state in zip(readers, states, strict=True)
        if state not in _ELIGIBLE_BEST_STATES
    ]

    metric_block: dict[str, dict[str, Any]] = {}
    for key in sorted({name for d in decls for name in d["metrics"]}):
        directions = [
            d["metrics"][key]["direction"] if key in d["metrics"] else None for d in decls
        ]
        sources = [d["metrics"][key]["source"] if key in d["metrics"] else None for d in decls]
        splits = [d["metrics"][key]["split"] if key in d["metrics"] else None for d in decls]
        reductions = [
            d["metrics"][key]["reduction"] or None if key in d["metrics"] else None for d in decls
        ]
        bests: list[dict[str, Any] | None] = []
        for reader, direction in zip(readers, directions, strict=True):
            if direction is None:
                bests.append(None)
                continue
            found = best_declared(reader, key)
            bests.append(
                {"value": found["value"], "step": found["step"]} if found is not None else None
            )

        non_null_dirs = {d for d in directions if d is not None}
        non_null_splits = {s for s in splits if s is not None}
        non_null_reductions = {r for r in reductions if r is not None}
        split_conflict = len(non_null_splits) > 1
        reduction_conflict = len(non_null_reductions) > 1

        best_run: str | None = None
        if (
            len(directions) > 0
            and len(non_null_dirs) == 1
            and None not in directions
            and not split_conflict
            and not reduction_conflict
        ):
            direction = directions[0]
            candidates = [
                (entry["value"], reader.id)
                for reader, state, entry in zip(readers, states, bests, strict=True)
                if entry is not None and state in _ELIGIBLE_BEST_STATES
            ]
            if candidates:
                # Equal values are ordered by run id, the same rule the printed headline
                # uses, so the two can never name different runs.
                sign = 1 if direction == "min" else -1
                best_run = min(candidates, key=lambda pair: (sign * pair[0], pair[1]))[1]

        if len(non_null_dirs) > 1:
            labels = ", ".join(
                f"{reader.id}: {d or 'undeclared'}"
                for reader, d in zip(readers, directions, strict=True)
            )
            cautions.append(
                {
                    "run": all_ids,
                    "section": "declared",
                    "kind": "direction_conflict",
                    "text": f"Runs declare different directions for {key} ({labels}).",
                }
            )
        elif None in directions:
            missing = [
                reader.id for reader, d in zip(readers, directions, strict=True) if d is None
            ]
            cautions.append(
                {
                    "run": ", ".join(missing),
                    "section": "declared",
                    "kind": "undeclared_metric",
                    "text": (
                        f"Metric {key} has a declared direction for some runs, "
                        f"but not {', '.join(missing)}."
                    ),
                }
            )

        if split_conflict:
            labels = ", ".join(
                f"{reader.id}: {s or 'undeclared'}"
                for reader, s in zip(readers, splits, strict=True)
            )
            cautions.append(
                {
                    "run": all_ids,
                    "section": "declared",
                    "kind": "split_differs",
                    "text": f"Runs declare different splits for {key} ({labels}).",
                }
            )

        if reduction_conflict:
            labels = ", ".join(
                f"{reader.id}: {r or 'undeclared'}"
                for reader, r in zip(readers, reductions, strict=True)
            )
            cautions.append(
                {
                    "run": all_ids,
                    "section": "declared",
                    "kind": "reduction_differs",
                    "text": f"Runs declare different reductions for {key} ({labels}).",
                }
            )

        metric_block[key] = {
            "directions": directions,
            "sources": sources,
            "splits": splits,
            "reductions": reductions,
            "best": bests,
            "best_run": best_run,
            "excluded": list(excluded),
        }

    return {"task": tasks, "primary": primaries, "metrics": metric_block}, cautions


def _energy_cautions(
    readers: list[RunReader], energies: list[dict[str, Any]]
) -> list[dict[str, str]]:
    cautions: list[dict[str, str]] = []
    measured = [e["measured"] for e in energies]
    if any(measured) and not all(measured):
        missing = [r.id for r, e in zip(readers, energies, strict=True) if not e["measured"]]
        cautions.append(
            {
                "run": ", ".join(missing),
                "section": "energy",
                "kind": "unmeasured_energy",
                "text": (
                    f"GPU energy was measured for some runs, but not {', '.join(missing)}, "
                    "so their energy cannot be compared."
                ),
            }
        )
    for reader, energy in zip(readers, energies, strict=True):
        if not energy["measured"]:
            continue
        if energy["used_gpu"] is False:
            cautions.append(
                {
                    "run": reader.id,
                    "section": "energy",
                    "kind": "gpu_unused",
                    "text": (
                        "The GPU energy figure is the GPU's draw while the run was alive; "
                        "the run itself did not use the GPU."
                    ),
                }
            )
        elif energy["used_gpu"] is None:
            cautions.append(
                {
                    "run": reader.id,
                    "section": "energy",
                    "kind": "gpu_usage_unknown",
                    "text": (
                        "The GPU energy figure is the GPU's draw while the run was alive; "
                        "the tool cannot tell whether the run used the GPU."
                    ),
                }
            )
    return cautions


def _energy_per_improvement(
    readers: list[RunReader],
    summaries_by_run: list[dict[str, dict[str, float]]],
    declared: dict[str, Any],
    energies: list[dict[str, Any]],
) -> dict[str, Any]:
    """GPU energy divided by primary-metric improvement when every run shares metric and mode."""
    n = len(readers)
    primaries = declared["primary"]
    empty = [None] * n
    if not any(primaries):
        return {
            "metric": None,
            "direction": None,
            "reason": "not shown (no run declares a primary metric)",
            "improvement": empty,
            "gpu_kwh_per_unit": empty,
        }
    if any(p is None for p in primaries):
        return {
            "metric": None,
            "direction": None,
            "reason": "not shown (not all runs declare a primary metric)",
            "improvement": empty,
            "gpu_kwh_per_unit": empty,
        }
    if len(set(primaries)) != 1:
        return {
            "metric": None,
            "direction": None,
            "reason": "not shown (runs declare different primary metrics)",
            "improvement": empty,
            "gpu_kwh_per_unit": empty,
        }

    primary = primaries[0]
    entry = declared["metrics"].get(primary)
    directions = entry["directions"] if entry else [None] * n
    if any(d is None for d in directions):
        return {
            "metric": primary,
            "direction": None,
            "reason": f"not shown (not all runs declare a direction for {primary})",
            "improvement": empty,
            "gpu_kwh_per_unit": empty,
        }
    if len(set(directions)) != 1 or directions[0] not in ("min", "max"):
        return {
            "metric": primary,
            "direction": None,
            "reason": f"not shown (runs declare different directions for {primary})",
            "improvement": empty,
            "gpu_kwh_per_unit": empty,
        }

    for what, declared_values in (("splits", entry["splits"]), ("reductions", entry["reductions"])):
        if len({value for value in declared_values if value is not None}) > 1:
            # The same refusal as naming a best run: the two numbers are not one measure.
            return {
                "metric": primary,
                "direction": None,
                "reason": f"not shown (runs declare different {what} for {primary})",
                "improvement": empty,
                "gpu_kwh_per_unit": empty,
            }

    direction = directions[0]
    improvements: list[float | None] = []
    per_unit: list[float | None] = []
    for summary_map, best, energy in zip(summaries_by_run, entry["best"], energies, strict=True):
        metric_summary = summary_map.get(primary)
        first = metric_summary.get("first") if metric_summary else None
        imp: float | None = None
        if (
            first is not None
            and not isinstance(first, bool)
            and isinstance(first, (int, float))
            and math.isfinite(first)
            and best is not None
            and math.isfinite(best["value"])
        ):
            imp = (first - best["value"]) if direction == "min" else (best["value"] - first)
        improvements.append(imp)
        kwh = energy["gpu_energy_kwh"] if energy["measured"] else None
        per_unit.append(
            (kwh / imp) if (kwh is not None and imp is not None and imp > 0.0) else None
        )

    reason: str | None = None
    if all(v is None for v in per_unit):
        if not any(e["measured"] for e in energies):
            reason = "not shown (GPU energy was not measured)"
        else:
            reason = f"not shown (no measured run improved on {primary})"

    return {
        "metric": primary,
        "direction": direction,
        "reason": reason,
        "improvement": improvements,
        "gpu_kwh_per_unit": per_unit,
    }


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
    declared, declared_cautions = _declared_comparison(readers, [s["state"] for s in summaries])
    energy_cfg = configured_energy_settings()
    energies = [run_energy(r, **energy_cfg, strict_country=False) for r in readers]
    energy_cautions = _energy_cautions(readers, energies)
    epi = _energy_per_improvement(readers, summaries_by_run, declared, energies)
    result = {
        "runs": summaries,
        "config": config_rows,
        "provenance": provenance_rows,
        "what_changed": what_changed,
        "cautions": (
            _state_cautions(summaries)
            + _backend_cautions(summaries)
            + _provenance_cautions(readers, provenances)
            + _history_cautions(readers)
            + declared_cautions
            + energy_cautions
        ),
        "metrics": metrics,
        "declared": declared,
        "timing": [timing_breakdown(r) for r in readers],
        "energy": energies,
        "energy_per_improvement": epi,
    }
    untrusted_sources = [s for r in readers if (s := r.untrusted_source()) is not None]
    if untrusted_sources:
        result["untrusted_text"] = True
        result["untrusted_source"] = ", ".join(dict.fromkeys(untrusted_sources))
    return result
