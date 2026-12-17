"""Shapes the dashboard can display, including for runs imported from other stores."""

from __future__ import annotations

from typing import Any

from ..store.compare import _object
from ..store.reader import RunReader, _number, _texts

Record = dict[str, Any]


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _strings(record: Record, *keys: str) -> Record:
    shown = dict(record)
    for key in keys:
        if key in shown and not isinstance(shown[key], str):
            shown[key] = None
    return shown


def _numbers(value: Any) -> Record:
    return {k: v for k, v in _object(value).items() if _number(v) is not None}


def _optional_numbers(record: Record, *keys: str) -> None:
    for key in keys:
        if _number(record.get(key)) is None:
            record.pop(key, None)


def _session(record: Record) -> None:
    if not isinstance(record.get("session"), int) or _number(record["session"]) is None:
        record.pop("session", None)


def status(value: Record) -> Record:
    shown = dict(value)
    for key in ("created", "started_at", "ended_at", "duration_s", "exit_code", "last_step"):
        if key in shown and _number(shown[key]) is None:
            shown[key] = None
    if "state" in shown and not isinstance(shown["state"], str):
        # Match RunReader.state() so listings and filters agree.
        shown["state"] = "unknown"
    if "peaks" in shown:
        shown["peaks"] = _numbers(shown["peaks"])
    if "failure" in shown:
        failure = dict(_object(shown["failure"]))
        for key in ("type", "message", "stderr", "traceback"):
            if not isinstance(failure.get(key), str):
                failure.pop(key, None)
        shown["failure"] = failure if "type" in failure or "message" in failure else None
    return shown


_BACKEND = ("backend", "device_name", "framework", "fallback_from")


def row(value: Record) -> Record:
    shown = _strings(
        status(value),
        "name",
        "project",
        "group",
        "question",
        "prediction",
        "baseline",
        "remote",
        "backend_requested",
        *_BACKEND,
        "gpu",
        "hardware_fingerprint",
        "environment",
        "environment_kind",
        "environment_fingerprint",
        "commit",
    )
    if value.get("backend") is not None and shown["backend"] is None and "backend_status" in shown:
        shown["backend_status"] = "unverified"
    if "dirty" in shown and not isinstance(shown["dirty"], bool):
        shown["dirty"] = None
    if "instrumented" in shown and not isinstance(shown["instrumented"], bool):
        shown["instrumented"] = False
    for key in ("tags", "flags"):
        if key in shown:
            shown[key] = _texts(shown[key])
    if "note" in shown and not isinstance(shown["note"], str):
        shown["note"] = ""
    if "archived" in shown and not isinstance(shown["archived"], bool):
        shown["archived"] = False
    if "params" in shown:
        shown["params"] = _object(shown["params"])
    result = _object(shown.get("result"))
    if "result" in shown and not (
        isinstance(result.get("metric"), str)
        and result.get("kind") == "best"
        and _number(result.get("step")) is not None
        and _number(result.get("value")) is not None
    ):
        shown["result"] = None
    if "metrics" in shown:
        shown["metrics"] = {
            k: metric(v)
            for k, v in _object(shown["metrics"]).items()
            if isinstance(v, dict) and _number(v.get("count")) is not None
        }
    return shown


def metric(value: Record) -> Record:
    shown = dict(value)
    _optional_numbers(
        shown, "first_step", "last_step", "min_step", "max_step", "min", "max", "mean"
    )
    if "last" in shown and _number(shown["last"]) is None:
        shown["last"] = None
    return shown


def _backend(value: Any) -> Record | None:
    if not isinstance(value, dict):
        return None
    shown = _strings(value, *_BACKEND, "requested", "selected_by", "device", "driver")
    _optional_numbers(shown, "until")
    if "vram_total_mb" in shown and _number(shown["vram_total_mb"]) is None:
        shown["vram_total_mb"] = None
    if "capabilities" in shown:
        caps = dict(_object(shown["capabilities"]))
        if "errors" in caps:
            caps["errors"] = {
                k: v for k, v in _object(caps["errors"]).items() if isinstance(v, str)
            }
        shown["capabilities"] = caps
    return shown


def _dataset(value: Record) -> Record:
    shown = dict(value)
    for key in ("sha256", "method"):
        if not isinstance(shown.get(key), str):
            shown.pop(key, None)
    _optional_numbers(shown, "files", "bytes")
    # A fingerprint must not replace its own alias when lineage flattens the mapping.
    shown.pop("alias", None)
    return shown


def provenance(value: Any) -> Record:
    shown = dict(_object(value))
    if "backend" in shown:
        shown["backend"] = _backend(shown["backend"])
    if "backend_history" in shown:
        shown["backend_history"] = [
            backend
            for item in _list(shown["backend_history"])
            if (backend := _backend(item)) is not None
        ]
    if "backend_sessions" in shown:
        sessions = []
        for item in _list(shown["backend_sessions"]):
            # Keep an empty last session: dropping it would credit the previous device.
            session = _strings(_object(item), "requested")
            _session(session)
            if "backend" in session:
                session["backend"] = _backend(session["backend"])
            sessions.append(session)
        shown["backend_sessions"] = sessions
    if "code" in shown:
        code = _strings(
            _object(shown["code"]), "commit", "branch", "patch_sha256", "untracked_sha256"
        )
        for key, kind in (("available", bool), ("dirty", bool), ("source", str)):
            if not isinstance(code.get(key), kind):
                code.pop(key, None)
        if _number(code.get("untracked_count")) is None and "untracked_count" in code:
            code["untracked_count"] = None
        shown["code"] = code
    if "datasets" in shown:
        shown["datasets"] = {
            name: _dataset(info)
            for name, info in _object(shown["datasets"]).items()
            if isinstance(info, dict)
        }
    if "environment" in shown:
        shown["environment"] = _strings(
            _object(shown["environment"]), "kind", "name", "python", "fingerprint"
        )
    if "hardware" in shown:
        shown["hardware"] = _strings(
            _object(shown["hardware"]), "gpu", "gpu_driver", "cpu", "os", "fingerprint"
        )
    if "command" in shown:
        command = _strings(_object(shown["command"]), "entry")
        if "argv" in command:
            command["argv"] = _texts(command["argv"])
        shown["command"] = command
    if "seed" in shown:
        seed = _object(shown["seed"])
        shown["seed"] = (
            {**seed, "generators": _texts(seed.get("generators"))}
            if _number(seed.get("value")) is not None
            else None
        )
    settings = _object(shown.get("settings"))
    capture = _object(settings.get("capture"))
    if "telemetry_interval" in capture and _number(capture["telemetry_interval"]) is None:
        shown["settings"] = {**settings, "capture": {**capture, "telemetry_interval": None}}
    if "config_sources" in shown:
        sources = dict(_object(shown["config_sources"]))
        if "overrides" in sources:
            sources["overrides"] = _object(sources["overrides"])
        shown["config_sources"] = sources
    return shown


def timing(records: list[Record]) -> list[Record]:
    samples = []
    for record in records:
        if any(_number(record.get(k)) is None for k in ("step", "t", "total", "data", "other")):
            continue
        if not isinstance(record.get("synced"), bool):
            continue
        sample = {**record, "phases": _numbers(record.get("phases"))}
        if "inclusive" in sample:
            sample["inclusive"] = _numbers(sample["inclusive"])
        if not isinstance(sample.get("warmup"), bool):
            sample.pop("warmup", None)
        _session(sample)
        _optional_numbers(sample, "mean_total", "n")
        if not isinstance(sample.get("n"), int):
            sample.pop("n", None)
        samples.append(sample)
    return samples


class DashboardReader(RunReader):
    """Use the same records for the charts, segment means and comparisons."""

    def launch(self) -> Record:
        return _strings(super().launch(), "backend")

    def timing(self) -> list[Record]:
        return timing(super().timing())

    def provenance(self) -> Record:
        return provenance(super().provenance())


def files(records: list[Record], *, checkpoints: bool, lineage: bool = False) -> list[Record]:
    entries = []
    for record in records:
        if _number(record.get("size")) is None:
            continue
        entry = dict(record)
        _optional_numbers(entry, "t")
        if not isinstance(entry.get("sha256"), str):
            if lineage:
                continue
            entry.pop("sha256", None)
        if checkpoints:
            if _number(entry.get("step")) is None:
                continue
            entry["metrics"] = _numbers(entry.get("metrics"))
        else:
            if not isinstance(entry.get("kind"), str):
                continue
            if _number(entry.get("step")) is None:
                entry["step"] = None
        entries.append(entry)
    return entries


def _node(value: Record) -> Record:
    shown = _strings(value, "name", "project", "backend", "framework", "commit", "run_id")
    if "dirty" in shown and not isinstance(shown["dirty"], bool):
        shown["dirty"] = None
    if not isinstance(shown.get("via"), str):
        shown.pop("via", None)
    _optional_numbers(shown, "version", "step")
    if "datasets" in shown:
        shown["datasets"] = _texts(shown["datasets"])
    if "parents" in shown:
        shown["parents"] = [_node(p) for p in shown["parents"]]
    if "from_run" in shown:
        shown["from_run"] = _node(shown["from_run"])
    return shown


def lineage(graph: Record) -> Record:
    inputs, outputs = graph["inputs"], graph["outputs"]
    declared = []
    for record in inputs["declared"]:
        if not isinstance(record.get("type"), str):
            continue
        entry = dict(record)
        for key in ("file", "sha256", "name", "run_id", "source_run", "role"):
            if not isinstance(entry.get(key), str):
                entry.pop(key, None)
        _optional_numbers(entry, "version", "step", "size")
        declared.append(entry)
    return {
        **graph,
        "run": _node(graph["run"]),
        "ancestry": _node(graph["ancestry"]),
        "parents": [_node(p) for p in graph["parents"]],
        "children": [_node(c) for c in graph["children"]],
        "inputs": {**inputs, "declared": declared},
        "outputs": {
            **outputs,
            "checkpoints": files(outputs["checkpoints"], checkpoints=True, lineage=True),
            "artifacts": files(outputs["artifacts"], checkpoints=False, lineage=True),
            "models": [_node(m) for m in outputs["models"]],
            "analyses": analyses(outputs["analyses"]),
        },
    }


def job(value: Record) -> Record:
    shown = _strings(value, "run_id", "run_state")
    shown.setdefault("run_id", None)
    shown.setdefault("run_state", None)
    if not isinstance(shown.get("note"), str):
        shown.pop("note", None)
    for key in ("started_at", "ended_at", "exit_code"):
        if _number(shown.get(key)) is None:
            shown[key] = None
    if _number(shown.get("created")) is None:
        shown["created"] = 0
    request = _strings(_object(shown.get("request")), "backend", "name", "group")
    request["command"] = _texts(request.get("command"))
    for key in ("backend", "name", "group"):
        request.setdefault(key, None)
    shown["request"] = request
    sweep = _object(shown.get("sweep"))
    if isinstance(sweep.get("id"), str):
        params = _object(sweep.get("params"))
        shown["sweep"] = {
            **sweep,
            "params": {k: v for k, v in params.items() if isinstance(v, str)},
        }
    else:
        shown["sweep"] = None
    return shown


def model(value: Record) -> Record:
    shown = _strings(value, "run_name", "project")
    shown["metrics"] = _numbers(shown.get("metrics"))
    lineage = _strings(_object(shown.get("lineage")), "backend", "framework", "commit")
    if not isinstance(lineage.get("dirty"), bool):
        lineage["dirty"] = None
    if "environment" in lineage:
        lineage["environment"] = _strings(_object(lineage["environment"]), "name", "fingerprint")
    shown["lineage"] = lineage
    return shown


def _summary(record: Record) -> Record:
    shown = dict(record)
    if not isinstance(shown.get("title"), str):
        shown["title"] = ""
    if _number(shown.get("step")) is None:
        shown["step"] = None
    if _number(shown.get("created")) is None:
        shown["created"] = 0  # fmtTime's missing timestamp
    return shown


def analyses(records: list[Record]) -> list[Record]:
    return [_summary(record) for record in records]


def _vector(value: Any, *, gaps: bool = False) -> list:
    # Removing a single element would shift every subsequent point or token.
    values = _list(value)
    return values if all((gaps and v is None) or _number(v) is not None for v in values) else []


def _analysis_data(kind: str, value: Any) -> Record:
    """Older analysis renderers read arrays directly, before the report block format."""
    data = dict(_object(value))
    if kind == "sharpness" and "notes" in data:
        data["notes"] = _texts(data["notes"])
    if kind in ("landscape_1d", "landscape_2d"):
        data["x"] = _vector(data.get("x"))
        if kind == "landscape_1d":
            data["loss"] = _vector(data.get("loss"), gaps=True)
            if "markers" in data:
                data["markers"] = [
                    m
                    for m in _list(data["markers"])
                    if isinstance(m, dict)
                    and isinstance(m.get("label"), str)
                    and _number(m.get("x")) is not None
                ]
        else:
            data["y"] = _vector(data.get("y"))
            loss = [_vector(r, gaps=True) for r in _list(data.get("loss"))]
            if len(loss) != len(data["y"]) or any(len(r) != len(data["x"]) for r in loss):
                data["x"], data["y"], loss = [], [], []
            data["loss"] = loss
            if "trajectory" in data:
                data["trajectory"] = [
                    p
                    for p in _list(data["trajectory"])
                    if isinstance(p, dict)
                    and all(_number(p.get(k)) is not None for k in ("x", "y"))
                ]
            data = _strings(data, "directions")
    if kind in ("landscape_2d", "embedding_2d") and data.get("explained") is not None:
        data["explained"] = _vector(data["explained"])
    if kind == "embedding_2d":
        points = [_vector(p) for p in _list(data.get("points"))]
        data["points"] = points if all(len(p) >= 2 for p in points) else []
        if data.get("labels") is not None:
            data["labels"] = _vector(data["labels"])
        if data.get("label_names") is not None:
            names = _texts(data["label_names"])
            data["label_names"] = names if names == data["label_names"] else []
        for key in ("steps", "units"):
            if key in data:
                data[key] = _list(data[key])
    if kind in ("attribution", "token_attribution"):
        items = []
        for item in _list(data.get("items")):
            if not isinstance(item, dict) or _number(item.get("index")) is None:
                continue
            if kind == "token_attribution":
                tokens = _texts(item.get("tokens"))
                scores = _vector(item.get("scores"), gaps=True)
                if (
                    tokens != item.get("tokens")
                    or scores != item.get("scores")
                    or len(tokens) != len(scores)
                ):
                    continue
            items.append(item)
        data["items"] = items
    if kind == "cka":
        rows, cols = _texts(data.get("rows")), _texts(data.get("cols"))
        matrix = [_vector(r) for r in _list(data.get("matrix"))]
        if (
            rows != data.get("rows")
            or cols != data.get("cols")
            or len(rows) != len(matrix)
            or any(len(r) != len(cols) for r in matrix)
        ):
            rows, cols, matrix = [], [], []
        data.update(rows=rows, cols=cols, matrix=matrix)
    if kind == "probe":
        data["probes"] = [
            item
            for item in _list(data.get("probes"))
            if isinstance(item, dict)
            and isinstance(item.get("layer"), str)
            and all(_number(item.get(k)) is not None for k in ("accuracy", "chance"))
            and all(_number(item[k]) is not None for k in ("n_train", "n_test") if k in item)
        ]
    if kind == "representation":
        fields = ("dim", "samples", "attainable_rank")
        layers = []
        for item in _list(data.get("layers")):
            if not (
                isinstance(item, dict)
                and isinstance(item.get("layer"), str)
                and all(_number(item[k]) is not None for k in fields if k in item)
            ):
                continue
            if "collapsed" in item and not isinstance(item["collapsed"], bool):
                item = {**item, "collapsed": None}
            layers.append(item)
        data["layers"] = layers
        if "spectrum" in data:
            data["spectrum"] = {
                k: _vector(v, gaps=True) for k, v in _object(data["spectrum"]).items()
            }
    if kind == "latent":
        data["kl_per_dim"] = _vector(data.get("kl_per_dim"), gaps=True)
        if "traversal_dims" in data:
            data["traversal_dims"] = _vector(data["traversal_dims"])
    return data


def analysis(record: Record, name: str) -> Record:
    shown = _strings(_summary(record), "checkpoint", "backend", "kind")
    shown["kind"] = shown.get("kind") or "unknown"
    shown["name"] = name
    shown.setdefault("checkpoint", None)
    shown.setdefault("backend", None)
    if _number(shown.get("seconds")) is None:
        shown["seconds"] = None
    shown["params"] = _object(shown.get("params"))
    shown["images"] = _texts(shown.get("images"))
    shown["data"] = _analysis_data(shown["kind"], shown.get("data"))
    return shown
