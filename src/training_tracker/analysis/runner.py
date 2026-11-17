"""Runs analyses against a finished run: `python -m training_tracker.analysis.runner`.

Started by `tt analyze` inside the environment the run trained in. A
checkpoint holds weights, not the model class or the data, so the user
supplies a small spec file with one function that rebuilds them:

    # analysis_spec.py
    from training_tracker.analysis import Context

    def build(request):
        model = MyModel(**request.config.model)
        model.load_state_dict(request.state["model"])
        model.to(request.device)
        return Context(model=model, device=request.device, loss_fn=..., loader=...)

Each analysis uses the context fields it needs and is skipped when they are
missing, so a spec can start small and grow.
"""

from __future__ import annotations

import argparse
import importlib.util
import pickle
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .. import settings
from .._util import safe_join
from ..sdk.config import Config, parse_value
from ..store import registry
from ..store.reader import RunReader
from ..torch import load_checkpoint, select_device
from . import (
    Context,
    Sink,
    Skip,
    attribution,
    landscape,
    m_phate,
    patching,
    representation,
    sae,
    sharpness,
    timeline,
    timer,
    units,
)
from .activations import read_history

# The order analyses run in when none are named: cheap and most informative first.
ORDER = [
    "sharpness",
    "landscape_1d",
    "landscape_2d",
    "interpolation",
    "trajectory",
    "attribution",
    "token_attribution",
    "gradient_shap",
    "kernel_shap",
    "deep_shap",
    "representation",
    "cka",
    "probe",
    "embedding",
    "ssl",
    "latent",
    *units.ANALYSES,
    *patching.ANALYSES,
    *timeline.ANALYSES,
    *sae.ANALYSES,
    *m_phate.ANALYSES,
]
ANALYSES = {
    **landscape.ANALYSES,
    **sharpness.ANALYSES,
    **attribution.ANALYSES,
    **representation.ANALYSES,
    **units.ANALYSES,
    **patching.ANALYSES,
    **timeline.ANALYSES,
    **sae.ANALYSES,
    **m_phate.ANALYSES,
}


@dataclass
class Request:
    """What a spec's `build` function receives."""

    run: RunReader
    config: Config
    device: Any
    backend: str
    state: dict[str, Any] | None  # the loaded checkpoint, or None if the run has none
    checkpoint: str | None
    step: int | None


def _load_spec(spec: str):  # noqa: ANN202
    path_text, _, function = spec.rpartition(":") if ":" in spec[2:] else (spec, "", "")
    path = Path(path_text or spec)
    function = function or "build"
    sys.path.insert(0, str(path.resolve().parent))  # let the spec import its neighbours
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[path.stem] = module
    module_spec.loader.exec_module(module)
    if not hasattr(module, function):
        raise SystemExit(f"{path.name} has no function {function!r}")
    return getattr(module, function)


def _pick_checkpoint(reader: RunReader, choice: str, metric: str, mode: str) -> dict | None:
    if not reader.checkpoints():
        return None
    if choice == "best":
        try:
            return registry.select_checkpoint(reader, metric=metric, mode=mode)[0]
        except LookupError:
            choice = "latest"
    return registry.select_checkpoint(reader, checkpoint=choice)[0]


def _trajectory(reader: RunReader) -> list[tuple[int, dict[str, torch.Tensor]]]:
    """Model weights from every checkpoint the run still has, oldest first."""
    states = []
    for entry in reader.checkpoints():
        path = safe_join(reader.paths.checkpoints_dir, entry["file"])
        if path is None:
            continue
        try:
            state = load_checkpoint(path)
        except Exception:  # noqa: BLE001 - e.g. a checkpoint that is not weights-only
            continue
        weights = state.get("model") if isinstance(state, dict) else None
        if isinstance(weights, dict):
            states.append((int(entry["step"]), weights))
    return states


def _analysis_options(options: dict[str, Any], name: str) -> dict[str, Any]:
    """Apply this analysis' overrides without leaking them into other analyses."""
    shared = {
        key: value
        for key, value in options.items()
        if "." not in key and key not in {"checkpoint_metric", "checkpoint_mode"}
    }
    # Keep the old checkpoint spelling usable, without sending min/max to
    # analyses whose mode means zero/mean or topk/l1.
    if shared.get("mode") in ("min", "max"):
        shared.pop("mode")
    prefix = name + "."
    shared.update(
        (key[len(prefix) :], value) for key, value in options.items() if key.startswith(prefix)
    )
    return shared


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run analyses against a finished run")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--what", default=None)
    parser.add_argument("--option", action="append", default=[])
    args = parser.parse_args(argv)

    options: dict[str, Any] = settings.load().section("analysis")
    for item in args.option:
        key, _, value = item.partition("=")
        options[key] = parse_value(value)

    reader = RunReader(Path(args.run_dir))
    backend = select_device(None, probe=False)
    entry = _pick_checkpoint(
        reader,
        args.checkpoint,
        options.get("checkpoint_metric", options.get("metric", "val/loss")),
        options.get(
            "checkpoint_mode",
            options.get("mode") if options.get("mode") in ("min", "max") else "min",
        ),
    )
    state = None
    if entry is not None:
        # The file name comes from a manifest and the file may come from a
        # bundle, so the path is checked and the file is read weights-only.
        path = safe_join(reader.paths.checkpoints_dir, entry["file"])
        if path is None:
            raise SystemExit(f"checkpoint {entry['file']!r} is not inside the run directory")
        try:
            state = load_checkpoint(path)
        except pickle.UnpicklingError as exc:
            raise SystemExit(f"cannot analyse this checkpoint: {exc}") from None
    request = Request(
        run=reader,
        config=Config(reader.config()),
        device=backend.device,
        backend=backend.name,
        state=state,
        checkpoint=entry["file"] if entry else None,
        step=int(entry["step"]) if entry else None,
    )
    print(f"backend: {backend.name} on {backend.device_name}; checkpoint: {request.checkpoint}")
    context = _load_spec(args.spec)(request)
    if not isinstance(context, Context):
        raise SystemExit("the spec function must return a training_tracker.analysis.Context")

    wanted = [w.strip() for w in args.what.split(",")] if args.what else ORDER
    unknown = [w for w in wanted if w not in ANALYSES]
    if unknown:
        raise SystemExit(f"unknown analysis: {', '.join(unknown)}. Known: {', '.join(ORDER)}")
    from_checkpoints = {"trajectory", "interpolation", "timeline"}
    if "m_phate" in wanted and len(read_history(reader.paths.root)[1]) < 3:
        # Without a recorded history of activations, M-PHATE reads them from the checkpoints.
        from_checkpoints.add("m_phate")
    if not context.trajectory and from_checkpoints & set(wanted):
        context.trajectory = _trajectory(reader)

    sink = Sink(reader.paths.root, request.step, request.checkpoint, backend.name)
    failed = 0
    for name in wanted:
        before = len(sink.recorded)
        try:
            with timer() as clock:
                ANALYSES[name](context, sink, _analysis_options(options, name))
        except Skip as reason:
            print(f"  skipped  {name}: {reason}")
            continue
        except Exception as exc:  # noqa: BLE001 - one failing analysis must not stop the rest
            failed += 1
            print(f"  FAILED   {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=4)
            continue
        added = ", ".join(sink.recorded[before:]) or "nothing recorded"
        print(f"  done     {name} ({clock.seconds:.1f} s): {added}")
    print(f"{len(sink.recorded)} result(s) recorded, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
