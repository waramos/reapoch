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
missing, so a spec can start small and grow. `NEEDS` lists those fields, and
`tt analyze --check` prints, for a spec, which analyses it provides for.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
from ..store.read_output import safe_text
from ..store.reader import RunReader
from ..store.trash import StoreBusy
from ..torch import load_checkpoint, select_device
from . import (
    Context,
    RunMoved,
    Sink,
    Skip,
    attribution,
    landscape,
    m_phate,
    patching,
    representation,
    run_place,
    sae,
    sharpness,
    timeline,
    timer,
    units,
)
from .activations import comparable, read_history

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


# What each analysis needs from the spec before it can start. A name is a field of the
# `Context`; `a|b` is either; and three stand for more than a field:
#   judge          a number to judge an intervention by: metric, forward with targets, or loss_fn
#   checkpoints:N  N checkpoints still in the run (or as many states in `trajectory`)
#   history        activations recorded during training, or 3 checkpoints with inputs and layers
#   inputs:image   `inputs` shaped (N, C, H, W) or (N, H, W): the result is drawn on them
#   inputs:picture `inputs` shaped (N, 1 or 3, H, W)
# An analysis can still be skipped for what the data turns out to be (a layer with no
# active unit); this is what the spec has to provide. The shape of `inputs` is part of
# it: a spec for a table was told that attribution and SHAP had what they needed, and
# each was then skipped for inputs that are not images (2026-12-21).
_LOSS = ("loss_fn", "loader")
_SHAP = ("forward", "inputs:image", "background")
_PATCH = ("layers", "clean_inputs", "corrupted_inputs", "judge")
NEEDS: dict[str, tuple[str, ...]] = {
    "sharpness": _LOSS,
    "landscape_1d": _LOSS,
    "landscape_2d": _LOSS,
    "interpolation": (*_LOSS, "checkpoints:2"),
    "trajectory": (*_LOSS, "checkpoints:3"),
    "attribution": ("forward", "inputs:image"),
    "token_attribution": ("forward", "embedding_layer", "token_ids"),
    "gradient_shap": _SHAP,
    "kernel_shap": _SHAP,
    "deep_shap": _SHAP,
    "representation": ("loader", "layers"),
    "cka": ("loader", "layers"),
    "probe": ("labelled_loader", "layers"),
    "embedding": ("layers", "labelled_loader|loader"),
    "ssl": ("encode", "extra.pairs"),
    "latent": ("posterior", "loader"),
    "top_examples": ("layers", "loader"),
    "unit_attribution": ("layers", "inputs"),
    "ablation": ("layers", "loader", "metric|loss_fn"),
    "feature_visualization": ("layers", "inputs:picture"),
    "dead_units": ("layers", "loader"),
    "activation_patching": _PATCH,
    "attribution_patching": _PATCH,
    "steering": ("layers", "inputs", "positive_inputs", "negative_inputs", "judge"),
    "timeline": ("checkpoints:1", "loader|inputs", "judge"),
    "sparse_autoencoder": ("layers", "loader", "metric|loss_fn"),
    "m_phate": ("history",),
}


def _has(context: Context, name: str) -> bool:
    if name.startswith("extra."):
        return context.extra.get(name[len("extra.") :]) is not None
    value = getattr(context, name, None)
    # A tensor has no truth value, so emptiness is asked of the plain containers only.
    return value is not None and not (isinstance(value, (list, dict, tuple)) and not value)


def missing(context: Context, name: str, checkpoints: int = 0, recorded_steps: int = 0) -> list:
    """What the analysis `name` still needs from the spec, in words. Empty when it can start.

    `checkpoints` is how many the run still has, and `recorded_steps` how many times its
    activations were recorded during training.
    """
    lacking = []
    states = max(checkpoints, len(context.trajectory))
    for need in NEEDS[name]:
        if need == "judge":
            judged = (
                _has(context, "metric")
                or (_has(context, "forward") and _has(context, "targets"))
                or _has(context, "loss_fn")
            )
            if not judged:
                lacking.append("metric, forward with targets, or loss_fn")
        elif need.startswith("checkpoints:"):
            wanted = int(need.partition(":")[2])
            if states < wanted:
                lacking.append(
                    f"{wanted} checkpoint{'s' if wanted > 1 else ''} (the run has {states})"
                )
        elif need == "history":
            from_checkpoints = states >= 3 and _has(context, "inputs") and _has(context, "layers")
            if recorded_steps < 3 and not from_checkpoints:
                lacking.append(
                    "activations recorded during training (ActivationRecorder), or 3 "
                    "checkpoints with inputs and layers"
                )
        elif need.startswith("inputs:"):
            wanted = _INPUT_SHAPES[need]
            if not _has(context, "inputs"):
                lacking.append("inputs")
            elif not _inputs_fit(context.inputs, need):
                lacking.append(f"inputs shaped {wanted} (the spec's are {_shape_text(context)})")
        elif not any(_has(context, option) for option in need.split("|")):
            lacking.append(need.replace("|", " or "))
    return lacking


_INPUT_SHAPES = {
    "inputs:image": "(N, C, H, W) or (N, H, W)",
    "inputs:picture": "(N, 1 or 3, H, W)",
}


def _inputs_fit(inputs: Any, need: str) -> bool:
    """Whether `inputs` have the shape the analyses behind `need` ask for when they start."""
    shape = getattr(inputs, "shape", None)
    if not hasattr(inputs, "dim") or shape is None:
        return False
    if need == "inputs:image":
        return len(shape) in (3, 4)
    floating = getattr(inputs, "is_floating_point", lambda: False)()
    return len(shape) == 4 and shape[1] in (1, 3) and floating


def _shape_text(context: Context) -> str:
    shape = getattr(context.inputs, "shape", None)
    if shape is None:
        return f"a {type(context.inputs).__name__}"
    return "(" + ", ".join(["N", *[str(size) for size in tuple(shape)[1:]]]) + ")"


def check(context: Context, checkpoints: int = 0, recorded_steps: int = 0) -> dict[str, list]:
    """For every analysis, in the order they run, what it still needs from the spec."""
    return {name: missing(context, name, checkpoints, recorded_steps) for name in ORDER}


def _print_check(context: Context, plan: dict[str, list], as_json: bool) -> None:
    if as_json:
        print(json.dumps({"about": context.about, "analyses": plan}))
        return
    ready = [name for name, lacking in plan.items() if not lacking]
    print(f"{len(ready)} of {len(plan)} analyses have what they need from this spec:")
    print("  " + ", ".join(ready) if ready else "  none")
    lacking = {name: needs for name, needs in plan.items() if needs}
    if lacking:
        print("the others need:")
        width = max(map(len, lacking))
        for name, needs in lacking.items():
            print(f"  {name.ljust(width)}  {'; '.join(needs)}")
    if context.about:
        print("the spec says:")
        width = max(map(len, context.about))
        for key, value in context.about.items():
            print(f"  {key.ljust(width)}  {value}")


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


def _device_kind(device: Any, accelerator: str = "cuda") -> str:
    """The kind of a device, without its index: `cuda:1` and `cuda` are one kind.

    A bare index is whatever PyTorch takes it for, as `Tensor.to` would: the tracker's own
    choice of accelerator stands in only where PyTorch gives no answer.
    """
    if isinstance(device, int) and not isinstance(device, bool):
        return _index_kind(device, accelerator)
    return str(device).split(":")[0].strip().lower()


def _model_kinds(model: Any) -> set[str]:
    """The kinds of device a model's weights and buffers are on: none where it has none."""
    from .activations import model_devices

    try:
        return {_device_kind(device) for device in model_devices(model)}
    except (AttributeError, TypeError):
        return set()


def _index_kind(index: int, fallback: str) -> str:
    try:
        return str(torch.device(index).type).lower()
    except (RuntimeError, TypeError, ValueError):
        return fallback


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run analyses against a finished run")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--what", default=None)
    parser.add_argument("--option", action="append", default=[])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    options: dict[str, Any] = settings.load().section("analysis")
    for item in args.option:
        key, _, value = item.partition("=")
        options[key] = parse_value(value)

    reader = RunReader(Path(args.run_dir))
    # Taken before anything of the run is read: what is computed from this run's
    # checkpoint is written only into the directory it was read from.
    began_at = run_place(reader.paths.root)
    if began_at is None:
        raise SystemExit(f"there is no run at {reader.paths.root}")
    backend = select_device(None, probe=False)
    # The checkpoint and the config are read with the run held, as results are written:
    # a run put in this one's place for a moment and then taken away again would otherwise
    # lend its weights to results that are filed under this run.
    try:
        with Sink(reader.paths.root, began_at=began_at).writing():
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
                    raise SystemExit(
                        f"checkpoint {entry['file']!r} is not inside the run directory"
                    )
                try:
                    state = load_checkpoint(path)
                except pickle.UnpicklingError as exc:
                    raise SystemExit(f"cannot analyse this checkpoint: {exc}") from None
            config = Config(reader.config())
    except (RunMoved, StoreBusy) as exc:
        raise SystemExit(str(exc)) from None
    except LookupError as exc:  # no such checkpoint; the text can hold a name from the manifest
        raise SystemExit(safe_text(str(exc.args[0] if exc.args else exc))) from None
    request = Request(
        run=reader,
        config=config,
        device=backend.device,
        backend=backend.name,
        state=state,
        checkpoint=entry["file"] if entry else None,
        step=int(entry["step"]) if entry else None,
    )
    if not (args.check and args.json):
        shown = safe_text(str(request.checkpoint))  # a file name out of the run's manifest
        print(f"backend: {backend.name} on {backend.device_name}; checkpoint: {shown}")
    context = _load_spec(args.spec)(request)
    if not isinstance(context, Context):
        raise SystemExit("the spec function must return a training_tracker.analysis.Context")

    wanted = [w.strip() for w in args.what.split(",")] if args.what else ORDER
    unknown = [w for w in wanted if w not in ANALYSES]
    if unknown:
        raise SystemExit(f"unknown analysis: {', '.join(unknown)}. Known: {', '.join(ORDER)}")
    if args.check:
        # The spec is built, which loads its model and data, and nothing is analysed.
        recorded = len(comparable(read_history(reader.paths.root)[1]))
        plan = check(context, len(reader.checkpoints()), recorded)
        _print_check(context, {name: plan[name] for name in wanted}, args.json)
        return 0
    from_checkpoints = {"trajectory", "interpolation", "timeline"}
    if "m_phate" in wanted and len(comparable(read_history(reader.paths.root)[1])) < 3:
        # Without a recorded history of activations, M-PHATE reads them from the checkpoints.
        from_checkpoints.add("m_phate")
    if not context.trajectory and from_checkpoints & set(wanted):
        context.trajectory = _trajectory(reader)

    ran_on = backend.name
    selected = _device_kind(backend.device)
    if isinstance(context.device, int) and not isinstance(context.device, bool):
        if context.device < 0:
            raise SystemExit(
                f"the spec's context names device {context.device}, which is no device; "
                "build the context on request.device"
            )
    used = _device_kind(context.device, selected if selected != "cpu" else "cuda")
    if used != selected:
        if used != "cpu":
            raise SystemExit(
                f"the spec's context is on a {used} device, but the backend in use is "
                f"{backend.name}; build the context on request.device, or choose the backend "
                "with TT_BACKEND"
            )
        # A context the spec put on the CPU runs there whatever was selected, and its
        # results must not carry the name of a device that did none of the work.
        ran_on = "cpu"
        print(f"note: the context runs on cpu, not on {backend.name}; results are labelled cpu")
    held = _model_kinds(context.model)
    if len(held) == 1 and used not in held:
        # The forward passes follow the model, and the results are named for the context.
        # A model spread over several kinds of device is its spec's own business.
        raise SystemExit(
            f"the spec's model is on a {next(iter(held))} device, but its context says "
            f"{used}; move the model to the context's device, as "
            "`model.to(request.device)` does"
        )
    sink = Sink(
        reader.paths.root,
        request.step,
        request.checkpoint,
        ran_on,
        context.about or None,
        began_at=began_at,
    )
    failed = 0
    for name in wanted:
        before = len(sink.recorded)
        try:
            with timer() as clock:
                ANALYSES[name](context, sink, _analysis_options(options, name))
        except Skip as reason:
            print(f"  skipped  {name}: {reason}")
            continue
        except (RunMoved, StoreBusy) as exc:
            # No later analysis could write either, and each would take minutes to find out.
            raise SystemExit(str(exc)) from None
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
