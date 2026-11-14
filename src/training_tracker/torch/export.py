"""ONNX export with a fidelity check. See ARCHITECTURE.md §15.

A converter reports whether conversion completed, not whether the result is
correct. This exports a model and then runs the same input through PyTorch and
through ONNX Runtime, so the artifact carries evidence that it still computes
the same thing.

The gate is cosine similarity plus top-k agreement, not absolute difference.
Backends and converters legitimately change precision (fp16 weights, fused
operators), and an absolute threshold tight enough to mean something fails
correct conversions.
"""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

import torch

from .._util import private_mkdir

__all__ = ["check_fidelity", "export_onnx"]


def _as_tuple(value: Any) -> tuple[Any, ...]:
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def _outputs(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [v for v in value if isinstance(v, torch.Tensor)]


def _topk_agreement(reference: torch.Tensor, candidate: torch.Tensor, k: int) -> dict[str, Any]:
    """Agreement of the top-k indices along the last dimension, for class-like outputs."""
    if reference.dim() < 2 or reference.shape[-1] < 2:
        return {}
    k = min(k, reference.shape[-1])
    ref = reference.reshape(-1, reference.shape[-1])
    cand = candidate.reshape(-1, candidate.shape[-1])
    ref_top = ref.topk(k, dim=-1).indices
    cand_top = cand.topk(k, dim=-1).indices
    top1 = (ref_top[:, 0] == cand_top[:, 0]).float().mean().item()
    same_set = (ref_top.sort(dim=-1).values == cand_top.sort(dim=-1).values).all(dim=-1)
    return {"top1": top1, "topk": same_set.float().mean().item(), "k": k}


def check_fidelity(
    model: torch.nn.Module,
    onnx_path: str | Path,
    example_inputs: Any,
    providers: list[str] | None = None,
    cosine_min: float = 0.999,
    topk: int = 5,
) -> dict[str, Any]:
    """Compare an exported model with the PyTorch model on the same input.

    Returns a record with `checked`, `passed`, and per-output cosine
    similarity, maximum absolute difference, and top-k agreement. If ONNX
    Runtime is not installed, `checked` is False and nothing is claimed.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        return {"checked": False, "passed": None, "reason": "onnxruntime is not installed"}

    inputs = tuple(x.detach().cpu() for x in _as_tuple(example_inputs))
    reference_model = copy.deepcopy(model).to("cpu").eval()
    with torch.no_grad():
        reference = _outputs(reference_model(*inputs))

    session = ort.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
    feed = {
        meta.name: tensor.numpy() for meta, tensor in zip(session.get_inputs(), inputs, strict=True)
    }
    produced = [torch.from_numpy(array) for array in session.run(None, feed)]
    if len(produced) != len(reference):
        return {
            "checked": True,
            "passed": False,
            "reason": f"output count differs: torch {len(reference)}, onnx {len(produced)}",
        }

    outputs = []
    passed = True
    for index, (ref, got) in enumerate(zip(reference, produced, strict=True)):
        if tuple(ref.shape) != tuple(got.shape):
            outputs.append({"index": index, "shape_mismatch": [list(ref.shape), list(got.shape)]})
            passed = False
            continue
        a, b = ref.float().flatten(), got.float().flatten()
        cosine = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        entry: dict[str, Any] = {
            "index": index,
            "shape": list(ref.shape),
            "cosine": cosine,
            "max_abs_diff": (a - b).abs().max().item() if a.numel() else 0.0,
        }
        agreement = _topk_agreement(ref.float(), got.float(), topk)
        if agreement:
            entry["top"] = agreement
        if not cosine >= cosine_min:  # written this way so NaN fails
            passed = False
        if agreement and agreement["top1"] < 1.0:
            passed = False
        outputs.append(entry)
    return {
        "checked": True,
        "passed": passed,
        "cosine_min": cosine_min,
        "providers": session.get_providers(),
        "outputs": outputs,
    }


def export_onnx(
    run: Any,
    model: torch.nn.Module,
    example_inputs: Any,
    name: str = "model.onnx",
    check: bool = True,
    cosine_min: float = 0.999,
    providers: list[str] | None = None,
    step: int | None = None,
    **export_kwargs: Any,
) -> dict[str, Any]:
    """Export `model` to ONNX as a run artifact and record a fidelity check.

    The export is done from a CPU copy of the model, so it does not depend on
    the training backend supporting tracing. Extra keyword arguments go to
    `torch.onnx.export` (for example `dynamic_axes` or `opset_version`).

    Returns the fidelity record, which is also stored beside the artifact as
    `<name>.fidelity.json` and as an `onnx_export` event on the run.
    """
    inputs = tuple(x.detach().cpu() for x in _as_tuple(example_inputs))
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    target = Path(run.paths.artifacts_dir) / name
    private_mkdir(target.parent)

    # Prefer the TorchScript-based exporter, which needs only the `onnx`
    # package. Newer torch versions default to an exporter with more
    # dependencies; fall back to whatever the installed version offers.
    kwargs = dict(export_kwargs)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs.setdefault("dynamo", False)
    try:
        torch.onnx.export(cpu_model, inputs, str(target), **kwargs)
    except Exception:
        if kwargs.get("dynamo") is False and "dynamo" not in export_kwargs:
            kwargs.pop("dynamo")
            torch.onnx.export(cpu_model, inputs, str(target), **kwargs)
        else:
            raise

    fidelity: dict[str, Any] = {"checked": False, "passed": None, "reason": "check disabled"}
    if check:
        try:
            fidelity = check_fidelity(cpu_model, target, inputs, providers, cosine_min)
        except Exception as exc:  # noqa: BLE001 - a failed check must be recorded, not lost
            fidelity = {"checked": True, "passed": False, "reason": f"{type(exc).__name__}: {exc}"}

    run.log_artifact(target, kind="model", step=step, name=name)
    sidecar = target.with_name(f"{target.name}.fidelity.json")
    sidecar.write_text(json.dumps(fidelity, indent=2), encoding="utf-8", newline="\n")
    run.log_artifact(sidecar, kind="data", step=step, name=sidecar.name)
    run.event(
        "onnx_export",
        file=name,
        checked=fidelity.get("checked"),
        passed=fidelity.get("passed"),
        reason=fidelity.get("reason"),
    )
    if fidelity.get("checked") and not fidelity.get("passed"):
        run.event("onnx_fidelity_failed", file=name)
    return fidelity
