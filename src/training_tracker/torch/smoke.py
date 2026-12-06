"""Smoke test for a backend: `python -m training_tracker.torch.smoke`.

Run by `tt doctor --smoke` inside the environment that provides the backend.
It answers one question before a real run depends on the answer: does this
torch build compute the same numbers as the CPU on this machine? That matters
most for nightly builds, which can change between installs.

Prints one JSON object on the last line of stdout. Exit code 0 means every
check passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from .. import backends as _backends
from ..backends.cuda import rocm_warnings
from ..backends.xpu import xpu_has_fp64
from . import select_device
from .capabilities import probe, probe_compile


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().float().cpu().flatten()
    b = b.detach().float().cpu().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def _train(device: torch.device, steps: int = 40) -> list[float]:
    """Train a small MLP on fixed synthetic data and return the loss curve."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(512, 32, generator=generator)
    y = (x[:, :4].sum(dim=1, keepdim=True) > 0).float()
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x, y = x.to(device), y.to(device)
    losses = []
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def _train_convnet(device: torch.device, steps: int = 20) -> list[float]:
    """Train a small CNN with batch normalisation and return the loss curve.

    A GPU library compiles the kernels of batch normalisation and of the
    backward pass of a convolution when a model first uses them. A build can
    fail there for one card while everything without them passes: AMD's
    ROCm 10.1.0 does on a Radeon RX 5700 XT, for batch normalisation of
    images of 64 by 64 pixels and more. Smaller ones take another kernel and
    work, so the images here are that size.
    """
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(8, 3, 64, 64, generator=generator)
    y = (x.mean(dim=(1, 2, 3)) > 0).float().unsqueeze(1)
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1),
        torch.nn.BatchNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(8, 1),
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    x, y = x.to(device), y.to(device)
    losses = []
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def _amp_benchmark(info, steps: int = 20, warmup: int = 5) -> dict:  # noqa: ANN001
    """Is mixed precision faster than full precision on this backend?

    A capability probe only shows that autocast computes the right numbers.
    Whether it helps is a separate question: a GPU without half-precision
    matrix hardware can run it correctly and slower. This times the same small
    convolutional model both ways and reports the ratio.
    """
    device = info.device
    device_type = info._backend.autocast_device_type(device)
    if device_type is None:
        return {"supported": False, "reason": "backend has no autocast"}
    if device_type == "cpu":
        # bfloat16 convolutions on a CPU take seconds per step; nobody trains
        # that way, and timing it would dominate the smoke test.
        return {"supported": False, "reason": "not measured on cpu"}
    dtype = torch.bfloat16 if device_type == "cpu" else torch.float16

    def build():  # noqa: ANN202
        torch.manual_seed(0)
        return torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(8), torch.nn.Flatten(),
            torch.nn.Linear(64 * 64, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 10),
        ).to(device)  # fmt: skip

    generator = torch.Generator().manual_seed(0)
    x = torch.randn(64, 3, 64, 64, generator=generator).to(device)
    y = torch.randint(0, 10, (64,), generator=generator).to(device)

    scaler_used = False
    scaler_reason = None

    def run(enabled: bool) -> float:
        nonlocal scaler_used, scaler_reason
        model = build()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scaler = None
        if enabled and device_type != "xpu":
            # Any float16 device, as the Trainer asks: it uses float16 only with a scaler.
            scaler, scaler_reason = _make_scaler(device_type)
            scaler_used = scaler is not None
        elif enabled:
            fp64 = xpu_has_fp64(device, getattr(info, "details", None))
            if fp64 is True:
                scaler, scaler_reason = _make_scaler("xpu")
                scaler_used = scaler is not None
            else:
                scaler_used = False
                scaler_reason = (
                    "XPU device does not support float64"
                    if fp64 is False
                    else "XPU float64 support is unknown"
                )
        for index in range(warmup + steps):
            if index == warmup:
                info.synchronize()
                started = time.perf_counter()
            with torch.autocast(device_type, dtype=dtype, enabled=enabled):
                loss = torch.nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        info.synchronize()
        return (time.perf_counter() - started) / steps

    try:
        full = run(False)
        mixed = run(True)
    except Exception as exc:  # noqa: BLE001
        return {"supported": False, "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return {
        "supported": True,
        "grad_scaler": scaler_used,
        "grad_scaler_reason": scaler_reason,
        "fp32_ms": round(full * 1000, 3),
        "amp_ms": round(mixed * 1000, 3),
        "speedup": round(full / mixed, 3) if mixed > 0 else None,
    }


def _make_scaler(device_type):
    try:
        scaler = torch.amp.GradScaler(device_type)
        if not scaler.is_enabled():
            return None, "GradScaler is disabled by this torch build"
        return scaler, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:200]}"


def amp_benchmark(info, steps: int = 20, warmup: int = 5) -> dict:
    """Record unsupported autocast, allocation and synchronisation failures."""
    try:
        return _amp_benchmark(info, steps, warmup)
    except Exception as exc:
        return {"supported": False, "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}


def run_smoke(backend: str | None, compile_probe: bool = False) -> dict:
    result: dict = {"requested": backend or "auto", "torch": torch.__version__, "checks": {}}
    result["available"] = _backends.available_backends()
    try:
        info = select_device(None, backend=backend, strict=bool(backend), probe=False)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["ok"] = False
        return result
    device = info.device
    result.update(
        backend=info.name,
        device_name=info.device_name,
        driver=info.driver,
        vram_total_mb=info.vram_total_mb,
        details=info.details,
    )
    hazards = rocm_warnings(info.details) if info.name == "rocm" else []
    if hazards:
        result["warnings"] = [message for _, message in hazards]
    if info.details.get("arch_in_build") is False:
        # Launching anything would only fail with an invalid-image error.
        result["error"] = hazards[0][1]
        result["ok"] = False
        return result
    checks = result["checks"]

    def check(name: str, fn) -> None:  # noqa: ANN001
        started = time.perf_counter()
        try:
            passed, detail = fn()
        except Exception as exc:  # noqa: BLE001
            passed, detail = False, f"{type(exc).__name__}: {str(exc)[:300]}"
        checks[name] = {
            "ok": bool(passed),
            "detail": detail,
            "seconds": round(time.perf_counter() - started, 3),
        }

    generator = torch.Generator().manual_seed(1)

    def matmul():
        a = torch.randn(256, 256, generator=generator, dtype=torch.float32)
        with torch.no_grad():
            out = a.to(device) @ a.to(device)
        cosine = _cosine(out, a @ a)
        return cosine > 0.9999, f"cosine {cosine:.6f}"

    def conv2d():
        image = torch.randn(4, 3, 32, 32, generator=generator, dtype=torch.float32)
        conv = torch.nn.Conv2d(3, 8, 3, padding=1)
        with torch.no_grad():
            reference = conv(image)
            out = conv.to(device)(image.to(device))
        conv.to("cpu")
        cosine = _cosine(out, reference)
        return cosine > 0.9999, f"cosine {cosine:.6f}"

    def training():
        reference = _train(torch.device("cpu"))
        losses = _train(device)
        decreased = losses[-1] < losses[0] * 0.8
        gap = abs(losses[-1] - reference[-1])
        detail = f"loss {losses[0]:.4f} -> {losses[-1]:.4f}, cpu final {reference[-1]:.4f}"
        return decreased and gap < 0.05, detail

    def convnet():
        reference = _train_convnet(torch.device("cpu"))
        losses = _train_convnet(device)
        gap = abs(losses[-1] - reference[-1])
        detail = f"loss {losses[0]:.4f} -> {losses[-1]:.4f}, cpu final {reference[-1]:.4f}"
        return losses[-1] < losses[0] and gap < 0.05, detail

    def synchronize():
        info.synchronize()
        if getattr(info._backend, "_sync_failed", False):
            return False, "torch.xpu.synchronize failed"
        return True, "real primitive" if info._backend.has_sync else "device-to-host copy"

    check("matmul_parity", matmul)
    check("conv2d_parity", conv2d)
    check("training_parity", training)
    check("convnet_parity", convnet)
    check("synchronize", synchronize)

    result["capabilities"] = probe(info._backend, device)
    if compile_probe:
        result["capabilities"]["compile"] = probe_compile(device)
    result["amp"] = amp_benchmark(info)

    def memory():
        result["memory_stats"] = info.memory_stats()
        return True, result["memory_stats"]

    check("memory_stats", memory)
    result["ok"] = all(c["ok"] for c in checks.values())
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a compute backend")
    parser.add_argument("--backend", default=None, help="rocm, cuda, xpu, directml, mps or cpu")
    parser.add_argument("--probe-compile", action="store_true")
    args = parser.parse_args(argv)
    result = run_smoke(args.backend, args.probe_compile)
    print(json.dumps(result, default=str))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
