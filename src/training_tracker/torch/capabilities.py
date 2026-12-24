"""Measured backend capabilities. See ARCHITECTURE.md §8.

Arithmetic capabilities are probed, not looked up: each feature is run on a small tensor
and compared with the CPU result. The outcome is cached per GPU, driver and
torch build, so a new nightly build is re-probed automatically. bf16_native
is a separate declaration, refreshed by select_device independently of this cache.

Probes run in a child process. An unsupported feature does not always raise
a Python exception: asking DirectML for a bfloat16 tensor aborts the whole
process. Probing in a child keeps that from taking a training run down with
it, and a crash is recorded as "not supported".
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._util import atomic_write_json, now, read_json, sha256_text
from ..backends.base import Backend
from ..paths import capabilities_dir

_PROBE_TIMEOUT_S = 180


def _cosine(a: Any, b: Any) -> float:
    import torch

    a = a.detach().float().cpu().flatten()
    b = b.detach().float().cpu().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def _fixture() -> tuple[Any, Any, Any]:
    import torch

    generator = torch.Generator().manual_seed(0)
    x = torch.randn(64, 64, generator=generator, dtype=torch.float32)
    torch.manual_seed(0)
    layer = torch.nn.Linear(64, 64, dtype=torch.float32)
    with torch.no_grad():
        reference = layer(x)
    return x, layer, reference


def _fp32(backend: Backend, device: Any) -> bool:
    import torch

    x, layer, reference = _fixture()
    with torch.no_grad():
        out = layer.to(device)(x.to(device))
    return _cosine(out, reference) > 0.999


def _amp(backend: Backend, device: Any) -> bool:
    import torch

    device_type = backend.autocast_device_type(device)
    if device_type is None:
        raise RuntimeError("backend does not expose an autocast device type")
    x, layer, reference = _fixture()
    dtype = torch.bfloat16 if device_type == "cpu" else torch.float16
    with torch.no_grad(), torch.autocast(device_type=device_type, dtype=dtype):
        out = layer.to(device)(x.to(device))
    return _cosine(out, reference) > 0.99


def _low_precision(dtype_name: str) -> Callable[[Backend, Any], bool]:
    def run(backend: Backend, device: Any) -> bool:
        import torch

        x, _, _ = _fixture()
        with torch.no_grad():
            low = x.to(device).to(getattr(torch, dtype_name))
            out = low @ low
        return _cosine(out, x @ x) > 0.99

    return run


def _memory_api(backend: Backend, device: Any) -> bool:
    return backend.memory_stats(device) is not None


# Each check runs a feature that an unsupported backend may reject by raising
# or by aborting the process.
CHECKS: dict[str, Callable[[Backend, Any], bool]] = {
    "fp32": _fp32,
    "amp": _amp,
    "fp16": _low_precision("float16"),
    "bf16": _low_precision("bfloat16"),
    "memory_api": _memory_api,
}


def probe_in_process(
    backend: Backend, device: Any, only: list[str] | None = None
) -> dict[str, Any]:
    """Run checks in this process. A hard crash here kills the caller."""
    capabilities: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for name, check in CHECKS.items():
        if only is not None and name not in only:
            continue
        try:
            capabilities[name] = bool(check(backend, device))
        except Exception as exc:  # noqa: BLE001 - an unsupported feature raises
            capabilities[name] = False
            errors[name] = f"{type(exc).__name__}: {str(exc)[:200]}"
    if errors:
        capabilities["errors"] = errors
    return capabilities


def _run_child(
    backend_name: str, only: list[str] | None, index: int = 0
) -> tuple[dict[str, Any] | None, int]:
    """Run checks in a child interpreter. Returns (result or None, exit code)."""
    # Not `resolve()`: under `tt run` from an installed wheel this package is reached through
    # a link in a directory of its own (`supervisor._sdk_path`). Following the link gives the
    # launcher's site-packages, whose torch the child would import and check in place of the
    # training environment's, and that answer is then stored for the device.
    package_parent = str(Path(os.path.abspath(__file__)).parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (package_parent, env.get("PYTHONPATH", "")) if p)
    command = [sys.executable, "-m", "training_tracker.torch.capabilities", backend_name]
    command += ["--index", str(index)]
    if only:
        command += ["--only", ",".join(only)]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S, env=env
        )
    except (OSError, subprocess.SubprocessError):
        return None, -1
    for line in reversed(result.stdout.strip().splitlines()):
        try:
            return json.loads(line), result.returncode
        except ValueError:
            continue
    return None, result.returncode


def probe(backend: Backend, device: Any = None) -> dict[str, Any]:
    """Run every capability check, isolated from this process. Never raises.

    All checks first run together in one child. If that child dies, each check
    is rerun in its own child so the one that crashes can be identified.
    """
    device = backend.device(0) if device is None else device
    index = getattr(device, "index", None) or 0
    result, _ = _run_child(backend.name, None, index)
    if result is None:
        result, errors = {}, {}
        for name in CHECKS:
            single, code = _run_child(backend.name, [name], index)
            if single is None:
                result[name] = False
                errors[name] = f"probe process crashed (exit code {code})"
            else:
                result[name] = bool(single.get(name, False))
                errors.update(single.get("errors") or {})
        if errors:
            result["errors"] = errors
    result["sync"] = backend.has_sync
    # Legacy flags alone do not establish which device executed the probe.
    result["device_checked"] = str(device) if result.get("fp32") is True else None
    # torch.compile can take minutes or need a compiler toolchain, so it is
    # only probed on request (`tt doctor --smoke --probe-compile`).
    result.setdefault("compile", None)
    try:
        result["bf16_native"], _ = backend.bfloat16_support(device)
    except Exception:
        result["bf16_native"] = None
    return result


def probe_compile(device: Any) -> bool:
    """Whether `torch.compile` works for a small module on this device."""
    import torch

    try:
        module = torch.compile(torch.nn.Linear(8, 8).to(device))
        with torch.no_grad():
            module(torch.randn(2, 8).to(device))
        return True
    except Exception:  # noqa: BLE001
        return False


def cache_key(backend_name: str, description: dict[str, Any], framework: str) -> str:
    parts = [
        backend_name,
        str(description.get("device_name")),
        str(description.get("driver")),
        framework,
    ]
    # Only when set, so that the keys of every other backend stay what they were
    # and nothing is probed again for no reason.
    for key, label in (
        ("mps_fallback_env", "mps_fallback"),
        ("xpu_fallback_env", "xpu_fallback"),
        ("xpu_debug_fallback_env", "xpu_debug_fallback"),
    ):
        if description.get(key) is not None:
            parts.append(f"{label}={description[key]}")
    return sha256_text("|".join(parts))[:16]


def get_capabilities(
    backend: Backend,
    device: Any,
    description: dict[str, Any],
    framework: str,
    refresh: bool = False,
) -> dict[str, Any]:
    """Cached capability flags for this backend, device, driver and torch build."""
    path = capabilities_dir() / f"{cache_key(backend.name, description, framework)}.json"
    if not refresh:
        cached = read_json(path)
        if cached and cached.get("device") == str(device) and "capabilities" in cached:
            return cached["capabilities"]
    capabilities = probe(backend, device)
    try:
        atomic_write_json(
            path,
            {
                "backend": backend.name,
                "device": str(device),
                "device_name": description.get("device_name"),
                "driver": description.get("driver"),
                "framework": framework,
                "probed_at": now(),
                "capabilities": capabilities,
            },
        )
    except OSError:
        pass
    return capabilities


def main(argv: list[str] | None = None) -> int:
    """Child entry point: `python -m training_tracker.torch.capabilities BACKEND`."""
    from .. import backends

    parser = argparse.ArgumentParser()
    parser.add_argument("backend")
    parser.add_argument("--only", default=None)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args(argv)
    backend = backends.get(args.backend)
    only = args.only.split(",") if args.only else None
    print(json.dumps(probe_in_process(backend, backend.device(args.index), only)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
