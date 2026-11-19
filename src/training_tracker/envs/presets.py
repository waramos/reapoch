"""The PyTorch builds an environment can be created with. Standard library only.

One table. Every row is an install line from the project that publishes the
build, looked up on the date in its comment. Nothing here is guessed: a build
with no official install line by package name is left out, and the nearest
row's note says so.

To update the table, open each source again, change the rows and the dates,
and update `tests/test_envs_plan.py`, which pins the argument lists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PLATFORM_NAMES = {"win32": "Windows", "linux": "Linux", "darwin": "macOS"}

# Named sets of packages for `tt env create --set`. They are added to the `--with`
# packages, so they install after PyTorch and never choose its build. Each row
# says what in the tracker uses the package; the rest is there because analysis
# work beside the tracker usually wants it. Licences, read from each project's
# repository on 2026-11-16: captum BSD-3-Clause, shap MIT, scikit-learn
# BSD-3-Clause, umap-learn BSD-3-Clause, matplotlib its own BSD-style licence.
# Left out on purpose: phate and m-phate (GPL-3.0; the tracker has its own
# M-PHATE), quantus and zennit (LGPL-3.0). Optuna is not a set: `tt sweep
# --sampler optuna` imports it in the Python that runs `tt`, not in a training
# environment.
PACKAGE_SETS: dict[str, tuple[tuple[str, ...], str]] = {
    "analysis": (
        ("captum", "shap", "scikit-learn", "umap-learn", "matplotlib"),
        "For analysis work. The tracker's deep_shap analysis needs captum; its other "
        "analyses need only PyTorch.",
    ),
}


def packages_of(sets: list[str] | tuple[str, ...], extra: list[str] | tuple[str, ...]) -> list:
    """The packages of the named sets, then `extra`, each once, in that order."""
    wanted: list[str] = []
    for name in sets:
        wanted.extend(PACKAGE_SETS[name][0])
    wanted.extend(extra)
    return list(dict.fromkeys(wanted))


# The Python versions the current stable PyTorch (2.15.0) is published for.
# Source: https://pytorch.org/get-started/locally/ ("Latest Stable PyTorch
# requires Python 3.11 or later"), and the wheels listed under
# https://download.pytorch.org/whl/ for the cpu, cu132, cu134 and rocm10.0
# indexes, which are built for 3.11 to 3.15. Looked up 2026-11-14. The body
# of the page still says 3.10 to 3.14; the note beside the selector and the
# published wheels agree with each other, so they are what is used here.
_TORCH_PYTHONS = ("3.11", "3.12", "3.13", "3.14", "3.15")


@dataclass(frozen=True)
class Preset:
    """One install line: these packages, from this index, on these platforms."""

    name: str
    label: str
    packages: tuple[str, ...]
    index_url: str | None
    platforms: tuple[str, ...]
    pythons: tuple[str, ...]
    note: str
    needs_gpu_target: bool = False


PRESETS: tuple[Preset, ...] = (
    Preset("none", "No PyTorch", (), None, ("win32", "linux", "darwin"), (), ""),
    # Source: https://pytorch.org/get-started/locally/ (Stable 2.15.0, Linux,
    # Pip, Python, CPU): "pip3 install torch torchvision --index-url
    # https://download.pytorch.org/whl/cpu". Looked up 2026-11-14.
    Preset(
        "cpu",
        "PyTorch, CPU only",
        ("torch", "torchvision"),
        "https://download.pytorch.org/whl/cpu",
        ("linux",),
        _TORCH_PYTHONS,
        "Uses no GPU. On Linux the CPU build comes from PyTorch's own package index.",
    ),
    # Source: https://pytorch.org/get-started/locally/ (Stable 2.15.0, Windows
    # and Mac, Pip, Python, CPU / Default): "pip3 install torch torchvision".
    # Looked up 2026-11-14.
    Preset(
        "cpu",
        "PyTorch, CPU only",
        ("torch", "torchvision"),
        None,
        ("win32", "darwin"),
        _TORCH_PYTHONS,
        "The default build. It uses no GPU on Windows; on a Mac with Apple silicon it can "
        "also use the built-in GPU (MPS).",
    ),
    # Source: https://pytorch.org/get-started/locally/ (Stable 2.15.0, Linux,
    # Pip, Python, CUDA 13.2): "pip3 install torch torchvision". The page also
    # offers CUDA 13.4 from https://download.pytorch.org/whl/cu134. On macOS it
    # says "CUDA is not available on MacOS". Looked up 2026-11-14.
    Preset(
        "cuda",
        "PyTorch for NVIDIA CUDA",
        ("torch", "torchvision"),
        None,
        ("linux",),
        _TORCH_PYTHONS,
        "The CUDA 13.2 build, which brings its own CUDA libraries and needs an NVIDIA GPU "
        "and driver. For CUDA 13.4 add --index-url https://download.pytorch.org/whl/cu134.",
    ),
    # Source: https://pytorch.org/get-started/locally/ (Stable 2.15.0, Windows,
    # Pip, Python, CUDA 13.2): "pip3 install torch torchvision --index-url
    # https://download.pytorch.org/whl/cu132". Looked up 2026-11-14.
    Preset(
        "cuda",
        "PyTorch for NVIDIA CUDA",
        ("torch", "torchvision"),
        "https://download.pytorch.org/whl/cu132",
        ("win32",),
        _TORCH_PYTHONS,
        "The CUDA 13.2 build, which brings its own CUDA libraries and needs an NVIDIA GPU "
        "and driver. For CUDA 13.4 add --index-url https://download.pytorch.org/whl/cu134.",
    ),
    # Source: https://pytorch.org/get-started/locally/ (Stable 2.15.0, Linux,
    # Pip, Python, ROCm 10.0): "pip3 install torch torchvision --index-url
    # https://download.pytorch.org/whl/rocm10.0". For Windows the same page
    # says "ROCm is not available on Windows". Looked up 2026-11-14.
    Preset(
        "rocm",
        "PyTorch for AMD ROCm",
        ("torch", "torchvision"),
        "https://download.pytorch.org/whl/rocm10.0",
        ("linux",),
        _TORCH_PYTHONS,
        "PyTorch's own ROCm 10.0 build for AMD GPUs on 64-bit Linux; ROCm itself must be "
        "installed. It has GPU code for a fixed list of cards, which leaves out the Radeon "
        "RX 5000 series and most of the RX 6000 series: for those, add --gpu-target "
        "gfxNNNN to install AMD's own build.",
    ),
    # Source: https://github.com/ROCm/TheRock/blob/main/RELEASES.md,
    # "Installing multi-arch PyTorch Python packages" and the stable channel:
    # pip install --index-url https://stable.repo.amd.com/rocm/whl-next/
    # "torch[device-gfxNNNN]" "torchvision[device-gfxNNNN]" torchaudio.
    # Looked up 2026-11-15. Python versions checked against torch's Windows
    # wheels at https://stable.repo.amd.com/rocm/whl-next/torch/ on that date.
    # The document gives one install line for both systems, and that index
    # lists `linux_x86_64` wheels of torch 2.14.0+rocm10.1.0 and of the
    # device packages for the same Python versions. Looked up 2026-11-16.
    # On Linux this row is used when a GPU target is given; PyTorch's own
    # build above stays the default.
    Preset(
        "rocm",
        "PyTorch for AMD ROCm (TheRock)",
        ("torch[device-{gpu_target}]", "torchvision[device-{gpu_target}]", "torchaudio"),
        "https://stable.repo.amd.com/rocm/whl-next/",
        ("win32", "linux"),
        ("3.10", "3.11", "3.12", "3.13", "3.14"),
        "AMD's own build from its TheRock project, stable channel. Needs a recent Radeon "
        "driver; the packages bring their ROCm libraries. Give --gpu-target gfxNNNN or, "
        "on Windows, let the tracker recognise the GPU name.",
        needs_gpu_target=True,
    ),
    # PyTorch 2.15.0 XPU install line and wheels, checked 2026-11-17.
    Preset(
        "xpu",
        "PyTorch for Intel XPU",
        ("torch", "torchvision", "torchaudio"),
        "https://download.pytorch.org/whl/xpu",
        ("linux", "win32"),
        _TORCH_PYTHONS,
        "For supported Intel Arc GPUs on Linux x86-64 and Windows AMD64. The wheels "
        "bring the Intel runtime libraries; install the GPU driver first. "
        "This backend has been tested against fakes only, not on an Intel GPU.",
    ),
    # Source: https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-windows
    # (page dated 2026-09-08): "pip install torch-directml". The Python
    # versions are those of the wheels of the current release, 0.2.5.dev240914,
    # listed at https://pypi.org/project/torch-directml/#files (3.8 to 3.12),
    # which requires torch 2.4.1 and installs it. Looked up 2026-11-14.
    Preset(
        "directml",
        "PyTorch with DirectML",
        ("torch-directml",),
        None,
        ("win32",),
        ("3.9", "3.10", "3.11", "3.12"),
        "For any DirectX 12 GPU on Windows. A public preview: torch-directml installs the "
        "torch version it was built for (2.4.1) and has no build for Python 3.13 or newer.",
    ),
)

NAMES = tuple(dict.fromkeys(preset.name for preset in PRESETS))


def _rows(name: str) -> list[Preset]:
    return [preset for preset in PRESETS if preset.name == name]


def _only(platforms: tuple[str, ...]) -> str:
    """`Linux only`, or `Windows and macOS only`."""
    names = [PLATFORM_NAMES.get(platform, platform) for platform in platforms]
    return " and ".join(names) + " only"


def find(
    name: str, platform: str, python: str | None = None, with_target: bool = False
) -> tuple[Preset | None, str | None]:
    """The row of a preset for this platform, or the reason there is none.

    With `python`, a row that is not published for that Python version is
    unavailable too. Linux has two ROCm rows: PyTorch's own build, and AMD's,
    which is the one meant when a GPU target is given (`with_target`).
    """
    rows = _rows(name)
    if not rows:
        return None, "unknown PyTorch preset; choose one of " + ", ".join(NAMES)
    here = [row for row in rows if platform in row.platforms]
    if len(here) > 1:
        here = [row for row in here if row.needs_gpu_target == with_target]
    for row in here:
        if python is not None and row.pythons and python not in row.pythons:
            return None, f"needs Python {row.pythons[0]} to {row.pythons[-1]}"
        return row, None
    return None, _only(tuple(dict.fromkeys(p for row in rows for p in row.platforms)))


def presets_for(platform: str, python: str | None = None) -> list[dict[str, Any]]:
    """Every preset, with whether it can be used here and why not.

    A preset that does not apply is still listed, so that the page can show it
    disabled with the reason.
    """
    out = []
    for name in NAMES:
        row, reason = find(name, platform, python)
        shown = row or _rows(name)[0]
        out.append(
            {
                "name": name,
                "label": shown.label,
                "available": row is not None,
                "reason": reason,
                "note": shown.note,
                "packages": list(shown.packages),
                "needs_gpu_target": shown.needs_gpu_target,
            }
        )
    return out


def _vendor(gpu: str | None) -> str | None:
    """The vendor from a GPU's name, or from its PCI vendor number on Linux."""
    text = (gpu or "").lower()
    if "nvidia" in text or "geforce" in text or text.startswith("0x10de"):
        return "nvidia"
    if "amd" in text or "radeon" in text or text.startswith("0x1002"):
        return "amd"
    if "intel" in text or text.startswith(("0x8086", "8086:")):
        return "intel"
    return None


def hardware_warning(name: str, gpu: str | None) -> str | None:
    """What to say when a build is chosen for a GPU this machine does not seem to have.

    `gpu` is the GPU's name, the empty string if the machine has none, and
    None if that is not known, in which case nothing is said. Installing the
    build is allowed either way: the machine may get the GPU later, and the
    detection is a best effort.

    The description the tracker keeps names one GPU only. A machine may have
    a second one, an integrated GPU beside the card that matters, so the
    warning says what was recorded, not what the machine has.
    """
    wanted = {
        "cuda": ("nvidia", "an NVIDIA GPU", "CUDA"),
        "rocm": ("amd", "an AMD GPU", "ROCm"),
        "xpu": ("intel", "an Intel GPU", "XPU"),
    }
    if gpu is None or name not in wanted:
        return None
    vendor, needed, build = wanted[name]
    if _vendor(gpu) == vendor:
        return None
    if not gpu:
        return (
            f"The tracker recorded no GPU for this machine. Without {needed} the {build} "
            "build will install but not use one."
        )
    return (
        f"The GPU the tracker recorded for this machine ({gpu}) is not {needed}. If the "
        f"machine has no other, the {build} build will install but not use one."
    )
