"""TheRock's Windows GPU targets and product names. Standard library only."""

from __future__ import annotations

import re

LOOKUP_URL = "https://github.com/ROCm/TheRock/blob/main/RELEASES.md#gfx-target-lookup-table"
SUPPORT_URL = "https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md"

# Sources: the GFX target lookup table at LOOKUP_URL and both Windows tables
# at SUPPORT_URL. Looked up 2026-11-15. Only names in AMD's lookup table are
# expanded here; no mapping is inferred from a similar model number.
# Each row is (target, Sanity Tested, product names). All these rows are Build
# Passing; the sanity-tested rows are also Release Ready in that snapshot.
WINDOWS_TARGETS = (
    (
        "gfx1201",
        True,
        ("Radeon RX 9070", "Radeon RX 9070 XT", "Radeon AI PRO R9700", "Radeon AI PRO R9600D"),
    ),
    ("gfx1200", True, ("Radeon RX 9060", "Radeon RX 9060 XT")),
    ("gfx1153", True, ("Radeon 820M iGPU",)),
    ("gfx1152", True, ("Ryzen AI 7 350",)),
    ("gfx1151", True, ("Ryzen AI Max+ PRO 395",)),
    ("gfx1150", True, ("Ryzen AI 9 HX 375",)),
    ("gfx1103", True, ("Ryzen 7 7840U", "Ryzen 9 270")),
    ("gfx1102", True, ("Radeon RX 7600",)),
    (
        "gfx1101",
        True,
        ("Radeon RX 7800 XT", "Radeon RX 7700 XT", "Radeon PRO V710", "Radeon PRO W7700"),
    ),
    (
        "gfx1100",
        True,
        ("Radeon RX 7900 XTX", "Radeon RX 7900 XT", "Radeon PRO W7900", "Radeon PRO W7800"),
    ),
    (
        "gfx1030",
        True,
        ("Radeon RX 6900 XT", "Radeon RX 6800 XT", "Radeon PRO W6800", "Radeon PRO V620"),
    ),
    ("gfx1031", True, ("Radeon RX 6750 XT", "Radeon RX 6700 XT")),
    ("gfx1032", True, ("Radeon RX 6600 XT", "Radeon RX 6600", "Radeon PRO W6600")),
    ("gfx1033", True, ("Van Gogh iGPU",)),
    ("gfx1034", True, ("Radeon RX 6500 XT",)),
    ("gfx1035", True, ("Radeon 680M iGPU",)),
    ("gfx1036", True, ("Raphael iGPU",)),
    ("gfx1010", True, ("Radeon RX 5700", "Radeon RX 5700 XT")),
    ("gfx1011", True, ("Radeon Pro V520",)),
    ("gfx1012", True, ("Radeon Pro W5500",)),
    ("gfx906", False, ("Instinct MI60", "Instinct MI50", "Radeon Pro VII", "Radeon VII")),
    ("gfx90c", False, ()),
    ("gfx900", False, ("Instinct MI25",)),
    ("gfx90a", False, ("Instinct MI250X", "Instinct MI250", "Instinct MI210")),
    ("gfx908", False, ("Instinct MI100",)),
)
# AMD also lists gfx117x, an architecture family, but supplies no concrete
# target for it in the lookup table. Do not invent a device extra for it.
WINDOWS_FAMILIES = ("gfx117x",)


def _normal_name(name: str) -> str:
    name = re.sub(r"\((?:tm|r)\)|[\u2122\u00ae]", "", name.lower())
    name = re.sub(r"^\s*amd\s+", "", name)
    return " ".join(name.split())


def from_gpu_name(name: str | None) -> str | None:
    """Match a whole published name, allowing case, whitespace and trademarks."""
    normalized = _normal_name(name or "")
    return next(
        (
            target
            for target, _, names in WINDOWS_TARGETS
            if any(normalized == _normal_name(product) for product in names)
        ),
        None,
    )


def target_problem(target: object) -> str | None:
    if target in WINDOWS_FAMILIES:
        return (
            f"{target} is a Windows architecture family, not a concrete GPU target in "
            f"AMD's lookup table; give --gpu-target with a published target: {LOOKUP_URL}"
        )
    if not isinstance(target, str) or target not in {row[0] for row in WINDOWS_TARGETS}:
        return (
            "the GPU target is not listed by AMD for Windows; give --gpu-target gfxNNNN "
            f"using {LOOKUP_URL} and the Windows entries in {SUPPORT_URL}"
        )
    return None


def target_warning(target: str) -> str | None:
    if any(value == target and not tested for value, tested, _ in WINDOWS_TARGETS):
        return (
            f"AMD has not marked {target} Sanity Tested on Windows. Its extra installs, "
            "but device enumeration, kernel launch, or library loads may fail at runtime. "
            f"See {SUPPORT_URL}."
        )
    return None
