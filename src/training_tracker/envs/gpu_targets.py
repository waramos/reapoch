"""TheRock's GPU targets and product names, for Windows and Linux. Standard library only."""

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

# Source: the two Linux tables at SUPPORT_URL ("ROCm on Linux") and the lookup
# table at LOOKUP_URL. Looked up 2026-11-16. Linux has every Windows row, two
# Instinct targets more, and marks gfx90a and gfx908 Sanity Tested. gfx1250 is
# in the Linux table too, but the lookup table has no device extra for it.
_LINUX_ONLY = (
    ("gfx950", True, ("Instinct MI355X", "Instinct MI350X")),
    ("gfx942", True, ("Instinct MI325X", "Instinct MI300X", "Instinct MI300A")),
)
_TESTED_ON_LINUX_ONLY = ("gfx90a", "gfx908")
LINUX_TARGETS = _LINUX_ONLY + tuple(
    (target, tested or target in _TESTED_ON_LINUX_ONLY, names)
    for target, tested, names in WINDOWS_TARGETS
)
_TARGETS = {"win32": WINDOWS_TARGETS, "linux": LINUX_TARGETS}
_SYSTEM = {"win32": "Windows", "linux": "Linux"}

# The GPU targets PyTorch's own ROCm wheels are compiled for. Source:
# PYTORCH_ROCM_ARCH in .ci/docker/manywheel/build.sh of pytorch/pytorch at
# v2.15.0, the same list as on main. Looked up 2026-11-16. That build fails
# every operation on a card outside the list: seen on a Radeon RX 5700 XT.
PYTORCH_ROCM_TARGETS = (
    "gfx908",
    "gfx90a",
    "gfx942",
    "gfx950",
    "gfx1030",
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1150",
    "gfx1151",
    "gfx1200",
    "gfx1201",
    "gfx1250",
)


def _normal_name(name: str) -> str:
    name = re.sub(r"\((?:tm|r)\)|[\u2122\u00ae]", "", name.lower())
    name = re.sub(r"^\s*amd\s+", "", name)
    return " ".join(name.split())


def from_gpu_name(name: str | None, platform: str = "win32") -> str | None:
    """Match a whole published name, allowing case, whitespace and trademarks."""
    normalized = _normal_name(name or "")
    return next(
        (
            target
            for target, _, names in _TARGETS[platform]
            if any(normalized == _normal_name(product) for product in names)
        ),
        None,
    )


def from_pci_name(name: str | None, platform: str = "linux") -> str | None:
    """The target a GPU's name in the PCI database points to, or None.

    Linux knows a card by its chip, and the PCI database lists the cards built
    on that chip in brackets: `Navi 10 [Radeon RX 5600 OEM/5600 XT / 5700/5700 XT]`.
    Each card on the list is looked up under the name AMD publishes, and the
    answer is the one target those names agree on. The list also holds cards
    AMD's table does not name, so this is a hint to show a person and never a
    choice made for them.
    """
    listed = re.findall(r"\[([^\[\]]+)\]", name or "")
    if not listed:
        return None
    parts = [part.strip() for part in listed[-1].split("/")]
    series = []  # the words before the model number: `Radeon RX`
    for word in parts[0].split():
        if any(character.isdigit() for character in word):
            break
        series.append(word)
    if not series:
        return None
    names = [part if part.startswith(series[0]) else " ".join([*series, part]) for part in parts]
    found = {from_gpu_name(card, platform) for card in names} - {None}
    return found.pop() if len(found) == 1 else None


def target_problem(target: object, platform: str = "win32") -> str | None:
    system = _SYSTEM[platform]
    if target in WINDOWS_FAMILIES:
        return (
            f"{target} is a {system} architecture family, not a concrete GPU target in "
            f"AMD's lookup table; give --gpu-target with a published target: {LOOKUP_URL}"
        )
    if not isinstance(target, str) or target not in {row[0] for row in _TARGETS[platform]}:
        return (
            f"the GPU target is not listed by AMD for {system}; give --gpu-target gfxNNNN "
            f"using {LOOKUP_URL} and the {system} entries in {SUPPORT_URL}"
        )
    return None


def target_warning(target: str, platform: str = "win32") -> str | None:
    if any(value == target and not tested for value, tested, _ in _TARGETS[platform]):
        return (
            f"AMD has not marked {target} Sanity Tested on {_SYSTEM[platform]}. Its extra "
            "installs, but device enumeration, kernel launch, or library loads may fail "
            f"at runtime. See {SUPPORT_URL}."
        )
    return None


NIGHTLY_INDEX = "https://nightly.repo.amd.com/rocm/whl-next/"
# Targets that AMD's stable release is known not to train on, by system, with what was seen.
# Their environments are made from the nightly channel unless an index is named. One entry,
# from one machine: on a Radeon RX 5700 XT under Ubuntu, torch 2.14.0+rocm10.1.0 could not
# compile the batch-normalisation kernel for images of 64 by 64 pixels and larger, and the
# nightly builds of 2026-10-29 and 2026-11-16 trained (docs/environments.md). Every card of
# the series takes the same packages. Take an entry out when a stable release trains there.
_STABLE_FAILS = {
    ("linux", "gfx1010"): (
        "AMD's stable release (ROCm 10.1.0) cannot train with batch normalisation on this GPU "
        "series (Navi 10: Radeon RX 5600 XT, 5700 and 5700 XT) under Linux; that was measured "
        "on an RX 5700 XT"
    ),
}


def stable_failure(target: str | None, platform: str) -> str | None:
    """What AMD's stable release fails at on this target, or None when nothing is known."""
    return _STABLE_FAILS.get((platform, target))
