"""Find unruptured intracranial aneurysms in TOF-MRA (Lausanne cohort, OpenNeuro ds003949).

Instrumented with training-tracker. A small 3D U-Net learns from what prepare.py cut: each
epoch it cuts new patches at random places around every training lesion and draws lesion-free
patches from a pool. Each epoch it is scored on held-out patches, always the same ones; at the
end the epoch with the best validation score is run over the whole scans of the validation
subjects, where prepare.py kept them, and of the held-out test subjects, and the lesions it
finds are counted per lesion and per subject:

    tt run --backend cuda -- python train.py data=DATA/prepared seed=0 amp=true
    tt run --backend cpu -- python train.py data=DATA/prepared epochs=2 base=4

score.py beside this file runs the same detection again on weights that were saved.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from prepare import anchor_span
from torch import nn

import training_tracker as tt
from training_tracker.torch import load_checkpoint, save_checkpoint, select_device
from training_tracker.torch.preflight import check, compare

DEFAULTS = {
    # The folder prepare.py wrote: patches.npz, meta.json and test/.
    "data": "data/lausanne/prepared",
    "epochs": 40,
    "batch_size": 8,
    # Evaluation and the sliding window hold no gradients, so they take a larger batch.
    "eval_batch_size": 16,
    "lr": 3e-4,
    "base": 16,
    "levels": 3,
    # Off unless asked for: on the processor autocast would mean bfloat16, which changes the
    # numbers and has not been measured there. job.py asks for it on CUDA; a run records
    # when the backend cannot give it.
    "amp": False,
    "flips": True,
    "seed": 0,
    # Processor threads. 0 leaves PyTorch's own choice.
    "threads": 0,
    # Lesion patches are cut afresh each epoch, this many from each training lesion's block,
    # with the lesion anywhere in the patch but its border (prepare.py's `--edge`). The first
    # run's four fixed patches a lesion all had it near the middle, and the model learnt to
    # answer only there.
    "positives": 4,
    # Each epoch also draws this many lesion-free patches for every lesion patch, from the
    # pool prepare.py cut and without taking one twice: the epoch stays the size it was
    # while the lesion-free patches seen over a run are three times as many.
    "negatives_per_positive": 3,
    # The output bias starts at the log-odds of this probability; 0.5 is a bias of zero. The
    # first run's "yes" was one value, 0.7536, which is sigmoid(bias) for its learnt bias of
    # 1.118: it said "lesion" wherever all its last features were off, so whatever it had not
    # learnt to call normal read as a lesion. Starting low makes "every feature off" mean "no
    # lesion" at the start. A hypothesis when written; in the one run since, the bias ended
    # near -4.95 and never came back up (see the README, "The retrained run").
    "prior": 0.01,
    # Above 0: an epoch of at most about this many patches, by keeping only some of the
    # lesion blocks, drawn at random once (never fewer than one block).
    "limit": 0,
    # A voxel is called lesion above this probability; connected regions smaller than
    # `min_voxels` are dropped as noise, in validation and in the final detection alike.
    "threshold": 0.5,
    "min_voxels": 8,
    "connectivity": 26,
    # How much neighbouring windows overlap in the sliding window, and below what intensity
    # (0..1) a window is taken to be air and skipped.
    "overlap": 0.5,
    "skip_below": 0.1,
    # How overlapping windows become one voxel's probability: "mean" averages them, "centre"
    # takes the nearest one's. "centre", because "mean" hid what the model does: on the first
    # run's validation scans 27 of 35 lesions to 2, and 15.09 false positives a subject to 0.64.
    "aggregate": "centre",
    # The final detection over whole scans: the validation scans, where prepare.py kept
    # them, and the test scans. A search turns it off.
    "test": True,
}
FORMAT = 2
AGGREGATES = ("mean", "centre")
# What the detection over whole scans is declared with for each split, and which way is better.
DETECTION_METRICS = (
    ("lesion_sensitivity", "max"),
    ("subject_sensitivity", "max"),
    ("fp_per_subject", "min"),
    ("subject_auc", "max"),
)


# --- the model ----------------------------------------------------------------------------


def _groups(channels: int) -> int:
    return math.gcd(8, channels)


class DoubleConv(nn.Module):
    """Two 3x3x3 convolutions, each with group normalisation and ReLU.

    Group normalisation does not depend on the batch, so a batch of eight 64-voxel patches
    trains as well as a larger one would, and evaluation behaves as training does.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def check_prior(prior: float) -> float:
    """`prior` if it is a probability a bias can start from, else an error."""
    if not 0.0 < prior < 1.0:
        raise ValueError(f"prior must lie between 0 and 1, neither included, not {prior}")
    return prior


class UNet3d(nn.Module):
    """A U-Net with `levels` poolings and channels base, 2*base, ... ending in one logit.

    The logit's bias starts at the log-odds of `prior`, so that a model whose last features
    are all off answers `prior` (see DEFAULTS). Weights loaded afterwards replace it.
    """

    def __init__(self, base: int = 16, levels: int = 3, prior: float = 0.01) -> None:
        super().__init__()
        prior = check_prior(prior)
        widths = [base * 2**level for level in range(levels + 1)]
        self.down = nn.ModuleList(
            DoubleConv(1 if level == 0 else widths[level - 1], widths[level])
            for level in range(levels)
        )
        self.bottom = DoubleConv(widths[levels - 1], widths[levels])
        self.up = nn.ModuleList(
            nn.ConvTranspose3d(widths[level + 1], widths[level], 2, stride=2)
            for level in reversed(range(levels))
        )
        self.decode = nn.ModuleList(
            DoubleConv(2 * widths[level], widths[level]) for level in reversed(range(levels))
        )
        self.head = nn.Conv3d(base, 1, 1)
        nn.init.constant_(self.head.bias, math.log(prior / (1.0 - prior)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool3d(x, 2)
        x = self.bottom(x)
        for up, block, skip in zip(self.up, self.decode, reversed(skips), strict=True):
            x = block(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def dice_ce_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Binary cross-entropy plus soft Dice, in float32 whatever the autocast type.

    The Dice is taken over the whole batch as one region. Most patches hold no lesion, and a
    Dice per patch would be undefined (or, smoothed, would dominate the loss) on each of them.
    """
    logits = logits.float()
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    dice = (2.0 * (probs * targets).sum() + eps) / (probs.sum() + targets.sum() + eps)
    return bce + (1.0 - dice)


def to_input(volumes: torch.Tensor) -> torch.Tensor:
    """Bytes in 0..255 to floats in -1..1, with a channel axis."""
    return (volumes.float() / 255.0 - 0.5).div(0.5).unsqueeze(1)


def random_flips(
    images: torch.Tensor, masks: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror each patch, and its mask with it, along each axis with probability one half.

    An aneurysm has no preferred side, and a patch is too small to show where in the head it
    lies, so every axis is fair.
    """
    for axis in (2, 3, 4):
        chosen = torch.rand(images.size(0), generator=generator) < 0.5
        if chosen.any():
            where = chosen.view(-1, 1, 1, 1, 1).to(images.device)
            images = torch.where(where, images.flip(axis), images)
            masks = torch.where(where, masks.flip(axis), masks)
    return images, masks


def configure_amp(
    run: Any, backend: Any, enabled: bool
) -> tuple[Callable[[], AbstractContextManager[Any]], Any, Any]:
    """The autocast context, gradient scaler and 16-bit type to use, or full precision."""
    if not enabled:
        return nullcontext, None, None
    device_type = (
        backend._backend.autocast_device_type(backend.device)
        if backend._backend is not None
        else None
    )
    dtype = backend.autocast_dtype()
    if backend.capabilities.get("amp") and device_type and dtype is not None:
        # float16 needs its gradients scaled to stay representable; bfloat16 does not.
        scaler = (
            torch.amp.GradScaler("cuda")
            if dtype is torch.float16 and device_type == "cuda"
            else None
        )
        return (lambda: torch.autocast(device_type, dtype=dtype)), scaler, dtype
    run.event("amp_unavailable", backend=backend.name)
    print(f"amp requested but unavailable on {backend.name}; running in full precision")
    return nullcontext, None, None


# --- connected regions and detection ------------------------------------------------------


def _offsets(connectivity: int) -> list[tuple[int, int, int]]:
    """Half of the neighbour offsets (the other half is the same pairs read backwards)."""
    reach = {6: 1, 18: 2, 26: 3}.get(connectivity)
    if reach is None:
        raise ValueError(f"connectivity must be 6, 18 or 26, not {connectivity}")
    return [
        offset
        for offset in product((-1, 0, 1), repeat=3)
        if offset > (0, 0, 0) and sum(map(abs, offset)) <= reach
    ]


def _join(parent: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Join the pairs `u`, `v` in `parent`, and return it with every entry at its root."""
    while True:
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
        root_u, root_v = parent[u], parent[v]
        differ = root_u != root_v
        if not differ.any():
            return parent
        u, v = u[differ], v[differ]
        low, high = np.minimum(root_u, root_v)[differ], np.maximum(root_u, root_v)[differ]
        del root_u, root_v, differ
        # Always hang the larger root under the smaller, so no round can make a cycle and
        # each region ends with its first voxel as its root.
        np.minimum.at(parent, high, low)


def label_components(mask: np.ndarray, connectivity: int = 26) -> tuple[np.ndarray, int]:
    """Number the connected regions of a 3D mask from 1, in the order of their first voxel.

    A union-find in numpy over the foreground voxels, joined to their neighbours one
    direction at a time, so a whole scan takes seconds without scipy.
    """
    mask = np.asarray(mask, dtype=bool)
    labels = np.zeros(mask.shape, dtype=np.int32)
    offsets = _offsets(connectivity)
    voxels = int(np.count_nonzero(mask))
    if voxels == 0:
        return labels, 0
    # Each foreground voxel's rank is kept in `labels` itself, so a neighbour is a shifted
    # view away. A table of every neighbouring pair, built first, took about 1 kB a voxel:
    # a model that marks most of a scan (an early epoch does) ran the machine out of memory.
    labels[mask] = np.arange(1, voxels + 1, dtype=np.int32)
    parent = np.arange(voxels, dtype=np.int32)
    for offset in offsets:
        sizes = zip(offset, mask.shape, strict=True)
        here = tuple(slice(max(0, -d), n - max(0, d)) for d, n in sizes)
        sizes = zip(offset, mask.shape, strict=True)
        there = tuple(slice(max(0, d), n - max(0, -d)) for d, n in sizes)
        both = mask[here] & mask[there]
        u, v = labels[here][both], labels[there][both]
        del both
        u -= 1
        v -= 1
        parent = _join(parent, u, v)
    # Every entry is at its root, and a root is its region's first voxel.
    is_root = parent == np.arange(voxels, dtype=np.int32)
    number = np.cumsum(is_root, dtype=np.int32)
    labels[mask] = number[parent]
    return labels, int(number[-1])


def regions(
    labels: np.ndarray,
    count: int,
    probs: np.ndarray,
    spacing: tuple[float, float, float],
    min_voxels: int,
) -> list[dict[str, Any]]:
    """Size, centre (mm) and highest probability of each labelled region of `min_voxels` or more."""
    index = np.flatnonzero(labels)
    if count == 0 or len(index) == 0:
        return []
    numbers = labels.reshape(-1)[index]
    sizes = np.bincount(numbers, minlength=count + 1)
    # One axis at a time: the coordinates of every marked voxel on all three at once are
    # three more arrays as long as the scan is marked.
    centres = []
    for axis, mm in enumerate(spacing):
        along = index // math.prod(labels.shape[axis + 1 :]) % labels.shape[axis]
        total = np.bincount(numbers, weights=along, minlength=count + 1)
        centres.append(total / np.maximum(sizes, 1) * mm)
        del along, total
    highest = np.zeros(count + 1)
    np.maximum.at(highest, numbers, probs.reshape(-1)[index])
    return [
        {
            "voxels": int(sizes[k]),
            "centre_mm": [round(float(c[k]), 2) for c in centres],
            "max_prob": round(float(highest[k]), 4),
        }
        for k in range(1, count + 1)
        if sizes[k] >= min_voxels
    ]


def lesions_of(
    label: np.ndarray, spacing: tuple[float, float, float], probs: np.ndarray | None = None
) -> list[dict[str, Any]]:
    """Centre and largest extent (mm) of each lesion of a lesion-number volume.

    With `probs`, also the highest probability inside the lesion's mask, which tells a lesion
    the model nearly marked from one it gave nothing.
    """
    found = []
    for number in np.unique(label[label > 0]):
        coords = np.nonzero(label == number)
        extent = max(
            (int(c.max()) - int(c.min()) + 1) * s for c, s in zip(coords, spacing, strict=True)
        )
        found.append(
            {
                "centre_mm": [
                    round(float(c.mean()) * s, 2) for c, s in zip(coords, spacing, strict=True)
                ],
                "extent_mm": round(float(extent), 2),
            }
        )
        if probs is not None:
            found[-1]["max_prob"] = round(float(probs[coords].max()), 4)
    return found


def match(candidates: list[dict], lesions: list[dict]) -> tuple[list[bool], list[bool]]:
    """Which lesions were found, and which candidates found one.

    A candidate finds a lesion when its centre lies within the lesion's largest extent of the
    lesion's centre: the rule of the dataset's paper, in which a hit is a predicted centre of
    mass within the maximum size of the aneurysm.
    """
    found = [False] * len(lesions)
    useful = [False] * len(candidates)
    for i, candidate in enumerate(candidates):
        for j, lesion in enumerate(lesions):
            distance = math.dist(candidate["centre_mm"], lesion["centre_mm"])
            if distance <= lesion["extent_mm"]:
                found[j] = True
                useful[i] = True
    return found, useful


def detect_scan(
    probs: np.ndarray,
    label: np.ndarray,
    spacing: tuple[float, float, float],
    threshold: float,
    min_voxels: int,
    connectivity: int,
) -> dict[str, Any]:
    """The candidates of one scan's probability map, scored against its lesions."""
    labels, count = label_components(probs > threshold, connectivity)
    candidates = regions(labels, count, probs, spacing, min_voxels)
    lesions = lesions_of(label, spacing, probs)
    found, useful = match(candidates, lesions)
    for candidate, hit in zip(candidates, useful, strict=True):
        candidate["hit"] = hit
    return {
        "lesions": len(lesions),
        "detected": sum(found),
        "false_positives": sum(1 for hit in useful if not hit),
        # Not rounded: the subject AUC ranks scans on it, and the maximum over millions of
        # voxels is usually within a hair of 1, where rounding would make ties of it.
        "max_prob": float(probs.max()) if probs.size else 0.0,
        "candidates": candidates,
        "lesion_list": [{**lesion, "found": f} for lesion, f in zip(lesions, found, strict=True)],
    }


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve from ranks, with tied scores sharing their mean rank."""
    scores = np.asarray(scores, dtype=np.float64)
    positive = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = ((ends - counts + 1 + ends) / 2.0)[inverse]
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def detection_metrics(
    subjects: list[dict[str, Any]], threshold: float, prefix: str = "test"
) -> dict[str, float]:
    """Sensitivity per lesion and per subject, false positives per subject, subject AUC.

    The names start with `prefix`, the split the scans came from, so that whole validation
    scans are logged beside the test scans and not over them.

    A subject's score is the highest probability anywhere in any of its scans, and a subject
    is positive when one of its scans has a lesion. The patients and controls with no voxel
    above `threshold` are counted too: the AUC still ranks them, on differences the detection
    never acts on, and on the first full run they were half the subjects and most of the AUC.
    """
    lesions = sum(scan["lesions"] for s in subjects for scan in s["scans"])
    detected = sum(scan["detected"] for s in subjects for scan in s["scans"])
    false_positives = sum(scan["false_positives"] for s in subjects for scan in s["scans"])
    with_lesion = [s for s in subjects if any(scan["lesions"] for scan in s["scans"])]
    found = [s for s in with_lesion if any(scan["detected"] for scan in s["scans"])]
    scores = [max(scan["max_prob"] for scan in s["scans"]) for s in subjects]
    labels = [any(scan["lesions"] for scan in s["scans"]) for s in subjects]
    # detect_scan compares the float32 probabilities with the threshold in float32, so a voxel
    # at the threshold rounded to float32 is not above it there and must not be here either.
    limit = float(np.float32(threshold))
    below = [p for score, p in zip(scores, labels, strict=True) if score <= limit]
    figures = {
        "lesion_sensitivity": detected / lesions if lesions else float("nan"),
        "subject_sensitivity": len(found) / len(with_lesion) if with_lesion else float("nan"),
        "fp_per_subject": false_positives / len(subjects) if subjects else float("nan"),
        "subject_auc": roc_auc(np.array(scores), np.array(labels)),
        "subjects": float(len(subjects)),
        "lesions": float(lesions),
        "patients": float(len(with_lesion)),
        "patients_below_threshold": float(sum(below)),
        "controls_below_threshold": float(len(below) - sum(below)),
    }
    return {f"{prefix}/{name}": value for name, value in figures.items()}


def window_starts(length: int, size: int, stride: int) -> list[int]:
    """Window starts along one axis that cover it to the end."""
    last = max(length - size, 0)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def check_aggregate(aggregate: str) -> str:
    """`aggregate` if it names a way of combining windows, else an error that lists them."""
    if aggregate not in AGGREGATES:
        raise ValueError(f"aggregate must be one of {', '.join(AGGREGATES)}, not {aggregate!r}")
    return aggregate


def owned_spans(starts: list[int], size: int, length: int) -> list[tuple[int, int]]:
    """For each window along one axis, the voxels that lie nearest its centre: [low, high).

    Two neighbouring windows meet halfway between their centres, wherever the starts fall
    (the last one is usually closer than a stride); a voxel exactly halfway goes to the later
    window. The first window owns from voxel 0 and the last to `length`, so the spans cover
    the axis once. A span never leaves its window: were the windows spaced further apart than
    they are wide, the voxels between them would belong to none, as they are covered by none.
    """
    edges = [0, *((a + b + size) // 2 for a, b in zip(starts, starts[1:], strict=False)), length]
    return [
        (max(low, start), min(high, start + size))
        for start, low, high in zip(starts, edges[:-1], edges[1:], strict=True)
    ]


def sliding_window(
    predict: Callable[[np.ndarray], np.ndarray],
    volume: np.ndarray,
    size: int,
    overlap: float,
    batch: int,
    skip_below: float,
    aggregate: str = "mean",
) -> np.ndarray:
    """A probability for every voxel of a scan, from the windows that cover it.

    With `aggregate` "mean" it is the average over every window that covers the voxel. With
    "centre" it is the answer of one window alone, the one whose centre is nearest, so that
    each window counts only in its middle: the first full run, trained on patches with their
    lesions near the middle, answered only there.

    A window darker everywhere than `skip_below` (0..1) is air outside the head; it counts as
    probability 0 and is not given to the model, which saves about a third of the windows.
    """
    check_aggregate(aggregate)
    shape = volume.shape
    padded = np.pad(volume, [(0, max(0, size - n)) for n in shape])
    stride = max(1, int(round(size * (1.0 - overlap))))
    starts = [window_starts(n, size, stride) for n in padded.shape]
    total = np.zeros(padded.shape, dtype=np.float32)
    level = skip_below * 255.0
    pending: list[tuple[int, ...]] = []
    if aggregate == "centre":
        covered = None
        owned = [
            dict(zip(along, owned_spans(along, size, n), strict=True))
            for along, n in zip(starts, padded.shape, strict=True)
        ]
    else:
        covered = np.zeros(padded.shape, dtype=np.uint16)

    def cube(corner: tuple[int, ...]) -> tuple[slice, ...]:
        return tuple(slice(start, start + size) for start in corner)

    def place(corner: tuple[int, ...], prob: np.ndarray) -> None:
        if covered is not None:
            total[cube(corner)] += prob
            return
        spans = [owned[axis][start] for axis, start in enumerate(corner)]
        inside = tuple(
            slice(low - start, high - start)
            for (low, high), start in zip(spans, corner, strict=True)
        )
        total[tuple(slice(low, high) for low, high in spans)] = prob[inside]

    def flush() -> None:
        if not pending:
            return
        probs = predict(np.stack([padded[cube(corner)] for corner in pending]))
        for corner, prob in zip(pending, probs, strict=True):
            place(corner, prob)
        pending.clear()

    for corner in product(*starts):
        if covered is not None:
            covered[cube(corner)] += 1
        # A skipped window adds nothing: in the mean it counts as a 0, and the voxels it
        # owns keep the 0 they started with.
        if padded[cube(corner)].max() < level:
            continue
        pending.append(corner)
        if len(pending) == batch:
            flush()
    flush()
    probs = total if covered is None else total / np.maximum(covered, 1)
    return probs[: shape[0], : shape[1], : shape[2]]


# --- data ---------------------------------------------------------------------------------


def unpack(packed: np.ndarray, size: int) -> np.ndarray:
    return np.unpackbits(packed, axis=1, count=size**3).reshape(-1, size, size, size)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def read_meta(directory: Path) -> dict[str, Any]:
    """The record prepare.py wrote beside its patches and scans."""
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} is missing: run prepare.py first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise ValueError(
            f"{meta_path} is format {meta.get('format')}, this script reads {FORMAT}: "
            "prepare the data again with this checkout's prepare.py"
        )
    return meta


def load_prepared(directory: Path) -> dict[str, Any]:
    """The blocks, patches and record prepare.py wrote, checked before any training starts."""
    meta = read_meta(directory)
    if meta.get("scans_only"):
        raise ValueError(
            f"{directory} holds whole scans and no patches (prepare.py --scans-only): score "
            "saved weights on it with score.py, or run prepare.py without --scans-only to train"
        )
    with np.load(directory / "patches.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    sides = {split: set(data["subject"][data["split"] == split]) for split in ("train", "val")}
    sides["train"] |= set(data["block_subject"])
    # The whole validation scans, where they were kept, are scored at the end as well.
    sides["val"] |= {entry["subject"] for entry in meta.get("val_files") or []}
    sides["test"] = {entry["subject"] for entry in meta["test_files"]}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = sides[a] & sides[b]
        if shared:
            raise ValueError(f"subjects on both the {a} and {b} sides: {sorted(shared)[:5]}")
    lesion_free = ~data["positive"]
    if not len(data["blocks"]) or not ((data["split"] == "train") & lesion_free).any():
        raise ValueError("training needs a lesion block and a lesion-free patch at the least")
    # `batches` gives every lesion-free training patch an empty mask and never reads the
    # stored one, so a patch that holds a lesion after all would teach the model to miss it.
    marked = int((data["masks"].any(axis=1) & (data["split"] == "train") & lesion_free).sum())
    if marked:
        raise ValueError(
            f"{marked} lesion-free training patch(es) with lesion voxels marked: "
            "prepare the data again"
        )
    validation = data["split"] == "val"
    if not (validation & data["positive"]).any() or not (validation & lesion_free).any():
        raise ValueError("the val patches need lesion and lesion-free ones alike")
    return {"meta": meta, **data}


def keep_blocks(blocks: int, limit: int, positives: int, ratio: int, seed: int) -> np.ndarray:
    """Which lesion blocks a run trains on: all of them, or with `limit` a few drawn once.

    As many as give an epoch of at most `limit` patches, each block counting for its crops
    and their share of lesion-free patches, and never fewer than one.
    """
    kept = blocks
    if limit > 0:
        kept = min(blocks, max(1, limit // (positives * (1 + ratio))))
    if kept == blocks:
        return np.arange(blocks)
    return np.sort(np.random.default_rng(seed).permutation(blocks)[:kept])


def draw_crops(
    blocks: np.ndarray,
    block_masks: np.ndarray,
    count: int,
    size: int,
    edge: int,
    generator: torch.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`count` new patches from every lesion block, each with its mask and its first voxel.

    A block's lesion anchor is its voxel `size` on every axis; where it falls in a patch is
    drawn from `anchor_span`, the rule prepare.py cuts the validation patches by. The mask is
    cut from the block's, so another lesion that reaches into the patch is marked too.
    """
    low, high = anchor_span(size, edge)
    places = torch.randint(low, high, (len(blocks), count, 3), generator=generator).numpy()
    starts = (size - places).reshape(-1, 3)
    images = np.empty((len(starts), size, size, size), dtype=np.uint8)
    masks = np.empty(images.shape, dtype=np.uint8)
    for number, start in enumerate(starts):
        block = number // count
        if number % count == 0:
            mask = np.unpackbits(block_masks[block]).reshape(blocks[block].shape)
        window = tuple(slice(int(first), int(first) + size) for first in start)
        images[number] = blocks[block][window]
        masks[number] = mask[window]
    return images, masks, starts


def draw_negatives(pool: int, wanted: int, generator: torch.Generator) -> np.ndarray:
    """Which of a pool of `pool` lesion-free patches an epoch uses, none of them twice.

    `wanted` of them at random, or the whole pool when it is no larger than that.
    """
    if wanted >= pool:
        return np.arange(pool)
    return np.sort(torch.randperm(pool, generator=generator)[:wanted].numpy())


def batches(
    crops: np.ndarray,
    crop_masks: np.ndarray,
    patches: np.ndarray,
    negatives: np.ndarray,
    order: np.ndarray,
    batch: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """An epoch's batches: its lesion crops and, from `patches`, its lesion-free `negatives`.

    `order` numbers the crops first and the negatives after them. A lesion-free patch has an
    empty mask (load_prepared has checked that), so its stored one is not read.
    """
    for start in range(0, len(order), batch):
        index = order[start : start + batch]
        is_crop = index < len(crops)
        images = np.empty((len(index), *crops.shape[1:]), dtype=np.uint8)
        masks = np.zeros(images.shape, dtype=np.uint8)
        images[is_crop] = crops[index[is_crop]]
        masks[is_crop] = crop_masks[index[is_crop]]
        images[~is_crop] = patches[negatives[index[~is_crop] - len(crops)]]
        yield torch.from_numpy(images), torch.from_numpy(masks)


def has_region(mask: np.ndarray, min_voxels: int, connectivity: int) -> bool:
    """Whether a mask holds a connected region of `min_voxels` or more."""
    if int(mask.sum()) < min_voxels:
        return False
    labels, count = label_components(mask, connectivity)
    return bool(np.bincount(labels.reshape(-1), minlength=count + 1)[1:].max() >= min_voxels)


def patch_scores(
    probs: np.ndarray,
    masks: np.ndarray,
    positive: np.ndarray,
    threshold: float,
    min_voxels: int,
    connectivity: int = 26,
) -> tuple[list[float], list[bool]]:
    """Dice of each lesion patch, and for each lesion-free patch whether anything was found.

    A lesion-free patch counts as a false alarm when it holds a connected region of at least
    `min_voxels` voxels above the threshold: what the final detection would call a candidate.
    Scattered voxels that the detection drops as noise do not count here either.
    """
    predicted = probs > threshold
    masks = masks.astype(bool)
    axes = (1, 2, 3)
    overlap = (predicted & masks).sum(axis=axes)
    total = predicted.sum(axis=axes) + masks.sum(axis=axes)
    dice = [
        2.0 * o / t if t else 1.0 for o, t in zip(overlap[positive], total[positive], strict=True)
    ]
    alarms = [has_region(p, min_voxels, connectivity) for p in predicted[~positive]]
    return dice, alarms


def lesion_peaks(probs: np.ndarray, masks: np.ndarray, positive: np.ndarray) -> list[float]:
    """The highest probability inside the lesion mask of each lesion patch.

    While no voxel passes the threshold the Dice is 0 whatever the model is learning; this
    says whether the lesions are answering at all. The first full run sat at a Dice of
    exactly 0 for 16 epochs with nothing to tell a slow start from a dead one.
    """
    flat = probs.reshape(len(probs), -1)
    lesion = masks.reshape(len(masks), -1).astype(bool)
    return [float(flat[i][lesion[i]].max()) for i in np.flatnonzero(positive) if lesion[i].any()]


def summarise(dice: list[float], alarms: list[bool]) -> dict[str, float]:
    """The validation figures, and the score that chooses the epoch.

    The score is the mean Dice times the share of lesion-free patches left quiet. A model
    that finds nothing scores 0 however quiet it is, and so does one that marks every patch,
    so neither can be chosen over a model that finds something.
    """
    mean_dice = float(np.mean(dice)) if dice else float("nan")
    alarm_rate = float(np.mean(alarms)) if alarms else float("nan")
    return {
        "val/dice": mean_dice,
        "val/false_alarm_rate": alarm_rate,
        "val/score": mean_dice * (1.0 - alarm_rate),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data: dict[str, Any],
    index: np.ndarray,
    device: Any,
    autocast_ctx: Callable[[], AbstractContextManager[Any]],
    cfg: Any,
) -> dict[str, float]:
    model.eval()
    size = int(data["patch"])
    loss_sum, dice, alarms, peaks = 0.0, [], [], []
    try:
        for start in range(0, len(index), int(cfg.eval_batch_size)):
            chosen = index[start : start + int(cfg.eval_batch_size)]
            images = torch.from_numpy(data["images"][chosen]).to(device)
            masks = unpack(data["masks"][chosen], size)
            with autocast_ctx():
                logits = model(to_input(images))
            target = torch.from_numpy(masks).to(device).unsqueeze(1)
            loss_sum += float(dice_ce_loss(logits, target)) * len(chosen)
            probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
            d, a = patch_scores(
                probs,
                masks,
                data["positive"][chosen],
                float(cfg.threshold),
                int(cfg.min_voxels),
                int(cfg.connectivity),
            )
            dice += d
            alarms += a
            peaks += lesion_peaks(probs, masks, data["positive"][chosen])
    finally:
        model.train()
    return {
        "val/loss": loss_sum / len(index),
        **summarise(dice, alarms),
        "val/lesion_peak": float(np.mean(peaks)) if peaks else float("nan"),
    }


@torch.no_grad()
def detect_scans(
    model: nn.Module,
    directory: Path,
    meta: dict[str, Any],
    device: Any,
    autocast_ctx: Callable[[], AbstractContextManager[Any]],
    cfg: Any,
    split: str = "test",
) -> list[dict[str, Any]]:
    """Run the model over every whole scan of one split and score what it finds, per subject.

    The split is "test", or "val" where prepare.py kept the validation scans whole. One line
    is printed per scan: a launcher that watches for silence takes a quiet job for a lost one.
    """
    model.eval()
    files = meta[f"{split}_files"]
    size = int(meta["settings"]["patch"])

    def predict(windows: np.ndarray) -> np.ndarray:
        with autocast_ctx():
            logits = model(to_input(torch.from_numpy(windows).to(device)))
        return torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()

    subjects: dict[str, dict[str, Any]] = {}
    for number, entry in enumerate(files, start=1):
        started = time.perf_counter()
        with np.load(directory / split / entry["file"], allow_pickle=False) as archive:
            image, label = archive["image"], archive["lesions"]
            spacing = tuple(float(s) for s in archive["spacing"])
        probs = sliding_window(
            predict,
            image,
            size,
            float(cfg.overlap),
            int(cfg.eval_batch_size),
            float(cfg.skip_below),
            str(cfg.aggregate),
        )
        record = detect_scan(
            probs, label, spacing, float(cfg.threshold), int(cfg.min_voxels), int(cfg.connectivity)
        )
        subject = subjects.setdefault(
            entry["subject"], {"subject": entry["subject"], "group": entry["group"], "scans": []}
        )
        # The shape in voxels, so that a region's place and size can be read against the scan's.
        subject["scans"].append({"scan": entry["scan"], "shape": list(image.shape), **record})
        print(
            f"{split} {number}/{len(files)} {entry['scan']}: {record['detected']}/"
            f"{record['lesions']} lesions found, {record['false_positives']} false positives, "
            f"{time.perf_counter() - started:.1f} s",
            flush=True,
        )
    model.train()
    return list(subjects.values())


def _finite(metrics: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in metrics.items() if isinstance(v, float) and math.isfinite(v)}


def declare_detection(run: Any, split: str, primary: str | None = None) -> None:
    """Declare what the detection over one split's whole scans logs; `primary` names one."""
    for name, direction in DETECTION_METRICS:
        run.declare_metric(f"{split}/{name}", direction, split=split, primary=name == primary)


def score_scans(
    run: Any,
    model: nn.Module,
    directory: Path,
    meta: dict[str, Any],
    device: Any,
    autocast_ctx: Callable[[], AbstractContextManager[Any]],
    cfg: Any,
    split: str,
    epoch: int,
    step: int,
) -> dict[str, float]:
    """The detection over one split's whole scans: logged, kept per subject, and returned.

    The one piece of code behind the end of a training run and score.py, so that the two
    cannot differ in what they count or keep. The figures come back by their bare names.
    """
    subjects = detect_scans(model, directory, meta, device, autocast_ctx, cfg, split)
    results = detection_metrics(subjects, float(cfg.threshold), prefix=split)
    run.log(results, step=step)
    record = {
        "chosen_epoch": epoch,
        "aggregate": str(cfg.aggregate),
        # What turned the probabilities into the regions listed below.
        "threshold": float(cfg.threshold),
        "min_voxels": int(cfg.min_voxels),
        "connectivity": int(cfg.connectivity),
        "overlap": float(cfg.overlap),
        "subjects": subjects,
    }
    results_file = run.dir / f"{split}_subjects.json"
    results_file.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    run.log_artifact(results_file, kind="predictions")
    results_file.unlink(missing_ok=True)
    print(
        f"{split}: {results[f'{split}/lesion_sensitivity']:.3f} of lesions found, "
        f"{results[f'{split}/fp_per_subject']:.2f} false positives per subject, "
        f"subject AUC {results[f'{split}/subject_auc']:.3f}"
    )
    return {key.removeprefix(f"{split}/"): value for key, value in _finite(results).items()}


def main() -> None:
    run = tt.init(project="lausanne-mra", config=DEFAULTS)
    cfg = run.config
    # Before anything else: a mistyped value must not cost the training it would fail after.
    aggregate = check_aggregate(str(cfg.aggregate))
    prior = check_prior(float(cfg.prior))
    positives, ratio = int(cfg.positives), int(cfg.negatives_per_positive)
    if positives < 1 or ratio < 0:
        raise ValueError("positives must be 1 or more and negatives_per_positive 0 or more")
    seed = int(cfg.seed)
    tt.seed_everything(seed)
    if int(cfg.threads) > 0:
        torch.set_num_threads(int(cfg.threads))
    backend = select_device(run)
    device = backend.device
    print(f"backend: {backend.name} on {backend.device_name} ({backend.framework})")

    directory = Path(str(cfg.data)).expanduser()
    data = load_prepared(directory)
    meta = data["meta"]
    size, edge = int(data["patch"]), int(meta["settings"]["edge"])
    levels = int(cfg.levels)
    if size % 2**levels:
        raise ValueError(f"a patch of {size} voxels cannot be halved {levels} times")
    # The lesion-free training patches, of which each epoch draws some.
    pool = np.flatnonzero((data["split"] == "train") & ~data["positive"])
    val_index = np.flatnonzero(data["split"] == "val")
    blocks, block_masks = data["blocks"], data["block_masks"]

    def epoch_patches(lesions: int) -> tuple[int, int]:
        crops = lesions * positives
        return crops, min(ratio * crops, len(pool))

    kept = keep_blocks(len(blocks), int(cfg.limit), positives, ratio, seed)
    if len(kept) < len(blocks):
        # In patches an epoch, which is what the limit is given in.
        run.data_selection(
            "train",
            "subset",
            sum(epoch_patches(len(kept))),
            sum(epoch_patches(len(blocks))),
            blocks=len(kept),
            of_blocks=len(blocks),
        )
        blocks, block_masks = blocks[kept], block_masks[kept]
    crops_per_epoch, negatives_per_epoch = epoch_patches(len(blocks))
    # Whole validation scans are there only when prepare.py was asked to keep them.
    scan_splits = [split for split in ("val", "test") if split == "test" or meta.get("val_files")]
    run.event(
        "data",
        dataset=meta.get("dataset"),
        doi=meta.get("doi"),
        licence=meta.get("licence"),
        patch=size,
        edge=edge,
        spacing_mm=meta.get("target_spacing"),
        # Training patches are not stored: an epoch cuts its lesion patches from the blocks
        # and draws its lesion-free ones from the pool.
        train_blocks=len(blocks),
        train_crops_per_epoch=crops_per_epoch,
        train_pool=len(pool),
        train_negatives_per_epoch=negatives_per_epoch,
        train_patches_per_epoch=crops_per_epoch + negatives_per_epoch,
        val_patches=len(val_index),
        val_positive=int(data["positive"][val_index].sum()),
        val_scans=len(meta.get("val_files") or []),
        test_scans=len(meta["test_files"]),
        counts=meta.get("counts"),
        sphere_like_masks=meta.get("sphere_like_masks"),
        measured_masks=meta.get("measured_masks"),
        patches_sha256=_sha256(directory / "patches.npz"),
    )
    run.log_artifact(Path(__file__), kind="source")
    # The rule the crops are cut by is prepare.py's.
    run.log_artifact(Path(__file__).with_name("prepare.py"), kind="source")
    run.log_artifact(directory / "meta.json", kind="data", name="prepared-meta.json")

    model = UNet3d(base=int(cfg.base), levels=levels, prior=prior)
    run.checkpoints.configure(best_metric="val/score", mode="max", keep_last=1)
    autocast_ctx, scaler, amp_dtype = configure_amp(run, backend, bool(cfg.amp))
    # Two patches of the pool: the memory a step takes does not depend on what a patch shows.
    sample = pool[:2]
    sample_batch = (
        to_input(torch.from_numpy(data["images"][sample])),
        torch.zeros(len(sample), 1, size, size, size),
    )
    # Measured on the CPU while the model is still there and still float32.
    report = check(
        run,
        model,
        sample_batch,
        batch_size=int(cfg.batch_size),
        eval_batch_size=int(cfg.eval_batch_size),
        optimizer="adam",
        loss_fn=lambda m, b: dice_ce_loss(m(b[0]), b[1]),
        precision="amp" if autocast_ctx is not nullcontext else "fp32",
        autocast_dtype=amp_dtype,
    )
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))
    run.declare_task("detection")
    run.declare_metric("val/score", "max", split="val", primary=True)
    run.declare_metric("val/dice", "max", split="val")
    run.declare_metric("val/false_alarm_rate", "min", split="val")
    run.declare_metric("val/loss", "min", split="val")
    run.declare_metric("val/lesion_peak", "max", split="val")
    # None of them primary: the epoch is chosen on val/score, the patches, and nothing else.
    for split in scan_splits:
        declare_detection(run, split)

    order_rng = torch.Generator().manual_seed(seed)
    flip_rng = torch.Generator().manual_seed(seed + 1)
    # What an epoch holds: where its lesion crops are cut and which lesion-free patches it draws.
    crop_rng = torch.Generator().manual_seed(seed + 2)
    step, start_epoch = 0, 0
    if run.resumed and run.checkpoints.latest() is not None:
        state = load_checkpoint(run.checkpoints.latest(), scaler=scaler, restore_rng=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, start_epoch = int(state["step"]), int(state["epoch"])
        # The order, the flips and the crops draw from generators of their own, which the
        # global state in a checkpoint does not hold.
        order_rng.set_state(state["order_rng"])
        flip_rng.set_state(state["flip_rng"])
        crop_rng.set_state(state["crop_rng"])
        print(f"resumed from step {step} (epoch {start_epoch})")

    sync = getattr(backend, "synchronize", None)
    epochs, batch = int(cfg.epochs), int(cfg.batch_size)
    epochs_done = start_epoch
    model.train()
    for epoch in range(start_epoch, epochs):
        if run.should_stop():
            print("stop requested; exiting before the epoch starts")
            break
        crops, crop_masks, _ = draw_crops(blocks, block_masks, positives, size, edge, crop_rng)
        negatives = pool[draw_negatives(len(pool), negatives_per_epoch, crop_rng)]
        order = torch.randperm(len(crops) + len(negatives), generator=order_rng).numpy()
        if callable(sync):
            sync()
        epoch_start, seen = time.perf_counter(), 0
        epoch_batches = batches(crops, crop_masks, data["images"], negatives, order, batch)
        for images, masks in run.timed(epoch_batches):
            with run.phase("transfer"):
                images = images.to(device)
                masks = masks.to(device)
            with run.phase("compute"):
                x, y = to_input(images), masks.unsqueeze(1).float()
                if bool(cfg.flips):
                    x, y = random_flips(x, y, flip_rng)
                optimizer.zero_grad(set_to_none=True)
                with autocast_ctx():
                    loss = dice_ce_loss(model(x), y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            seen += len(images)
            if step % 10 == 0:
                run.log({"train/loss": float(loss.item())}, step=step)
            step += 1
            if run.should_stop():
                break
        if run.should_stop():
            print("stop requested; exiting after the current step")
            break
        if callable(sync):
            sync()
        elapsed = max(time.perf_counter() - epoch_start, 1e-9)
        metrics = evaluate(model, data, val_index, device, autocast_ctx, cfg)
        metrics["train/patches_per_s"] = seen / elapsed
        # The logit where every last feature is off. The first full run's ended at 1.118, a
        # probability of 0.7536, which it gave every region it marked; `prior` starts it
        # low, and this shows whether training carries it back up.
        metrics["model/head_bias"] = float(model.head.bias.detach().float().item())
        run.log({**metrics, "epoch": epoch + 1}, step=max(0, step - 1))
        save_checkpoint(
            run,
            step,
            model,
            optimizer,
            metrics=_finite(metrics),
            scaler=scaler,
            epoch=epoch + 1,
            order_rng=order_rng.get_state(),
            flip_rng=flip_rng.get_state(),
            crop_rng=crop_rng.get_state(),
            val=_finite(metrics),
        )
        epochs_done = epoch + 1
        print(
            f"epoch {epoch + 1}/{epochs}  val/score {metrics['val/score']:.4f}  "
            f"dice {metrics['val/dice']:.4f}  false alarms {metrics['val/false_alarm_rate']:.3f}  "
            f"{metrics['train/patches_per_s']:.1f} patches/s",
            flush=True,
        )
        # After the checkpoint, so a resume repeats nothing; the epoch lets a staged search
        # (`tt sweep --cuts`) stop the run at its budget.
        if run.should_stop(at="epoch", epoch=epoch + 1):
            print("stop requested; exiting at the end of the epoch")
            break

    if report is not None:
        compare(run, report)
    chosen_path = run.checkpoints.best() or run.checkpoints.latest()
    if not bool(cfg.test):
        run.event("test_skipped", reason="test=false")
    elif epochs_done < epochs or chosen_path is None:
        # A stopped run, or one stage of a search, is not finished: its test would be read as
        # the result of a run that never was.
        run.event("test_skipped", reason=f"trained {epochs_done} of {epochs} epochs")
        print(f"test skipped: trained {epochs_done} of {epochs} epochs")
    else:
        state = load_checkpoint(chosen_path)
        chosen_on = "val/score"
        if state.get("val", {}).get("val/score") == 0.0 and run.checkpoints.latest() is not None:
            # The best of equal scores is the first of them: a model that has hardly trained.
            # None is better than another, so the last, which has at least trained, is scored,
            # and the run says that it was not chosen.
            state = load_checkpoint(run.checkpoints.latest())
            chosen_on = "the last epoch: val/score was 0 at every epoch"
        model.load_state_dict(state["model"])
        chosen_epoch = int(state["epoch"])
        if chosen_on == "val/score":
            print(
                f"{' and '.join(scan_splits)} scans: the weights of epoch {chosen_epoch}, "
                "chosen on val/score alone"
            )
        else:
            print(
                f"{' and '.join(scan_splits)} scans: val/score was 0 at every epoch, so none "
                f"was better than another and the weights of the last epoch, {chosen_epoch}, "
                "are scored"
            )
        # The validation scans first, as score.py takes them: a choice about the detection
        # belongs to them, and the test scans only report what it gave.
        figures = {
            split: score_scans(
                run,
                model,
                directory,
                meta,
                device,
                autocast_ctx,
                cfg,
                split,
                chosen_epoch,
                max(0, step - 1),
            )
            for split in scan_splits
        }
        run.event(
            "result",
            chosen_on=chosen_on,
            epoch=chosen_epoch,
            aggregate=aggregate,
            val=state.get("val", {}),
            # The test figures by their bare names, as they always were.
            **figures["test"],
            **({"val_scans": figures["val"]} if "val" in figures else {}),
        )
    run.finish()


if __name__ == "__main__":
    main()
