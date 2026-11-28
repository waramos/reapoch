"""Download the Lausanne TOF-MRA Aneurysm Cohort and cut it into training patches.

    python prepare.py RAW_DIR OUT_DIR --download             # every usable subject
    python prepare.py RAW_DIR OUT_DIR --download --limit 6   # six subjects, for a quick pass
    python prepare.py RAW_DIR OUT_DIR                        # cut again from files already there
    python prepare.py RAW_DIR OUT_DIR --val-scans            # validation scans kept whole as well
    python prepare.py RAW_DIR OUT_DIR --scans-only           # whole scans alone, for score.py

The dataset is OpenNeuro ds003949 (CC0). Only the raw angiograms, the lesion masks and two small
text files are fetched, from the public S3 listing, never the derivatives as a whole (about
200 GB). A file already on disk at its listed size is not fetched again, so an interrupted run
can be started again with the same command.

OUT_DIR receives `patches.npz`, `meta.json` (counts, splits and what was checked) and `test/`,
one file per held-out scan. The split is by subject, from a hash of the subject id, so no person
is on two sides. `patches.npz` holds, with the subject and scan of each:

- for every training lesion one block, a cube of twice the patch size around the lesion, from
  which train.py cuts its lesion patches afresh each epoch;
- lesion-free training patches, the pool train.py draws from each epoch;
- the validation patches, with and without a lesion. They are fixed: they choose the epoch, so
  every epoch must be measured on the same ones.

`--val-scans` also keeps the validation scans whole, under `val/`, so that a choice about the
detection can be made on them and not on the test scans. `--scans-only` writes the whole scans
and nothing else: no patch is cut and no training scan is opened, which is most of the work.

Needs the standard library and numpy; `nifti1.py` beside this file reads the images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from nifti1 import MAX_VOXELS, read_header, read_nifti

BUCKET_URL = "https://s3.amazonaws.com/openneuro.org"
DATASET = "ds003949"
PREFIX = DATASET + "/"
EXPECTED_DOI = "10.18112/openneuro.ds003949.v1.0.0"
# 2: training lesions are stored as blocks, not as patches. train.py and score.py refuse a
# folder of another format.
FORMAT = 2
SPLITS = ("train", "val", "test")
GROUPS = ("patient", "control")
TEXT_FILES = ("participants.tsv", "dataset_description.json")
_SUB = r"(sub-[A-Za-z0-9]+)/(?:(ses-[A-Za-z0-9]+)/)?anat/\1_(?(2)\2_)"
ANGIO = re.compile(rf"^{DATASET}/{_SUB}angio\.nii\.gz$")
LESION = re.compile(rf"^{DATASET}/derivatives/manual_masks/{_SUB}desc-Lesion_(\d+)_mask\.nii\.gz$")
# A voxel this bright, after scaling to 0..255, is inside the head rather than air.
HEAD_LEVEL = 26
# Masks and scans should share a grid ("Space": "orig"); this much difference is rounding.
GRID_TOLERANCE_MM = 0.01
SPHERE_IOU = 0.9
# Plausible voxel sizes of an MR angiogram. A header outside them is broken or hostile, and a
# huge one against the median would make resampling ask for an enormous grid.
SPACING_RANGE_MM = (0.05, 10.0)

Opener = Callable[[urllib.request.Request, float], Any]


class IncompleteDownload(Exception):
    """A response ended early or did not match the listing."""


@dataclass(frozen=True)
class Entry:
    """One object of the bucket listing."""

    key: str
    size: int
    etag: str = ""


@dataclass
class Session:
    """One scan: its angiogram and the masks of its aneurysms, as bucket keys."""

    subject: str
    session: str
    angio: str
    lesions: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.subject}_{self.session}" if self.session else self.subject


# --- the network --------------------------------------------------------------------------


class BucketOnly(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to the bucket's own scheme and host; refuse any other.

    urllib would otherwise follow one anywhere, also from https to http, and after a redirect
    only the size and a plain ETag would still vouch for what arrives.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(urllib.parse.urljoin(req.full_url, newurl))
        bucket = urllib.parse.urlsplit(BUCKET_URL)
        if (target.scheme, target.netloc) != (bucket.scheme, bucket.netloc):
            raise urllib.error.HTTPError(
                req.full_url, code, f"refusing a redirect to {newurl}", headers, fp
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(BucketOnly)


def default_opener(request: urllib.request.Request, timeout: float) -> Any:
    return _OPENER.open(request, timeout=timeout)


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": "reapoch-example"})


def with_retries(
    action: Callable[[], Any], what: str, retries: int = 4, sleep: Callable = time.sleep
) -> Any:
    """Run `action`, trying again after a network error or a short download.

    A client error such as 403 or 404 is not tried again: it will not change.
    """
    error: BaseException | None = None
    for attempt in range(retries + 1):
        try:
            return action()
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise RuntimeError(f"{what}: HTTP {exc.code} ({exc.reason})") from exc
            error = exc
        except (OSError, http.client.HTTPException, IncompleteDownload) as exc:
            error = exc
        if attempt < retries:
            print(f"{what}: {error}; trying again", flush=True)
            sleep(min(30.0, 2.0**attempt))
    raise RuntimeError(f"{what}: failed after {retries + 1} attempts: {error}") from error


def _read_url(opener: Opener, url: str, timeout: float) -> bytes:
    with opener(_request(url), timeout) as response:
        return response.read()


def list_objects(
    opener: Opener, prefix: str = PREFIX, timeout: float = 60.0, sleep: Callable = time.sleep
) -> list[Entry]:
    """Every object under `prefix`, following the listing's continuation tokens."""
    entries: list[Entry] = []
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        url = f"{BUCKET_URL}?{urllib.parse.urlencode(query)}"
        body = with_retries(lambda url=url: _read_url(opener, url, timeout), "listing", sleep=sleep)
        root = ET.fromstring(body)
        ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
        for item in root.findall(f"{ns}Contents"):
            entries.append(
                Entry(
                    key=item.findtext(f"{ns}Key") or "",
                    size=int(item.findtext(f"{ns}Size") or 0),
                    etag=(item.findtext(f"{ns}ETag") or "").strip('"'),
                )
            )
        if (root.findtext(f"{ns}IsTruncated") or "").strip().lower() != "true":
            return entries
        token = root.findtext(f"{ns}NextContinuationToken")
        if not token:
            raise RuntimeError("the listing says it continues but gives no continuation token")


def local_path(root: Path, key: str) -> Path:
    """Where a key is stored under `root`. Refuses any key that could lead outside it."""
    if not key.startswith(PREFIX):
        raise ValueError(f"refusing {key!r}: it is not under {PREFIX}")
    rest = key[len(PREFIX) :]
    parts = rest.split("/")
    if (
        not rest
        or any(part in ("", ".", "..") for part in parts)
        or any(char in key for char in ("\\", ":", "\x00"))
    ):
        raise ValueError(f"refusing {key!r}: not a plain relative path")
    path = root.joinpath(*parts)
    if root.resolve() not in path.resolve().parents:
        raise ValueError(f"refusing {key!r}: it leads outside {root}")
    return path


def _complete(path: Path, entry: Entry) -> bool:
    return path.is_file() and path.stat().st_size == entry.size


def download_one(
    opener: Opener,
    entry: Entry,
    root: Path,
    timeout: float = 120.0,
    sleep: Callable = time.sleep,
) -> bool:
    """Fetch one object unless it is already complete. Returns whether it was fetched."""
    path = local_path(root, entry.key)
    if _complete(path, entry):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    url = f"{BUCKET_URL}/{urllib.parse.quote(entry.key)}"
    # A multipart upload's ETag is not an MD5 of the file, so only a plain one is checked.
    md5 = entry.etag if re.fullmatch(r"[0-9a-f]{32}", entry.etag) else None

    def attempt() -> None:
        digest = hashlib.md5(usedforsecurity=False)
        written = 0
        with opener(_request(url), timeout) as response, part.open("wb") as handle:
            headers = getattr(response, "headers", None)
            announced = headers.get("Content-Length") if headers is not None else None
            if announced is not None and announced.strip() != str(entry.size):
                raise IncompleteDownload(
                    f"the response announces {announced.strip()} bytes, "
                    f"the listing says {entry.size}"
                )
            # Never more than one byte past the listed size, so a response that runs on
            # cannot fill the disk that the free-space check measured for the listing.
            while chunk := response.read(min(1 << 20, entry.size + 1 - written)):
                handle.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if written > entry.size:
                    raise IncompleteDownload(
                        f"the response runs past the {entry.size} bytes listed"
                    )
        if written != entry.size:
            raise IncompleteDownload(f"got {written} bytes, the listing says {entry.size}")
        if md5 is not None and digest.hexdigest() != md5:
            raise IncompleteDownload("the checksum does not match the listing's")
        os.replace(part, path)

    try:
        with_retries(attempt, entry.key, sleep=sleep)
    finally:
        part.unlink(missing_ok=True)
    return True


def download_all(
    opener: Opener,
    entries: Iterable[Entry],
    root: Path,
    connections: int = 4,
    sleep: Callable = time.sleep,
) -> dict[str, int]:
    """Fetch the objects that are not yet complete, a few at a time."""
    entries = list(entries)
    root.mkdir(parents=True, exist_ok=True)
    # Every key is checked before anything is fetched, so a bad listing fetches nothing.
    paths = [local_path(root, entry.key) for entry in entries]
    todo = [e for e, p in zip(entries, paths, strict=True) if not _complete(p, e)]
    needed = sum(entry.size for entry in todo)
    free = shutil.disk_usage(root).free
    if needed > free * 0.95:
        raise RuntimeError(
            f"the download needs {needed / 1e9:.1f} GB and {root} has {free / 1e9:.1f} GB free"
        )
    print(
        f"download: {len(todo)} of {len(entries)} files to fetch, {needed / 1e9:.2f} GB",
        flush=True,
    )
    done = 0
    report_every = max(1, len(todo) // 20)
    with ThreadPoolExecutor(max_workers=max(1, connections)) as pool:
        futures = [pool.submit(download_one, opener, e, root, sleep=sleep) for e in todo]
        pending = set(futures)
        while pending:
            finished, pending = wait(pending, return_when=FIRST_EXCEPTION)
            for future in finished:
                if future.exception() is not None:
                    for other in pending:
                        other.cancel()
                    raise future.exception()
                done += 1
                if done % report_every == 0 or done == len(todo):
                    print(f"download: {done}/{len(todo)} files", flush=True)
    return {
        "files": len(entries),
        "fetched": len(todo),
        "skipped": len(entries) - len(todo),
        "bytes_fetched": needed,
    }


# --- the cohort ---------------------------------------------------------------------------


def index_keys(keys: Iterable[str]) -> dict[tuple[str, str], Session]:
    """Group the keys of angiograms and lesion masks by scan."""
    sessions: dict[tuple[str, str], Session] = {}
    lesions: dict[tuple[str, str], list[str]] = {}
    for key in sorted(keys):
        if match := ANGIO.match(key):
            ident = (match.group(1), match.group(2) or "")
            sessions[ident] = Session(ident[0], ident[1], key)
        elif match := LESION.match(key):
            lesions.setdefault((match.group(1), match.group(2) or ""), []).append(key)
    for ident, masks in lesions.items():
        if ident not in sessions:
            raise ValueError(f"lesion masks without an angiogram: {masks}")
        sessions[ident].lesions = masks
    return sessions


def read_participants(path: Path) -> dict[str, str]:
    """Each participant's group, from participants.tsv (which has a row per session)."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = {"participant_id", "group"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} has no column {sorted(missing)}: {reader.fieldnames}")
        groups: dict[str, str] = {}
        for row in reader:
            subject = (row["participant_id"] or "").strip()
            group = (row["group"] or "").strip().lower()
            if group not in GROUPS:
                raise ValueError(f"{path.name}: {subject} has group {group!r}, not patient/control")
            if groups.setdefault(subject, group) != group:
                raise ValueError(f"{path.name}: {subject} is listed as both patient and control")
    return groups


def build_cohort(
    index: dict[tuple[str, str], Session], groups: dict[str, str]
) -> tuple[list[Session], list[dict[str, str]]]:
    """The scans that can be used, and those left out with the reason."""
    usable, excluded = [], []
    for ident in sorted(index):
        session = index[ident]
        if session.subject not in groups:
            raise ValueError(f"{session.subject} has scans but no row in participants.tsv")
        group = groups[session.subject]
        if group == "control" and session.lesions:
            raise ValueError(f"{session.name} is a control with lesion masks: {session.lesions}")
        if group == "patient" and not session.lesions:
            # Its aneurysm is not outlined, so it is neither a positive nor a negative.
            excluded.append({"scan": session.name, "reason": "patient scan without a lesion mask"})
            continue
        usable.append(session)
    return usable, excluded


def hash_share(subject: str, salt: str) -> float:
    """A number in [0, 1) fixed by the subject id: where the subject falls in the split."""
    digest = hashlib.sha256(f"{salt}/{subject}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def split_of(subject: str, salt: str, fractions: tuple[float, float, float]) -> str:
    share = hash_share(subject, salt)
    if share < fractions[0]:
        return "train"
    return "val" if share < fractions[0] + fractions[1] else "test"


def select_subjects(
    sessions: list[Session],
    groups: dict[str, str],
    salt: str,
    fractions: tuple[float, float, float],
    limit: int = 0,
) -> set[str]:
    """Every subject, or with `limit` a few taken in turn from each split and group.

    The split of a subject is the same either way; the limit only chooses whom to keep, so
    that a quick pass still has a patient and a control in every split when it can.
    """
    subjects = sorted({s.subject for s in sessions}, key=lambda sub: hash_share(sub, salt))
    if limit <= 0:
        chosen = set(subjects)
    else:
        queues = {
            (split, group): [
                s for s in subjects if split_of(s, salt, fractions) == split and groups[s] == group
            ]
            for split in SPLITS
            for group in GROUPS
        }
        chosen = set()
        while len(chosen) < limit and any(queues.values()):
            for group in GROUPS:
                for split in SPLITS:
                    if queues[(split, group)] and len(chosen) < limit:
                        chosen.add(queues[(split, group)].pop(0))
    present = {split_of(s, salt, fractions) for s in chosen}
    for split in SPLITS:
        if split not in present:
            raise ValueError(f"no subject falls in the {split} split; raise --limit or --split")
    return chosen


def check_disjoint(subjects_by_split: dict[str, Iterable[str]]) -> None:
    """Raise if any subject is in more than one split."""
    seen: dict[str, str] = {}
    for split, subjects in subjects_by_split.items():
        for subject in subjects:
            if seen.setdefault(subject, split) != split:
                raise RuntimeError(f"{subject} is in both the {seen[subject]} and {split} splits")


# --- the images ---------------------------------------------------------------------------


def output_shape(shape: tuple[int, ...], spacing: Iterable[float], target: Iterable[float]):
    return tuple(max(1, round(n * s / t)) for n, s, t in zip(shape, spacing, target, strict=True))


def sample_positions(n_in: int, n_out: int) -> np.ndarray:
    """Where the centres of `n_out` new voxels fall, in units of the `n_in` old ones."""
    return np.clip((np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5, 0.0, n_in - 1.0)


def interpolate_axis(array: np.ndarray, positions: np.ndarray, axis: int) -> np.ndarray:
    lower = np.floor(positions).astype(np.intp)
    upper = np.minimum(lower + 1, array.shape[axis] - 1)
    shape = [1] * array.ndim
    shape[axis] = -1
    weight = (positions - lower).astype(np.float32).reshape(shape)
    return (
        np.take(array, lower, axis=axis) * (1 - weight) + np.take(array, upper, axis=axis) * weight
    )


def resample(volume: np.ndarray, spacing, target) -> np.ndarray:
    """Linear resampling to the target voxel size, one axis at a time."""
    out = volume.astype(np.float32, copy=False)
    for axis, n_out in enumerate(output_shape(volume.shape, spacing, target)):
        if n_out != out.shape[axis]:
            out = interpolate_axis(out, sample_positions(out.shape[axis], n_out), axis)
    return out


def resample_mask(mask: np.ndarray, spacing, target) -> np.ndarray:
    """Resample a binary mask, working only on the box around it.

    A lesion is a few hundred voxels of a scan of millions, so resampling the whole mask
    would cost as much as resampling the scan. A lesion that would vanish (one smaller than
    a new voxel) keeps the new voxel nearest its centre.
    """
    shape_out = output_shape(mask.shape, spacing, target)
    result = np.zeros(shape_out, dtype=bool)
    coords = np.nonzero(mask)
    if len(coords[0]) == 0:
        return result
    crop = []
    placed = []
    for axis in range(3):
        low = max(int(coords[axis].min()) - 1, 0)
        high = min(int(coords[axis].max()) + 1, mask.shape[axis] - 1)
        positions = sample_positions(mask.shape[axis], shape_out[axis])
        chosen = np.flatnonzero((positions >= low) & (positions <= high))
        crop.append(slice(low, high + 1))
        placed.append((chosen, positions[chosen] - low))
    block = mask[tuple(crop)].astype(np.float32)
    for axis, (chosen, positions) in enumerate(placed):
        if len(chosen) == 0:
            block = None
            break
        block = interpolate_axis(block, positions, axis)
    if block is not None:
        result[tuple(slice(c[0], c[-1] + 1) for c, _ in placed)] = block > 0.5
    if not result.any():
        centre = [float(np.mean(c)) for c in coords]
        index = tuple(
            int(np.clip(round((c + 0.5) * n_out / n_in - 0.5), 0, n_out - 1))
            for c, n_in, n_out in zip(centre, mask.shape, shape_out, strict=True)
        )
        result[index] = True
    return result


def normalise(volume: np.ndarray) -> np.ndarray:
    """Scale one scan's intensities to 0..255 between its 0.5th and 99.9th percentiles.

    Time-of-flight intensities are in arbitrary scanner units, so each scan is scaled on its
    own. The upper percentile is high because the vessels, the subject of the scan, are only
    a few percent of its voxels.
    """
    sample = volume.ravel()[:: max(1, volume.size // 2_000_000)]
    low, high = np.percentile(sample, [0.5, 99.9])
    if not high > low:
        raise ValueError("the scan has no intensity range to normalise")
    scaled = np.clip((volume - low) / (high - low), 0.0, 1.0)
    return np.round(scaled * 255.0).astype(np.uint8)


def sphere_iou(mask: np.ndarray) -> float:
    """Overlap of a mask with the solid ellipsoid that has the same centre and spread.

    A solid ellipsoid's variance along an axis is a fifth of its semi-axis squared, so the
    mask's own variances give the ellipsoid to compare it with. In voxels a sphere is an
    ellipsoid when the voxels are not cubes. About 1 for a sphere label drawn around an
    aneurysm, clearly lower for a box or an outline traced voxel by voxel.
    """
    points = np.argwhere(mask).astype(np.float64)
    centre = points.mean(axis=0)
    semi = np.maximum(np.sqrt(5.0 * points.var(axis=0)), 0.5)
    low = np.maximum(np.floor(centre - semi) - 1, 0).astype(int)
    high = np.minimum(np.ceil(centre + semi) + 2, mask.shape).astype(int)
    low = np.minimum(low, points.min(axis=0).astype(int))
    high = np.maximum(high, points.max(axis=0).astype(int) + 1)
    box = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
    grids = np.ogrid[box]
    inside = sum(((g - c) / s) ** 2 for g, c, s in zip(grids, centre, semi, strict=True)) <= 1
    crop = mask[box].astype(bool)
    return float((crop & inside).sum() / max(1, (crop | inside).sum()))


def extract(volume: np.ndarray, centre: Iterable[int], size: int) -> np.ndarray:
    """A cube of `size` voxels around `centre`, with zeros where it passes the edge."""
    out = np.zeros((size, size, size), dtype=volume.dtype)
    source, target = [], []
    for c, n in zip(centre, volume.shape, strict=True):
        start = int(c) - size // 2
        low, high = max(start, 0), min(start + size, n)
        if high <= low:
            return out
        source.append(slice(low, high))
        target.append(slice(low - start, high - start))
    out[tuple(target)] = volume[tuple(source)]
    return out


def lesion_box(mask: np.ndarray) -> dict[str, Any]:
    coords = np.nonzero(mask)
    points = np.stack(coords, axis=1)
    centroid = points.mean(axis=0)
    # The lesion voxel nearest the centroid: the centroid of a curved lesion can lie outside it.
    anchor = points[np.argmin(((points - centroid) ** 2).sum(axis=1))]
    return {
        "low": [int(c.min()) for c in coords],
        "high": [int(c.max()) for c in coords],
        "anchor": [int(a) for a in anchor],
    }


def _overlaps(centre: np.ndarray, size: int, box: dict[str, Any], margin: int) -> bool:
    start = centre - size // 2
    for axis in range(3):
        if start[axis] + size - 1 < box["low"][axis] - margin:
            return False
        if start[axis] > box["high"][axis] + margin:
            return False
    return True


def anchor_span(size: int, edge: int) -> tuple[int, int]:
    """Where in a patch its lesion's anchor voxel may lie, along each axis: [low, high).

    Everywhere but a border of `edge` voxels. The one rule for the validation patches cut
    here and the crops train.py cuts each epoch: the first run's patches kept every lesion
    within a quarter of a patch of the middle, and the model learnt to answer only there.
    The border keeps a little of the lesion's surroundings in view on every side; the anchor
    itself is always in the patch, so no lesion patch can pass for a lesion-free one.
    """
    if edge < 0 or 2 * edge >= size:
        raise ValueError(
            f"an edge of {edge} voxels leaves the anchor no place in a patch of {size}: "
            "it must be 0 or more and less than half the patch"
        )
    return edge, size - edge


def anchored_centres(boxes, count: int, size: int, edge: int, rng: np.random.Generator) -> list:
    """Centres of `count` patches per lesion, with its anchor wherever `anchor_span` allows."""
    low, high = anchor_span(size, edge)
    centres = []
    for box in boxes:
        anchor = np.array(box["anchor"])
        for _ in range(count):
            # The anchor's place in the patch, and from it the patch's first voxel; `extract`
            # is given centres.
            centres.append(anchor - rng.integers(low, high, size=3) + size // 2)
    return centres


def lesion_block(
    image: np.ndarray, label: np.ndarray, anchor: Iterable[int], size: int
) -> tuple[np.ndarray, np.ndarray]:
    """The cube of twice the patch size around a lesion's anchor voxel, and its lesion mask.

    Twice the patch, so that a patch which holds the anchor anywhere lies inside the block:
    the anchor is the block's voxel `size` on every axis. The mask marks every lesion in the
    block, not this one alone.
    """
    anchor = [int(a) for a in anchor]
    block, mask = extract(image, anchor, 2 * size), extract(label, anchor, 2 * size) > 0
    if not mask[size, size, size]:
        raise RuntimeError("a lesion block is not centred on a lesion voxel")
    return block, mask


def negative_centres(
    image: np.ndarray,
    boxes,
    count: int,
    size: int,
    margin: int,
    rng: np.random.Generator,
) -> list:
    """Centres whose patches stay `margin` voxels clear of every lesion.

    Half are drawn among the brightest voxels of the head, which in a time-of-flight scan are
    the vessels: the places where an aneurysm could be, and so the hard negatives. The rest are
    drawn anywhere in the head.
    """
    flat = image.ravel()
    sample = flat[rng.integers(0, flat.size, size=min(flat.size, 200_000))]
    in_head = sample[sample >= HEAD_LEVEL]
    bright_level = np.percentile(in_head, 99) if len(in_head) else 0
    centres: list[np.ndarray] = []
    for want_bright in [True] * (count // 2) + [False] * (count - count // 2):
        level = bright_level if want_bright else HEAD_LEVEL
        for _ in range(50):
            candidates = rng.integers(0, flat.size, size=4096)
            candidates = candidates[flat[candidates] >= level]
            found = None
            for index in candidates[:64]:
                centre = np.array(np.unravel_index(index, image.shape))
                if not any(_overlaps(centre, size, box, margin) for box in boxes):
                    found = centre
                    break
            if found is not None:
                centres.append(found)
                break
    return centres


# --- cutting ------------------------------------------------------------------------------


def _parse_triple(text: str, what: str) -> tuple[float, float, float]:
    parts = [float(p) for p in text.split(",")]
    if len(parts) != 3 or min(parts) <= 0:
        raise ValueError(f"{what} needs three positive numbers separated by commas: {text!r}")
    return parts[0], parts[1], parts[2]


def _rng(seed: int, name: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}/{name}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def check_headers(raw: Path, sessions: list[Session]) -> dict[str, dict[str, Any]]:
    """Read every header first, so a scan that is not as expected stops the run at once."""
    headers = {}
    for session in sessions:
        angio = read_header(local_path(raw, session.angio))
        low, high = SPACING_RANGE_MM
        if not all(low <= s <= high for s in angio["spacing"]):
            raise ValueError(
                f"{session.angio}: voxel sizes {angio['spacing']} mm lie outside "
                f"{low} to {high} mm, which no angiogram has"
            )
        for key in session.lesions:
            mask = read_header(local_path(raw, key))
            if mask["shape"] != angio["shape"]:
                raise ValueError(
                    f"{key}: grid {mask['shape']} differs from its angiogram's {angio['shape']}"
                )
            if not np.allclose(mask["affine"], angio["affine"], atol=GRID_TOLERANCE_MM):
                raise ValueError(f"{key}: its voxel-to-world matrix differs from its angiogram's")
        headers[session.name] = angio
    return headers


def check_grids(headers: dict[str, dict[str, Any]], target) -> None:
    """Refuse a scan whose resampled grid would be too large to hold, before any is read."""
    for name, header in headers.items():
        shape = output_shape(header["shape"], header["spacing"], target)
        if math.prod(shape) > MAX_VOXELS:
            raise ValueError(
                f"{name}: resampled to {', '.join(f'{v:.3f}' for v in target)} mm it would be "
                f"{shape} voxels, more than the {MAX_VOXELS} allowed"
            )


def cut(
    raw: Path,
    out: Path,
    sessions: list[Session],
    groups: dict[str, str],
    settings: dict[str, Any],
    val_scans: bool = False,
    scans_only: bool = False,
) -> dict[str, Any]:
    """Read each scan, resample and normalise it, and cut it or keep it whole for test.

    A training scan gives a block per lesion and lesion-free patches; a validation scan
    gives fixed patches of both kinds. With `val_scans` the validation scans are kept whole
    too, beside their patches. With `scans_only` only whole scans are written: nothing is
    cut, and a training scan, which would give nothing else, is not opened at all.
    """
    size, edge = int(settings["patch"]), int(settings["edge"])
    whole_splits = ("val", "test") if val_scans or scans_only else ("test",)
    salt, fractions = settings["salt"], settings["split"]
    headers = check_headers(raw, sessions)
    spacings = np.array([headers[s.name]["spacing"] for s in sessions])
    if settings["spacing"] == "median":
        target = tuple(float(v) for v in np.median(spacings, axis=0))
    else:
        target = _parse_triple(settings["spacing"], "--spacing")
    print(f"voxel size: {', '.join(f'{v:.3f}' for v in target)} mm", flush=True)
    check_grids(headers, target)

    images, masks, subjects, scans, splits, positive = [], [], [], [], [], []
    blocks, block_masks, block_subjects, block_scans = [], [], [], []
    lesions_seen, scan_records = [], []
    whole_files: dict[str, list[dict[str, Any]]] = {split: [] for split in whole_splits}
    for split in whole_splits:
        (out / split).mkdir(parents=True, exist_ok=True)
    for number, session in enumerate(sessions, start=1):
        started = time.perf_counter()
        split = split_of(session.subject, salt, fractions)
        header = headers[session.name]
        if scans_only and split not in whole_splits:
            # Its header has already given its voxel size to the median, which is all a
            # folder of whole scans needs of it. The masks are counted as listed, unopened.
            scan_records.append(
                {
                    "scan": session.name,
                    "subject": session.subject,
                    "group": groups[session.subject],
                    "split": split,
                    "lesions": len(session.lesions),
                    "source_shape": list(header["shape"]),
                    "source_spacing": [round(v, 4) for v in header["spacing"]],
                    "shape": list(output_shape(header["shape"], header["spacing"], target)),
                    "blocks": 0,
                    "positive": 0,
                    "negative": 0,
                    "read": False,
                }
            )
            print(
                f"{number}/{len(sessions)} {session.name} ({split}, "
                f"{groups[session.subject]}): not read, only whole scans are wanted",
                flush=True,
            )
            continue
        scan = read_nifti(local_path(raw, session.angio))
        image = normalise(resample(scan.data, scan.spacing, target))
        del scan
        label = np.zeros(image.shape, dtype=np.uint8)
        boxes = []
        for index, key in enumerate(session.lesions, start=1):
            source = read_nifti(local_path(raw, key)).data > 0
            if not source.any():
                lesions_seen.append({"file": key.rsplit("/", 1)[-1], "empty": True})
                continue
            lesions_seen.append(
                {
                    "file": key.rsplit("/", 1)[-1],
                    "voxels": int(source.sum()),
                    "sphere_iou": round(sphere_iou(source), 4),
                }
            )
            resampled = resample_mask(source, header["spacing"], target)
            label[resampled & (label == 0)] = index
            boxes.append(lesion_box(resampled))
        rng = _rng(int(settings["seed"]), session.name)
        made = {"blocks": 0, "positive": 0, "negative": 0}
        if split in whole_splits:
            name = f"{session.name}.npz"
            np.savez_compressed(
                out / split / name,
                image=image,
                lesions=label,
                spacing=np.array(target),
                subject=np.array(session.subject),
                scan=np.array(session.name),
            )
            whole_files[split].append(
                {
                    "file": name,
                    "subject": session.subject,
                    "scan": session.name,
                    "group": groups[session.subject],
                    "lesions": len(boxes),
                }
            )
        if split != "test" and not scans_only:
            chosen = []
            if split == "train":
                # No patch is cut around a training lesion here: train.py cuts new ones
                # from the block each epoch.
                for box in boxes:
                    block, block_mask = lesion_block(image, label, box["anchor"], size)
                    blocks.append(block)
                    block_masks.append(np.packbits(block_mask.ravel()))
                    block_subjects.append(session.subject)
                    block_scans.append(session.name)
                made["blocks"] = len(boxes)
                wanted = settings["negatives"]
            else:
                centres = anchored_centres(boxes, settings["positives"], size, edge, rng)
                chosen += [(c, True) for c in centres]
                wanted = settings["val_negatives"]
            centres = negative_centres(image, boxes, wanted, size, settings["margin"], rng)
            chosen += [(c, False) for c in centres]
            for centre, is_positive in chosen:
                patch_mask = extract(label, centre, size) > 0
                if is_positive != bool(patch_mask.any()):
                    raise RuntimeError(f"{session.name}: a patch disagrees with its label")
                images.append(extract(image, centre, size))
                masks.append(np.packbits(patch_mask.ravel()))
                subjects.append(session.subject)
                scans.append(session.name)
                splits.append(split)
                positive.append(is_positive)
                made["positive" if is_positive else "negative"] += 1
        scan_records.append(
            {
                "scan": session.name,
                "subject": session.subject,
                "group": groups[session.subject],
                "split": split,
                "lesions": len(boxes),
                "source_shape": list(header["shape"]),
                "source_spacing": [round(v, 4) for v in header["spacing"]],
                "shape": list(image.shape),
                **made,
            }
        )
        print(
            f"{number}/{len(sessions)} {session.name} ({split}, {groups[session.subject]}): "
            f"{len(boxes)} lesions, {made['blocks']} blocks, "
            f"{made['positive']}+{made['negative']} patches, "
            f"{time.perf_counter() - started:.1f} s",
            flush=True,
        )

    by_split = {
        split: sorted({r["subject"] for r in scan_records if r["split"] == split})
        for split in SPLITS
    }
    check_disjoint(by_split)
    if not scans_only:
        if not images:
            raise RuntimeError("no training or validation patches were cut")
        # A line before the one long step that prints nothing: the launcher watches for silence.
        print(f"writing {len(blocks)} blocks and {len(images)} patches", flush=True)
        arrays = {}
        # Each list is let go as soon as it is one array: together, twice over, the full
        # cohort's patches would be the largest thing this script holds.
        for name, pieces, shape in (
            ("images", images, (0, size, size, size)),
            ("masks", masks, (0, size**3 // 8)),
            ("blocks", blocks, (0, 2 * size, 2 * size, 2 * size)),
            ("block_masks", block_masks, (0, size**3)),
        ):
            arrays[name] = np.stack(pieces) if pieces else np.zeros(shape, dtype=np.uint8)
            pieces.clear()
        partial = out / "patches.partial.npz"
        np.savez(
            partial,
            **arrays,
            subject=np.array(subjects),
            scan=np.array(scans),
            split=np.array(splits),
            positive=np.array(positive, dtype=bool),
            block_subject=np.array(block_subjects, dtype=str),
            block_scan=np.array(block_scans, dtype=str),
            patch=np.array(size),
        )
        del arrays
        os.replace(partial, out / "patches.npz")

    counts = {}
    for split in SPLITS:
        records = [r for r in scan_records if r["split"] == split]
        counts[split] = {
            "subjects": len(by_split[split]),
            "patients": sum(1 for s in by_split[split] if groups[s] == "patient"),
            "controls": sum(1 for s in by_split[split] if groups[s] == "control"),
            "scans": len(records),
            "lesions": sum(r["lesions"] for r in records),
            "blocks": sum(r["blocks"] for r in records),
            "positive_patches": sum(r["positive"] for r in records),
            "negative_patches": sum(r["negative"] for r in records),
        }
    measured = [x for x in lesions_seen if not x.get("empty")]
    result = {
        "target_spacing": list(target),
        "counts": counts,
        "subjects": by_split,
        "scans": scan_records,
        "test_files": whole_files["test"],
        "lesion_masks": lesions_seen,
        "sphere_like_masks": sum(1 for x in measured if x["sphere_iou"] >= SPHERE_IOU),
        "measured_masks": len(measured),
        "empty_masks": len(lesions_seen) - len(measured),
        "unknown_spacing_unit": sum(1 for h in headers.values() if h["unit_code"] == 0),
    }
    # Only when asked for: without the new options the record is what it always was.
    if "val" in whole_files:
        result["val_files"] = whole_files["val"]
    if scans_only:
        result["scans_only"] = True
    return result


# --- the command --------------------------------------------------------------------------


def description_warnings(description: dict[str, Any]) -> list[str]:
    """What in dataset_description.json differs from the release the README describes.

    The bucket holds whatever snapshot is current, not a pinned one, so a later release
    would be fetched under the same name; the DOI it gives is the way to tell.
    """
    warnings = []
    licence = description.get("License")
    if licence != "CC0":
        warnings.append(f"the dataset's licence reads {licence!r}, not CC0 as the README says")
    doi = str(description.get("DatasetDOI") or "").strip().lower().removeprefix("doi:")
    if doi != EXPECTED_DOI:
        warnings.append(
            f"the dataset's DOI reads {description.get('DatasetDOI')!r}, not {EXPECTED_DOI} "
            "(version 1.0.0, which the README describes): the counts may differ"
        )
    return warnings


def _local_keys(raw: Path) -> list[str]:
    return [
        PREFIX + path.relative_to(raw).as_posix()
        for path in raw.rglob("*.nii.gz")
        if path.is_file()
    ]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("raw_dir", type=Path, help="where the downloaded files are kept")
    parser.add_argument("out_dir", type=Path, help="where the patches are written")
    parser.add_argument("--download", action="store_true", help="fetch what is missing first")
    parser.add_argument("--limit", type=int, default=0, help="keep this many subjects (0: all)")
    parser.add_argument("--patch", type=int, default=64, help="patch side in voxels")
    parser.add_argument(
        "--positives", type=int, default=4, help="validation patches per validation lesion"
    )
    parser.add_argument(
        "--negatives", type=int, default=24, help="lesion-free patches per training scan"
    )
    parser.add_argument(
        "--val-negatives", type=int, default=8, help="lesion-free patches per validation scan"
    )
    parser.add_argument(
        "--edge",
        type=int,
        default=4,
        help="border of a lesion patch, in voxels, where the lesion's anchor voxel never lies",
    )
    parser.add_argument(
        "--margin", type=int, default=8, help="voxels between negatives and lesions"
    )
    parser.add_argument("--spacing", default="median", help="'median' or x,y,z in mm")
    parser.add_argument("--split", default="0.7,0.15,0.15", help="train,val,test shares")
    parser.add_argument("--salt", default="lausanne-v1", help="mixed into the split's hash")
    parser.add_argument("--seed", type=int, default=0, help="for the choice of patches")
    parser.add_argument("--connections", type=int, default=4, help="parallel downloads")
    parser.add_argument(
        "--val-scans", action="store_true", help="also keep the validation scans whole, in val/"
    )
    parser.add_argument(
        "--scans-only",
        action="store_true",
        help="write the whole validation and test scans and no patches (for score.py)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, opener: Opener | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    opener = opener or default_opener
    raw, out = args.raw_dir, args.out_dir
    fractions = _parse_triple(args.split, "--split")
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f"--split shares must add up to 1: {args.split}")
    if args.patch < 8 or args.patch % 8:
        raise ValueError("--patch must be a multiple of 8")
    # Here and not at the first lesion: a bad value must not cost the download.
    anchor_span(args.patch, args.edge)
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    listing: dict[str, Entry] = {}
    downloaded: dict[str, int] = {}
    if args.download:
        listing = {entry.key: entry for entry in list_objects(opener)}
        texts = [listing[PREFIX + name] for name in TEXT_FILES if PREFIX + name in listing]
        if PREFIX + "participants.tsv" not in listing:
            raise RuntimeError("the listing has no participants.tsv")
        download_all(opener, texts, raw, args.connections)
        keys = list(listing)
    else:
        keys = _local_keys(raw)
    groups = read_participants(raw / "participants.tsv")
    description_path = raw / "dataset_description.json"
    description = (
        json.loads(description_path.read_text(encoding="utf-8"))
        if description_path.is_file()
        else {}
    )
    licence = description.get("License")
    for warning in description_warnings(description):
        print(f"warning: {warning}")

    index = index_keys(keys)
    if not index:
        raise RuntimeError(f"no angiograms found ({'in the listing' if args.download else raw})")
    usable, excluded = build_cohort(index, groups)
    chosen = select_subjects(usable, groups, args.salt, fractions, args.limit)
    sessions = [s for s in usable if s.subject in chosen]
    if args.download:
        wanted = [listing[key] for s in sessions for key in (s.angio, *s.lesions)]
        downloaded = download_all(opener, wanted, raw, args.connections)

    settings = {
        "patch": args.patch,
        "positives": args.positives,
        "negatives": args.negatives,
        "val_negatives": args.val_negatives,
        "edge": args.edge,
        "margin": args.margin,
        "spacing": args.spacing,
        "split": fractions,
        "salt": args.salt,
        "seed": args.seed,
    }
    meta = {
        "format": FORMAT,
        "dataset": DATASET,
        "doi": description.get("DatasetDOI"),
        "licence": licence,
        "normalisation": "per scan: 0.5th to 99.9th percentile scaled to 0..255",
        "settings": {**settings, "limit": args.limit},
        "warnings": description_warnings(description),
        "excluded": excluded,
        "download": downloaded,
        **cut(raw, out, sessions, groups, settings, args.val_scans, args.scans_only),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print_counts(meta)
    return meta


def print_counts(meta: dict[str, Any]) -> None:
    # Blocks are the training lesions; positives and negatives are fixed patches.
    print("split  subjects  patients  controls  scans  lesions  blocks  positives  negatives")
    for split, row in meta["counts"].items():
        print(
            f"{split:<6} {row['subjects']:>8}  {row['patients']:>8}  {row['controls']:>8}  "
            f"{row['scans']:>5}  {row['lesions']:>7}  {row['blocks']:>6}  "
            f"{row['positive_patches']:>9}  {row['negative_patches']:>9}"
        )
    print(
        f"lesion masks that look like spheres (IoU >= {SPHERE_IOU}): "
        f"{meta['sphere_like_masks']} of {meta['measured_masks']}; "
        f"empty masks: {meta['empty_masks']}; scans left out: {len(meta['excluded'])}"
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
