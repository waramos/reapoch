"""The Lausanne TOF-MRA example, on small synthetic scans in temporary folders (CPU only).

Nothing here touches the network: the bucket is a stand-in that serves files made in the test.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
import tracemalloc
import urllib.error
import urllib.parse
import warnings
import zipfile
from collections import deque
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from training_tracker.launcher import cli  # noqa: E402
from training_tracker.store import RunReader, list_runs  # noqa: E402
from training_tracker.store.layout import valid_run_id  # noqa: E402

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "lausanne_mra"
SALT = "lausanne-v1"
FRACTIONS = (0.7, 0.15, 0.15)
SHAPE = (32, 32, 16)
TINY_PREPARE = ["--patch", "16", "--positives", "2", "--negatives", "3", "--val-negatives", "2"]
TINY_PREPARE += ["--margin", "2"]
TINY_TRAIN = {
    "base": 4,
    "levels": 2,
    "batch_size": 4,
    "eval_batch_size": 4,
    "amp": False,
    "threads": 2,
    "min_voxels": 2,
    # Two crops from each of the four lesion blocks and as many lesion-free patches, of a
    # pool of eleven: an epoch of sixteen patches that does not use up its pool.
    "positives": 2,
    "negatives_per_positive": 1,
}


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_DIR / file)
    module = importlib.util.module_from_spec(spec)
    # Registered by name: dataclasses look their module up, and prepare.py imports nifti1.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_beside(name: str, file: str, **beside):
    """Load a script that imports the scripts beside it by the names they have there.

    The names are lent only while it loads, because other examples' tests load a train.py
    and a prepare.py of their own.
    """
    others = {key: sys.modules.get(key) for key in beside}
    sys.modules.update(beside)
    try:
        return _load(name, file)
    finally:
        for key, other in others.items():
            if other is None:
                del sys.modules[key]
            else:
                sys.modules[key] = other


nifti1 = _load("nifti1", "nifti1.py")
prepare = _load("lausanne_prepare", "prepare.py")
job = _load("lausanne_job", "job.py")
train = _load_beside("lausanne_train", "train.py", prepare=prepare)
score = _load_beside("lausanne_score", "score.py", train=train)


# --- a synthetic cohort and a stand-in for the bucket ---------------------------------------


def _sphere(centre, radius, shape=SHAPE) -> np.ndarray:
    grid = np.indices(shape)
    return sum((g - c) ** 2 for g, c in zip(grid, centre, strict=True)) <= radius**2


def _scan(seed: int, lesions: list[np.ndarray]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    volume = 100.0 + rng.normal(0.0, 8.0, SHAPE)
    volume[:2], volume[-2:], volume[:, :2], volume[:, -2:] = 2.0, 2.0, 2.0, 2.0
    volume[20, 12, :] = 300.0
    volume[12, 22, :] = 300.0
    for lesion in lesions:
        volume[lesion] = 300.0
    return volume


def _cohort() -> dict[str, tuple[str, str]]:
    """Subject ids chosen so the hash split puts the groups this test needs on each side."""
    want = {
        ("train", "patient"): 2,
        ("train", "control"): 1,
        ("val", "patient"): 1,
        ("val", "control"): 1,
        ("test", "patient"): 1,
        ("test", "control"): 1,
    }
    chosen: dict[str, tuple[str, str]] = {}
    for number in range(1, 5000):
        subject = f"sub-{number:03d}"
        split = prepare.split_of(subject, SALT, FRACTIONS)
        for group in ("patient", "control"):
            if want.get((split, group), 0) > 0:
                want[(split, group)] -= 1
                chosen[subject] = (split, group)
                break
        if not any(want.values()):
            return chosen
    raise AssertionError("no cohort found")


def make_bucket(folder: Path) -> tuple[dict[str, bytes], dict[str, tuple[str, str]]]:
    """The files of a small cohort as the bucket holds them, keyed by their bucket keys."""
    cohort = _cohort()
    folder.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {}
    rows = ["participant_id\texam_date\tgroup"]
    first_train_patient = next(
        s for s, (sp, g) in cohort.items() if (sp, g) == ("train", "patient")
    )
    # One more patient whose scan has no mask: it must be left out, not used as a negative.
    unmasked = f"sub-{max(int(s[4:]) for s in cohort) + 1:03d}"
    scans = []
    for subject, (_, group) in sorted(cohort.items()):
        two = subject == first_train_patient
        for session in ["ses-20100101", "ses-20110101"] if two else ["ses-20100101"]:
            scans.append((subject, session, group, len(scans), two))
    scans.append((unmasked, "ses-20100101", "unmasked", len(scans), False))
    for subject, session, group, seed, second in scans:
        lesions = []
        if group == "patient":
            lesions.append(_sphere((5, 5, 8), 2.5))
        if group == "patient" and second and session == "ses-20100101":
            # A second aneurysm, and an outline that is not a sphere.
            cube = np.zeros(SHAPE, dtype=bool)
            cube[4:8, 24:28, 6:10] = True
            lesions.append(cube)
        spacing = (1.0, 1.0, 1.0) if seed % 2 == 0 else (0.8, 0.8, 1.2)
        base = f"{prepare.PREFIX}{subject}/{session}/anat/{subject}_{session}"
        volume = _scan(seed, lesions)
        # Stored as integers with a slope, so the reader's scaling is part of the path.
        path = nifti1.write_nifti(
            folder / "scan.nii.gz", np.round(volume / 0.5).astype(np.int16), spacing, slope=0.5
        )
        files[f"{base}_angio.nii.gz"] = path.read_bytes()
        files[f"{base}_angio.json"] = b"{}"
        files[f"{base}_T1w.nii.gz"] = b"not wanted"
        derived = f"{prepare.PREFIX}derivatives/manual_masks/{subject}/{session}/anat/"
        files[f"{derived}{subject}_{session}_desc-brain_mask.nii.gz"] = b"not wanted either"
        for number, lesion in enumerate(lesions, start=1):
            mask = nifti1.write_nifti(folder / "mask.nii.gz", lesion.astype(np.uint8), spacing)
            files[f"{derived}{subject}_{session}_desc-Lesion_{number}_mask.nii.gz"] = (
                mask.read_bytes()
            )
        rows.append(f"{subject}\t{session[4:]}\t{'patient' if group == 'unmasked' else group}")
    files[prepare.PREFIX + "participants.tsv"] = ("\n".join(rows) + "\n").encode()
    files[prepare.PREFIX + "dataset_description.json"] = json.dumps(
        {"License": "CC0", "DatasetDOI": "doi:10.18112/openneuro.ds003949.v1.0.0"}
    ).encode()
    files["ds000001/README"] = b"another dataset"
    cohort[unmasked] = ("?", "patient")
    return files, cohort


class FakeBucket:
    """Answers listing and object requests the way the public bucket does, a page at a time."""

    def __init__(self, files: dict[str, bytes], page: int = 4) -> None:
        self.files = files
        self.page = page
        self.requests: list[str] = []
        self.failures: dict[str, deque] = {}

    def __call__(self, request, timeout):
        url = request.full_url
        self.requests.append(url)
        parts = urllib.parse.urlsplit(url)
        assert parts.scheme == "https" and parts.netloc == "s3.amazonaws.com"
        if parts.query:
            return io.BytesIO(self.listing(urllib.parse.parse_qs(parts.query)))
        key = urllib.parse.unquote(parts.path.removeprefix("/openneuro.org/"))
        queued = self.failures.get(key)
        if queued:
            failure = queued.popleft()
            if isinstance(failure, Exception):
                raise failure
            return io.BytesIO(failure)
        if key not in self.files:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return io.BytesIO(self.files[key])

    def listing(self, query: dict[str, list[str]]) -> bytes:
        prefix = query["prefix"][0]
        keys = sorted(k for k in self.files if k.startswith(prefix))
        start = int(query.get("continuation-token", ["0"])[0])
        chosen = keys[start : start + self.page]
        more = start + self.page < len(keys)
        contents = "".join(
            f"<Contents><Key>{k}</Key><Size>{len(self.files[k])}</Size>"
            f"<ETag>&quot;{hashlib.md5(self.files[k]).hexdigest()}&quot;</ETag></Contents>"
            for k in chosen
        )
        token = (
            f"<NextContinuationToken>{start + self.page}</NextContinuationToken>" if more else ""
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"<IsTruncated>{'true' if more else 'false'}</IsTruncated>{contents}{token}"
            "</ListBucketResult>"
        ).encode()

    def objects(self) -> list[str]:
        return [
            urllib.parse.unquote(urllib.parse.urlsplit(u).path.removeprefix("/openneuro.org/"))
            for u in self.requests
            if not urllib.parse.urlsplit(u).query
        ]


@pytest.fixture(scope="module")
def bucket_files(tmp_path_factory):
    return make_bucket(tmp_path_factory.mktemp("bucket"))


@pytest.fixture(scope="module")
def raw_files(bucket_files, tmp_path_factory):
    """The cohort's files on disk, as a download leaves them."""
    files, _ = bucket_files
    raw = tmp_path_factory.mktemp("raw")
    for key, content in files.items():
        if key.startswith(prepare.PREFIX):
            path = raw.joinpath(*key[len(prepare.PREFIX) :].split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    return raw


@pytest.fixture(scope="module")
def prepared(raw_files, tmp_path_factory):
    """Every usable subject cut from files already on disk, as a second run of prepare.py does."""
    out = tmp_path_factory.mktemp("prepared")
    meta = prepare.main([str(raw_files), str(out), *TINY_PREPARE])
    return out, meta


@pytest.fixture(scope="module")
def prepared_val(raw_files, tmp_path_factory):
    """The same preparation with the validation scans kept whole beside their patches."""
    out = tmp_path_factory.mktemp("prepared-val")
    meta = prepare.main([str(raw_files), str(out), *TINY_PREPARE, "--val-scans"])
    return out, meta


@pytest.fixture(scope="module")
def prepared_scans(raw_files, tmp_path_factory):
    """Whole validation and test scans and no patches, as scoring on Colab prepares them."""
    out = tmp_path_factory.mktemp("prepared-scans")
    meta = prepare.main([str(raw_files), str(out), *TINY_PREPARE, "--scans-only"])
    return out, meta


@pytest.fixture(autouse=True)
def preflight_capacities(monkeypatch):
    monkeypatch.setattr(
        "training_tracker.torch.preflight.scan_hardware",
        lambda **kw: {
            "gpu_total_bytes": 0,
            "gpu_used_bytes": 0,
            "system_available_bytes": 16 * 1024**3,
            "disk_free_bytes": 20 * 1024**3,
        },
    )


def no_sleep(seconds: float) -> None:
    return None


# --- NIfTI --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype", [np.uint8, np.int8, np.int16, np.uint16, np.int32, np.float32, np.float64]
)
@pytest.mark.parametrize("name", ["image.nii", "image.nii.gz"])
def test_nifti_round_trip_keeps_values_types_and_voxel_sizes(tmp_path, dtype, name):
    rng = np.random.default_rng(1)
    data = (rng.random((5, 4, 3)) * 100).astype(dtype)
    path = nifti1.write_nifti(tmp_path / name, data, (0.4, 0.5, 1.2))
    header = nifti1.read_header(path)
    image = nifti1.read_nifti(path)
    assert header["datatype"] == nifti1.CODES[np.dtype(dtype)]
    assert image.data.shape == (5, 4, 3)
    np.testing.assert_allclose(image.data, data.astype(np.float64), rtol=1e-6)
    assert image.spacing == pytest.approx((0.4, 0.5, 1.2))
    np.testing.assert_allclose(image.affine, np.diag([0.4, 0.5, 1.2, 1.0]), atol=1e-6)


def test_nifti_applies_scaling_reads_big_endian_and_converts_units(tmp_path):
    data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    scaled = nifti1.write_nifti(tmp_path / "a.nii.gz", data, slope=2.0, inter=-5.0)
    np.testing.assert_allclose(nifti1.read_nifti(scaled).data, data * 2.0 - 5.0)
    # The first axis is the fastest in the file: a reader that got the order wrong differs here.
    assert nifti1.read_nifti(scaled).data[1, 2, 3] == pytest.approx(23 * 2.0 - 5.0)
    # A slope of zero means no scaling at all, by the standard.
    unscaled = nifti1.write_nifti(tmp_path / "b.nii", data, slope=0.0, inter=7.0)
    np.testing.assert_allclose(nifti1.read_nifti(unscaled).data, data)
    big = nifti1.write_nifti(tmp_path / "c.nii", data, (2.0, 2.0, 2.0), big_endian=True)
    np.testing.assert_allclose(nifti1.read_nifti(big).data, data)
    metres = nifti1.write_nifti(tmp_path / "d.nii", data, (0.001, 0.002, 0.003), unit_code=1)
    assert nifti1.read_nifti(metres).spacing == pytest.approx((1.0, 2.0, 3.0))
    microns = nifti1.write_nifti(tmp_path / "e.nii", data, (500.0, 500.0, 1000.0), unit_code=3)
    assert nifti1.read_nifti(microns).spacing == pytest.approx((0.5, 0.5, 1.0))


@pytest.mark.parametrize(("slope", "inter"), [(1.0, 0.0), (2.5, -5.0)])
def test_nifti_voxels_come_back_in_c_order(tmp_path, slope, inter):
    # prepare.py resamples, normalises and cuts patches many times slower from the Fortran
    # order the file's bytes are in.
    data = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
    path = nifti1.write_nifti(tmp_path / "x.nii", data, slope=slope, inter=inter)
    image = nifti1.read_nifti(path).data
    assert image.flags.c_contiguous and image.flags.writeable
    expected = data.astype(np.float32) * np.float32(slope) + np.float32(inter)
    np.testing.assert_array_equal(image, expected)


def _patched(path: Path, offset: int, fmt: str, *values) -> Path:
    raw = bytearray(path.read_bytes())
    struct.pack_into(fmt, raw, offset, *values)
    path.write_bytes(bytes(raw))
    return path


def test_nifti_reads_the_qform_when_there_is_no_sform(tmp_path):
    path = nifti1.write_nifti(tmp_path / "q.nii", np.zeros((2, 2, 2), np.uint8), (2.0, 3.0, 4.0))
    half = float(np.sqrt(0.5))
    _patched(path, 252, "<2h", 1, 0)
    _patched(path, 256, "<6f", 0.0, 0.0, half, 10.0, 20.0, 30.0)
    affine = nifti1.read_header(path)["affine"]
    # A quarter turn about the third axis: the first voxel axis points along world y.
    expected = np.array([[0, -3, 0, 10], [2, 0, 0, 20], [0, 0, 4, 30], [0, 0, 0, 1.0]])
    np.testing.assert_allclose(affine, expected, atol=1e-5)


@pytest.mark.parametrize(
    ("offset", "fmt", "values", "message"),
    [
        (344, "<4s", (b"ni1\x00",), "two-file"),
        (344, "<4s", (b"abcd",), "magic"),
        (0, "<i", (540,), "NIfTI-2"),
        (0, "<i", (100,), "not a NIfTI-1"),
        (40, "<5h", (4, 3, 3, 3, 2), "only a 3D image"),
        (70, "<2h", (32, 64), "not a real-valued"),
        (70, "<2h", (16, 8), "bitpix"),
        (123, "<B", (5,), "spatial unit"),
    ],
)
def test_nifti_refuses_what_it_does_not_handle(tmp_path, offset, fmt, values, message):
    path = nifti1.write_nifti(tmp_path / "x.nii", np.zeros((3, 3, 3), np.uint8))
    _patched(path, offset, fmt, *values)
    with pytest.raises(ValueError, match=message):
        nifti1.read_nifti(path)


def test_nifti_refuses_a_file_that_ends_early(tmp_path):
    path = nifti1.write_nifti(tmp_path / "x.nii", np.zeros((4, 4, 4), np.int16))
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="the image needs"):
        nifti1.read_nifti(path)


def test_nifti_decompresses_only_what_the_header_says_the_image_takes(tmp_path, monkeypatch):
    plain = nifti1.write_nifti(tmp_path / "x.nii", np.arange(64, dtype=np.uint8).reshape(4, 4, 4))
    padded = tmp_path / "padded.nii.gz"
    with gzip.open(padded, "wb") as handle:
        handle.write(plain.read_bytes() + b"\x00" * (4 << 20))
    taken = []
    real_open = nifti1._open

    class Counting:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def read(self, size=-1):
            data = self.handle.read(size)
            taken.append(len(data))
            return data

    monkeypatch.setattr(nifti1, "_open", lambda path: Counting(real_open(path)))
    image = nifti1.read_nifti(padded)
    np.testing.assert_array_equal(image.data, np.arange(64).reshape(4, 4, 4))
    assert sum(taken) == nifti1.DATA_OFFSET + 64
    _patched(plain, 108, "<f", float(1 << 30))
    with pytest.raises(ValueError, match="too much before the image"):
        nifti1.read_nifti(plain)
    monkeypatch.setattr(nifti1, "MAX_VOXELS", 63)
    with pytest.raises(ValueError, match="more than the 63"):
        nifti1.read_nifti(padded)


# --- the download -------------------------------------------------------------------------


def test_the_listing_follows_its_continuation_tokens():
    files = {f"{prepare.PREFIX}f{i}": bytes(i) for i in range(7)}
    files["ds000001/other"] = b"x"
    bucket = FakeBucket(files, page=3)
    entries = prepare.list_objects(bucket)
    assert [e.key for e in entries] == sorted(k for k in files if k.startswith(prepare.PREFIX))
    assert [e.size for e in entries] == [len(files[e.key]) for e in entries]
    assert all(len(e.etag) == 32 for e in entries)
    assert len(bucket.requests) == 3
    assert "continuation-token=3" in bucket.requests[1]


def test_a_listing_that_continues_without_a_token_is_an_error():
    def opener(request, timeout):
        return io.BytesIO(b"<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>")

    with pytest.raises(RuntimeError, match="continuation token"):
        prepare.list_objects(opener)


def _entries(files: dict[str, bytes]) -> list:
    return [prepare.Entry(k, len(v), hashlib.md5(v).hexdigest()) for k, v in sorted(files.items())]


def test_download_skips_complete_files_and_fetches_the_rest(tmp_path):
    files = {f"{prepare.PREFIX}sub-1/a.nii.gz": b"a" * 50, f"{prepare.PREFIX}b.tsv": b"b" * 10}
    files[f"{prepare.PREFIX}sub-2/c.nii.gz"] = b"c" * 30
    (tmp_path / "sub-1").mkdir()
    (tmp_path / "sub-1" / "a.nii.gz").write_bytes(b"a" * 50)
    (tmp_path / "b.tsv").write_bytes(b"short")
    bucket = FakeBucket(files)
    counts = prepare.download_all(bucket, _entries(files), tmp_path, connections=2)
    assert sorted(bucket.objects()) == [f"{prepare.PREFIX}b.tsv", f"{prepare.PREFIX}sub-2/c.nii.gz"]
    assert counts == {"files": 3, "fetched": 2, "skipped": 1, "bytes_fetched": 40}
    assert (tmp_path / "b.tsv").read_bytes() == b"b" * 10
    assert (tmp_path / "sub-2" / "c.nii.gz").read_bytes() == b"c" * 30
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize(
    "key",
    [
        "ds000001/sub-1/a.nii.gz",
        "ds003949/../outside.txt",
        "ds003949/sub-1/../../outside.txt",
        "ds003949/sub-1//a.nii.gz",
        "ds003949/sub-1\\a.nii.gz",
        "ds003949/C:/a.nii.gz",
        "ds003949/",
    ],
)
def test_download_refuses_keys_outside_the_prefix_before_fetching_anything(tmp_path, key):
    files = {f"{prepare.PREFIX}fine.tsv": b"ok", key: b"bad"}
    bucket = FakeBucket(files)
    with pytest.raises(ValueError, match="refusing"):
        prepare.download_all(bucket, _entries(files), tmp_path)
    assert bucket.requests == []
    assert not (tmp_path / "fine.tsv").exists()


def test_download_tries_again_after_a_short_or_failed_response(tmp_path):
    key = f"{prepare.PREFIX}a.bin"
    bucket = FakeBucket({key: b"x" * 100})
    bucket.failures[key] = deque([b"x" * 60, urllib.error.URLError("reset")])
    prepare.download_all(bucket, _entries(bucket.files), tmp_path, sleep=no_sleep)
    assert (tmp_path / "a.bin").read_bytes() == b"x" * 100
    assert len(bucket.objects()) == 3


def test_download_gives_up_on_a_wrong_checksum_and_at_once_on_a_missing_file(tmp_path):
    key = f"{prepare.PREFIX}a.bin"
    bucket = FakeBucket({key: b"x" * 100})
    bucket.failures[key] = deque([b"y" * 100] * 10)
    with pytest.raises(RuntimeError, match="failed after 5 attempts"):
        prepare.download_all(bucket, _entries(bucket.files), tmp_path, sleep=no_sleep)
    assert not (tmp_path / "a.bin").exists() and not (tmp_path / "a.bin.part").exists()
    missing = FakeBucket({})
    with pytest.raises(RuntimeError, match="HTTP 404"):
        prepare.download_all(missing, [prepare.Entry(key, 5)], tmp_path / "m", sleep=no_sleep)
    assert len(missing.requests) == 1


def test_download_stops_before_starting_when_the_disk_is_too_small(tmp_path, monkeypatch):
    key = f"{prepare.PREFIX}a.bin"
    bucket = FakeBucket({key: b"x" * 1000})
    monkeypatch.setattr(
        prepare.shutil, "disk_usage", lambda path: SimpleNamespace(total=0, used=0, free=10)
    )
    with pytest.raises(RuntimeError, match="GB free"):
        prepare.download_all(bucket, _entries(bucket.files), tmp_path)
    assert bucket.requests == []


class _Endless:
    """A response body that never ends, counting what is read from it."""

    def __init__(self, headers=None) -> None:
        self.read_bytes = 0
        if headers is not None:
            self.headers = headers

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        size = 1 << 20 if size < 0 else size
        self.read_bytes += size
        # A reader that never stops would hang the test instead of failing it.
        if self.read_bytes > 4 << 20:
            raise AssertionError("read megabytes past a ten-byte listing")
        return b"z" * size


def test_download_never_reads_past_the_listed_size(tmp_path):
    bodies: list[_Endless] = []

    def opener(request, timeout):
        bodies.append(_Endless())
        return bodies[-1]

    entry = prepare.Entry(f"{prepare.PREFIX}a.bin", 10)
    with pytest.raises(RuntimeError, match="runs past the 10 bytes listed"):
        prepare.download_one(opener, entry, tmp_path, sleep=no_sleep)
    assert len(bodies) == 5 and all(body.read_bytes == 11 for body in bodies)
    assert not list(tmp_path.rglob("*.part"))
    announced = _Endless(headers={"Content-Length": "999"})
    with pytest.raises(RuntimeError, match="announces 999 bytes"):
        prepare.download_one(lambda r, t: announced, entry, tmp_path, sleep=no_sleep)
    assert announced.read_bytes == 0


def test_download_refuses_a_redirect_to_another_host():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    hits = []

    class Elsewhere(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"z" * 100)

        def log_message(self, *args):
            return None

    other = HTTPServer(("127.0.0.1", 0), Elsewhere)

    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{other.server_port}/other")
            self.end_headers()

        def log_message(self, *args):
            return None

    first = HTTPServer(("127.0.0.1", 0), Redirect)
    threads = [Thread(target=s.serve_forever, daemon=True) for s in (first, other)]
    for thread in threads:
        thread.start()
    try:
        url = f"http://127.0.0.1:{first.server_port}/{prepare.PREFIX}a"
        with pytest.raises(RuntimeError, match="HTTP 302 .refusing a redirect"):
            prepare.with_retries(
                lambda: prepare._read_url(prepare.default_opener, url, 5), "a", sleep=no_sleep
            )
        assert hits == []
    finally:
        for server in (first, other):
            server.shutdown()
            server.server_close()
    # Within the bucket's own host and scheme a redirect is still followed.
    request = prepare._request(f"{prepare.BUCKET_URL}/{prepare.PREFIX}a")
    moved = prepare.BucketOnly().redirect_request(
        request, None, 301, "Moved", {}, f"{prepare.BUCKET_URL}/{prepare.PREFIX}b"
    )
    assert moved.full_url == f"{prepare.BUCKET_URL}/{prepare.PREFIX}b"


def test_a_later_release_or_another_licence_is_reported():
    current = {"License": "CC0", "DatasetDOI": "doi:10.18112/openneuro.ds003949.v1.0.0"}
    assert prepare.description_warnings(current) == []
    later = {**current, "DatasetDOI": "doi:10.18112/openneuro.ds003949.v1.1.0"}
    (warning,) = prepare.description_warnings(later)
    assert "v1.1.0" in warning and "version 1.0.0" in warning
    assert len(prepare.description_warnings({})) == 2


# --- the cohort and the split -------------------------------------------------------------


def _tsv(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "participants.tsv"
    path.write_text("participant_id\texam_date\tgroup\n" + "\n".join(rows) + "\n", "utf-8")
    return path


def test_participants_give_one_group_per_subject(tmp_path):
    groups = prepare.read_participants(
        _tsv(tmp_path, ["sub-1\t2010\tpatient", "sub-1\t2011\tpatient", "sub-2\t2010\tControl"])
    )
    assert groups == {"sub-1": "patient", "sub-2": "control"}
    with pytest.raises(ValueError, match="both patient and control"):
        prepare.read_participants(_tsv(tmp_path, ["sub-1\t2010\tpatient", "sub-1\t2011\tcontrol"]))
    with pytest.raises(ValueError, match="not patient/control"):
        prepare.read_participants(_tsv(tmp_path, ["sub-1\t2010\tunknown"]))
    (tmp_path / "participants.tsv").write_text("participant_id\tage\nsub-1\t40\n", "utf-8")
    with pytest.raises(ValueError, match="no column"):
        prepare.read_participants(tmp_path / "participants.tsv")


def _key(subject: str, session: str, kind: str) -> str:
    if kind == "angio":
        return f"{prepare.PREFIX}{subject}/{session}/anat/{subject}_{session}_angio.nii.gz"
    return (
        f"{prepare.PREFIX}derivatives/manual_masks/{subject}/{session}/anat/"
        f"{subject}_{session}_desc-Lesion_{kind}_mask.nii.gz"
    )


def test_the_cohort_leaves_out_unmasked_patient_scans_and_refuses_surprises():
    keys = [
        _key("sub-1", "ses-1", "angio"),
        _key("sub-1", "ses-1", "1"),
        _key("sub-1", "ses-1", "3"),
        _key("sub-1", "ses-2", "angio"),
        _key("sub-2", "ses-1", "angio"),
        f"{prepare.PREFIX}sub-3/anat/sub-3_angio.nii.gz",
        f"{prepare.PREFIX}sub-2/ses-1/anat/sub-2_ses-1_T1w.nii.gz",
    ]
    index = prepare.index_keys(keys)
    assert sorted(index) == [
        ("sub-1", "ses-1"),
        ("sub-1", "ses-2"),
        ("sub-2", "ses-1"),
        ("sub-3", ""),
    ]
    assert len(index[("sub-1", "ses-1")].lesions) == 2
    groups = {"sub-1": "patient", "sub-2": "control", "sub-3": "control"}
    usable, excluded = prepare.build_cohort(index, groups)
    assert [s.name for s in usable] == ["sub-1_ses-1", "sub-2_ses-1", "sub-3"]
    assert excluded == [{"scan": "sub-1_ses-2", "reason": "patient scan without a lesion mask"}]
    with pytest.raises(ValueError, match="control with lesion masks"):
        prepare.build_cohort(index, {**groups, "sub-1": "control"})
    with pytest.raises(ValueError, match="no row in participants"):
        prepare.build_cohort(index, {"sub-1": "patient", "sub-2": "control"})
    with pytest.raises(ValueError, match="without an angiogram"):
        prepare.index_keys([_key("sub-9", "ses-1", "1")])


def test_the_split_is_by_subject_and_a_limit_keeps_every_side():
    sessions = [
        prepare.Session(f"sub-{i:03d}", f"ses-{j}", "k", ["m"] if i % 2 else [])
        for i in range(60)
        for j in range(2)
    ]
    groups = {s.subject: ("patient" if s.lesions else "control") for s in sessions}
    splits = {s.subject: prepare.split_of(s.subject, SALT, FRACTIONS) for s in sessions}
    assert set(splits.values()) == {"train", "val", "test"}
    assert prepare.select_subjects(sessions, groups, SALT, FRACTIONS) == set(groups)
    chosen = prepare.select_subjects(sessions, groups, SALT, FRACTIONS, limit=6)
    assert len(chosen) == 6
    assert {(splits[s], groups[s]) for s in chosen} == {
        (split, group) for split in prepare.SPLITS for group in prepare.GROUPS
    }
    with pytest.raises(ValueError, match="no subject falls in the val split"):
        prepare.select_subjects(sessions, groups, SALT, (1.0, 0.0, 0.0), limit=4)
    prepare.check_disjoint({"train": ["a", "b"], "val": ["c"], "test": ["d"]})
    with pytest.raises(RuntimeError, match="both the train and test"):
        prepare.check_disjoint({"train": ["a", "b"], "val": ["c"], "test": ["b"]})


# --- images and patches -------------------------------------------------------------------


def test_resampling_is_linear_and_keeps_a_lesion_smaller_than_a_new_voxel():
    ramp = np.broadcast_to(np.arange(10.0)[:, None, None], (10, 2, 2))
    finer = prepare.resample(ramp, (1.0, 1.0, 1.0), (0.5, 1.0, 1.0))
    assert finer.shape == (20, 2, 2)
    np.testing.assert_allclose(finer[:, 0, 0], prepare.sample_positions(10, 20), atol=1e-6)
    coarser = prepare.resample(ramp, (1.0, 1.0, 1.0), (2.0, 2.0, 2.0))
    assert coarser.shape == (5, 1, 1)
    np.testing.assert_allclose(coarser[:, 0, 0], [0.5, 2.5, 4.5, 6.5, 8.5], atol=1e-6)
    dot = np.zeros((9, 9, 9), dtype=bool)
    dot[6, 2, 4] = True
    small = prepare.resample_mask(dot, (1.0, 1.0, 1.0), (3.0, 3.0, 3.0))
    assert small.shape == (3, 3, 3) and np.argwhere(small).tolist() == [[2, 0, 1]]
    ball = _sphere((10, 10, 6), 3, shape=(20, 20, 12))
    same = prepare.resample_mask(ball, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    np.testing.assert_array_equal(same, ball)
    whole = prepare.resample(ball.astype(np.float32), (1.0, 1.0, 1.5), (0.7, 0.7, 1.0)) > 0.5
    cropped = prepare.resample_mask(ball, (1.0, 1.0, 1.5), (0.7, 0.7, 1.0))
    np.testing.assert_array_equal(cropped, whole)


def test_a_sphere_label_is_told_from_a_traced_outline():
    assert prepare.sphere_iou(_sphere((8, 8, 8), 4, shape=(17, 17, 17))) > 0.9
    cube = np.zeros((10, 10, 10), dtype=bool)
    cube[2:8, 2:8, 2:8] = True
    assert prepare.sphere_iou(cube) < 0.8


def test_extract_pads_with_zeros_at_the_edge():
    volume = np.arange(1, 65, dtype=np.uint8).reshape(4, 4, 4)
    patch = prepare.extract(volume, (0, 0, 0), 4)
    assert patch.shape == (4, 4, 4)
    assert patch[:2].sum() == 0 and patch[:, :2].sum() == 0
    np.testing.assert_array_equal(patch[2:, 2:, 2:], volume[:2, :2, :2])


def test_patches_are_cut_by_subject_and_say_what_they_hold(prepared, bucket_files):
    out, meta = prepared
    _, cohort = bucket_files
    with np.load(out / "patches.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    size = int(data["patch"])
    masks = train.unpack(data["masks"], size)
    assert meta["format"] == prepare.FORMAT == train.FORMAT == 2
    assert size == 16 and data["images"].shape[1:] == (16, 16, 16)
    assert data["images"].dtype == np.uint8 and data["masks"].dtype == np.uint8
    assert masks[data["positive"]].reshape(int(data["positive"].sum()), -1).any(axis=1).all()
    assert not masks[~data["positive"]].any()
    sides = {split: set(data["subject"][data["split"] == split]) for split in ("train", "val")}
    sides["test"] = {entry["subject"] for entry in meta["test_files"]}
    assert not (sides["train"] & sides["val"] or sides["train"] & sides["test"])
    assert not sides["val"] & sides["test"]
    for subject, (split, _) in cohort.items():
        if split != "?":
            assert subject in sides[split]
    # Both scans of the subject with two sessions are on the training side.
    two = [r for r in meta["scans"] if r["scan"].endswith("ses-20110101")]
    assert len(two) == 1 and two[0]["split"] == "train"
    assert meta["excluded"] == [
        {"scan": f"{max(cohort)}_ses-20100101", "reason": "patient scan without a lesion mask"}
    ]
    counts = meta["counts"]
    for split in ("train", "val"):
        chosen = data["split"] == split
        assert counts[split]["positive_patches"] == int((data["positive"] & chosen).sum())
        assert counts[split]["negative_patches"] == int((~data["positive"] & chosen).sum())
    # No fixed patch holds a training lesion: train.py cuts them from the blocks. Three
    # lesion-free patches from each of the four training scans, but for the scan with two
    # lesions, which has room for two only; two from each validation scan, and two
    # validation patches for the one validation lesion.
    assert (counts["train"]["positive_patches"], counts["train"]["negative_patches"]) == (0, 11)
    per_scan = sorted(r["negative"] for r in meta["scans"] if r["split"] == "train")
    assert per_scan == [2, 3, 3, 3]
    assert (counts["val"]["positive_patches"], counts["val"]["negative_patches"]) == (2, 4)
    assert counts["test"]["patients"] == 1 and counts["test"]["controls"] == 1
    assert counts["train"]["lesions"] == counts["train"]["blocks"] == 4
    assert counts["val"]["blocks"] == counts["test"]["blocks"] == 0
    recorded = {name: meta["settings"][name] for name in ("negatives", "val_negatives", "edge")}
    assert recorded == {"negatives": 3, "val_negatives": 2, "edge": 4}
    assert meta["measured_masks"] == 6 and meta["sphere_like_masks"] == 5
    assert meta["licence"] == "CC0" and meta["unknown_spacing_unit"] == 0
    for entry in meta["test_files"]:
        with np.load(out / "test" / entry["file"], allow_pickle=False) as archive:
            assert archive["image"].dtype == np.uint8
            assert int(archive["lesions"].max() > 0) == entry["lesions"]
    sources = [r["source_spacing"] for r in meta["scans"]]
    assert {tuple(s) for s in sources} == {(1.0, 1.0, 1.0), (0.8, 0.8, 1.2)}
    assert meta["target_spacing"] == pytest.approx(np.median(sources, axis=0))


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _places(centres, anchor, size: int) -> set[tuple[int, ...]]:
    """Where in its patch the anchor voxel lies, for patches cut around the given centres."""
    return {
        tuple(int(a - (c - size // 2)) for a, c in zip(anchor, centre, strict=True))
        for centre in centres
    }


def test_the_anchor_may_lie_anywhere_in_a_patch_but_its_border():
    # The first run's patches kept every lesion within a quarter of a patch of the middle,
    # and the model answered only there. Places 1 to 6 of 8 on each axis, all 216 of them.
    size, edge, anchor = 8, 1, (20, 30, 40)
    assert prepare.anchor_span(size, edge) == (1, 7)
    allowed = set(product(range(1, 7), repeat=3))
    centres = prepare.anchored_centres(
        [{"anchor": list(anchor)}], 6000, size, edge, np.random.default_rng(0)
    )
    assert _places(centres, anchor, size) == allowed
    # The patch `extract` cuts there does hold the anchor voxel, at that place.
    volume = np.zeros((48, 48, 48), np.uint8)
    volume[anchor] = 7
    for centre in centres[:50]:
        (place,) = np.argwhere(prepare.extract(volume, centre, size) == 7).tolist()
        assert {tuple(place)} == _places([centre], anchor, size)
    # train.py cuts its crops by the same rule, from the same function.
    assert train.anchor_span is prepare.anchor_span
    blocks = np.zeros((1, 2 * size, 2 * size, 2 * size), np.uint8)
    packed = np.packbits(blocks.reshape(1, -1), axis=1)
    generator = torch.Generator().manual_seed(0)
    _, _, starts = train.draw_crops(blocks, packed, 6000, size, edge, generator)
    assert {tuple(place) for place in (size - starts).tolist()} == allowed
    # No border at all is allowed; one that leaves the anchor no place is not.
    assert prepare.anchor_span(size, 0) == (0, size)
    for bad in (-1, 4, 9):
        with pytest.raises(ValueError, match="less than half the patch"):
            prepare.anchor_span(size, bad)


def test_a_bad_edge_is_refused_before_anything_is_fetched(tmp_path):
    def opener(request, timeout):
        raise AssertionError("the bucket was asked")

    arguments = [str(tmp_path / "raw"), str(tmp_path / "out"), "--download", "--patch", "16"]
    with pytest.raises(ValueError, match="an edge of 8 voxels"):
        prepare.main([*arguments, "--edge", "8"], opener=opener)


def test_a_lesion_block_is_centred_on_the_anchor_and_padded_with_zeros():
    rng = np.random.default_rng(2)
    # No voxel is 0, so that what the padding added can be told from the scan.
    image = rng.integers(1, 256, (20, 18, 12)).astype(np.uint8)
    label = np.zeros(image.shape, np.uint8)
    label[1:4, 8:11, 5:8] = 1
    label[6:8, 9, 6] = 2
    anchor = prepare.lesion_box(label == 1)["anchor"]
    assert anchor == [2, 9, 6]
    block, mask = prepare.lesion_block(image, label, anchor, 8)
    assert block.shape == mask.shape == (16, 16, 16) and block.dtype == np.uint8
    assert block[8, 8, 8] == image[2, 9, 6] and mask[8, 8, 8]
    # The block starts at voxel (-6, 1, -2) of the scan and runs past its end on the last axis.
    np.testing.assert_array_equal(block[6:, :, 2:14], image[:10, 1:17, :])
    np.testing.assert_array_equal(mask[6:, :, 2:14], label[:10, 1:17, :] > 0)
    outside = np.ones(block.shape, bool)
    outside[6:, :, 2:14] = False
    assert not block[outside].any() and not mask[outside].any()
    # The other lesion that reaches into the block is marked as well.
    assert mask[12:14, 8, 8].all() and mask.sum() == 27 + 2
    with pytest.raises(RuntimeError, match="not centred on a lesion voxel"):
        prepare.lesion_block(image, label, (15, 2, 2), 8)


def test_each_training_lesion_is_stored_as_one_block(prepared):
    out, meta = prepared
    data = _arrays(out / "patches.npz")
    size = int(data["patch"])
    blocks = data["blocks"]
    assert blocks.shape == (4, 2 * size, 2 * size, 2 * size) and blocks.dtype == np.uint8
    masks = np.unpackbits(data["block_masks"], axis=1).reshape(blocks.shape).astype(bool)
    # Each is centred on a lesion voxel, and the middle of a lesion is bright in these scans.
    assert masks[:, size, size, size].all() and (blocks[:, size, size, size] > 200).all()
    assert set(data["block_subject"]) <= set(meta["subjects"]["train"])
    per_scan = {r["scan"]: r for r in meta["scans"]}
    for scan in set(data["block_scan"]):
        record = per_scan[scan]
        assert record["split"] == "train"
        assert record["blocks"] == record["lesions"] == int((data["block_scan"] == scan).sum())
    assert all(r["blocks"] == 0 for r in meta["scans"] if r["split"] != "train")
    # The scan with two lesions: each block marks the other lesion where it reaches in, so
    # the two blocks are the same scan seen from two centres.
    (double,) = [scan for scan, r in per_scan.items() if r["lesions"] == 2]
    first, second = np.flatnonzero(data["block_scan"] == double)
    assert masks[first].sum() > 0 and not np.array_equal(blocks[first], blocks[second])


def test_validation_patches_hold_their_anchor_off_the_border_and_are_cut_the_same_twice(
    prepared, prepared_val
):
    # Two preparations, one of which kept the validation scans whole to compare with.
    out, meta = prepared
    val_out, val_meta = prepared_val
    plain, kept = _arrays(out / "patches.npz"), _arrays(val_out / "patches.npz")
    assert plain.keys() == kept.keys()
    for name in plain:
        np.testing.assert_array_equal(kept[name], plain[name])
    size, edge = int(kept["patch"]), val_meta["settings"]["edge"]
    lesion_patches = np.flatnonzero((kept["split"] == "val") & kept["positive"])
    assert len(lesion_patches) == 2
    masks = train.unpack(kept["masks"], size).astype(bool)
    low, high = prepare.anchor_span(size, edge)
    for number in lesion_patches:
        (entry,) = [e for e in val_meta["val_files"] if e["scan"] == kept["scan"][number]]
        scan = _arrays(val_out / "val" / entry["file"])
        anchor = prepare.lesion_box(scan["lesions"] > 0)["anchor"]
        # The patch is the scan cut with the anchor at one of the allowed places, and at
        # no other: a patch cut any other way matches none of them.
        matches = [
            place
            for place in product(range(low, high), repeat=3)
            if np.array_equal(
                prepare.extract(scan["image"], np.array(anchor) - place + size // 2, size),
                kept["images"][number],
            )
        ]
        assert len(matches) == 1 and masks[number][matches[0]]
        np.testing.assert_array_equal(
            prepare.extract(scan["lesions"], np.array(anchor) - matches[0] + size // 2, size) > 0,
            masks[number],
        )


def test_validation_scans_are_kept_whole_only_when_asked_for(prepared, prepared_val):
    out, meta = prepared
    val_out, val_meta = prepared_val
    assert "val_files" not in meta and "scans_only" not in meta
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "patches.npz", "test"]
    # The option adds the scans and their list, and changes nothing that was there.
    assert {key: value for key, value in val_meta.items() if key != "val_files"} == meta
    plain, kept = _arrays(out / "patches.npz"), _arrays(val_out / "patches.npz")
    assert plain.keys() == kept.keys()
    for name in plain:
        np.testing.assert_array_equal(kept[name], plain[name])
    assert (kept["split"] == "val").any()
    entries = val_meta["val_files"]
    assert sorted(e["subject"] for e in entries) == val_meta["subjects"]["val"]
    assert set(entries[0]) == set(meta["test_files"][0])
    assert sum(e["lesions"] for e in entries) == val_meta["counts"]["val"]["lesions"] == 1
    assert sorted(p.name for p in (val_out / "val").iterdir()) == sorted(e["file"] for e in entries)
    for entry in entries:
        scan = _arrays(val_out / "val" / entry["file"])
        assert scan["image"].dtype == np.uint8
        assert int(scan["lesions"].max() > 0) == entry["lesions"]
        record = next(r for r in val_meta["scans"] if r["scan"] == entry["scan"])
        assert list(scan["image"].shape) == record["shape"]
        assert str(scan["subject"]) == entry["subject"]


def test_scans_only_writes_the_same_whole_scans_and_opens_no_training_scan(
    raw_files, prepared_val, tmp_path, monkeypatch
):
    full_out, full = prepared_val
    opened, headers = [], []
    read_nifti, read_header = prepare.read_nifti, prepare.read_header
    monkeypatch.setattr(prepare, "read_nifti", lambda p: opened.append(Path(p)) or read_nifti(p))
    monkeypatch.setattr(prepare, "read_header", lambda p: headers.append(Path(p)) or read_header(p))
    out = tmp_path / "scans"
    meta = prepare.main([str(raw_files), str(out), *TINY_PREPARE, "--scans-only"])
    assert meta["scans_only"] is True
    assert json.loads((out / "meta.json").read_text("utf-8"))["scans_only"] is True
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "test", "val"]
    # The voxel size is the median over every scan, the training scans too, so every header
    # is still read; only then are the scans those of a full preparation.
    assert len({p for p in headers if p.name.endswith("_angio.nii.gz")}) == len(meta["scans"])
    assert meta["target_spacing"] == full["target_spacing"]
    assert meta["subjects"] == full["subjects"]
    for split in ("val", "test"):
        assert meta[f"{split}_files"] == full[f"{split}_files"]
        names = sorted(p.name for p in (out / split).iterdir())
        assert names == sorted(e["file"] for e in meta[f"{split}_files"]) and len(names) == 2
        for name in names:
            ours, theirs = _arrays(out / split / name), _arrays(full_out / split / name)
            assert ours.keys() == theirs.keys()
            for key in ours:
                np.testing.assert_array_equal(ours[key], theirs[key])
    training = meta["subjects"]["train"]
    assert training and opened
    assert not [p for p in opened if any(p.name.startswith(f"{s}_") for s in training)]
    unread = [r for r in meta["scans"] if r.get("read") is False]
    assert {r["split"] for r in unread} == {"train"}
    assert len(unread) == full["counts"]["train"]["scans"]
    assert all(r["positive"] == r["negative"] == 0 for r in meta["scans"])
    shapes = {r["scan"]: r["shape"] for r in full["scans"]}
    assert all(r["shape"] == shapes[r["scan"]] for r in meta["scans"])
    # Nothing to train on: the refusal says what such a folder is for.
    with pytest.raises(ValueError, match=r"--scans-only.*score\.py"):
        train.load_prepared(out)


def test_a_mask_on_another_grid_stops_the_run_before_any_cutting(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    folder = raw / "sub-001" / "ses-1" / "anat"
    folder.mkdir(parents=True)
    nifti1.write_nifti(folder / "sub-001_ses-1_angio.nii.gz", np.ones((8, 8, 8), np.int16))
    masks = raw / "derivatives" / "manual_masks" / "sub-001" / "ses-1" / "anat"
    masks.mkdir(parents=True)
    nifti1.write_nifti(
        masks / "sub-001_ses-1_desc-Lesion_1_mask.nii.gz", np.ones((8, 8, 6), np.uint8)
    )
    session = prepare.Session(
        "sub-001", "ses-1", _key("sub-001", "ses-1", "angio"), [_key("sub-001", "ses-1", "1")]
    )
    with pytest.raises(ValueError, match="differs from its angiogram"):
        prepare.check_headers(raw, [session])
    nifti1.write_nifti(
        masks / "sub-001_ses-1_desc-Lesion_1_mask.nii.gz",
        np.ones((8, 8, 8), np.uint8),
        (1.0, 1.0, 2.0),
    )
    with pytest.raises(ValueError, match="voxel-to-world"):
        prepare.check_headers(raw, [session])
    assert not out.exists()


def test_implausible_voxel_sizes_or_grids_stop_the_run_before_any_cutting(tmp_path, monkeypatch):
    folder = tmp_path / "sub-001" / "ses-1" / "anat"
    folder.mkdir(parents=True)
    angio = folder / "sub-001_ses-1_angio.nii.gz"
    session = prepare.Session("sub-001", "ses-1", _key("sub-001", "ses-1", "angio"))
    nifti1.write_nifti(angio, np.ones((4, 4, 4), np.int16), (1000.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="outside 0.05 to 10.0 mm"):
        prepare.check_headers(tmp_path, [session])
    nifti1.write_nifti(angio, np.ones((4, 4, 4), np.int16), (0.5, 0.5, 0.5))
    headers = prepare.check_headers(tmp_path, [session])
    prepare.check_grids(headers, (0.5, 0.5, 0.5))
    monkeypatch.setattr(prepare, "MAX_VOXELS", 100)
    with pytest.raises(ValueError, match=r"\(8, 8, 8\) voxels, more than the 100"):
        prepare.check_grids(headers, (0.25, 0.25, 0.25))


# --- connected regions and detection ------------------------------------------------------


def _reference_labels(mask: np.ndarray, connectivity: int) -> list[set]:
    offsets = [
        o
        for o in np.ndindex(3, 3, 3)
        if o != (1, 1, 1) and sum(abs(v - 1) for v in o) <= {6: 1, 18: 2, 26: 3}[connectivity]
    ]
    seen = np.zeros(mask.shape, dtype=bool)
    groups = []
    for start in zip(*np.nonzero(mask), strict=True):
        if seen[start]:
            continue
        group, todo = set(), [start]
        seen[start] = True
        while todo:
            voxel = todo.pop()
            group.add(tuple(int(v) for v in voxel))
            for o in offsets:
                n = tuple(v + d - 1 for v, d in zip(voxel, o, strict=True))
                if all(0 <= a < s for a, s in zip(n, mask.shape, strict=True)) and mask[n]:
                    if not seen[n]:
                        seen[n] = True
                        todo.append(n)
        groups.append(group)
    return groups


def test_connected_regions_on_hand_built_cases():
    empty, count = train.label_components(np.zeros((3, 3, 3), bool))
    assert count == 0 and not empty.any()
    two = np.zeros((5, 5, 5), bool)
    two[0, 0, 0:2] = True
    two[4, 4, 4] = True
    labels, count = train.label_components(two)
    assert count == 2 and labels[0, 0, 1] == 1 and labels[4, 4, 4] == 2
    corner = np.zeros((2, 2, 2), bool)
    corner[0, 0, 0] = corner[1, 1, 1] = True
    edge = np.zeros((2, 2, 2), bool)
    edge[0, 0, 0] = edge[1, 1, 0] = True
    assert train.label_components(corner, 26)[1] == 1
    assert train.label_components(corner, 18)[1] == 2
    assert train.label_components(edge, 18)[1] == 1
    assert train.label_components(edge, 6)[1] == 2
    # A ring closes on itself: the union must join both ends into one region.
    ring = np.zeros((7, 7, 1), bool)
    ring[0, :, 0] = ring[6, :, 0] = ring[:, 0, 0] = ring[:, 6, 0] = True
    labels, count = train.label_components(ring, 6)
    assert count == 1 and set(np.unique(labels[ring])) == {1}
    with pytest.raises(ValueError, match="connectivity"):
        train.label_components(two, 8)


@pytest.mark.parametrize("connectivity", [6, 18, 26])
def test_connected_regions_agree_with_a_plain_search(connectivity):
    rng = np.random.default_rng(connectivity)
    for density in (0.15, 0.3):
        mask = rng.random((9, 8, 7)) < density
        labels, count = train.label_components(mask, connectivity)
        found = [set(map(tuple, np.argwhere(labels == k).tolist())) for k in range(1, count + 1)]
        expected = _reference_labels(mask, connectivity)
        assert sorted(map(sorted, found)) == sorted(map(sorted, expected))
        assert (labels > 0).sum() == mask.sum()


def test_a_scan_marked_almost_everywhere_is_scored_within_a_memory_budget():
    # The first run on real scans was killed here for memory: after two epochs the model
    # marked most of a scan of 38 million voxels, and the labelling took about 1.1 kB for
    # every marked voxel. 64 bytes a voxel keeps a scan of 64 million within 4 GB.
    probs = np.full((64, 64, 64), 0.9, np.float32)
    label = np.zeros(probs.shape, np.uint8)
    tracemalloc.start()
    try:
        record = train.detect_scan(probs, label, (0.4, 0.4, 0.6), 0.5, 8, 26)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert [c["voxels"] for c in record["candidates"]] == [probs.size]
    assert record["candidates"][0]["centre_mm"] == [12.6, 12.6, 18.9]
    assert peak / probs.size < 64


def test_detection_counts_hits_false_positives_and_small_noise():
    shape = (20, 20, 10)
    label = np.zeros(shape, np.uint8)
    label[_sphere((5, 5, 5), 2, shape)] = 1
    label[_sphere((15, 15, 5), 2, shape)] = 2
    probs = np.zeros(shape, np.float32)
    probs[4:7, 5:8, 4:7] = 0.9
    probs[15:18, 2:5, 2:5] = 0.8
    probs[0, 19, 9] = 0.95
    probs[15, 15, 5] = 0.3
    record = train.detect_scan(probs, label, (1.0, 1.0, 2.0), 0.5, 2, 26)
    assert record["lesions"] == 2 and record["detected"] == 1
    assert record["false_positives"] == 1
    assert record["max_prob"] == pytest.approx(0.95)
    assert [c["hit"] for c in record["candidates"]] == [True, False]
    assert [lesion["found"] for lesion in record["lesion_list"]] == [True, False]
    # A missed lesion says how close it came: on the first full run 27 of 28 were missed and
    # nothing recorded told a lesion the model nearly marked from one it never saw.
    assert [lesion["max_prob"] for lesion in record["lesion_list"]] == pytest.approx([0.9, 0.3])
    near = {"centre_mm": [0.0, 3.0, 0.0]}
    far = {"centre_mm": [0.0, 5.0, 0.0]}
    lesion = {"centre_mm": [0.0, 0.0, 0.0], "extent_mm": 4.0}
    assert train.match([near, far], [lesion]) == ([True], [True, False])


def test_detection_metrics_per_lesion_and_per_subject():
    def scan(lesions, detected, fps, top):
        return {"lesions": lesions, "detected": detected, "false_positives": fps, "max_prob": top}

    subjects = [
        {"subject": "a", "scans": [scan(2, 1, 0, 0.9), scan(1, 0, 1, 0.3)]},
        {"subject": "b", "scans": [scan(1, 0, 0, 0.4)]},
        {"subject": "c", "scans": [scan(0, 0, 2, 0.6)]},
        {"subject": "d", "scans": [scan(0, 0, 0, 0.1)]},
    ]
    metrics = train.detection_metrics(subjects, 0.5)
    assert metrics["test/lesion_sensitivity"] == pytest.approx(1 / 4)
    assert metrics["test/subject_sensitivity"] == pytest.approx(1 / 2)
    assert metrics["test/fp_per_subject"] == pytest.approx(3 / 4)
    # Positives score 0.9 and 0.4, negatives 0.6 and 0.1: three of four pairs in order.
    assert metrics["test/subject_auc"] == pytest.approx(0.75)


def test_detection_metrics_take_the_name_of_the_split_their_scans_came_from():
    def scan(lesions, detected, fps, top):
        return {"lesions": lesions, "detected": detected, "false_positives": fps, "max_prob": top}

    subjects = [
        {"subject": "a", "scans": [scan(2, 1, 1, 0.9)]},
        {"subject": "b", "scans": [scan(0, 0, 2, 0.6)]},
    ]
    held_out = train.detection_metrics(subjects, 0.5)
    validation = train.detection_metrics(subjects, 0.5, prefix="val")
    assert all(name.startswith("test/") for name in held_out)
    assert {name.removeprefix("val/"): v for name, v in validation.items()} == {
        name.removeprefix("test/"): v for name, v in held_out.items()
    }
    assert validation["val/lesion_sensitivity"] == 0.5 and validation["val/fp_per_subject"] == 1.5


def test_detection_metrics_count_the_subjects_ranked_below_the_threshold():
    # On the first full run 19 of 39 subjects had no voxel above the threshold, their highest
    # probabilities within 0.01 of each other, and most of an AUC of 0.58 was their order.
    def scan(lesions, top):
        return {"lesions": lesions, "detected": 0, "false_positives": 0, "max_prob": top}

    subjects = [
        {"subject": "p1", "scans": [scan(1, 0.381), scan(0, 0.2)]},
        {"subject": "p2", "scans": [scan(1, 0.383)]},
        {"subject": "p3", "scans": [scan(2, 0.9)]},
        # At the threshold: detection marks only what lies above it.
        {"subject": "p4", "scans": [scan(1, 0.5)]},
        {"subject": "c1", "scans": [scan(0, 0.376)]},
        {"subject": "c2", "scans": [scan(0, 0.7)]},
    ]
    metrics = train.detection_metrics(subjects, 0.5)
    assert metrics["test/patients"] == 4
    assert metrics["test/patients_below_threshold"] == 3
    assert metrics["test/controls_below_threshold"] == 1
    lower = train.detection_metrics(subjects, 0.38)
    assert lower["test/patients_below_threshold"] == 0
    assert lower["test/controls_below_threshold"] == 1
    # The counts follow the threshold; the ranking, and so the AUC, does not.
    assert lower["test/subject_auc"] == metrics["test/subject_auc"]


def test_the_count_below_the_threshold_agrees_with_detection_in_float32():
    # 0.3 is not exact in float32, and detection compares float32 probabilities in float32: a
    # highest voxel of float32(0.3) is not above a threshold of 0.3, though it is above 0.3.
    probs = np.full((4, 4, 4), np.float32(0.3), dtype=np.float32)
    control = train.detect_scan(probs, np.zeros(probs.shape, np.uint8), (1, 1, 1), 0.3, 1, 26)
    assert control["candidates"] == [] and control["max_prob"] > 0.3
    patient = {"lesions": 1, "detected": 1, "false_positives": 0, "max_prob": 0.9}
    subjects = [{"subject": "c", "scans": [control]}, {"subject": "p", "scans": [patient]}]
    assert train.detection_metrics(subjects, 0.3)["test/controls_below_threshold"] == 1


def test_roc_auc_against_hand_computed_values():
    assert train.roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    assert train.roc_auc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5
    assert np.isnan(train.roc_auc(np.array([0.5, 0.7]), np.array([1, 1])))


def test_the_sliding_window_covers_every_voxel_and_skips_air():
    volume = np.full((10, 9, 7), 200, np.uint8)
    volume[:, 5:, :] = 0
    calls = []

    def predict(windows):
        calls.append(len(windows))
        return np.ones(windows.shape, np.float32)

    probs = train.sliding_window(predict, volume, 4, 0.5, 3, 0.1)
    assert probs.shape == volume.shape
    # Every window that touches the bright part was run; the dark windows were not.
    assert (probs[:, :3] == 1).all()
    assert (probs[:, 8:] == 0).all()
    # Half of the windows over this row were skipped as air: the average says so.
    assert (probs[:, 7] == 0.5).all()
    assert max(calls) <= 3
    starts = [train.window_starts(n, 4, 2) for n in volume.shape]
    assert starts[0] == [0, 2, 4, 6] and starts[1] == [0, 2, 4, 5] and starts[2] == [0, 2, 3]
    small = train.sliding_window(predict, np.full((2, 3, 1), 99, np.uint8), 4, 0.5, 8, 0.1)
    assert small.shape == (2, 3, 1) and (small == 1).all()


def test_a_lesion_one_window_in_eight_answers_for_is_found_by_centre_and_not_by_mean():
    # What the first full run's weights were seen to do: a window says yes to a lesion near
    # its own middle, where every training patch had one, and no to the same lesion anywhere
    # else. Of the eight windows over a voxel one says yes, and the mean stays under 0.5.
    size, lesion = 8, (13, 13, 13)
    volume = np.full((24, 24, 24), 120, np.uint8)
    volume[lesion] = 255

    def predict(windows):
        probs = np.zeros(windows.shape, np.float32)
        for window, *where in np.argwhere(windows == 255):
            if all(abs(v + 0.5 - size / 2) < 2 for v in where):
                probs[(window, *where)] = 0.754
        return probs

    mean = train.sliding_window(predict, volume, size, 0.5, 4, 0.1)
    centre = train.sliding_window(predict, volume, size, 0.5, 4, 0.1, aggregate="centre")
    assert mean[lesion] == pytest.approx(0.754 / 8) and mean.max() < 0.5
    assert centre[lesion] == pytest.approx(0.754)
    assert np.argwhere(centre > 0.5).tolist() == [list(lesion)]
    label = np.zeros(volume.shape, np.uint8)
    label[lesion] = 1
    found = [
        train.detect_scan(probs, label, (1.0, 1.0, 1.0), 0.5, 1, 26)["detected"]
        for probs in (mean, centre)
    ]
    assert found == [0, 1]


def _nearest_start(starts: list[int], size: int, voxel: int) -> int:
    """The window whose centre is nearest a voxel's, the later one when two are as near."""
    return min(reversed(starts), key=lambda start: abs(voxel + 0.5 - (start + size / 2)))


@pytest.mark.parametrize(
    ("shape", "size", "overlap"),
    [
        ((10, 9, 7), 4, 0.5),  # the last start of two axes is closer than a stride
        ((2, 3, 1), 4, 0.5),  # smaller than the window on every axis
        ((11, 6, 9), 4, 0.25),
        ((9, 7, 5), 4, 0.75),
        ((9, 8, 5), 4, 0.0),
        ((13, 10, 3), 6, 0.5),
    ],
)
def test_centre_aggregation_gives_each_voxel_to_the_one_window_nearest_it(shape, size, overlap):
    volume = np.full(shape, 200, np.uint8)
    answered = []

    def predict(windows):
        # Each window answers with a number of its own, so the map says whose every voxel is.
        numbers = [len(answered) + k + 1 for k in range(len(windows))]
        answered.extend(numbers)
        return np.stack(
            [np.full(w.shape, n, np.float32) for w, n in zip(windows, numbers, strict=True)]
        )

    probs = train.sliding_window(predict, volume, size, overlap, 3, 0.0, aggregate="centre")
    padded = [max(n, size) for n in shape]
    stride = max(1, int(round(size * (1.0 - overlap))))
    starts = [train.window_starts(n, size, stride) for n in padded]
    corners = list(product(*starts))
    assert len(answered) == len(corners)
    expected = np.zeros(shape, np.float32)
    for voxel in np.ndindex(*shape):
        owner = tuple(_nearest_start(starts[axis], size, voxel[axis]) for axis in range(3))
        expected[voxel] = corners.index(owner) + 1
    np.testing.assert_array_equal(probs, expected)
    for along, n in zip(starts, padded, strict=True):
        spans = train.owned_spans(along, size, n)
        # End to end with no gap and no overlap, and each inside its own window.
        assert spans[0][0] == 0 and spans[-1][1] == n
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
        assert all(
            start <= low < high <= start + size
            for start, (low, high) in zip(along, spans, strict=True)
        )


def test_the_voxels_a_window_owns_at_an_irregular_last_start():
    # Starts 0, 2, 4 and then 5, not 6: centres at 2, 4, 6 and 7. The last two meet at 6.5,
    # the middle of voxel 6, which goes to the later window.
    assert train.owned_spans([0, 2, 4, 5], 4, 9) == [(0, 3), (3, 5), (5, 6), (6, 9)]
    assert train.owned_spans([0], 4, 4) == [(0, 4)]
    # Windows further apart than they are wide leave the voxels between them to no window.
    assert train.owned_spans([0, 6], 4, 10) == [(0, 4), (6, 10)]


def _mean_as_it_was(predict, volume, size, overlap, batch, skip_below):
    """The sliding window before `aggregate` existed, kept to hold "mean" to its numbers."""
    shape = volume.shape
    padded = np.pad(volume, [(0, max(0, size - n)) for n in shape])
    stride = max(1, int(round(size * (1.0 - overlap))))
    total = np.zeros(padded.shape, dtype=np.float32)
    covered = np.zeros(padded.shape, dtype=np.uint16)
    pending = []

    def flush():
        if pending:
            probs = predict(np.stack([padded[w] for w in pending]))
            for window, prob in zip(pending, probs, strict=True):
                total[window] += prob
                covered[window] += 1
            pending.clear()

    for corner in product(*(train.window_starts(n, size, stride) for n in padded.shape)):
        window = tuple(slice(start, start + size) for start in corner)
        if padded[window].max() < skip_below * 255.0:
            covered[window] += 1
            continue
        pending.append(window)
        if len(pending) == batch:
            flush()
    flush()
    return (total / np.maximum(covered, 1))[: shape[0], : shape[1], : shape[2]]


def test_both_aggregates_agree_when_the_answer_does_not_depend_on_the_window():
    rng = np.random.default_rng(3)
    volume = rng.integers(0, 256, (11, 9, 6)).astype(np.uint8)

    def by_value(windows):
        return (windows / 255.0).astype(np.float32)

    mean = train.sliding_window(by_value, volume, 4, 0.5, 5, 0.0)
    centre = train.sliding_window(by_value, volume, 4, 0.5, 5, 0.0, aggregate="centre")
    np.testing.assert_array_equal(centre, by_value(volume))
    np.testing.assert_allclose(mean, centre, rtol=1e-6)

    # And "mean", named or not, is to the last bit what it was before there was a choice.
    def by_place(windows):
        return np.random.default_rng(int(windows.sum())).random(windows.shape, dtype=np.float32)

    volume[:, 5:, :] = 3
    before = _mean_as_it_was(by_place, volume, 4, 0.5, 5, 0.1)
    assert 0 < np.count_nonzero(before) < before.size
    for arguments in ((), ("mean",)):
        after = train.sliding_window(by_place, volume, 4, 0.5, 5, 0.1, *arguments)
        assert after.dtype == before.dtype and np.array_equal(after, before)


def test_centre_aggregation_leaves_zeros_where_the_window_that_owns_them_was_air():
    volume = np.full((10, 9, 7), 200, np.uint8)
    volume[:, 5:, :] = 0
    calls = []

    def predict(windows):
        calls.append(len(windows))
        return np.ones(windows.shape, np.float32)

    probs = train.sliding_window(predict, volume, 4, 0.5, 3, 0.1, aggregate="centre")
    # Along the second axis the windows start at 0, 2, 4 and 5 and own rows 0-2, 3-4, 5 and
    # 6-8. The last is all air: its rows are 0 although the window before it covers two.
    assert (probs[:, :6] == 1).all() and (probs[:, 6:] == 0).all()
    # The same windows are skipped either way.
    predicted = sum(calls)
    train.sliding_window(predict, volume, 4, 0.5, 3, 0.1)
    assert sum(calls) == 2 * predicted


def test_an_unknown_aggregate_is_refused_before_any_window_is_predicted():
    def predict(windows):
        raise AssertionError("a window was predicted")

    volume = np.full((4, 4, 4), 200, np.uint8)
    with pytest.raises(ValueError, match="one of mean, centre, not 'median'"):
        train.sliding_window(predict, volume, 4, 0.5, 1, 0.1, aggregate="median")
    # The default since validation scans were scored with both; score.py takes train.py's.
    assert train.DEFAULTS["aggregate"] == score.DEFAULTS["aggregate"] == "centre"


def test_validation_scores_lesion_patches_and_lesion_free_patches():
    masks = np.zeros((3, 4, 4, 4), bool)
    masks[0, :2] = True
    probs = np.zeros((3, 4, 4, 4), np.float32)
    probs[0, :1] = 0.9
    probs[1, 0, 0, :3] = 0.8
    probs[2, 0, 0, 0] = 0.7
    positive = np.array([True, False, False])
    dice, alarms = train.patch_scores(probs, masks, positive, 0.5, 2)
    assert dice == [pytest.approx(2 * 16 / (16 + 32))]
    assert alarms == [True, False]
    summary = train.summarise(dice, alarms)
    assert summary["val/false_alarm_rate"] == 0.5
    assert summary["val/score"] == pytest.approx(2 / 3 * 0.5)


def test_an_epoch_that_finds_nothing_is_never_chosen_over_one_that_finds_something():
    empty = train.summarise([0.0] * 10, [False] * 20)["val/score"]
    assert empty == 0.0
    # The case that chose the empty epoch when the score was the mean of the two figures.
    working = train.summarise([0.35] * 10, [True] * 8 + [False] * 12)["val/score"]
    assert working > empty
    for dice in (0.01, 0.2, 0.9):
        for alarmed in range(20):
            alarms = [True] * alarmed + [False] * (20 - alarmed)
            assert train.summarise([dice] * 10, alarms)["val/score"] > empty
    # Marking every patch is no better than marking none.
    assert train.summarise([0.9] * 10, [True] * 20)["val/score"] == 0.0


def test_scattered_voxels_are_no_false_alarm_in_validation_as_in_the_detection():
    probs = np.zeros((2, 16, 16, 16), np.float32)
    for i in range(8):
        probs[0, 2 * i, (2 * i) % 16, (4 * i) % 16] = 0.9
    probs[1, 4:6, 4:6, 4:6] = 0.9
    _, alarms = train.patch_scores(
        probs, np.zeros(probs.shape, bool), np.array([False, False]), 0.5, 8, 26
    )
    assert alarms == [False, True]
    for patch, alarm in zip(probs, alarms, strict=True):
        record = train.detect_scan(patch, np.zeros(patch.shape, np.uint8), (1, 1, 1), 0.5, 8, 26)
        assert record["false_positives"] == int(alarm)


def test_the_subject_auc_ranks_on_maxima_that_are_not_rounded():
    label = np.zeros((8, 8, 8), np.uint8)
    label[2:4, 2:4, 2:4] = 1
    patient = np.zeros((8, 8, 8), np.float32)
    patient[0, 0, 0] = 0.99999
    control = np.zeros((8, 8, 8), np.float32)
    control[0, 0, 0] = 0.99996
    scans = [
        train.detect_scan(patient, label, (1, 1, 1), 0.5, 8, 26),
        train.detect_scan(control, np.zeros_like(label), (1, 1, 1), 0.5, 8, 26),
    ]
    assert scans[0]["max_prob"] > scans[1]["max_prob"]
    subjects = [{"subject": "p", "scans": [scans[0]]}, {"subject": "c", "scans": [scans[1]]}]
    assert train.detection_metrics(subjects, 0.5)["test/subject_auc"] == 1.0


def _blocks(count: int, size: int, seed: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lesion blocks of random voxels and random masks, with the masks also packed to bits."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, (count, 2 * size, 2 * size, 2 * size)).astype(np.uint8)
    masks = rng.random(blocks.shape) < 0.3
    masks[:, size, size, size] = True
    return blocks, masks, np.packbits(masks.reshape(count, -1), axis=1)


def test_an_epochs_lesion_crops_hold_their_anchor_and_the_blocks_own_mask():
    size, edge, count = 8, 1, 4
    blocks, masks, packed = _blocks(3, size)
    generator = torch.Generator().manual_seed(5)
    images, crop_masks, starts = train.draw_crops(blocks, packed, count, size, edge, generator)
    assert images.shape == crop_masks.shape == (12, size, size, size)
    assert images.dtype == crop_masks.dtype == np.uint8 and starts.shape == (12, 3)
    for number, start in enumerate(starts):
        block = number // count
        window = tuple(slice(first, first + size) for first in start)
        # The anchor is the block's middle voxel: inside the crop, off its border, and
        # marked, so that no crop can pass for a lesion-free patch.
        place = tuple(size - start)
        assert all(edge <= axis < size - edge for axis in place)
        assert crop_masks[number][place] == 1
        np.testing.assert_array_equal(images[number], blocks[block][window])
        # Every lesion voxel of the block that falls in the crop, not the anchor's alone.
        np.testing.assert_array_equal(crop_masks[number], masks[block][window])
    assert len({tuple(start) for start in starts.tolist()}) > 1
    # The next epoch cuts other crops; the same seed cuts the same ones again.
    later = train.draw_crops(blocks, packed, count, size, edge, generator)
    assert not np.array_equal(later[2], starts)
    again = train.draw_crops(blocks, packed, count, size, edge, torch.Generator().manual_seed(5))
    for ours, theirs in zip(again, (images, crop_masks, starts), strict=True):
        np.testing.assert_array_equal(ours, theirs)


def test_an_epochs_lesion_free_patches_are_drawn_without_taking_one_twice():
    generator = torch.Generator().manual_seed(3)
    first = train.draw_negatives(50, 12, generator)
    second = train.draw_negatives(50, 12, generator)
    for drawn in (first, second):
        assert len(drawn) == len(set(drawn.tolist())) == 12
        assert drawn.min() >= 0 and drawn.max() < 50
    assert not np.array_equal(first, second)
    again = train.draw_negatives(50, 12, torch.Generator().manual_seed(3))
    np.testing.assert_array_equal(again, first)
    # A pool no larger than what is wanted is used whole.
    for pool in (5, 12):
        assert train.draw_negatives(pool, 12, generator).tolist() == list(range(pool))
    # Over a run the draws reach most of a pool three times an epoch's share, which a fixed
    # set of patches never would.
    seen = set()
    for _ in range(10):
        seen.update(train.draw_negatives(36, 12, generator).tolist())
    assert len(seen) > 30


def test_an_epochs_batches_take_crops_with_their_masks_and_pool_patches_with_none():
    size = 4
    crops = np.arange(3 * size**3, dtype=np.uint8).reshape(3, size, size, size)
    crop_masks = (crops % 2).astype(np.uint8)
    patches = (
        np.full((10, size, size, size), 200, np.uint8)
        + np.arange(10, dtype=np.uint8)[:, None, None, None]
    )
    negatives = np.array([7, 2])
    order = np.array([4, 0, 3, 2, 1])
    got = list(train.batches(crops, crop_masks, patches, negatives, order, 2))
    assert [len(images) for images, _ in got] == [2, 2, 1]
    images = torch.cat([images for images, _ in got]).numpy()
    masks = torch.cat([masks for _, masks in got]).numpy()
    # In `order`, crops numbered first and the epoch's lesion-free patches after them.
    np.testing.assert_array_equal(images[1], crops[0])
    np.testing.assert_array_equal(masks[1], crop_masks[0])
    np.testing.assert_array_equal(images[3], crops[2])
    assert (images[0] == 202).all() and (images[2] == 207).all()
    assert not masks[0].any() and not masks[2].any() and masks[4].any()


def test_a_flip_mirrors_a_patch_and_its_mask_alike():
    # Mirrored apart, a mask would mark the place its lesion has left.
    patches = torch.arange(8 * 4**3, dtype=torch.float32).reshape(8, 1, 4, 4, 4)
    generator = torch.Generator().manual_seed(0)
    images, masks = train.random_flips(patches, patches.clone(), generator)
    assert torch.equal(images, masks) and not torch.equal(images, patches)
    mirrors = [axes for count in range(4) for axes in combinations((1, 2, 3), count)]
    for flipped, original in zip(images, patches, strict=True):
        assert any(torch.equal(flipped, original.flip(axes)) for axes in mirrors)


def test_a_limit_keeps_some_lesion_blocks_drawn_once():
    # Each block counts for its crops and their lesion-free patches: 4 * (1 + 3) an epoch.
    assert train.keep_blocks(135, 0, 4, 3, seed=0).tolist() == list(range(135))
    kept = train.keep_blocks(135, 160, 4, 3, seed=0)
    assert len(kept) == 10 == len(set(kept.tolist())) and kept.tolist() == sorted(kept.tolist())
    assert kept.tolist() == train.keep_blocks(135, 160, 4, 3, seed=0).tolist()
    assert kept.tolist() != train.keep_blocks(135, 160, 4, 3, seed=1).tolist()
    # Never none, and never more than there are.
    assert len(train.keep_blocks(135, 3, 4, 3, seed=0)) == 1
    assert train.keep_blocks(5, 10_000, 4, 3, seed=0).tolist() == list(range(5))


def _logit(probability: float) -> float:
    return float(np.log(probability / (1.0 - probability)))


def test_the_output_bias_starts_at_the_log_odds_of_the_prior():
    # The first run ended with a bias of 1.118: where all its last features were off it
    # answered sigmoid(1.118) = 0.7536, a lesion. A new model answers the prior there.
    assert float(torch.sigmoid(torch.tensor(1.118))) == pytest.approx(0.7536, abs=5e-5)
    model = train.UNet3d(base=4, levels=2, prior=0.2)
    assert model.head.bias.shape == (1,)
    assert torch.sigmoid(model.head.bias).item() == pytest.approx(0.2)
    with torch.no_grad():
        features = torch.zeros(1, 4, 2, 2, 2)
        assert torch.sigmoid(model.head(features)).flatten().tolist() == pytest.approx([0.2] * 8)
    assert train.UNet3d(base=4, levels=2, prior=0.5).head.bias.item() == 0.0
    # Left out, it is the setting's own default, which is low.
    assert train.DEFAULTS["prior"] == 0.01
    default = train.UNet3d(base=4, levels=2)
    assert default.head.bias.item() == pytest.approx(_logit(train.DEFAULTS["prior"]))
    # Only the bias: the weights are drawn as they were.
    torch.manual_seed(0)
    one = train.UNet3d(base=4, levels=2, prior=0.01).state_dict()
    torch.manual_seed(0)
    other = train.UNet3d(base=4, levels=2, prior=0.5).state_dict()
    assert all(torch.equal(one[name], other[name]) for name in one if name != "head.bias")
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="prior must lie between 0 and 1"):
            train.UNet3d(base=4, levels=2, prior=bad)


def test_scoring_takes_the_bias_from_the_weights_whatever_the_prior_was(tmp_path):
    # score.py has no such setting and needs none: what it builds is overwritten.
    assert "prior" not in score.DEFAULTS
    for prior in (0.01, 0.5, 0.9):
        model = train.UNet3d(base=4, levels=2, prior=prior)
        with torch.no_grad():
            # As training leaves it: somewhere else than where it started.
            model.head.bias.add_(0.37)
        path = tmp_path / f"prior-{prior}.pt"
        torch.save({"model": model.state_dict(), "epoch": 1, "step": 1}, path)
        _, loaded, base, levels = score.load_model(path)
        assert (base, levels) == (4, 2)
        assert loaded.head.bias.item() == pytest.approx(_logit(prior) + 0.37)
        saved = model.state_dict()
        assert all(torch.equal(value, saved[name]) for name, value in loaded.state_dict().items())


class _Recorder:
    def __init__(self) -> None:
        self.events = []

    def event(self, kind, **fields):
        self.events.append((kind, fields))


class _Backend:
    def __init__(self, capabilities, device_type):
        self.name = "fake"
        self.device = torch.device("cpu")
        self.capabilities = capabilities
        self._backend = type("B", (), {"autocast_device_type": lambda self, d: device_type})()

    def autocast_dtype(self):
        if self.capabilities.get("bf16"):
            return torch.bfloat16
        return torch.float16 if self.capabilities.get("fp16") else None


def test_mixed_precision_is_used_only_where_the_backend_supports_it():
    run = _Recorder()
    context, scaler, dtype = train.configure_amp(
        run, _Backend({"amp": True, "bf16": True}, "cpu"), True
    )
    assert dtype is torch.bfloat16 and scaler is None
    with context():
        assert torch.get_autocast_dtype("cpu") == torch.bfloat16
    with warnings.catch_warnings():
        # A CPU-only build warns that the scaler it made will do nothing.
        warnings.simplefilter("ignore")
        _, scaler, dtype = train.configure_amp(
            run, _Backend({"amp": True, "fp16": True}, "cuda"), True
        )
    assert dtype is torch.float16 and isinstance(scaler, torch.amp.GradScaler)
    _, scaler, dtype = train.configure_amp(run, _Backend({"amp": False}, "cuda"), True)
    assert dtype is None and scaler is None
    assert run.events == [("amp_unavailable", {"backend": "fake"})]
    assert train.configure_amp(run, _Backend({"amp": True}, "cuda"), False)[2] is None


def test_mixed_precision_is_off_on_the_processor_unless_asked_for(store, monkeypatch):
    from contextlib import nullcontext

    import training_tracker as tt
    from training_tracker.torch import select_device

    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    for argv, expected in ((["train.py"], False), (["train.py", "amp=true"], True)):
        monkeypatch.setattr(sys, "argv", argv)
        run = tt.init(project="lausanne-amp", config=train.DEFAULTS)
        try:
            assert bool(run.config.amp) is expected
            context, _, dtype = train.configure_amp(run, select_device(run), bool(run.config.amp))
            # The CPU backend offers bfloat16, so only the default keeps it out.
            assert (context is nullcontext) is not expected
            assert (dtype is None) is not expected
        finally:
            run.finish()
    cuda = job.load_settings({"root": "/r"})
    assert "amp=true" in job.train_arguments(cuda, 0)
    cpu = job.load_settings({"root": "/r", "backend": "cpu"})
    assert not any(a.startswith("amp=") for a in job.train_arguments(cpu, 0))


# --- end to end ---------------------------------------------------------------------------


def newest() -> RunReader:
    return max(list_runs(), key=lambda reader: reader.status().get("ended_at") or 0)


def train_on(monkeypatch, data: Path, **overrides) -> RunReader:
    settings = {**TINY_TRAIN, **overrides}
    monkeypatch.setattr(
        sys, "argv", ["train.py", f"data={data}", *(f"{k}={v}" for k, v in settings.items())]
    )
    train.main()
    return newest()


def test_prepare_and_train_through_the_launchers_commands(
    store, tmp_path, monkeypatch, bucket_files
):
    """The command lines job.py gives prepare.py and `tt run`, against the stand-in bucket."""
    files, cohort = bucket_files
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setattr(prepare.time, "sleep", no_sleep)
    settings = job.load_settings(
        {
            "root": str(tmp_path / "colab"),
            "quick": True,
            "seeds": [0],
            "prepare_options": TINY_PREPARE,
            "train_overrides": TINY_TRAIN,
        }
    )
    assert settings.limit == 6 and settings.epochs == 2
    bucket = FakeBucket(files)
    prepare_args = job.prepare_arguments(settings)
    assert prepare_args[0] == "prepare.py" and "--download" in prepare_args
    # A training run scores the whole validation scans at its end, so the job keeps them.
    assert "--val-scans" in prepare_args and "--scans-only" not in prepare_args
    meta = prepare.main(prepare_args[1:], opener=bucket)
    assert len(meta["val_files"]) == 2
    fetched = bucket.objects()
    assert all(key.startswith(prepare.PREFIX) for key in fetched)
    assert not any("T1w" in key or "brain_mask" in key or "angio.json" in key for key in fetched)
    kept = {s for split in meta["subjects"].values() for s in split}
    assert len(kept) == 6
    for subject in set(cohort) - kept:
        assert not any(f"/{subject}/" in key for key in fetched)

    train_args = job.train_arguments(settings, 0)
    assert train_args[:2] == ["train.py", f"data={settings.prepared}"]
    monkeypatch.setattr(sys, "argv", train_args)
    train.main()
    run = newest()
    assert run.config()["epochs"] == 2 and run.config()["seed"] == 0
    series = run.series()
    assert len(series["val/score"]) == 2 and len(series["val/false_alarm_rate"]) == 2
    for split in ("val", "test"):
        for name in (
            "lesion_sensitivity",
            "fp_per_subject",
            "subject_auc",
            "patients_below_threshold",
            "controls_below_threshold",
        ):
            assert len(series[f"{split}/{name}"]) == 1
    events = run.events()
    result = next(e for e in events if e["type"] == "result")
    # Two tiny epochs from a low starting bias mark nothing, so no epoch is better than
    # another and the last is the one scored: the case a real run must not hide.
    best = max(value for _, _, value in run.series()["val/score"])
    if best > 0:
        assert result["chosen_on"] == "val/score" and result["epoch"] in (1, 2)
    else:
        assert result["chosen_on"].startswith("the last epoch") and result["epoch"] == 2
    assert result["val_scans"]["subjects"] == 2.0 and result["subjects"] == 2.0
    data_event = next(e for e in events if e["type"] == "data")
    assert data_event["licence"] == "CC0" and data_event["test_scans"] == 2
    assert data_event["val_scans"] == 2 and data_event["edge"] == 4
    # What an epoch trains on, as it is and not as patches that no longer exist: crops cut
    # from the lesion blocks, and a draw from the pool of lesion-free patches.
    counts = meta["counts"]["train"]
    blocks, pool = counts["blocks"], counts["negative_patches"]
    assert blocks >= 1 and 2 * counts["scans"] <= pool <= 3 * counts["scans"]
    crops = TINY_TRAIN["positives"] * blocks
    assert {name: value for name, value in data_event.items() if name.startswith("train_")} == {
        "train_blocks": blocks,
        "train_crops_per_epoch": crops,
        "train_pool": pool,
        "train_negatives_per_epoch": min(crops, pool),
        "train_patches_per_epoch": crops + min(crops, pool),
    }
    assert data_event["val_patches"] == 6 and data_event["val_positive"] == 2
    artefacts = {a["file"]: a for a in run.artifacts()}
    assert artefacts["test_subjects.json"]["kind"] == "predictions"
    assert artefacts["val_subjects.json"]["kind"] == "predictions"
    assert "train.py" in artefacts and "prepared-meta.json" in artefacts
    # train.py cuts its crops by a rule that lies in prepare.py, so that is source as well.
    assert artefacts["prepare.py"]["kind"] == artefacts["train.py"]["kind"] == "source"
    saved = json.loads((run.paths.artifacts_dir / "test_subjects.json").read_text("utf-8"))
    assert sorted(s["subject"] for s in saved["subjects"]) == sorted(meta["subjects"]["test"])
    assert saved["chosen_epoch"] == result["epoch"]
    # Nothing named an aggregate, so this is the default at work.
    assert saved["aggregate"] == result["aggregate"] == "centre"
    assert len(list(run.paths.checkpoints_dir.glob("*.pt"))) <= 2
    # The bundle is all that outlives the Colab machine when nothing was pulled, so it holds
    # the weights the test figures came from.
    bundles = tmp_path / "bundles"
    bundles.mkdir()
    assert cli.main(job.export_arguments(run.id, bundles)) == 0
    (bundle,) = bundles.glob("*.ttrun.zip")
    with zipfile.ZipFile(bundle) as archive:
        kept = [n for n in archive.namelist() if n.startswith("run/checkpoints/step-")]
    assert kept
    declarations = run.declarations()
    # The whole validation scans are scored and declared, and still do not lead: the epoch
    # is chosen on the validation patches.
    assert declarations["primary"] == "val/score" and declarations["task"] == "detection"
    assert declarations["metrics"]["val/fp_per_subject"] == {
        **declarations["metrics"]["test/fp_per_subject"],
        "split": "val",
    }
    assert declarations["metrics"]["val/lesion_sensitivity"]["direction"] == "max"


def _record_epochs(monkeypatch) -> list[tuple]:
    """Note what each epoch of the runs to come trains on: its crops, its draw, its order."""
    seen: list[tuple] = []
    draw_crops, draw_negatives, batches = train.draw_crops, train.draw_negatives, train.batches

    def crops(*args):
        drawn = draw_crops(*args)
        seen.append(("crops", drawn[2].tolist()))
        return drawn

    def negatives(*args):
        drawn = draw_negatives(*args)
        seen.append(("negatives", drawn.tolist()))
        return drawn

    def ordered(*args):
        seen.append(("patches", args[3].tolist()))
        seen.append(("order", args[4].tolist()))
        return batches(*args)

    monkeypatch.setattr(train, "draw_crops", crops)
    monkeypatch.setattr(train, "draw_negatives", negatives)
    monkeypatch.setattr(train, "batches", ordered)
    return seen


def _last_weights(reader: RunReader) -> dict:
    files = reader.paths.checkpoints_dir.glob("*.pt")
    states = [torch.load(path, weights_only=True) for path in files]
    return max(states, key=lambda state: state["epoch"])["model"]


def test_a_resumed_run_trains_on_as_an_uninterrupted_one_would(store, monkeypatch, prepared):
    """The order, the flips and the crops have generators of their own; a checkpoint holds them."""
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    data, _ = prepared
    seen = _record_epochs(monkeypatch)
    whole = train_on(monkeypatch, data, epochs=3, test=False)
    uninterrupted = list(seen)
    seen.clear()
    part = train_on(monkeypatch, data, epochs=1, test=False)
    monkeypatch.setenv("TT_RESUME_FROM", part.id)
    resumed = train_on(monkeypatch, data, epochs=3, test=False)
    assert resumed.id == part.id and resumed.id != whole.id

    # Three epochs each, and the resumed run cut the same crops, drew the same lesion-free
    # patches and took them in the same order as the run that was never stopped.
    assert [kind for kind, _ in uninterrupted] == ["crops", "negatives", "patches", "order"] * 3
    assert seen == uninterrupted
    crops, negatives, patches, orders = (
        [what for kind, what in uninterrupted if kind == name]
        for name in ("crops", "negatives", "patches", "order")
    )
    # What is drawn is drawn from the lesion-free patches of the training scans, and from
    # no patch that measures the epochs.
    stored = _arrays(data / "patches.npz")
    pool = np.flatnonzero((stored["split"] == "train") & ~stored["positive"]).tolist()
    assert len(pool) == 11
    assert all(set(epoch) <= set(pool) and len(epoch) == 8 for epoch in patches)
    # An epoch is two crops from each of the four blocks and as many lesion-free patches,
    # eight of the pool's eleven, none of them twice; and no two epochs are the same.
    assert all(len(epoch) == 8 for epoch in crops)
    assert all(len(epoch) == len(set(epoch)) == 8 and max(epoch) < 11 for epoch in negatives)
    assert all(sorted(epoch) == list(range(16)) for epoch in orders)
    for epochs in (crops, negatives, orders):
        assert epochs[0] != epochs[1] != epochs[2] != epochs[0]

    def losses(reader: RunReader) -> list[float]:
        return [value for _, _, value in reader.series()["val/loss"]]

    assert len(losses(whole)) == 3
    assert losses(resumed) == pytest.approx(losses(whole), rel=1e-6)
    ours, theirs = _last_weights(resumed), _last_weights(whole)
    assert all(torch.allclose(ours[name], theirs[name], rtol=1e-5, atol=1e-7) for name in theirs)
    assert any(e["type"] == "test_skipped" for e in whole.events())


def test_a_limit_trains_on_fewer_lesion_blocks_and_says_so(store, monkeypatch, prepared, tmp_path):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    source, _ = prepared
    # The same patches stored in the reverse order, the validation patches first: the pool
    # is then not the first patches of the file, as it happens to be in the fixture.
    data = tmp_path / "reordered"
    shutil.copytree(source, data)
    stored = _arrays(source / "patches.npz")
    for name in ("images", "masks", "subject", "scan", "split", "positive"):
        stored[name] = stored[name][::-1]
    np.savez(data / "patches.npz", **stored)
    pool = np.flatnonzero((stored["split"] == "train") & ~stored["positive"]).tolist()
    assert pool == list(range(6, 17))
    seen = _record_epochs(monkeypatch)
    # One crop a block and two lesion-free patches a crop: a limit of six is two blocks.
    run = train_on(
        monkeypatch, data, epochs=1, test=False, limit=6, positives=1, negatives_per_positive=2
    )
    # In patches an epoch: two crops and four lesion-free patches, of four and eight.
    assert run.provenance()["data_selection"]["train"] == {
        "kind": "subset",
        "examples": 6,
        "of": 12,
        "blocks": 2,
        "of_blocks": 4,
    }
    drawn = dict(seen)
    # Twice as many lesion-free patches as crops, as the setting says.
    assert len(drawn["crops"]) == 2 and len(drawn["negatives"]) == len(drawn["patches"]) == 4
    # Drawn from the lesion-free training patches, wherever in the file they lie.
    assert set(drawn["patches"]) <= set(pool) and len(set(drawn["patches"])) == 4
    assert sorted(drawn["order"]) == list(range(6))
    data_event = next(e for e in run.events() if e["type"] == "data")
    assert data_event["train_blocks"] == 2 and data_event["train_patches_per_epoch"] == 6
    assert data_event["train_pool"] == 11
    # Without a limit nothing is recorded as a part of the data.
    whole = train_on(monkeypatch, data, epochs=1, test=False)
    assert "data_selection" not in whole.provenance()


def test_a_run_stopped_at_an_epoch_keeps_its_checkpoint_and_skips_the_test(
    store, monkeypatch, prepared
):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_EPOCH_BUDGET", "1")
    data, _ = prepared
    run = train_on(monkeypatch, data, epochs=2)
    assert len(run.series()["val/score"]) == 1
    assert "test/lesion_sensitivity" not in run.series()
    skipped = next(e for e in run.events() if e["type"] == "test_skipped")
    assert skipped["reason"] == "trained 1 of 2 epochs"
    assert run.checkpoints() and any(e["type"] == "preflight" for e in run.events())


@pytest.mark.parametrize(("scores", "chosen"), [((0.1, 0.4, 0.3, 0.2), 2), ((0.0, 0.0, 0.0), 3)])
def test_the_final_detection_scores_the_weights_of_the_best_validation_score(
    store, monkeypatch, capsys, prepared, scores, chosen
):
    """Not the last epoch's, unless every epoch scored 0: then the last, and the run says so."""
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    data, _ = prepared
    given = iter(scores)

    def scripted(*args):
        # Which epoch scores best is all that matters here, so the scores are handed out.
        value = next(given)
        return {"val/loss": 1.0, "val/dice": value, "val/false_alarm_rate": 0.0, "val/score": value}

    scored = []
    score_scans = train.score_scans

    def recording(run, model, *args):
        scored.append({name: value.clone() for name, value in model.state_dict().items()})
        return score_scans(run, model, *args)

    monkeypatch.setattr(train, "evaluate", scripted)
    monkeypatch.setattr(train, "score_scans", recording)
    run = train_on(monkeypatch, data, epochs=len(scores))
    result = next(e for e in run.events() if e["type"] == "result")
    assert result["epoch"] == chosen and result["val"]["val/score"] == scores[chosen - 1]
    states = [torch.load(p, weights_only=True) for p in run.paths.checkpoints_dir.glob("*.pt")]
    kept = {state["epoch"]: state["model"] for state in states}
    (weights,) = scored
    assert all(torch.equal(weights[name], kept[chosen][name]) for name in weights)
    printed = capsys.readouterr().out
    warned = "val/score was 0 at every epoch"
    assert (warned in printed) is (max(scores) == 0)
    if max(scores) > 0:
        # The last epoch's checkpoint is kept beside the chosen one, and is not the one scored.
        assert sorted(kept) == [chosen, len(scores)]
        assert not all(torch.equal(weights[name], kept[len(scores)][name]) for name in weights)
        assert f"test scans: the weights of epoch {chosen}, chosen on val/score alone" in printed
        assert result["chosen_on"] == "val/score"
    else:
        # With every epoch at 0 none is better than another, and the first is what the tracker
        # calls the best: a model that has hardly trained. The last has at least trained, so
        # that one is scored, and the run says it was not chosen.
        assert chosen == len(scores) and 1 in kept
        (line,) = [line for line in printed.splitlines() if warned in line]
        assert f"the weights of the last epoch, {chosen}, are scored" in line
        assert "chosen on val/score alone" not in printed
        assert result["chosen_on"] == "the last epoch: val/score was 0 at every epoch"
        assert printed.index(warned) < printed.index("test 1/2 ")


def test_the_peak_inside_each_validation_lesion_is_measured():
    # While nothing passes the threshold the Dice is 0 whatever the model is learning; the
    # peak inside the lesions says whether it is on its way.
    probs = np.zeros((3, 4, 4, 4), dtype=np.float32)
    masks = np.zeros((3, 64), dtype=bool)
    probs[0, 1, 1, 1], probs[0, 3, 3, 3] = 0.3, 0.9  # the 0.9 lies outside the lesion
    masks[0, 21] = True  # voxel (1, 1, 1)
    probs[1, 0, 0, 0] = 0.7  # a lesion-free patch: no lesion, so no peak
    probs[2, 2, 2, 2], probs[2, 2, 2, 3] = 0.2, 0.6
    masks[2, 42], masks[2, 43] = True, True  # voxels (2, 2, 2) and (2, 2, 3)
    peaks = train.lesion_peaks(probs, masks, np.array([True, False, True]))
    assert peaks == pytest.approx([0.3, 0.6])


def test_each_epoch_logs_the_lesions_peak_and_the_output_bias(store, monkeypatch, prepared):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    data, _ = prepared
    run = train_on(monkeypatch, data, epochs=2, prior=0.2)
    series = run.series()
    peaks = [value for _, _, value in series["val/lesion_peak"]]
    assert len(peaks) == 2 and all(0.0 <= peak <= 1.0 for peak in peaks)
    biases = [value for _, _, value in series["model/head_bias"]]
    # After training, so near the start it was given and no longer exactly on it.
    assert len(biases) == 2 and biases[0] != pytest.approx(math.log(0.2 / 0.8), abs=1e-9)
    assert biases[0] == pytest.approx(math.log(0.2 / 0.8), abs=0.5)
    declarations = run.declarations()
    assert declarations["metrics"]["val/lesion_peak"]["direction"] == "max"
    assert declarations["primary"] == "val/score"


def test_training_refuses_prepared_data_that_mixes_subjects(store, monkeypatch, prepared, tmp_path):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    source, meta = prepared
    broken = tmp_path / "broken"
    shutil.copytree(source, broken)
    meta = json.loads((broken / "meta.json").read_text("utf-8"))
    meta["test_files"][0]["subject"] = meta["subjects"]["train"][0]
    (broken / "meta.json").write_text(json.dumps(meta), "utf-8")
    with pytest.raises(ValueError, match="both the train and test"):
        train_on(monkeypatch, broken, epochs=1)


def test_the_blocks_and_the_whole_validation_scans_are_checked_like_the_patches(
    prepared_val, tmp_path
):
    source, meta = prepared_val
    assert set(train.load_prepared(source)["block_subject"]) <= set(meta["subjects"]["train"])
    broken = tmp_path / "broken"
    shutil.copytree(source, broken)
    arrays = _arrays(source / "patches.npz")
    # A lesion block of someone whose patches measure the epochs.
    moved = arrays["block_subject"].copy()
    moved[0] = meta["subjects"]["val"][0]
    np.savez(broken / "patches.npz", **{**arrays, "block_subject": moved})
    with pytest.raises(ValueError, match="both the train and val"):
        train.load_prepared(broken)
    # No lesion to cut a crop from: every epoch would be lesion-free.
    empty = {name: arrays[name][:0] for name in arrays if name.startswith("block")}
    np.savez(broken / "patches.npz", **{**arrays, **empty})
    with pytest.raises(ValueError, match="needs a lesion block and a lesion-free patch"):
        train.load_prepared(broken)
    # A lesion-free training patch with a lesion voxel marked: training gives every such
    # patch an empty mask without reading the stored one, and would teach that lesion away.
    pool = np.flatnonzero((arrays["split"] == "train") & ~arrays["positive"])
    marked = arrays["masks"].copy()
    assert not marked[pool].any()
    marked[pool[-1], 3] = 0x10
    np.savez(broken / "patches.npz", **{**arrays, "masks": marked})
    with pytest.raises(ValueError, match="1 lesion-free training patch.* lesion voxels marked"):
        train.load_prepared(broken)
    # A whole validation scan, scored at the end, of someone who is trained on.
    np.savez(broken / "patches.npz", **arrays)
    changed = json.loads((broken / "meta.json").read_text("utf-8"))
    changed["val_files"][0]["subject"] = meta["subjects"]["train"][0]
    (broken / "meta.json").write_text(json.dumps(changed), "utf-8")
    with pytest.raises(ValueError, match="both the train and val"):
        train.load_prepared(broken)


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"aggregate": "median"}, "aggregate must be one of mean, centre"),
        ({"prior": 0}, "prior must lie between 0 and 1, neither included, not 0.0"),
        ({"prior": 1.0}, "prior must lie between 0 and 1"),
        ({"positives": 0}, "positives must be 1 or more"),
    ],
)
def test_training_refuses_a_bad_setting_before_it_reads_any_data(
    store, monkeypatch, tmp_path, setting, message
):
    # The aggregate is first used after the last epoch, and a mistyped one must not cost the
    # epochs; no folder is prepared here, so reading one would be another error.
    monkeypatch.setenv("TT_BACKEND", "cpu")
    with pytest.raises(ValueError, match=message):
        train_on(monkeypatch, tmp_path / "nothing-prepared", **setting)


@pytest.mark.parametrize(
    ("script", "folder"),
    [("train", "prepared"), ("score", "prepared"), ("score", "prepared_scans")],
)
def test_a_folder_prepared_in_the_old_format_is_refused_with_what_to_do(
    store, monkeypatch, tmp_path, request, script, folder
):
    # A folder of fixed lesion patches, from before the blocks: nothing in it to cut crops
    # from. Its whole scans are as they were, and score.py refuses it all the same.
    monkeypatch.setenv("TT_BACKEND", "cpu")
    source, _ = request.getfixturevalue(folder)
    old = tmp_path / "old"
    shutil.copytree(source, old)
    meta = json.loads((old / "meta.json").read_text("utf-8"))
    assert meta["format"] == 2
    (old / "meta.json").write_text(json.dumps({**meta, "format": 1}), "utf-8")
    predicted = []
    monkeypatch.setattr(train, "sliding_window", lambda *a, **k: predicted.append(a))
    with pytest.raises(ValueError, match="format 1, this script reads 2: prepare the data again"):
        if script == "train":
            train_on(monkeypatch, old, epochs=1)
        else:
            score_on(monkeypatch, old, _checkpoint(tmp_path / "weights.pt"))
    assert predicted == []


# --- scoring saved weights again ----------------------------------------------------------


def score_on(monkeypatch, data: Path, weights: Path, **overrides) -> RunReader:
    names = ("eval_batch_size", "amp", "threads", "min_voxels")
    settings = {**{name: TINY_TRAIN[name] for name in names}, **overrides}
    arguments = [f"weights={weights}", f"data={data}", *(f"{k}={v}" for k, v in settings.items())]
    monkeypatch.setattr(sys, "argv", ["score.py", *arguments])
    score.main()
    return newest()


def _values(reader: RunReader, prefix: str) -> dict[str, list[float]]:
    series = reader.series()
    return {name: [v for _, _, v in series[name]] for name in series if name.startswith(prefix)}


def _checkpoint(path: Path, base: int = 4, levels: int = 2) -> Path:
    """A checkpoint with what train.py puts in one, of a model that has learnt nothing."""
    torch.manual_seed(0)
    state = {"model": train.UNet3d(base=base, levels=levels).state_dict(), "epoch": 3, "step": 12}
    torch.save({**state, "val": {"val/score": 0.25}}, path)
    return path


def _chosen_weights(trained: RunReader) -> Path:
    """The checkpoint of the epoch a finished run chose for its test."""
    result = next(e for e in trained.events() if e["type"] == "result")
    return next(
        path
        for path in trained.paths.checkpoints_dir.glob("*.pt")
        if torch.load(path, weights_only=True)["epoch"] == result["epoch"]
    )


def _subjects(reader: RunReader, split: str = "test") -> list[dict]:
    saved = reader.paths.artifacts_dir / f"{split}_subjects.json"
    return json.loads(saved.read_text("utf-8"))["subjects"]


# The figures the detection over whole scans logs for a split, by their bare names.
SCAN_FIGURES = (
    "lesion_sensitivity",
    "subject_sensitivity",
    "fp_per_subject",
    "subject_auc",
    "subjects",
    "lesions",
    "patients",
    "patients_below_threshold",
    "controls_below_threshold",
)


def _scan_figures(reader: RunReader, split: str) -> dict[str, list[float]]:
    """What a run logged of one split's whole scans; a training run logs its patches too."""
    logged = _values(reader, f"{split}/")
    return {name: logged[name] for name in logged if name.split("/", 1)[1] in SCAN_FIGURES}


@pytest.mark.parametrize(("aggregate", "val_scans"), [("mean", False), ("centre", True)])
def test_scoring_a_runs_chosen_weights_repeats_the_figures_the_run_logged(
    store, tmp_path, monkeypatch, request, aggregate, val_scans
):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    # With the validation scans kept whole, a training run scores them at its end as score.py
    # does, before the test scans; without them it scores the test scans alone.
    data, meta = request.getfixturevalue("prepared_val" if val_scans else "prepared")
    splits = ["val", "test"] if val_scans else ["test"]
    scans = sum(len(meta[f"{split}_files"]) for split in splits)
    used = []
    sliding_window = train.sliding_window

    def recording(*args, **kwargs):
        used.append(args[6] if len(args) > 6 else kwargs.get("aggregate", "mean"))
        return sliding_window(*args, **kwargs)

    monkeypatch.setattr(train, "sliding_window", recording)
    # Left out for "centre", so that the default is what a run without the setting scores
    # with; "mean" is asked for by name and must still repeat its run.
    asked = {} if aggregate == "centre" else {"aggregate": aggregate}
    # Not the default, and not told to score.py, which takes the bias from the weights.
    trained = train_on(monkeypatch, data, epochs=2, prior=0.3, **asked)
    assert used == [aggregate] * scans
    result = next(e for e in trained.events() if e["type"] == "result")
    assert result["aggregate"] == aggregate
    weights = _chosen_weights(trained)

    scored = score_on(monkeypatch, data, weights, source_run=trained.id, **asked)
    assert scored.id != trained.id and scored.status()["state"] == "finished"
    assert used == [aggregate] * 2 * scans
    artefacts = {a["file"]: a for a in scored.artifacts()}
    shapes = {record["scan"]: record["shape"] for record in meta["scans"]}
    for split in splits:
        # The property that makes a second scoring worth anything: with the run's own
        # settings it gives the run's own figures, to the last digit, and the same record
        # of every scan.
        assert _scan_figures(scored, split) == _scan_figures(trained, split)
        assert len(_scan_figures(scored, split)) == 9
        saved = [
            json.loads((run.paths.artifacts_dir / f"{split}_subjects.json").read_text("utf-8"))
            for run in (scored, trained)
        ]
        assert saved[0] == saved[1]
        assert saved[0]["aggregate"] == aggregate and saved[0]["chosen_epoch"] == result["epoch"]
        # What produced the regions, and the size of the scan they lie in, beside the keys
        # that were there before.
        produced_by = {name: saved[0][name] for name in saved[0] if name != "subjects"}
        assert produced_by == {
            "chosen_epoch": result["epoch"],
            "aggregate": aggregate,
            "threshold": 0.5,
            "min_voxels": TINY_TRAIN["min_voxels"],
            "connectivity": 26,
            "overlap": 0.5,
        }
        recorded = [scan for subject in saved[0]["subjects"] for scan in subject["scans"]]
        assert len(recorded) == len(meta[f"{split}_files"]) == 2
        for scan in recorded:
            assert scan["shape"] == shapes[scan["scan"]] and len(scan["shape"]) == 3
            assert {"lesions", "detected", "false_positives", "max_prob", "candidates"} <= set(scan)
        assert artefacts[f"{split}_subjects.json"]["kind"] == "predictions"
    assert artefacts["score.py"]["kind"] == artefacts["train.py"]["kind"] == "source"
    # train.py imports prepare.py, so a scoring loads it too and keeps it with the others.
    assert artefacts["prepare.py"]["kind"] == "source"
    assert "prepared-meta.json" in artefacts
    declarations = scored.declarations()
    assert declarations["task"] == "detection"
    assert declarations["metrics"]["test/fp_per_subject"]["direction"] == "min"
    trained_artefacts = {a["file"] for a in trained.artifacts()}
    if val_scans:
        # The run's own primary metric stays the patches' score; score.py's is the scans'.
        assert trained.declarations()["primary"] == "val/score"
        assert declarations["primary"] == "val/lesion_sensitivity"
        assert (
            result["val_scans"]
            == next(e for e in scored.events() if e["type"] == "result")["val_scans"]
        )
        assert result["val_scans"]["lesions"] == 1.0
    else:
        # This folder has no whole validation scans: none is scored and no metric leads.
        assert not _values(scored, "val/") and "val_subjects.json" not in artefacts
        assert not _scan_figures(trained, "val") and "val_subjects.json" not in trained_artefacts
        assert "val/lesion_sensitivity" not in trained.declarations()["metrics"]
        assert declarations["primary"] is None and "val_scans" not in result
    events = scored.events()
    recorded = next(e for e in events if e["type"] == "weights")
    assert recorded["sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    assert recorded["source_run"] == trained.id and recorded["epoch"] == result["epoch"]
    assert recorded["val"] == result["val"] and recorded["val"]["val/score"] >= 0
    assert (recorded["base"], recorded["levels"]) == (TINY_TRAIN["base"], TINY_TRAIN["levels"])
    again = next(e for e in events if e["type"] == "result")
    assert again["aggregate"] == aggregate and again["weights_sha256"] == recorded["sha256"]
    assert again["lesion_sensitivity"] == result["lesion_sensitivity"]
    assert "base" not in scored.config() and "epochs" not in scored.config()
    bundles = tmp_path / "bundles"
    bundles.mkdir()
    assert cli.main(job.export_arguments(scored.id, bundles)) == 0


def test_scoring_reads_the_width_from_the_weights_and_takes_validation_scans_where_kept(
    store, tmp_path, monkeypatch, prepared_scans
):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    data, meta = prepared_scans
    # Neither the width nor the depth that score.py's or train.py's settings would give.
    weights = _checkpoint(tmp_path / "other.pt", base=6, levels=1)
    assert score.model_shape(torch.load(weights, weights_only=True)["model"]) == (6, 1)
    assert score.model_shape(train.UNet3d(base=8, levels=3).state_dict()) == (8, 3)
    with pytest.raises(ValueError, match="not those of this example"):
        score.model_shape({"layer.weight": torch.zeros(2, 2)})

    scored = score_on(monkeypatch, data, weights, aggregate="centre")
    recorded = next(e for e in scored.events() if e["type"] == "weights")
    assert (recorded["base"], recorded["levels"], recorded["epoch"]) == (6, 1, 3)
    assert recorded["source_run"] == "" and recorded["val"] == {"val/score": 0.25}
    figures = {**_values(scored, "val/"), **_values(scored, "test/")}
    assert len(figures) == 18 and all(len(points) == 1 for points in figures.values())
    assert figures["val/subjects"] == [2.0] and figures["val/lesions"] == [1.0]
    assert figures["test/subjects"] == [2.0] and figures["test/patients"] == [1.0]
    artefacts = {a["file"]: a for a in scored.artifacts()}
    for split in ("val", "test"):
        assert artefacts[f"{split}_subjects.json"]["kind"] == "predictions"
        saved = json.loads(
            (scored.paths.artifacts_dir / f"{split}_subjects.json").read_text("utf-8")
        )
        assert saved["aggregate"] == "centre" and saved["chosen_epoch"] == 3
        assert sorted(s["subject"] for s in saved["subjects"]) == meta["subjects"][split]
    declarations = scored.declarations()
    # A choice between the aggregates is made on the validation scans, so they lead.
    assert declarations["primary"] == "val/lesion_sensitivity"
    assert declarations["metrics"]["val/fp_per_subject"] == {
        **declarations["metrics"]["test/fp_per_subject"],
        "split": "val",
    }
    result = next(e for e in scored.events() if e["type"] == "result")
    assert result["val_scans"]["subjects"] == 2.0 and result["subjects"] == 2.0


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"weights": "missing.pt"}, FileNotFoundError, "not a file"),
        ({"weights": ""}, FileNotFoundError, "not a file"),
        ({"aggregate": "median"}, ValueError, "aggregate must be one of mean, centre"),
    ],
)
def test_scoring_refuses_weights_that_are_not_there_and_an_unknown_aggregate(
    store, tmp_path, monkeypatch, prepared, arguments, error, message
):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    data, _ = prepared
    weights = tmp_path / arguments.pop("weights", "weights.pt")
    with pytest.raises(error, match=message):
        score_on(monkeypatch, data, weights, **arguments)


def test_scoring_under_mixed_precision_repeats_a_run_that_trained_under_it(
    store, monkeypatch, prepared
):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    data, _ = prepared
    # On the processor autocast is bfloat16, which is enough to tell the two paths apart.
    trained = train_on(monkeypatch, data, epochs=2, amp=True)
    assert not [e for e in trained.events() if e["type"] == "amp_unavailable"]
    weights = _chosen_weights(trained)
    as_trained = score_on(monkeypatch, data, weights, amp=True)
    assert not [e for e in as_trained.events() if e["type"] == "amp_unavailable"]
    assert _values(as_trained, "test/") == _values(trained, "test/")
    assert _subjects(as_trained) == _subjects(trained)
    # In full precision the same weights give other probabilities: a scoring that left the
    # setting out, or one that always took it, would agree with the wrong one of the two.
    full = score_on(monkeypatch, data, weights, amp=False)
    highest = [
        [scan["max_prob"] for subject in _subjects(run) for scan in subject["scans"]]
        for run in (as_trained, full)
    ]
    assert len(highest[0]) == len(highest[1]) == 2
    assert all(a != b for a, b in zip(*highest, strict=True))


def test_scoring_counts_with_the_threshold_it_was_given(store, monkeypatch, prepared):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    data, _ = prepared
    threshold = 0.9
    # A model that starts by answering 0.5 everywhere ends two short epochs between the two
    # thresholds; from the low default it would end them under both.
    trained = train_on(monkeypatch, data, epochs=2, threshold=threshold, prior=0.5)
    scored = score_on(monkeypatch, data, _chosen_weights(trained), threshold=threshold)
    figures = _values(scored, "test/")
    assert figures == _values(trained, "test/")
    assert _subjects(scored) == _subjects(trained)
    # The comparison bites only if the two thresholds part these subjects, so that is held
    # too: figures taken at train.py's own threshold would be other figures.
    at_default = train.detection_metrics(_subjects(scored), train.DEFAULTS["threshold"])
    at_given = train.detection_metrics(_subjects(scored), threshold)
    for name in ("test/patients_below_threshold", "test/controls_below_threshold"):
        assert figures[name] == [at_given[name]] != [at_default[name]]


@pytest.mark.parametrize(
    ("moved", "onto", "sides"),
    [("val_files", "test", "test and val"), ("test_files", "train", "test and train")],
)
def test_scoring_refuses_scans_of_a_subject_who_is_on_another_side(
    store, tmp_path, monkeypatch, prepared_scans, moved, onto, sides
):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    source, _ = prepared_scans
    broken = tmp_path / "broken"
    shutil.copytree(source, broken)
    meta = json.loads((broken / "meta.json").read_text("utf-8"))
    meta[moved][0]["subject"] = meta["subjects"][onto][0]
    (broken / "meta.json").write_text(json.dumps(meta), "utf-8")
    predicted = []
    monkeypatch.setattr(train, "sliding_window", lambda *a, **k: predicted.append(a))
    with pytest.raises(ValueError, match=f"both the {sides} sides"):
        score_on(monkeypatch, broken, _checkpoint(tmp_path / "weights.pt"))
    assert predicted == []


def test_a_look_at_saved_weights_says_what_they_are_and_starts_no_run(
    store, tmp_path, monkeypatch, capsys
):
    weights = _checkpoint(tmp_path / "weights.pt", base=6, levels=1)
    line = score.probe(weights)
    # One line, with what tells this checkpoint from the run's other one: a run keeps the
    # last epoch's file and the best one, and the files are named only by their step.
    assert line == "epoch 3, step 12, 6 channels, 1 poolings, val/score 0.25"
    state = torch.load(weights, weights_only=True)
    # As train.py saves it: every validation figure, and its speed among them.
    state["val"] = {"val/score": 0.125, "train/patches_per_s": 20.0, "val/dice": 0.5}
    torch.save(state, tmp_path / "full.pt")
    assert score.probe(tmp_path / "full.pt").endswith("poolings, val/dice 0.5, val/score 0.125")
    torch.save({key: value for key, value in state.items() if key != "val"}, tmp_path / "bare.pt")
    assert score.probe(tmp_path / "bare.pt").endswith("poolings, no validation figures")
    monkeypatch.setattr(sys, "argv", ["score.py", "--probe", str(weights)])
    capsys.readouterr()
    score.main()
    assert capsys.readouterr().out == line + "\n"
    assert list_runs() == []
    monkeypatch.setattr(sys, "argv", ["score.py", "--probe"])
    with pytest.raises(SystemExit, match="--probe takes one file"):
        score.main()


def test_a_look_at_saved_weights_refuses_what_score_could_not_load(tmp_path):
    import pickle

    state = torch.load(_checkpoint(tmp_path / "good.pt"), weights_only=True)
    # The first layer alone gives a width and a depth; the rest must be there as well.
    partial = tmp_path / "partial.pt"
    first = "down.0.block.0.weight"
    torch.save({**state, "model": {first: state["model"][first]}}, partial)
    with pytest.raises(RuntimeError, match="Missing key"):
        score.probe(partial)
    for name, content in (("bare.pt", state["model"]), ("list.pt", [1, 2])):
        torch.save(content, tmp_path / name)
        with pytest.raises(ValueError, match="holds no model"):
            score.probe(tmp_path / name)
    other = tmp_path / "other.pt"
    torch.save({**state, "model": {"layer.weight": torch.zeros(2, 2)}}, other)
    with pytest.raises(ValueError, match="not those of this example"):
        score.probe(other)
    # A file that needs more than tensors and plain values is never unpickled.
    unsafe = tmp_path / "unsafe.pt"
    torch.save({**state, "made_by": Path("somewhere")}, unsafe)
    with pytest.raises(pickle.UnpicklingError, match="not a weights-only checkpoint"):
        score.probe(unsafe)


def test_prepare_and_score_through_the_launchers_commands(
    store, tmp_path, monkeypatch, bucket_files, capsys
):
    """The command lines job.py gives score.py and prepare.py, against the stand-in bucket."""
    files, _ = bucket_files
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setattr(prepare.time, "sleep", no_sleep)
    weights = _checkpoint(tmp_path / "weights.pt")
    run_id = "20260101-000000-abcd"
    settings = job.load_settings(
        {
            "root": str(tmp_path / "colab"),
            "quick": True,
            "prepare_options": TINY_PREPARE,
            "score": {"weights": str(weights), "source_run": run_id},
        }
    )
    # In the job's order: the look at the weights comes before any data is fetched.
    monkeypatch.setattr(sys, "argv", job.probe_arguments(settings))
    score.main()
    assert capsys.readouterr().out.startswith("epoch 3, step 12, 4 channels, 2 poolings")
    assert not settings.prepared.exists() and list_runs() == []

    prepare_args = job.prepare_arguments(settings)
    assert prepare_args[0] == "prepare.py" and "--download" in prepare_args
    meta = prepare.main(prepare_args[1:], opener=FakeBucket(files))
    assert meta["scans_only"] is True and not (settings.prepared / "patches.npz").exists()
    assert len({s for split in meta["subjects"].values() for s in split}) == 6

    assert settings.score["aggregates"] == ["mean", "centre"]
    for aggregate in settings.score["aggregates"]:
        score_args = job.score_arguments(settings, aggregate)
        assert score_args[:3] == ["score.py", f"weights={weights}", f"data={settings.prepared}"]
        monkeypatch.setattr(sys, "argv", score_args)
        score.main()
        run = newest()
        assert run.status()["state"] == "finished"
        # The settings name a CUDA machine, so the job asks for mixed precision as it does
        # for training; here the processor gives it.
        assert run.config()["aggregate"] == aggregate and run.config()["amp"] is True
        assert not [e for e in run.events() if e["type"] == "amp_unavailable"]
        recorded = next(e for e in run.events() if e["type"] == "weights")
        assert (recorded["source_run"], recorded["epoch"], recorded["step"]) == (run_id, 3, 12)
        assert recorded["sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
        figures = {**_values(run, "val/"), **_values(run, "test/")}
        assert len(figures) == 18 and all(len(points) == 1 for points in figures.values())
        for split in ("val", "test"):
            saved = json.loads(
                (run.paths.artifacts_dir / f"{split}_subjects.json").read_text("utf-8")
            )
            assert saved["aggregate"] == aggregate
            assert sorted(s["subject"] for s in saved["subjects"]) == meta["subjects"][split]
        assert run.declarations()["primary"] == "val/lesion_sensitivity"
    assert len(list_runs()) == 2


# --- the remote job and the launcher ------------------------------------------------------


def test_the_remote_job_fills_in_quick_and_full_settings():
    full = job.load_settings({"root": "/r"})
    assert (full.epochs, full.limit, full.base, full.seeds) == (40, 0, 16, [0])
    assert "--limit" not in job.prepare_arguments(full)
    # A training run scores the whole validation scans at its end, so they are kept whole;
    # the patches are still cut, which --scans-only would leave out.
    assert job.prepare_arguments(full)[-2:] == ["--download", "--val-scans"]
    quick = job.load_settings({"root": "/r", "quick": True, "seeds": [1, 2], "epochs": 5})
    assert (quick.epochs, quick.limit, quick.base) == (5, 6, 8)
    assert job.prepare_arguments(quick)[-3:] == ["--limit", "6", "--val-scans"]
    assert "--scans-only" not in job.prepare_arguments(quick)
    assert job.train_arguments(quick, 2) == [
        "train.py",
        f"data={Path('/r') / 'prepared'}",
        "seed=2",
        "epochs=5",
        "base=8",
        "amp=true",
    ]
    assert full.tt_home == Path("/r") / "work" / "tt_home"
    assert job.run_name(2) == "lausanne-seed2"


def test_the_remote_job_refuses_an_archive_that_leads_outside(tmp_path):
    archive = tmp_path / "example.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("examples/lausanne_mra/train.py", "")
        handle.writestr("../outside.py", "")
    with pytest.raises(job.StepFailed, match="unsafe entry"):
        job.unpack_example(archive, tmp_path / "dest")
    assert not (tmp_path / "outside.py").exists()
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as handle:
        handle.writestr("examples/lausanne_mra/train.py", "")
    assert job.unpack_example(good, tmp_path / "dest").name == "lausanne_mra"


@pytest.mark.parametrize("dirty", [True, False, None])
def test_the_remote_job_passes_checkout_settings_to_each_run(tmp_path, monkeypatch, dirty):
    commit = "a" * 40
    config = tmp_path / "config.json"
    archive = tmp_path / "example.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("examples/lausanne_mra/train.py", "")
    settings = {"root": str(tmp_path), "example_zip": str(archive), "seeds": [0, 2]}
    expected = (None, None)
    if dirty is not None:
        settings.update(git_commit=commit, git_dirty=dirty)
        expected = (commit, str(dirty).lower())
    config.write_text(json.dumps(settings), encoding="utf-8", newline="\n")
    monkeypatch.setattr(sys, "argv", ["job.py", "--config", str(config)])
    monkeypatch.setenv("REAPOCH_LAUNCH_GIT_COMMIT", "b" * 40)
    monkeypatch.setenv("REAPOCH_LAUNCH_GIT_DIRTY", "true")
    recorded = []

    def checked(cmd, env, cwd=None):
        if "prepare.py" in cmd:
            meta = tmp_path / "prepared" / "meta.json"
            meta.parent.mkdir()
            meta.write_text('{"counts": {}}', encoding="utf-8", newline="\n")
        if cmd[3:4] == ["run"]:
            recorded.append(
                (env.get("REAPOCH_LAUNCH_GIT_COMMIT"), env.get("REAPOCH_LAUNCH_GIT_DIRTY"))
            )
        return ["stand-in"]

    monkeypatch.setattr(job, "_checked", checked)
    assert job.main() == 0
    assert recorded == [expected, expected]


def test_the_remote_job_takes_settings_for_scoring_and_refuses_bad_ones():
    settings = job.load_settings(
        {
            "root": "/r",
            "quick": True,
            "score": {"weights": "/r/weights.pt", "source_run": "20260101-000000-abcd"},
        }
    )
    assert settings.score == {
        "weights": "/r/weights.pt",
        "source_run": "20260101-000000-abcd",
        "sha256": "",
        "aggregates": ["mean", "centre"],
    }
    # job.py cannot import train.py (it has no torch yet), so it names the aggregates itself.
    assert job.AGGREGATES == train.AGGREGATES
    assert job.prepare_arguments(settings)[-3:] == ["--limit", "6", "--scans-only"]
    assert "--val-scans" not in job.prepare_arguments(settings)
    assert job.score_arguments(settings, "centre") == [
        "score.py",
        "weights=/r/weights.pt",
        f"data={Path('/r') / 'prepared'}",
        "aggregate=centre",
        "source_run=20260101-000000-abcd",
        "amp=true",
    ]
    assert job.probe_arguments(settings) == ["score.py", "--probe", "/r/weights.pt"]
    # A quick pass and a full one both land in the store at home: runs of one name there
    # could not be told apart by it, and `tt compare` refuses a name two runs share.
    assert job.score_name("centre") == "lausanne-score-centre"
    assert job.score_name("centre", quick=True) == "lausanne-score-quick-centre"
    digest = hashlib.sha256(b"saved weights").hexdigest()
    one = {"weights": "w.pt", "aggregates": ["centre"], "sha256": digest}
    cpu = job.load_settings({"root": "/r", "backend": "cpu", "score": one})
    assert cpu.score["aggregates"] == ["centre"] and cpu.score["source_run"] == ""
    assert cpu.score["sha256"] == digest
    assert job.score_arguments(cpu, "centre") == [
        "score.py",
        "weights=w.pt",
        f"data={Path('/r') / 'prepared'}",
        "aggregate=centre",
    ]
    training = job.load_settings({"root": "/r", "score": None})
    assert training.score is None and "--scans-only" not in job.prepare_arguments(training)
    for bad, message in (
        ({}, "score.weights"),
        ({"weights": " "}, "score.weights"),
        ({"weights": 3}, "score.weights"),
        ("weights.pt", "must be an object"),
        ({"weights": "w.pt", "aggregates": ["mean", "median"]}, "'median' is not one of"),
        ({"weights": "w.pt", "aggregates": []}, "one or more of: mean, centre"),
        ({"weights": "w.pt", "aggregates": "centre"}, "one or more of: mean, centre"),
        ({"weights": "w.pt", "aggregates": ["mean", "mean"]}, "twice"),
        ({"weights": "w.pt", "sha256": "abc123"}, "score.sha256"),
        ({"weights": "w.pt", "sha256": "Z" * 64}, "score.sha256"),
        ({"weights": "w.pt", "sha256": 7}, "score.sha256"),
    ):
        with pytest.raises(ValueError, match=message):
            job.load_settings({"root": "/r", "score": bad})


def test_the_remote_job_scores_once_for_each_aggregate_and_trains_nothing(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    archive = tmp_path / "example.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("examples/lausanne_mra/train.py", "")
        handle.writestr("examples/lausanne_mra/score.py", "")
    # No digest came with these settings, as from a driver older than the check: the file
    # is still looked at.
    (tmp_path / "weights.pt").write_bytes(b"saved weights")
    settings = {
        "root": str(tmp_path),
        "example_zip": str(archive),
        "seeds": [0, 1],
        "score": {"weights": str(tmp_path / "weights.pt"), "source_run": "20260101-000000-abcd"},
    }
    config.write_text(json.dumps(settings), encoding="utf-8", newline="\n")
    monkeypatch.setattr(sys, "argv", ["job.py", "--config", str(config)])
    commands = []

    def checked(cmd, env, cwd=None):
        commands.append(cmd)
        if "prepare.py" in cmd:
            meta = tmp_path / "prepared" / "meta.json"
            meta.parent.mkdir()
            meta.write_text('{"counts": {}}', encoding="utf-8", newline="\n")
        return ["stand-in"]

    monkeypatch.setattr(job, "_checked", checked)
    assert job.main() == 0
    with zipfile.ZipFile(tmp_path / "results.zip") as results:
        summary = json.loads(results.read("summary.json"))
    assert [step["name"] for step in summary["steps"]] == [
        "install",
        "unpack",
        "weights",
        "prepare",
        "score mean",
        "score centre",
        "export",
    ]
    assert summary["passed"] and summary["settings"]["score"]["aggregates"] == ["mean", "centre"]
    assert not any("train.py" in cmd for cmd in commands)
    (prepared_with,) = [cmd for cmd in commands if "prepare.py" in cmd]
    assert prepared_with[-1] == "--scans-only"
    (looked,) = [cmd for cmd in commands if "--probe" in cmd]
    assert looked[1:] == job.probe_arguments(job.load_settings(settings))
    # Before the download and the resampling, which are what a bad file would waste.
    assert commands.index(looked) < commands.index(prepared_with)
    runs = [cmd for cmd in commands if cmd[3:4] == ["run"]]
    assert [cmd[cmd.index("--name") + 1] for cmd in runs] == [
        "lausanne-score-mean",
        "lausanne-score-centre",
    ]
    for cmd, aggregate in zip(runs, ("mean", "centre"), strict=True):
        script = cmd[cmd.index("--") + 2 :]
        assert script == job.score_arguments(job.load_settings(settings), aggregate)
        assert f"aggregate={aggregate}" in script and cmd[cmd.index("--backend") + 1] == "cuda"
    exported = [cmd[4] for cmd in commands if cmd[3:4] == ["export"]]
    assert exported == ["lausanne-score-mean", "lausanne-score-centre"]
    order = [commands.index(cmd) for cmd in (prepared_with, runs[0], runs[1])]
    assert order == sorted(order) and order[-1] < min(
        commands.index(cmd) for cmd in commands if cmd[3:4] == ["export"]
    )
    # An archive without score.py stops the job at once, before the data is fetched for it.
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("examples/lausanne_mra/train.py", "")
    settings["root"] = str(tmp_path / "again")
    config.write_text(json.dumps(settings), encoding="utf-8", newline="\n")
    commands.clear()
    assert job.main() == 1
    assert not any("prepare.py" in cmd or cmd[3:4] == ["run"] for cmd in commands)
    with zipfile.ZipFile(tmp_path / "again" / "results.zip") as results:
        failed = [s for s in json.loads(results.read("summary.json"))["steps"] if not s["passed"]]
    assert [s["name"] for s in failed] == ["unpack"]
    assert "score.py is not in" in failed[0]["failure"]


def _score_job(tmp_path: Path, monkeypatch, weights: Path, **settings) -> tuple[int, dict, list]:
    """job.py in score mode: its look at the weights is real, every other command a stand-in."""
    root = tmp_path / "colab"
    root.mkdir()
    archive = root / "example.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        # As the driver packs them: score.py imports train.py, which imports prepare.py for
        # the rule the two share, which imports the reader of the images.
        for name in ("train.py", "score.py", "prepare.py", "nifti1.py"):
            handle.write(EXAMPLE_DIR / name, f"{job.EXAMPLE}/{name}")
    config = root / "config.json"
    raw = {"root": str(root), "example_zip": str(archive), "backend": "cpu", **settings}
    raw["score"] = {"weights": str(weights), **raw.get("score", {})}
    config.write_text(json.dumps(raw), encoding="utf-8", newline="\n")
    monkeypatch.setattr(sys, "argv", ["job.py", "--config", str(config)])
    commands = []
    really = job._checked

    def checked(cmd, env, cwd=None):
        commands.append(cmd)
        if "--probe" in cmd:
            return really(cmd, env, cwd)
        if "prepare.py" in cmd:
            meta = root / "prepared" / "meta.json"
            meta.parent.mkdir()
            meta.write_text('{"counts": {}}', encoding="utf-8", newline="\n")
        return ["stand-in"]

    monkeypatch.setattr(job, "_checked", checked)
    code = job.main()
    # Written and readable whatever happened: it is how the driver learns of a failure.
    with zipfile.ZipFile(root / "results.zip") as results:
        summary = json.loads(results.read("summary.json"))
    return code, summary, commands


@pytest.mark.parametrize("fault", ["missing", "damaged", "not a checkpoint"])
def test_the_remote_job_stops_at_weights_it_cannot_score_before_any_data_is_fetched(
    tmp_path, monkeypatch, fault
):
    # The file is first needed after the download and the resampling. On a paid machine a
    # wrong one must be found before them, not after.
    weights = tmp_path / "weights.pt"
    sent = {}
    if fault == "damaged":
        _checkpoint(weights)
        sent["sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
        weights.write_bytes(weights.read_bytes()[:-1])
    elif fault == "not a checkpoint":
        weights.write_bytes(b"saved weights")
        sent["sha256"] = hashlib.sha256(b"saved weights").hexdigest()
    code, summary, commands = _score_job(tmp_path, monkeypatch, weights, score=sent)
    assert code == 1 and summary["passed"] is False
    assert [step["name"] for step in summary["steps"]] == ["install", "unpack", "weights"]
    assert [step["passed"] for step in summary["steps"]] == [True, True, False]
    assert not any("prepare.py" in cmd or cmd[3:4] in (["run"], ["export"]) for cmd in commands)
    failure = summary["steps"][-1]["failure"]
    looked = [cmd for cmd in commands if "--probe" in cmd]
    if fault == "missing":
        assert "weights.pt is not there" in failure and not looked
    elif fault == "damaged":
        # Both digests, so that the log says which file arrived.
        assert sent["sha256"] in failure and "not the file that was sent" in failure
        assert hashlib.sha256(weights.read_bytes()).hexdigest() in failure and not looked
    else:
        assert len(looked) == 1 and "exit 1" in failure
        assert any("Error" in line for line in summary["steps"][-1]["tail"])


def test_the_remote_job_looks_at_the_weights_first_and_says_which_epoch_they_are(
    tmp_path, monkeypatch
):
    weights = _checkpoint(tmp_path / "weights.pt")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    code, summary, commands = _score_job(
        tmp_path, monkeypatch, weights, quick=True, score={"sha256": digest}
    )
    assert code == 0 and summary["passed"] is True
    steps = {step["name"]: step for step in summary["steps"]}
    assert list(steps) == [
        "install",
        "unpack",
        "weights",
        "prepare",
        "score mean",
        "score centre",
        "export",
    ]
    # The epoch is what tells a run's best checkpoint from its last, so the step says it.
    assert steps["weights"]["detail"] == score.probe(weights)
    assert steps["weights"]["detail"].startswith("epoch 3, step 12, 4 channels, 2 poolings")
    assert summary["settings"]["score"]["sha256"] == digest
    looked, prepared_with = (
        next(i for i, cmd in enumerate(commands) if word in cmd)
        for word in ("--probe", "prepare.py")
    )
    assert looked < prepared_with
    # A quick pass names its runs apart from a full one's.
    runs = [cmd[cmd.index("--name") + 1] for cmd in commands if cmd[3:4] == ["run"]]
    assert runs == ["lausanne-score-quick-mean", "lausanne-score-quick-centre"]
    assert runs == [job.score_name(a, quick=True) for a in job.AGGREGATES]


FAKE_COLAB = """#!/usr/bin/env bash
echo "colab $*" >> "$FAKE_LOG"
case "$1" in
    new) [[ -z "${FAKE_NEW_FAIL:-}" ]] || exit 4 ;;
    upload)
        case "${@: -1}" in
            */config.json) cp "${@: -2:1}" "$FAKE_SETTINGS" ;;
            */example.zip) cp "${@: -2:1}" "$FAKE_SETTINGS.example.zip" ;;
            */weights.pt) cp "${@: -2:1}" "$FAKE_SETTINGS.weights.pt" ;;
        esac ;;
    exec)
        if [[ "$*" == *" -f "* ]]; then
            # A real job outlasts the start of the follower; one that ended first would have
            # the follower stopped before it had logged its call.
            for _ in $(seq 100); do
                if grep -q -- "--follow" "$FAKE_LOG"; then break; fi
                sleep 0.05
            done
            [[ -z "${FAKE_EXEC_SLEEP:-}" ]] || sleep "$FAKE_EXEC_SLEEP"
            if [[ -n "${FAKE_EXEC_HANG:-}" ]]; then
                echo "RuntimeError: Connection was lost."
                exec sleep 120
            fi
            [[ -z "${FAKE_EXEC_SAYS:-}" ]] || printf "$FAKE_EXEC_SAYS"
            [[ -z "${FAKE_EXEC_FAIL:-}" ]] || exit 3
        else
            cat >/dev/null
        fi ;;
    download)
        if [[ -n "${FAKE_NO_SUMMARY:-}" ]]; then
            : > "${@: -1}"
        else
            "$PYTHON" -c 'import json, sys, zipfile
steps = [{"name": "prepare", "passed": True}, {"name": "train seed 0", "passed": sys.argv[2] == ""}]
with zipfile.ZipFile(sys.argv[1], "w") as archive:
    archive.writestr("summary.json", json.dumps({"passed": sys.argv[2] == "", "steps": steps}))
' "${@: -1}" "${FAKE_JOB_FAILED:-}"
        fi ;;
esac
exit 0
"""
FAKE_UV = """#!/usr/bin/env bash
: > "$FAKE_SETTINGS.wheel-built"
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--out-dir" ]]; then : > "$2/reapoch-0.1.0-py3-none-any.whl"; fi
    shift
done
"""
FAKE_GIT = """#!/usr/bin/env bash
[[ -n "${FAKE_GIT_STATE:-}" && ! -e "$FAKE_SETTINGS.wheel-built" ]] || exit 128
[[ "$1" == "-C" && -f "$2/examples/lausanne_mra/colab.sh" ]] || exit 128
root="$2"
shift 2
case "$*" in
    'rev-parse --show-toplevel')
        if [[ -n "${FAKE_GIT_TOPLEVEL:-}" ]]; then
            printf '%s\\n' "$FAKE_GIT_TOPLEVEL"
        else
            (cd -- "$root" && pwd -P)
        fi ;;
    'rev-parse --verify HEAD') printf '%040d\\n' 1 ;;
    *'status --porcelain --untracked-files=normal')
        case "$FAKE_GIT_STATE" in
            tracked) printf ' M train.py\\n' ;;
            untracked) printf '?? scratch.txt\\n' ;;
        esac ;;
    *) exit 128 ;;
esac
"""
# What `colab ssh` said when Colab refused the final pull of a real session.
REFUSAL = (
    "exit code 255: [colab] Already-active SSH session (HTTP 429): another `colab ssh` is "
    "connected to this runtime. Disconnect it and retry."
)
FAKE_TT = """#!/usr/bin/env bash
echo "tt $*" >> "$FAKE_LOG"
if [[ "$*" == *--follow* ]]; then
    if [[ -n "${FAKE_FOLLOW_CHILD:-}" ]]; then
        # As the `colab ssh` of a pull that is under way: it does not end with the follower.
        # A minute at most, so that one a broken launcher leaves behind goes by itself.
        sleep 60 &
        echo "$!" > "$FAKE_LOG.child"
    fi
    if [[ -n "${FAKE_FOLLOW_READS:-}" ]] && read -r -t 5 line; then
        echo "tt: the follower read $line" >> "$FAKE_LOG"
    fi
    if [[ -n "${FAKE_FOLLOW_PULLING:-}" ]]; then
        # A pull that is under way when the follower is asked to end and takes a second
        # more. As `tt pull --follow` does, the follower waits for it and then leaves.
        (
            trap 'exit 1' TERM
            while [[ ! -e "$FAKE_LOG.asked" ]]; do sleep 0.1; done
            sleep 1
            echo "tt: the pull under way ended by itself" >> "$FAKE_LOG"
        ) &
        trap ': > "$FAKE_LOG.asked"; wait; exit 0' TERM
    elif [[ -n "${FAKE_FOLLOW_DEAF:-}" ]]; then
        trap '' TERM
    else
        trap 'exit 0' TERM
    fi
    # Not for ever: it leads a process group of its own, which outlives a launcher that
    # fails to end it.
    while ((SECONDS < 300)); do sleep 0.1; done
fi
if [[ "$*" == *--checkpoints* ]]; then
    if [[ -f "$FAKE_LOG.child" ]] && kill -0 "$(cat "$FAKE_LOG.child")" 2>/dev/null; then
        echo "tt: what the follower started is still running" >> "$FAKE_LOG"
    fi
    # The refusal as `tt pull` passes it on, for the first FAKE_PULL_FAILS attempts.
    if (($(grep -c -- "--checkpoints" "$FAKE_LOG") <= ${FAKE_PULL_FAILS:-0})); then
        [[ -z "${FAKE_PULL_SLOW:-}" ]] || sleep "$FAKE_PULL_SLOW"
        [[ -z "${FAKE_PULL_SILENT:-}" ]] || exit 1
        echo "[tt] connecting" >&2
        echo 'tt pull: reapoch-lausanne: REFUSAL' >&2
        echo >&2
        exit 1
    fi
fi
""".replace("REFUSAL", REFUSAL)
# The packing and settings steps run the real interpreter; on Windows the shell's paths are
# translated for it first.
FAKE_PYTHON = """#!/usr/bin/env bash
args=()
for a in "$@"; do
    if [[ "$a" == /* ]] && command -v cygpath >/dev/null 2>&1; then a="$(cygpath -w "$a")"; fi
    args+=("$a")
done
exec "$REAL_PYTHON" "${args[@]}"
"""


def _bash() -> str | None:
    if sys.platform == "win32":
        # Only a POSIX shell that was named: the one on PATH may be another system's.
        return os.environ.get("LAUSANNE_TEST_BASH")
    return shutil.which("bash")


def _groups(session: int) -> set[int]:
    """The process groups that have a process in a session, as `ps` lists them now."""
    listing = subprocess.run(
        ["ps", "-A", "-o", "pid=", "-o", "pgid="], capture_output=True, text=True, check=False
    )
    groups = set()
    for line in listing.stdout.splitlines():
        pid, group = (int(field) for field in line.split())
        try:
            if os.getsid(pid) == session:
                groups.add(group)
        except OSError:
            # Gone since the listing, or not ours to ask about.
            continue
    return groups


def _end(proc: subprocess.Popen) -> None:
    """Kill a driver a test started and everything it started in turn, if it still runs."""
    if proc.poll() is None:
        if hasattr(os, "killpg"):
            # Every group of the driver's session: killed alone, the driver leaves its job
            # and its follower behind, and the follower leads a group of its own. Only
            # while the driver is still there, for its number is the session's and could
            # be another's once it has been collected.
            for group in _groups(proc.pid) | {proc.pid}:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    continue
        else:
            proc.kill()
    if proc.stdout is not None:
        proc.stdout.close()
    proc.wait(timeout=30)


def _launcher(tmp_path: Path):
    """Stand-ins for the driver's tools and a way to start it; ends what it started.

    A test leaves a driver that hangs to this teardown and does not kill it itself.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("needs a POSIX shell (on Windows, set LAUSANNE_TEST_BASH)")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("colab", FAKE_COLAB), ("uv", FAKE_UV), ("tt", FAKE_TT), ("git", FAKE_GIT)):
        (bin_dir / name).write_text(text, encoding="utf-8", newline="\n")
    (bin_dir / "fakepython").write_text(FAKE_PYTHON, encoding="utf-8", newline="\n")
    for path in bin_dir.iterdir():
        path.chmod(0o755)
    log = tmp_path / "calls.log"
    log.write_text("", encoding="utf-8")
    env = {
        # A key of the machine's own would change the follow URL the tests expect.
        **{k: v for k, v in os.environ.items() if k != "REAPOCH_COLAB_KEY"},
        "PATH": os.pathsep.join([str(bin_dir), str(Path(bash).parent), os.environ["PATH"]]),
        "FAKE_LOG": log.as_posix(),
        "FAKE_GIT_STATE": "",
        "FAKE_SETTINGS": (tmp_path / "work" / "uploaded.json").as_posix(),
        "REAL_PYTHON": Path(sys.executable).as_posix(),
        "PYTHON": (bin_dir / "fakepython").as_posix(),
    }
    work = tmp_path / "work"
    work.mkdir()

    started: list[subprocess.Popen] = []

    def start(
        *args: str,
        script: Path = EXAMPLE_DIR / "colab.sh",
        cwd: Path = work,
        stdin: int | None = None,
        **extra: str,
    ) -> subprocess.Popen:
        proc = subprocess.Popen(
            [bash, script.as_posix(), *args],
            cwd=cwd,
            env={**env, **extra},
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # A session, and so a group, of its own: the teardown can then end all of it.
            start_new_session=True,
        )
        started.append(proc)
        return proc

    def calls() -> list[str]:
        return log.read_text(encoding="utf-8").splitlines()

    try:
        yield start, calls, work
    finally:
        for proc in started:
            _end(proc)


@pytest.fixture
def launcher(tmp_path):
    yield from _launcher(tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="looks for a POSIX process group")
def test_the_launcher_fixture_ends_what_a_test_left_running(tmp_path):
    harness = _launcher(tmp_path)
    start, calls, _ = next(harness)
    # As a test that timed out leaves it: the driver waiting on a job that says nothing
    # (for five minutes, by default), with the follower beside it.
    proc = start(FAKE_EXEC_HANG="1")

    def under_way() -> bool:
        log = calls()
        return any("--follow" in line for line in log) and any(" -f " in line for line in log)

    try:
        deadline = time.monotonic() + 60
        while not under_way() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert under_way() and proc.poll() is None
        # The job is in the driver's group and the follower leads one of its own.
        assert len(_groups(proc.pid)) == 2
        harness.close()
        assert proc.poll() is not None
        # Both were in the driver's session, and a session no process answers for has
        # none left in it.
        deadline = time.monotonic() + 30
        while _groups(proc.pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        if _groups(proc.pid):
            pytest.fail("the driver's job or follower outlived the fixture")
    finally:
        # Whatever the fixture did, this test is not the one to leave them running.
        _end(proc)


def test_the_launcher_runs_the_job_follows_it_and_releases_the_runtime(launcher):
    start, calls, work = launcher
    proc = start("--gpu", "L4", "--seeds", "0,2", "--quick")
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    log = calls()
    assert log[0] == "colab new -s reapoch-lausanne --gpu L4"
    uploads = [line.split()[-1] for line in log if line.startswith("colab upload")]
    assert uploads == [
        "/content/lausanne/reapoch-0.1.0-py3-none-any.whl",
        "/content/lausanne/example.zip",
        "/content/lausanne/config.json",
    ]
    follow = "tt pull colab://reapoch-lausanne/content/lausanne/work/tt_home"
    # Only the last pull takes the checkpoints: while following they would be copied each
    # epoch, and without them the weights go when the runtime is released.
    assert f"{follow} --follow --interval 15" in log and f"{follow} --checkpoints" in log
    assert any(line.startswith("colab exec -s reapoch-lausanne --timeout 0 -f") for line in log)
    assert log[-1] == "colab stop -s reapoch-lausanne"
    assert "tt compare lausanne-seed0 lausanne-seed2" in output
    assert list(work.glob("lausanne-results-*.zip"))


@pytest.mark.parametrize("state", ["clean", "tracked", "untracked", ""])
def test_the_launcher_uploads_only_the_checkout_commit_and_dirty_flag(launcher, state):
    start, _, work = launcher
    proc = start(FAKE_GIT_STATE=state)
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    uploaded = json.loads((work / "uploaded.json").read_text(encoding="utf-8"))
    ordinary_settings = {"root", "wheel", "example_zip", "backend", "quick", "seeds"}
    checkout = {key: value for key, value in uploaded.items() if key not in ordinary_settings}
    expected = {"git_commit": "1".zfill(40), "git_dirty": state != "clean"} if state else {}
    assert checkout == expected
    if state:
        assert type(checkout["git_dirty"]) is bool


@pytest.fixture
def git(tmp_path):
    executable = shutil.which("git")
    if executable is None:
        pytest.skip("Git is unavailable")
    env = {
        **{name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }

    def run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            [executable, "-c", f"core.excludesFile={os.devnull}", *args],
            cwd=tmp_path,
            env=env,
            check=check,
            capture_output=True,
            encoding="utf-8",
        )

    return run


def test_the_repository_ignores_lausanne_launcher_results(tmp_path, git):
    git("init", "--quiet", "--template=")
    shutil.copyfile(EXAMPLE_DIR.parents[1] / ".gitignore", tmp_path / ".gitignore")
    archive = "lausanne-results-20260101-123456.zip"
    extracted = "lausanne-results-20260101-123456"
    (tmp_path / archive).touch()
    (tmp_path / extracted).mkdir()
    names = [archive, f"{extracted}/"]
    result = git("check-ignore", "--", *names, check=False)
    assert result.stdout.splitlines() == names
    assert result.returncode == 0


def test_the_launcher_omits_checkout_settings_inside_an_enclosing_repository(
    tmp_path, launcher, git
):
    start, _, work = launcher
    git("init", "--quiet", "--template=")
    (tmp_path / ".gitignore").write_text("/release/\n", encoding="utf-8", newline="\n")
    script = tmp_path / "release" / "examples" / "lausanne_mra" / "colab.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(EXAMPLE_DIR / "colab.sh", script)
    top = git("-C", str(script.parents[2]), "rev-parse", "--show-toplevel").stdout.rstrip("\n")
    proc = start(script=script, FAKE_GIT_STATE="clean", FAKE_GIT_TOPLEVEL=top)
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    uploaded = json.loads((work / "uploaded.json").read_text(encoding="utf-8"))
    assert {"git_commit", "git_dirty"}.isdisjoint(uploaded)


def test_the_launcher_releases_the_runtime_when_the_job_fails(launcher):
    start, calls, _ = launcher
    proc = start(FAKE_EXEC_FAIL="1")
    proc.communicate(timeout=120)
    assert proc.returncode == 3
    assert calls()[-1] == "colab stop -s reapoch-lausanne"
    failed = start(FAKE_NEW_FAIL="1")
    failed.communicate(timeout=120)
    assert failed.returncode == 4
    assert calls()[-1] == "colab stop -s reapoch-lausanne"


def test_the_launcher_takes_the_jobs_own_summary_over_the_exit_code_of_exec(launcher):
    # On the first real run `colab exec` ended with 0 although the job had failed and said so
    # (it ends by raising SystemExit in the kernel), and the launcher reported success.
    start, calls, _ = launcher
    proc = start(FAKE_JOB_FAILED="1")
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 1, output
    assert "the job failed on Colab: train seed 0" in output
    assert calls()[-1] == "colab stop -s reapoch-lausanne"
    unreadable = start(FAKE_NO_SUMMARY="1")
    output, _ = unreadable.communicate(timeout=120)
    assert unreadable.returncode == 1, output
    assert "no readable summary" in output
    assert calls()[-1] == "colab stop -s reapoch-lausanne"


def test_the_launcher_does_not_wait_on_a_job_that_has_gone_silent(launcher):
    # On a real run `colab exec` lost its connection, said so and then never exited: the
    # launcher waited on it for over an hour with the paid runtime open.
    start, calls, _ = launcher
    proc = start(FAKE_EXEC_HANG="1", REAPOCH_JOB_SILENCE="2")
    try:
        output, _ = proc.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        # Not killed here: alone, it would leave its job and follower; the fixture ends all.
        pytest.fail("the launcher was still waiting on a silent job after a minute")
    assert proc.returncode == 1, output
    assert "Connection was lost." in output
    assert "no output from the job for 2 s" in output
    assert calls()[-1] == "colab stop -s reapoch-lausanne"


def test_the_launcher_shows_the_jobs_output_once_and_whole(launcher):
    start, _, _ = launcher
    proc = start(FAKE_EXEC_SAYS="first line\nlast line without a newline")
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    assert output.count("first line") == 1
    assert output.count("last line without a newline") == 1


def test_the_launcher_refuses_bad_options_before_starting_anything(launcher):
    start, calls, _ = launcher
    for args in (["--seeds", "zero"], ["--epochs", "0"], ["--identity"], ["--gpu"], ["--key"]):
        proc = start(*args)
        proc.communicate(timeout=60)
        assert proc.returncode == 2
    for variable, value in (
        ("REAPOCH_JOB_SILENCE", "soon"),
        ("REAPOCH_PULL_ATTEMPTS", "0"),
        ("REAPOCH_PULL_ATTEMPTS", "a few"),
        ("REAPOCH_PULL_PAUSE", "0"),
        ("REAPOCH_PULL_PAUSE", "1.5"),
        ("REAPOCH_PULL_PAUSE", "-1"),
    ):
        proc = start(**{variable: value})
        output, _ = proc.communicate(timeout=60)
        assert proc.returncode == 2, (variable, value, output)
        assert f"Error: {variable} takes a positive whole number" in output
    assert calls() == []


def test_the_launcher_sends_saved_weights_to_be_scored_and_names_only_their_run(launcher):
    start, calls, work = launcher
    run_id = "20260101-000000-abcd"
    weights = work / "store" / "runs" / run_id / "checkpoints" / "step-9.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"saved weights")
    # A few subjects, scored: the cheap check of the whole path.
    proc = start("--quick", "--score", f"store/runs/{run_id}/checkpoints/step-9.pt")
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    log = calls()
    uploads = [line.split()[-1] for line in log if line.startswith("colab upload")]
    assert uploads == [
        "/content/lausanne/reapoch-0.1.0-py3-none-any.whl",
        "/content/lausanne/example.zip",
        "/content/lausanne/weights.pt",
        "/content/lausanne/config.json",
    ]
    assert (work / "uploaded.json.weights.pt").read_bytes() == b"saved weights"
    sent = (work / "uploaded.json").read_text(encoding="utf-8")
    uploaded = json.loads(sent)
    assert uploaded["score"] == {
        "weights": "/content/lausanne/weights.pt",
        "source_run": run_id,
        # Of the file as it lies here, for the other side to compare with what arrived.
        "sha256": hashlib.sha256(b"saved weights").hexdigest(),
    }
    assert uploaded["quick"] is True and "epochs" not in uploaded
    # The run's id goes, and nothing else of where the file lies on this machine.
    for local in (work.parent.as_posix(), "store", "checkpoints", "step-9"):
        assert local not in sent
    assert job.load_settings(uploaded).score["aggregates"] == ["mean", "centre"]
    with zipfile.ZipFile(work / "uploaded.json.example.zip") as archive:
        names = set(archive.namelist())
    assert {f"examples/lausanne_mra/{n}" for n in ("score.py", "train.py", "job.py")} <= names
    assert "weights to score" in output and "scoring" in output
    # The names job.py gives a quick pass's runs, which are not a full pass's.
    names = [job.score_name(aggregate, quick=True) for aggregate in job.AGGREGATES]
    assert names == ["lausanne-score-quick-mean", "lausanne-score-quick-centre"]
    assert f"tt compare {' '.join(names)} \n" in output + "\n"
    follow = "tt pull colab://reapoch-lausanne/content/lausanne/work/tt_home"
    assert f"{follow} --follow --interval 15" in log and f"{follow} --checkpoints" in log
    assert log[-1] == "colab stop -s reapoch-lausanne"


@pytest.mark.parametrize(
    ("folder", "run_id"),
    [
        ("kept weights", ""),  # in no checkpoints folder at all
        ("a private name/checkpoints", ""),
        ("run/checkpoints", ""),  # an unzipped bundle
        ("seed0-best/checkpoints", ""),  # a folder someone named
        ("20260101-000000-abcd.bak/checkpoints", ""),
        ("copy-20260101-000000-abcd/checkpoints", ""),
        ("20260101-000000-abcd/kept", ""),  # an id, but the file is not among its checkpoints
        # Digits of another script are digits to a pattern read in the user's own locale.
        ("20260101-000000-abc\u0663/checkpoints", ""),
        ("20260101-000000-abcd-2/checkpoints", "20260101-000000-abcd-2"),
    ],
)
def test_the_launcher_names_a_run_only_by_an_id_of_the_trackers_shape(
    launcher, tmp_path, folder, run_id
):
    # The folder above `checkpoints` is a run's id in a store and anything at all elsewhere,
    # and a name someone chose is not to leave the machine.
    start, _, work = launcher
    weights = tmp_path / folder / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"w")
    above = weights.parent.parent.name
    if weights.parent.name == "checkpoints":
        assert valid_run_id(above) is (run_id != "") and run_id in ("", above)
    # In a locale with collation rules, as a user's shell usually is; where it is not installed
    # bash falls back to C and the last-but-one case proves nothing.
    proc = start(f"--score={weights}", LC_ALL="en_US.UTF-8")
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    sent = (work / "uploaded.json").read_text(encoding="utf-8")
    uploaded = json.loads(sent)
    assert uploaded["score"] == {
        "weights": "/content/lausanne/weights.pt",
        "source_run": run_id,
        "sha256": hashlib.sha256(b"w").hexdigest(),
    }
    assert uploaded["quick"] is False
    for local in ("private", "kept", "seed0", "bak", "best", tmp_path.as_posix()):
        assert local not in sent
    # A full pass's runs, by the names job.py gives them.
    names = [job.score_name(aggregate) for aggregate in job.AGGREGATES]
    assert f"tt compare {' '.join(names)} \n" in output + "\n"


def test_the_launcher_refuses_weights_it_cannot_send_before_starting_anything(launcher, tmp_path):
    start, calls, work = launcher
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"w")
    for args, message in (
        (["--score", str(tmp_path / "missing.pt")], "readable file of saved weights"),
        (["--score", str(tmp_path)], "readable file of saved weights"),
        (["--score="], "readable file of saved weights"),
        (["--score"], "--score requires a value"),
        (["--score", str(weights), "--seeds", "0"], "neither --seeds nor --epochs"),
        (["--epochs=3", f"--score={weights}"], "neither --seeds nor --epochs"),
    ):
        proc = start(*args)
        output, _ = proc.communicate(timeout=60)
        assert proc.returncode == 2, output
        assert message in output
    assert calls() == []
    # Not even the wheel was built.
    assert not (work / "uploaded.json.wheel-built").exists()


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="every file is readable to root"
)
def test_the_launcher_refuses_weights_it_may_not_read_before_starting_anything(launcher, tmp_path):
    start, calls, work = launcher
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"w")
    weights.chmod(0)
    try:
        proc = start("--score", str(weights))
        output, _ = proc.communicate(timeout=60)
    finally:
        # So that the temporary folder can be cleared away.
        weights.chmod(0o600)
    assert proc.returncode == 2, output
    assert "readable file of saved weights" in output
    assert calls() == [] and not (work / "uploaded.json.wheel-built").exists()


def test_the_launcher_sends_weights_named_like_an_option_by_their_whole_path(launcher, tmp_path):
    # `colab upload` would read a bare `-w.pt` as an option of its own.
    start, calls, _ = launcher
    folder = tmp_path / "kept"
    folder.mkdir()
    (folder / "-w.pt").write_bytes(b"w")
    proc = start("--score", "-w.pt", cwd=folder)
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    (upload,) = [line for line in calls() if line.endswith(" /content/lausanne/weights.pt")]
    source = upload.removeprefix("colab upload -s reapoch-lausanne ").rsplit(" ", 1)[0]
    assert Path(source).is_absolute() and Path(source) == (folder / "-w.pt").resolve()


def test_the_launchers_help_is_true_of_a_scoring_session_too(launcher):
    start, calls, _ = launcher
    proc = start("--help")
    output, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0 and calls() == []
    (line,) = [line for line in output.splitlines() if line.startswith("  --no-follow")]
    # Nothing trains under --score, and its runs are followed all the same.
    assert "while they train" not in line and line.endswith("while the job runs")


def test_the_text_says_what_was_measured_and_names_the_runs_as_the_job_does():
    readme = (EXAMPLE_DIR / "README.md").read_text(encoding="utf-8")
    # A full run exists, so the text may no longer say that none does; and a scoring session
    # has been timed, so its length is no longer given as an estimate.
    assert "Nothing here has been run on Colab yet" not in readme
    assert "Two full runs exist" in readme and "costs minutes" not in readme
    (row,) = [line for line in readme.splitlines() if line.startswith("| Scoring (`--score`)")]
    assert "measured once, on a T4" in row and "estimate" not in row
    assert "about 28 minutes" in row and "0.57 compute units" in row
    # Both aggregates have been measured, on validation scans first, and the default is the
    # one the text says it is.
    assert "has not been measured" not in readme and "Nothing has been measured" not in readme
    rows = [line.split("|")[1:6] for line in readme.splitlines() if " of 35 |" in line]
    rows += [line.split("|")[1:6] for line in readme.splitlines() if " of 28 |" in line]
    # The two aggregates on the first model, then the first model against the retrained one.
    assert [[cell.strip() for cell in row[1:]] for row in rows] == [
        ["`mean`", "2 of 35", "0.64", "0.452"],
        ["`centre`", "27 of 35", "15.09", "0.503"],
        ["first", "27 of 35", "15.09", "0.503"],
        ["retrained", "28 of 35", "7.64", "0.713"],
        ["`mean`", "1 of 28", "0.38", "0.582"],
        ["`centre`", "20 of 28", "13.79", "0.522"],
        ["first", "20 of 28", "13.79", "0.522"],
        ["retrained", "19 of 28", "6.46", "0.588"],
    ]
    assert rows[0][0].strip().startswith("Validation") and rows[4][0].strip().startswith("Test")
    assert f"- `{train.DEFAULTS['aggregate']}` (the default)" in readme
    # The retrained run is reported with the bar it was held to, and as one seed.
    assert "has **not** been tried" not in readme
    assert "Neither was met" in readme and "This is one seed and one run" in readme
    changelog = (EXAMPLE_DIR.parents[1] / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "not yet run on Colab" not in changelog
    assert "the last epoch's and the best one's" in readme
    assert f"--name {job.score_name('<aggregate>')} " in readme
    assert f"`{job.score_name('<aggregate>', quick=True)}` with `--quick`" in readme
    # One yes among eight windows is a mean under 0.5, not under every threshold there is.
    assert "any threshold" not in (EXAMPLE_DIR / "train.py").read_text(encoding="utf-8")


def test_the_text_describes_the_new_sampling_and_promises_nothing_of_it():
    readme = (EXAMPLE_DIR / "README.md").read_text(encoding="utf-8")
    # The settings by the values they have, in the scripts and in the text alike.
    cut = prepare.parse_args(["raw", "out"])
    assert (cut.patch, cut.positives, cut.negatives, cut.val_negatives, cut.edge) == (
        64,
        4,
        24,
        8,
        4,
    )
    for said in (
        "128 voxels for the default `--patch 64`",
        "up to 24 lesion-free 64-voxel patches (`--negatives`)",
        "4 around each lesion (`--positives`)",
        "a border of 4 voxels (`--edge`)",
        "up to 8 lesion-free ones (`--val-negatives`)",
    ):
        assert said in readme
    for name in ("positives", "negatives_per_positive", "prior"):
        assert f"`{name}={train.DEFAULTS[name]}`" in readme
    # The full cohort's epoch, from the counts of the one full run: 135 training lesions.
    crops = 135 * train.DEFAULTS["positives"]
    negatives = crops * train.DEFAULTS["negatives_per_positive"]
    assert (crops, negatives, 206 * cut.negatives) == (540, 1620, 4944)
    assert "540 crops and 1,620 of up to 4,944 lesion-free patches" in readme
    assert "an epoch of 2,160 patches" in readme
    # The reason, with the measured value it rests on, and no more than is known: one run
    # has trained this way, which shows what its bias did and not which change helped.
    assert "0.7536" in readme and "1.118" in readme
    # One run has trained this way since: the text says what its bias did and no more.
    assert "no run has used them yet" not in readme
    assert "was a hypothesis" in readme and "does not show which of them did it" in readme
    source = (EXAMPLE_DIR / "train.py").read_text(encoding="utf-8")
    comment = source[source.index("# The output bias starts") : source.index('"prior": 0.01')]
    assert "0.7536" in comment and "1.118" in comment and "A hypothesis" in comment
    # What the change does to an estimate is itself given as an estimate.
    (row,) = [line for line in readme.splitlines() if line.startswith("| Time |")]
    assert "Estimates for what has changed" in row
    assert "now over 89 scans (50 validation and 39 test), takes about 9 minutes" in row
    assert "`prepare.py` with `--download` and `--val-scans`" in readme
    assert "`val_subjects.json`" in readme and "shape in voxels" in readme
    assert "format 1" in readme and "prepare the data again" in readme
    # A run that never left zero scores its first epoch, and the text does not hide it.
    assert "When no epoch scores above 0" in readme and "the first epoch's" in readme


def test_the_launcher_hands_a_named_key_to_the_pull(launcher):
    start, calls, _ = launcher
    follow = "tt pull colab://reapoch-lausanne/content/lausanne/work/tt_home"
    proc = start("--identity", "keys/colab key&1")
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    assert f"{follow}?identity=keys/colab%20key%261 --follow --interval 15" in calls()
    from_env = start(REAPOCH_COLAB_KEY="keys/other")
    output, _ = from_env.communicate(timeout=120)
    assert from_env.returncode == 0, output
    assert f"{follow}?identity=keys/other --checkpoints" in calls()


@pytest.mark.skipif(sys.platform == "win32", reason="sends a POSIX signal")
def test_the_launcher_releases_the_runtime_on_ctrl_c(launcher):
    start, calls, _ = launcher
    proc = start(FAKE_EXEC_SLEEP="3")
    deadline = time.monotonic() + 60
    while not any(" -f " in line for line in calls()) and time.monotonic() < deadline:
        time.sleep(0.1)
    proc.send_signal(signal.SIGINT)
    proc.communicate(timeout=60)
    assert proc.returncode == 130
    assert calls()[-1] == "colab stop -s reapoch-lausanne"


def test_the_launcher_does_not_try_again_a_final_pull_that_was_slow_to_fail(launcher):
    # Colab's refusal comes at once. A pull that waits before it fails has lost its
    # connection (`tt pull` gives one five minutes), and each further attempt would keep the
    # paid runtime open as long again.
    start, calls, _ = launcher
    proc = start(
        FAKE_PULL_FAILS="9", FAKE_PULL_SLOW="3", REAPOCH_PULL_ATTEMPTS="2", REAPOCH_PULL_PAUSE="1"
    )
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    log = calls()
    assert len([line for line in log if line.endswith(" --checkpoints")]) == 1
    assert "Warning: the final pull failed 1 time(s), the last with: tt pull: " in output
    assert "too long to be tried again" in output and "Trying again" not in output
    assert 'tt import --force "$b"' in output
    assert log[-1] == "colab stop -s reapoch-lausanne"


def test_the_launcher_lets_a_pull_that_is_under_way_end_by_itself(launcher):
    # Cut off, the pull's `colab ssh` would not close its connection as it does after every
    # other pull, and the final pull is the next to ask Colab for one.
    start, calls, work = launcher
    proc = start(FAKE_FOLLOW_PULLING="1")
    output, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0, output
    log = calls()
    ended = log.index("tt: the pull under way ended by itself")
    (final,) = [number for number, line in enumerate(log) if line.endswith(" --checkpoints")]
    assert ended < final
    (follow_log,) = work.glob("lausanne-results-*-follow.log")
    assert "[launcher]" not in follow_log.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="looks for POSIX processes")
def test_the_launcher_leaves_nothing_of_its_follower_behind_on_ctrl_c(launcher):
    # The follower leads a process group of its own, which the terminal's Ctrl+C does not
    # reach: only the launcher's own tidying up ends it and what it started.
    start, calls, work = launcher
    proc = start(FAKE_EXEC_SLEEP="10", FAKE_FOLLOW_CHILD="1")
    child_file = work.parent / "calls.log.child"
    deadline = time.monotonic() + 60
    while not (child_file.is_file() and child_file.read_text("utf-8").strip()) and (
        time.monotonic() < deadline
    ):
        time.sleep(0.1)
    while not any(" -f " in line for line in calls()) and time.monotonic() < deadline:
        time.sleep(0.1)
    child = int(child_file.read_text("utf-8"))
    os.kill(child, 0)
    (followers,) = _groups(proc.pid) - {proc.pid}
    proc.send_signal(signal.SIGINT)
    proc.communicate(timeout=60)
    assert proc.returncode == 130
    assert calls()[-1] == "colab stop -s reapoch-lausanne"
    # Asked only, never signalled: the numbers may be another's by now.
    assert followers not in _groups(proc.pid)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


@pytest.mark.skipif(sys.platform == "win32", reason="looks for POSIX processes")
def test_a_second_ctrl_c_does_not_cut_the_tidying_up_short(launcher):
    # Someone who has pressed Ctrl+C presses it again when nothing seems to happen. The
    # tidying up takes seconds here, with a follower that ignores TERM, and must still end
    # with the session stopped and nothing of the follower left.
    start, calls, work = launcher
    proc = start(FAKE_EXEC_SLEEP="10", FAKE_FOLLOW_CHILD="1", FAKE_FOLLOW_DEAF="1")
    child_file = work.parent / "calls.log.child"
    deadline = time.monotonic() + 60
    while not (child_file.is_file() and child_file.read_text("utf-8").strip()) and (
        time.monotonic() < deadline
    ):
        time.sleep(0.1)
    while not any(" -f " in line for line in calls()) and time.monotonic() < deadline:
        time.sleep(0.1)
    child = int(child_file.read_text("utf-8"))
    (followers,) = _groups(proc.pid) - {proc.pid}
    proc.send_signal(signal.SIGINT)
    time.sleep(2)
    proc.send_signal(signal.SIGINT)
    proc.communicate(timeout=60)
    assert proc.returncode == 130
    assert calls()[-1] == "colab stop -s reapoch-lausanne"
    assert followers not in _groups(proc.pid)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_the_follower_is_not_given_the_launchers_own_input(launcher):
    # A background job that reads the terminal is stopped by it, and would then follow nothing.
    start, calls, _ = launcher
    proc = start(stdin=subprocess.PIPE, FAKE_FOLLOW_READS="1")
    output, _ = proc.communicate("typed at the launcher\n", timeout=120)
    assert proc.returncode == 0, output
    assert any("--follow" in line for line in calls())
    assert not [line for line in calls() if line.startswith("tt: the follower read")]


def test_the_launcher_tries_the_final_pull_again_when_colab_refuses_it(launcher):
    # On a real scoring session Colab refused the final pull, which the launcher ran the
    # moment the follower had ended, and the runs stayed half pulled in the store.
    start, calls, work = launcher
    began = time.monotonic()
    proc = start(FAKE_PULL_FAILS="2", REAPOCH_PULL_PAUSE="2")
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output
    # Two pauses: tried again at once, Colab would have had no time to let go.
    assert time.monotonic() - began >= 4
    log = calls()
    assert len([line for line in log if line.endswith(" --checkpoints")]) == 3
    assert log[-1] == "colab stop -s reapoch-lausanne"
    # Each time it says that it tries again, and why: the last line of the failure, whole.
    reason = f"The final pull failed: tt pull: reapoch-lausanne: {REFUSAL}\n"
    assert output.count(reason) == 2
    for attempt in (2, 3):
        assert f"Trying again in 2 s (attempt {attempt} of 5)..." in output
    # It worked in the end, so nothing is left to do by hand.
    assert "The runs are in your local store already" in output
    assert "Warning" not in output and "tt import" not in output
    (follow_log,) = work.glob("lausanne-results-*-follow.log")
    assert follow_log.read_text(encoding="utf-8").count(REFUSAL) == 2


def test_the_launcher_says_how_to_import_over_what_a_failed_final_pull_left(
    launcher, store, monkeypatch, capsys
):
    import training_tracker as tt

    start, calls, _ = launcher
    proc = start(FAKE_PULL_FAILS="9", REAPOCH_PULL_ATTEMPTS="3", REAPOCH_PULL_PAUSE="1")
    output, _ = proc.communicate(timeout=120)
    # The job passed and its archive came home, so the exit code is what it was.
    assert proc.returncode == 0, output
    log = calls()
    assert len([line for line in log if line.endswith(" --checkpoints")]) == 3
    assert log[-1] == "colab stop -s reapoch-lausanne"
    warning = "Warning: the final pull failed 3 time(s), the last with: tt pull: "
    assert f"{warning}reapoch-lausanne: {REFUSAL}\n" in output
    assert output.count(REFUSAL) == 3 and "(attempt 3 of 3)" in output
    assert "attempt 4" not in output and "too long to be tried again" not in output
    assert "in your local store already" not in output
    assert "in your local store is incomplete" in output
    (line,) = [line for line in output.splitlines() if " tt import " in line]
    before, _, after = line.partition(" do tt ")
    assert before.endswith("/bundles/*.ttrun.zip;") and after.endswith(' "$b"; done')
    command = after.removesuffix(' "$b"; done').split()

    # The command as printed and as a person types it (an agent is asked to confirm what
    # replaces a run), on a store that holds a part of the run under the run's own id: what
    # the follower had pulled before the final pull failed.
    monkeypatch.delenv("TT_AGENT", raising=False)
    monkeypatch.setattr(sys, "argv", ["score.py"])
    run = tt.init(project="lausanne-mra", config={})
    run.log({"test/lesion_sensitivity": 0.5}, step=0)
    run.finish()
    reader = newest()
    bundles = store.parent / "bundles"
    bundles.mkdir()
    assert cli.main(job.export_arguments(reader.id, bundles)) == 0
    (bundle,) = bundles.glob("*.ttrun.zip")
    reader.paths.scalars.unlink()
    assert "test/lesion_sensitivity" not in RunReader(reader.paths.root).series()
    with pytest.raises(SystemExit, match="already in the store"):
        cli.main(["import", str(bundle)])
    capsys.readouterr()
    assert cli.main([*command, str(bundle)]) == 0
    assert f"the copy of {reader.id} that was in the store is in the trash" in (
        capsys.readouterr().out
    )
    assert len(RunReader(reader.paths.root).series()["test/lesion_sensitivity"]) == 1

    # Whatever the pull did, a job that failed still ends the launcher with its own code;
    # and a pull that fails without a word is still given a reason.
    failed = start(
        FAKE_EXEC_FAIL="1", FAKE_PULL_FAILS="9", FAKE_PULL_SILENT="1", REAPOCH_PULL_ATTEMPTS="1"
    )
    output, _ = failed.communicate(timeout=120)
    assert failed.returncode == 3, output
    assert "the final pull failed 1 time(s), the last with: exit code 1 and no message" in output
    assert "Trying again" not in output
    assert calls()[-1] == "colab stop -s reapoch-lausanne"


@pytest.mark.skipif(sys.platform == "win32", reason="looks for POSIX processes")
@pytest.mark.parametrize("deaf", [False, True])
def test_the_launcher_ends_what_the_follower_started_before_the_final_pull(launcher, deaf):
    # Colab lets one `colab ssh` into a session at a time: one that the follower started
    # and that outlives it shuts the final pull out.
    start, calls, work = launcher
    extra = {"FAKE_FOLLOW_DEAF": "1"} if deaf else {}
    proc = start(FAKE_FOLLOW_CHILD="1", **extra)
    try:
        output, _ = proc.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("the launcher was still waiting on its follower after a minute")
    assert proc.returncode == 0, output
    log = calls()
    child = int((work.parent / "calls.log.child").read_text(encoding="utf-8"))
    # The final pull looked for it when it started, and it was gone by then.
    assert any(line.endswith(" --checkpoints") for line in log)
    assert "tt: what the follower started is still running" not in log
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)
    assert "The runs are in your local store already" in output
    # The follower's log names what had to be stopped, for whoever asks why later.
    (follow_log,) = work.glob("lausanne-results-*-follow.log")
    said = follow_log.read_text(encoding="utf-8")
    assert "[launcher] still running of what the follower started" in said
    assert f"{child} sleep 60" in said
    assert ("the follower had not ended 5 s after it was asked to" in said) is deaf
    # Nothing of this reaches the terminal, the shell's own word on a killed job included.
    assert "Killed" not in output and "[launcher]" not in output
