"""The Lausanne TOF-MRA example, on small synthetic scans in temporary folders (CPU only).

Nothing here touches the network: the bucket is a stand-in that serves files made in the test.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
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
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training_tracker.launcher import cli  # noqa: E402
from training_tracker.store import RunReader, list_runs  # noqa: E402

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "lausanne_mra"
SALT = "lausanne-v1"
FRACTIONS = (0.7, 0.15, 0.15)
SHAPE = (32, 32, 16)
TINY_PREPARE = ["--patch", "16", "--positives", "2", "--negatives", "2", "--margin", "2"]
TINY_TRAIN = {
    "base": 4,
    "levels": 2,
    "batch_size": 4,
    "eval_batch_size": 4,
    "amp": False,
    "threads": 2,
    "min_voxels": 2,
}


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_DIR / file)
    module = importlib.util.module_from_spec(spec)
    # Registered by name: dataclasses look their module up, and prepare.py imports nifti1.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


nifti1 = _load("nifti1", "nifti1.py")
prepare = _load("lausanne_prepare", "prepare.py")
job = _load("lausanne_job", "job.py")
train = _load("lausanne_train", "train.py")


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
def prepared(bucket_files, tmp_path_factory):
    """Every usable subject cut from files already on disk, as a second run of prepare.py does."""
    files, _ = bucket_files
    raw = tmp_path_factory.mktemp("raw")
    for key, content in files.items():
        if key.startswith(prepare.PREFIX):
            path = raw.joinpath(*key[len(prepare.PREFIX) :].split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    out = tmp_path_factory.mktemp("prepared")
    meta = prepare.main([str(raw), str(out), *TINY_PREPARE])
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
    assert counts["train"]["positive_patches"] == int(
        (data["positive"] & (data["split"] == "train")).sum()
    )
    assert counts["val"]["negative_patches"] == int(
        (~data["positive"] & (data["split"] == "val")).sum()
    )
    assert counts["test"]["patients"] == 1 and counts["test"]["controls"] == 1
    assert counts["train"]["lesions"] == 4
    assert meta["measured_masks"] == 6 and meta["sphere_like_masks"] == 5
    assert meta["licence"] == "CC0" and meta["unknown_spacing_unit"] == 0
    for entry in meta["test_files"]:
        with np.load(out / "test" / entry["file"], allow_pickle=False) as archive:
            assert archive["image"].dtype == np.uint8
            assert int(archive["lesions"].max() > 0) == entry["lesions"]
    sources = [r["source_spacing"] for r in meta["scans"]]
    assert {tuple(s) for s in sources} == {(1.0, 1.0, 1.0), (0.8, 0.8, 1.2)}
    assert meta["target_spacing"] == pytest.approx(np.median(sources, axis=0))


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
    meta = prepare.main(prepare_args[1:], opener=bucket)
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
    for name in (
        "test/lesion_sensitivity",
        "test/fp_per_subject",
        "test/subject_auc",
        "test/patients_below_threshold",
        "test/controls_below_threshold",
    ):
        assert len(series[name]) == 1
    events = run.events()
    result = next(e for e in events if e["type"] == "result")
    assert result["chosen_on"] == "val/score" and result["epoch"] in (1, 2)
    data_event = next(e for e in events if e["type"] == "data")
    assert data_event["licence"] == "CC0" and data_event["test_scans"] == 2
    artefacts = {a["file"]: a for a in run.artifacts()}
    assert artefacts["test_subjects.json"]["kind"] == "predictions"
    assert "train.py" in artefacts and "prepared-meta.json" in artefacts
    saved = json.loads((run.paths.artifacts_dir / "test_subjects.json").read_text("utf-8"))
    assert sorted(s["subject"] for s in saved["subjects"]) == sorted(meta["subjects"]["test"])
    assert saved["chosen_epoch"] == result["epoch"]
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
    assert declarations["primary"] == "val/score" and declarations["task"] == "detection"


def test_a_resumed_run_trains_on_as_an_uninterrupted_one_would(store, monkeypatch, prepared):
    """The order and the flips have generators of their own; a checkpoint must hold them."""
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    data, _ = prepared
    whole = train_on(monkeypatch, data, epochs=3, test=False)
    part = train_on(monkeypatch, data, epochs=1, test=False)
    monkeypatch.setenv("TT_RESUME_FROM", part.id)
    resumed = train_on(monkeypatch, data, epochs=3, test=False)
    assert resumed.id == part.id and resumed.id != whole.id

    def losses(reader: RunReader) -> list[float]:
        return [value for _, _, value in reader.series()["val/loss"]]

    assert len(losses(whole)) == 3
    assert losses(resumed) == pytest.approx(losses(whole), rel=1e-6)
    assert any(e["type"] == "test_skipped" for e in whole.events())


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


# --- the remote job and the launcher ------------------------------------------------------


def test_the_remote_job_fills_in_quick_and_full_settings():
    full = job.load_settings({"root": "/r"})
    assert (full.epochs, full.limit, full.base, full.seeds) == (40, 0, 16, [0])
    assert "--limit" not in job.prepare_arguments(full)
    quick = job.load_settings({"root": "/r", "quick": True, "seeds": [1, 2], "epochs": 5})
    assert (quick.epochs, quick.limit, quick.base) == (5, 6, 8)
    assert job.prepare_arguments(quick)[-2:] == ["--limit", "6"]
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


FAKE_COLAB = """#!/usr/bin/env bash
echo "colab $*" >> "$FAKE_LOG"
case "$1" in
    new) [[ -z "${FAKE_NEW_FAIL:-}" ]] || exit 4 ;;
    upload)
        if [[ "${@: -1}" == */config.json ]]; then cp "${@: -2:1}" "$FAKE_SETTINGS"; fi ;;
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
FAKE_TT = """#!/usr/bin/env bash
echo "tt $*" >> "$FAKE_LOG"
if [[ "$*" == *--follow* ]]; then
    trap 'exit 0' TERM
    while true; do sleep 0.1; done
fi
"""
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


@pytest.fixture
def launcher(tmp_path):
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

    def start(
        *args: str, script: Path = EXAMPLE_DIR / "colab.sh", **extra: str
    ) -> subprocess.Popen:
        return subprocess.Popen(
            [bash, script.as_posix(), *args],
            cwd=work,
            env={**env, **extra},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def calls() -> list[str]:
        return log.read_text(encoding="utf-8").splitlines()

    return start, calls, work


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
        proc.kill()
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
    silence = start(REAPOCH_JOB_SILENCE="soon")
    silence.communicate(timeout=60)
    assert silence.returncode == 2
    assert calls() == []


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
