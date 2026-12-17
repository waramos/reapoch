"""Files the SDK and the provenance probe read once where they used to read them again.

Each change keeps its result: the package list, the dataset fingerprints and the checkpoint
entries are compared across runs, so they must come out as they did before.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from importlib import metadata

import pytest

from training_tracker.probes import provenance
from training_tracker.sdk import checkpoints as ck
from training_tracker.sdk.datasets import fingerprint_path


class _Distribution:
    """Counts the readings of its metadata: each one of a real distribution parses a file."""

    def __init__(self, name, version):
        self._meta = {"Name": name, "Version": version}
        self.reads = 0

    @property
    def metadata(self):
        self.reads += 1
        return self._meta

    @property
    def version(self):
        return self.metadata["Version"]


def test_environment_info_reads_each_distributions_metadata_once(monkeypatch):
    monkeypatch.delenv("PIXI_ENVIRONMENT_NAME", raising=False)
    dists = [_Distribution("b-pkg", "2"), _Distribution("A", "1"), _Distribution(None, "0")]
    monkeypatch.setattr(provenance.metadata, "distributions", lambda: iter(dists))
    assert provenance.environment_info()["packages"] == ["A==1", "b-pkg==2"]
    assert [dist.reads for dist in dists] == [1, 1, 1]


def test_environment_info_names_the_versions_dist_version_gives():
    """The package list is hashed into the environment's fingerprint, so on every Python
    the version read from the metadata has to be the one `dist.version` gave."""
    found = metadata.distributions()
    expected = sorted(
        {f"{d.metadata['Name']}=={d.version}" for d in found if d.metadata["Name"]}, key=str.lower
    )
    assert provenance.environment_info()["packages"] == expected


def test_fingerprints_of_a_known_tree(tmp_path):
    root = tmp_path / "data"
    files = {"a.bin": b"12345", "sub.bin": b"yz", "sub/b.bin": b"x", "sub/deeper/c.bin": b""}
    when = 1_700_000_000_000_000_000
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.utime(path, ns=(when, when))
    lines = "".join(f"{name}|{len(data)}|{when}\n" for name, data in sorted(files.items()))
    assert fingerprint_path(root) == {
        "sha256": hashlib.sha256(lines.encode()).hexdigest(),
        "files": 4,
        "bytes": 8,
        "method": "stat",
    }

    def framed(items):
        return b"".join(
            json.dumps([name, hashlib.sha256(data).hexdigest()], ensure_ascii=True).encode()
            for name, data in items
        )

    assert fingerprint_path(root, method="content") == {
        "sha256": hashlib.sha256(framed(sorted(files.items()))).hexdigest(),
        "files": 4,
        "bytes": 8,
        "method": "content",
    }
    single = fingerprint_path(root / "a.bin", method="content")["sha256"]
    assert single == hashlib.sha256(framed([("a.bin", b"12345")])).hexdigest()


@pytest.mark.skipif(
    sys.platform != "linux" or sys.getfilesystemencoding() != "utf-8",
    reason="needs Linux, where a name can be any bytes, with names read as UTF-8",
)
def test_a_name_that_is_not_utf8_is_hashed_as_its_bytes(tmp_path):
    """The stat fingerprint used to fail on such a name, and run.dataset() recorded none."""
    when = 1_700_000_000_000_000_000
    # In the order of the names as Python holds them: U+00E9 comes before the surrogate that
    # stands for the byte 0xE9. The first name is valid UTF-8 and is hashed as it always was.
    names = ["caf\u00e9.bin".encode(), b"caf\xe9.bin", b"plain.bin"]
    for name in names:
        full = os.path.join(os.fsencode(tmp_path), name)
        try:
            with open(full, "wb") as handle:
                handle.write(b"12345")
        except OSError:
            pytest.skip("this file system refuses a name that is not UTF-8")
        os.utime(full, ns=(when, when))
    lines = [name + b"|5|%d\n" % when for name in names]
    assert fingerprint_path(tmp_path) == {
        "sha256": hashlib.sha256(b"".join(lines)).hexdigest(),
        "files": 3,
        "bytes": 15,
        "method": "stat",
    }
    single = fingerprint_path(tmp_path / os.fsdecode(names[1]))["sha256"]
    assert single == hashlib.sha256(lines[1]).hexdigest()
    # The content fingerprint frames each name in JSON, which escapes the surrogate: unchanged.
    digest = hashlib.sha256(b"12345").hexdigest()
    framed = b"".join(
        json.dumps([os.fsdecode(name), digest], ensure_ascii=True).encode() for name in names
    )
    content = fingerprint_path(tmp_path, method="content")
    assert content["sha256"] == hashlib.sha256(framed).hexdigest() and content["files"] == 3


@pytest.mark.skipif(
    sys.platform != "win32", reason="needs Windows, where a name can hold a lone surrogate"
)
def test_a_windows_name_with_a_lone_surrogate_is_hashed(tmp_path):
    """NTFS keeps a name as UTF-16 units, unpaired ones included; strict UTF-8 refused it."""
    when = 1_700_000_000_000_000_000
    name = "half\ud800.bin"
    try:
        (tmp_path / name).write_bytes(b"12345")
    except (OSError, UnicodeError):
        pytest.skip("this file system refuses a name with a lone surrogate")
    os.utime(tmp_path / name, ns=(when, when))
    line = f"{name}|5|{when}\n".encode("utf-8", "surrogatepass")
    assert fingerprint_path(tmp_path)["sha256"] == hashlib.sha256(line).hexdigest()
    assert fingerprint_path(tmp_path / name)["sha256"] == hashlib.sha256(line).hexdigest()


def test_a_checkpoint_manager_reads_its_manifest_once(tmp_path, monkeypatch):
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    records = []
    for step in range(50):
        records.append({"file": f"step-{step:09d}.pt", "step": step, "t": float(step), "size": 1})
        if step >= 3:
            records.append({"deleted": f"step-{step - 3:09d}.pt", "t": float(step)})
    records.append({"recency_warning": True, "t": 50.0})
    manifest = "".join(json.dumps(record) + "\n" for record in records)
    (directory / "manifest.jsonl").write_text(manifest, encoding="utf-8", newline="\n")
    for step in (47, 48, 49):
        (directory / f"step-{step:09d}.pt").write_bytes(b"x")
    reads = []
    read_jsonl = ck.read_jsonl
    monkeypatch.setattr(ck, "read_jsonl", lambda path: reads.append(path) or read_jsonl(path))
    manager = ck.CheckpointManager(directory)
    assert [entry["step"] for entry in manager.entries()] == [47, 48, 49]
    assert len(manager._history) == 50 and manager._recency_warned
    assert reads == [directory / "manifest.jsonl"]
    # A reload is a fresh look, so it reads the manifest again.
    manager.reload()
    assert len(reads) == 2 and [entry["step"] for entry in manager.entries()] == [47, 48, 49]
