"""Learned analysis dictionaries require the same export opt-in as checkpoints."""

import zipfile

import pytest

from training_tracker.store.bundle import export_run
from training_tracker.store.reader import RunReader


@pytest.mark.parametrize("keep_local", [False, True])
def test_dictionary_export_requires_checkpoint_opt_in(tmp_path, keep_local):
    root = tmp_path / "run"
    dictionary = root / "artifacts" / "analysis" / "sparse-autoencoder-layer" / "dictionary.pt"
    dictionary.parent.mkdir(parents=True)
    dictionary.write_bytes(b"weights\x00private training information")
    image = dictionary.with_name("example.png")
    image.write_bytes(b"\x89PNG\x00")
    reader = RunReader(root)
    for include in (False, True):
        path = export_run(
            reader,
            tmp_path / f"export-{include}.zip",
            include_checkpoints=include,
            keep_local=keep_local,
        )
        with zipfile.ZipFile(path) as archive:
            name = "run/artifacts/analysis/sparse-autoencoder-layer/dictionary.pt"
            assert (name in archive.namelist()) is include
            assert (
                "run/artifacts/analysis/sparse-autoencoder-layer/example.png" in archive.namelist()
            )
            if include:
                assert archive.read(name) == dictionary.read_bytes()
