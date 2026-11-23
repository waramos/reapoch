"""Derived tensor artifacts use the checkpoint durability ordering on the CPU."""

import os
import stat

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import Sink, sae  # noqa: E402
from training_tracker.analysis.activations import ActivationRecorder  # noqa: E402


@pytest.mark.parametrize("kind", ["activations", "dictionary"])
@pytest.mark.parametrize("refused", [False, True])
def test_artifacts_sync_before_rename(tmp_path, monkeypatch, capsys, kind, refused):
    calls = []
    replace = os.replace

    def sync(fd):
        calls.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        if refused:
            raise OSError("unsupported")

    def renamed(source, target):
        if target.suffix == ".pt":
            calls.append("rename")
        replace(source, target)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", renamed)
    if kind == "activations":
        recorder = ActivationRecorder(tmp_path, torch.nn.Linear(2, 2), [""], torch.eye(2))
        recorder.record(1)
        recorder.record(2)
    else:
        sink = Sink(tmp_path)
        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        inputs = torch.arange(32.0).reshape(16, 2)
        for _ in range(2):
            sae.sparse_autoencoder(
                sink,
                model,
                [inputs],
                "0",
                features=2,
                k=1,
                steps=1,
                max_seconds=20,
                loss_fn=lambda network, batch: network(batch).square().mean(),
            )
    expected = ["file", "rename"] + ([] if os.name == "nt" else ["directory"])
    assert calls == expected * 2
    assert capsys.readouterr().err.count("artifact sync failed") == int(refused)
    assert len(list(tmp_path.rglob("*.pt"))) == 2
