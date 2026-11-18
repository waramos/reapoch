"""The VAE pre-flight uses the training loss on synthetic CPU data."""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_vae_preflight_and_comparison(store, monkeypatch):
    from training_tracker.store import list_runs

    path = Path(__file__).parents[1] / "examples" / "mnist_vae" / "train.py"
    spec = importlib.util.spec_from_file_location("vae_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.delenv("TT_PREFLIGHT", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "epochs=1", "hidden=8", "latent_dim=2", "batch_size=4", "num_workers=0"],
    )
    images = torch.rand(8, 1, 28, 28, generator=torch.Generator().manual_seed(3))
    monkeypatch.setattr(module, "load_data", lambda run, cfg: (images, images, "synthetic"))
    monkeypatch.setattr(
        "training_tracker.torch.preflight.scan_hardware",
        lambda **kw: {
            "gpu_total_bytes": 0,
            "gpu_used_bytes": 0,
            "system_available_bytes": 16 * 1024**3,
            "disk_free_bytes": 20 * 1024**3,
        },
    )
    module.main()
    reader = next(iter(list_runs()))
    events = list(reader.events())
    report = next(e["report"] for e in events if e["type"] == "preflight")
    assert report["evaluation"]["batch_size"] == 512
    assert report["target"] == "cpu"
    assert report["resources"]["gpu"]["status"] == "not used"
    assert report["parts"]["activations_retained"] > 0
    assert any(e["type"] == "preflight_comparison" for e in events)
