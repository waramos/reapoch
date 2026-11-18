"""The nuclei U-Net example, on a few random images (CPU only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from training_tracker.store import RunReader, list_runs  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "nuclei_unet" / "train.py"


def train(monkeypatch, data: Path, epochs: int, **settings) -> RunReader:
    """Run the example's `main` in this process and return the run it wrote to."""
    spec = importlib.util.spec_from_file_location("nuclei_unet_train", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    overrides = [f"data={data}", f"epochs={epochs}", "base=4", "batch_size=4"]
    overrides += [f"{key}={value}" for key, value in settings.items()]
    monkeypatch.setattr(sys, "argv", ["train.py", *overrides])
    module.main()
    return max(list_runs(), key=lambda reader: reader.status().get("ended_at") or 0)


def test_a_resumed_run_trains_on_as_an_uninterrupted_one_would(store, tmp_path, monkeypatch):
    """The shuffle and the flips have generators of their own; a checkpoint must hold them."""
    monkeypatch.setenv("TT_BACKEND", "cpu")
    generator = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (20, 3, 32, 32), dtype=torch.uint8, generator=generator)
    masks = (images[:, :1] > 127).to(torch.uint8)
    payload = {
        "train_images": images[:16],
        "train_masks": masks[:16],
        "val_images": images[16:],
        "val_masks": masks[16:],
    }
    data = tmp_path / "tiny.pt"
    torch.save(payload, data)

    whole = train(monkeypatch, data, epochs=3)
    part = train(monkeypatch, data, epochs=1)
    monkeypatch.setenv("TT_RESUME_FROM", part.id)
    resumed = train(monkeypatch, data, epochs=3)
    assert resumed.id == part.id and resumed.id != whole.id

    def losses(reader: RunReader) -> list[float]:
        return [value for _, _, value in reader.series()["val/loss"]]

    assert losses(resumed) == pytest.approx(losses(whole), rel=1e-6)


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


def test_preflight_preserves_first_step_loss(store, tmp_path, monkeypatch):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    images = torch.randint(
        0, 256, (8, 3, 32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(12)
    )
    data = tmp_path / "sample.pt"
    torch.save(
        {
            "train_images": images[:4],
            "train_masks": (images[:4, :1] > 127).byte(),
            "val_images": images[4:],
            "val_masks": (images[4:, :1] > 127).byte(),
        },
        data,
    )
    monkeypatch.delenv("TT_PREFLIGHT", raising=False)
    checked = train(monkeypatch, data, epochs=1)
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    unchecked = train(monkeypatch, data, epochs=1)
    assert checked.series()["train/loss"][0][2] == unchecked.series()["train/loss"][0][2]
    events = list(checked.events())
    report = next(e["report"] for e in events if e["type"] == "preflight")
    assert report["evaluation"]["batch_size"] == 32
    assert report["target"] == "cpu" and report["resources"]["gpu"]["status"] == "not used"
    assert any(e["type"] == "preflight_comparison" for e in events)
    assert not any(e["type"] == "preflight" for e in unchecked.events())


def test_the_evaluation_batch_size_is_a_setting(store, tmp_path, monkeypatch):
    """The check can say that evaluation is what does not fit; the script must let it be lowered."""
    monkeypatch.setenv("TT_BACKEND", "cpu")
    images = torch.randint(
        0, 256, (8, 3, 32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(3)
    )
    data = tmp_path / "sample.pt"
    torch.save(
        {
            "train_images": images[:4],
            "train_masks": (images[:4, :1] > 127).byte(),
            "val_images": images[4:],
            "val_masks": (images[4:, :1] > 127).byte(),
        },
        data,
    )
    monkeypatch.delenv("TT_PREFLIGHT", raising=False)
    run = train(monkeypatch, data, epochs=1, eval_batch_size=2)
    report = next(e["report"] for e in run.events() if e["type"] == "preflight")
    assert report["evaluation"]["batch_size"] == 2
    assert run.config()["eval_batch_size"] == 2
