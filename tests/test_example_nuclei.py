"""The nuclei U-Net example, on a few random images (CPU only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from training_tracker.store import RunReader, list_runs  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "nuclei_unet" / "train.py"


def train(monkeypatch, data: Path, epochs: int) -> RunReader:
    """Run the example's `main` in this process and return the run it wrote to."""
    spec = importlib.util.spec_from_file_location("nuclei_unet_train", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    overrides = [f"data={data}", f"epochs={epochs}", "base=4", "batch_size=4"]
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
