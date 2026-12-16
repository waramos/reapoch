"""The convolutional MNIST VAE (`train_conv.py`) and its analysis spec, on synthetic CPU data."""

from __future__ import annotations

import importlib.util
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "mnist_vae"


def _load(name: str, file: str, **beside):
    """Load a script that imports the scripts beside it by the names they have there.

    The names are lent only while it loads, because other examples' tests load a train.py
    of their own.
    """
    others = {key: sys.modules.get(key) for key in beside}
    sys.modules.update(beside)
    try:
        spec = importlib.util.spec_from_file_location(name, EXAMPLE / file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for key, other in others.items():
            if other is None:
                del sys.modules[key]
            else:
                sys.modules[key] = other


base = _load("vae_train", "train.py")
conv = _load("vae_train_conv", "train_conv.py", train=base)


def test_the_loss_builds_only_the_reconstruction_terms_it_uses(monkeypatch):
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(4, 1, 28, 28, generator=generator)
    logits = torch.randn(4, 784, generator=generator)
    mu, log_var = torch.randn(4, 2, generator=generator), torch.randn(4, 2, generator=generator)
    pred, target = torch.sigmoid(logits), x.flatten(1)
    mse = F.mse_loss(pred, target, reduction="sum") / 4
    ssim = (1 - conv.ssim_per_image(pred.view(-1, 1, 28, 28), x)).sum() / 4 * 784
    for recon, expected in (("mse", mse), ("ssim", ssim), ("mix", mse + 0.5 * ssim)):
        cfg = SimpleNamespace(recon=recon, ssim_weight=0.5)
        assert torch.equal(conv.conv_loss(logits, x, mu, log_var, 0.1, cfg)[1], expected)
    # "mse" used to build SSIM's five convolutions on every step and throw them away.
    monkeypatch.setattr(conv, "ssim_per_image", lambda *images: pytest.fail("SSIM was built"))
    conv.conv_loss(logits, x, mu, log_var, 0.1, SimpleNamespace(recon="mse", ssim_weight=0.5))


def test_a_set_smaller_than_mnist_keeps_a_twelfth_for_validation(store, monkeypatch):
    from training_tracker.store import list_runs

    # Without a `mnist` alias the script trains on 6,000 synthetic images, and it once held
    # out only what lay past the 55,000th: nothing, so the first validation divided by zero.
    images = torch.rand(80, 1, 28, 28, generator=torch.Generator().manual_seed(3))
    monkeypatch.setattr(conv, "load_data", lambda run, cfg: (images[:64], images[64:], "toy"))
    monkeypatch.setenv("TT_BACKEND", "cpu")
    argv = ["epochs=1", "channels=4", "hidden=8", "latent_dim=2", "batch_size=16", "num_workers=0"]
    monkeypatch.setattr(sys, "argv", ["train_conv.py", *argv])
    conv.main()
    (reader,) = list_runs()
    assert reader.state() == "finished"
    data = next(event for event in reader.events() if event["type"] == "data")
    assert (data["train"], data["val"], data["test"]) == (59, 5, 16)
    assert reader.series(["val/ssim"])["val/ssim"]


def test_the_conv_spec_reads_idx_files_with_the_readers_of_train_py(tmp_path, monkeypatch):
    from training_tracker.sdk.config import Config

    raw = tmp_path / "MNIST" / "raw"
    raw.mkdir(parents=True)
    pixels = bytes(range(256)) * 18 + bytes(range(96))  # six images of 28 x 28
    labels = bytes([0, 1, 2, 1, 0, 1])
    (raw / "t10k-images-idx3-ubyte").write_bytes(struct.pack(">IIII", 2051, 6, 28, 28) + pixels)
    (raw / "t10k-labels-idx1-ubyte").write_bytes(struct.pack(">II", 2049, 6) + labels)
    spec = _load("vae_analysis_spec_conv", "analysis_spec_conv.py", train=base, train_conv=conv)
    monkeypatch.setattr(spec, "resolve_alias", lambda alias: tmp_path)
    config = {"latent_dim": 2, "channels": 4, "hidden": 8, "data": "toy", "beta": 0.1}
    config.update(recon="mse", ssim_weight=1.0)
    ctx = spec.build(SimpleNamespace(config=Config(config), device="cpu", state=None))
    expected = torch.tensor(list(pixels), dtype=torch.uint8).view(6, 1, 28, 28).float() / 255
    assert torch.equal(ctx.inputs, expected)
    assert torch.equal(ctx.positive_inputs, expected[[1, 3, 5]])
    assert torch.equal(ctx.negative_inputs, expected[[0, 4]])
