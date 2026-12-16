"""The VesselMNIST3D example, on a few random volumes (CPU only)."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from training_tracker.store import RunReader, list_runs  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "vessel_3d" / "train.py"


def _load():
    spec = importlib.util.spec_from_file_location("vessel_3d_train", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vessel = _load()
NUMPY_CODES = {np.dtype(v): k for k, v in vessel.DTYPES.items()}


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata=None) -> Path:
    """The format by hand: a length, a JSON header, then the raw little-endian tensors."""
    header: dict = {"__metadata__": metadata or {}}
    body = b""
    for name, array in tensors.items():
        raw = np.ascontiguousarray(array).astype(array.dtype.newbyteorder("<")).tobytes()
        header[name] = {
            "dtype": NUMPY_CODES[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [len(body), len(body) + len(raw)],
        }
        body += raw
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + body)
    return path


def checkpoint_2d(path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    """A 2D ResNet-18 with torchvision's names, as a safetensors file of random weights."""
    rng = np.random.default_rng(0)
    tensors = {}
    for name, value in vessel.VesselNet().state_dict().items():
        shape = tuple(value.shape)
        if name == "conv1.weight":
            shape = (64, 3, 7, 7)
        if value.dtype == torch.int64:
            tensors[name] = np.array(3, dtype=np.int64)
        else:
            tensors[name] = rng.standard_normal(shape).astype(np.float32)
    tensors["fc.weight"] = rng.standard_normal((1000, 512)).astype(np.float32)
    tensors["fc.bias"] = np.zeros(1000, np.float32)
    return write_safetensors(path, tensors), tensors


def tiny_npz(path: Path) -> Path:
    rng = np.random.default_rng(1)

    def part(count: int) -> tuple[np.ndarray, np.ndarray]:
        images = rng.integers(0, 256, (count, 16, 16, 16), dtype=np.uint8)
        labels = (np.arange(count) % 2).reshape(-1, 1).astype(np.uint8)
        return images, labels

    arrays = {}
    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        arrays[f"{split}_images"], arrays[f"{split}_labels"] = part(count)
    np.savez(path, **arrays)
    return path


def train(monkeypatch, data: Path, **settings) -> RunReader:
    overrides = [f"data={data}", "epochs=1", "batch_size=4", "eval_batch_size=4", "threads=2"]
    overrides += [f"{key}={value}" for key, value in settings.items()]
    monkeypatch.setattr(sys, "argv", ["train.py", *overrides])
    vessel.main()
    return max(list_runs(), key=lambda reader: reader.status().get("ended_at") or 0)


def test_read_safetensors_returns_each_tensor_with_its_type_and_shape(tmp_path):
    tensors = {
        "a": np.arange(6, dtype=np.float32).reshape(2, 3),
        "b": np.array([1, -2, 3], dtype=np.int64),
        "c": np.array([[0.5, 1.5]], dtype=np.float16),
        "d": np.arange(4, dtype=np.int32),
    }
    path = write_safetensors(tmp_path / "t.safetensors", tensors, {"format": "pt"})
    read = vessel.read_safetensors(path)
    assert sorted(read) == ["a", "b", "c", "d"]
    for name, array in tensors.items():
        assert read[name].dtype == torch.from_numpy(array).dtype
        np.testing.assert_array_equal(read[name].numpy(), array)


def test_read_safetensors_refuses_a_header_that_is_not_one(tmp_path):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(struct.pack("<Q", 200_000_000) + b"{}")
    with pytest.raises(ValueError, match="not a safetensors header"):
        vessel.read_safetensors(path)


def test_roc_auc_against_hand_computed_values():
    # Positives 0.35 and 0.8, negatives 0.1 and 0.4: three of the four pairs in order.
    assert vessel.roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    assert vessel.roc_auc(np.array([0.3, 0.3, 0.9]), np.array([0, 1, 1])) == 0.75
    assert vessel.roc_auc(np.array([0.9, 0.1]), np.array([0, 1])) == 0.0
    assert np.isnan(vessel.roc_auc(np.array([0.2, 0.4]), np.array([0, 0])))


def test_load_2d_folds_the_colour_channels_and_leaves_out_the_classifier(tmp_path):
    path, tensors = checkpoint_2d(tmp_path / "model.safetensors")
    model = vessel.VesselNet()
    left_out = model.load_2d(vessel.read_safetensors(path))
    assert left_out == {"missing": ["fc.weight", "fc.bias"], "unexpected": []}
    expected = tensors["conv1.weight"].sum(axis=1, keepdims=True)
    np.testing.assert_allclose(model.conv1.weight.detach().numpy(), expected, rtol=1e-5)
    np.testing.assert_array_equal(
        model.layer2[0].conv1.weight.detach().numpy(), tensors["layer2.0.conv1.weight"]
    )


def test_training_from_random_weights_records_the_result(store, tmp_path, monkeypatch):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    run = train(monkeypatch, tiny_npz(tmp_path / "tiny.npz"))
    series = run.series()
    assert len(series["val/auc"]) == 1 and len(series["test/auc"]) == 1
    events = run.events()
    assert next(e for e in events if e["type"] == "start_from")["source"] == "random weights"
    data = next(e for e in events if e["type"] == "data")
    assert (data["train"], data["val"], data["test"], data["size"]) == (8, 4, 4, 16)
    result = next(e for e in events if e["type"] == "result")
    assert result["chosen_on"] == "val/auc" and result["epoch"] == 1
    kinds = {a["file"]: a["kind"] for a in run.artifacts()}
    assert kinds == {"train.py": "source", "predictions.npz": "predictions"}
    with np.load(run.paths.artifacts_dir / "predictions.npz") as saved:
        assert saved["test_scores"].shape == (4,) and saved["val_labels"].shape == (4,)
    assert run.declarations()["primary"] == "val/auc"


def test_training_from_a_2d_checkpoint_records_where_it_started(store, tmp_path, monkeypatch):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    weights, _ = checkpoint_2d(tmp_path / "model.safetensors")
    run = train(
        monkeypatch,
        tiny_npz(tmp_path / "tiny.npz"),
        weights=weights,
        source="example/resnet18",
        limit=4,
    )
    events = run.events()
    start = next(e for e in events if e["type"] == "start_from")
    assert start["source"] == "example/resnet18"
    assert start["missing"] == ["fc.weight", "fc.bias"] and start["unexpected"] == []
    assert next(e for e in events if e["type"] == "data")["train"] == 4
    assert len(run.series()["val/auc"]) == 1
