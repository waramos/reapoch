"""Sparse dictionary recovery and intervention checks on small CPU models."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import Context, Sink, Skip, sae  # noqa: E402
from training_tracker.store.analysis import list_results, load_result  # noqa: E402


def tiles(data):
    block = next(block for block in data["blocks"] if block["type"] == "tiles")
    return {item["label"]: item["value"] for item in block["items"]}


def identity(width):
    model = torch.nn.Sequential(torch.nn.Linear(width, width, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(width))
    return model


def loss(model, batch):
    return (model(batch) - batch).square().mean()


def sparse_data():
    generator = torch.Generator().manual_seed(17)
    directions, _ = torch.linalg.qr(torch.randn(8, 4, generator=generator))
    codes = torch.zeros(192, 4)
    indices = torch.randint(4, (192, 2), generator=generator)
    values = 0.5 + torch.rand(192, 2, generator=generator)
    codes.scatter_add_(1, indices, values)
    return codes @ directions.T, directions


def artifact(sink, name=None):
    record = load_result(sink.run_dir, name or sink.recorded[-1])
    path = sink.run_dir / record["params"]["artifact"]
    return record, torch.load(path, weights_only=True)


def test_known_sparse_dictionary_recovery_and_stored_report(tmp_path):
    values, directions = sparse_data()
    sink = Sink(tmp_path / "run", step=5)
    data = sae.sparse_autoencoder(
        sink,
        identity(8),
        [values],
        "0",
        loss_fn=loss,
        features=4,
        k=2,
        steps=250,
        max_seconds=20,
        batch_size=64,
        seed=5,
    )
    record, saved = artifact(sink)
    decoder = saved["state_dict"]["decoder"]
    similarity = (directions.T @ decoder).abs().max(dim=1).values
    assert (similarity > 0.95).sum() >= 3
    assert tiles(data)["Fraction of variance unexplained"] < 0.05
    assert tiles(data)["Average active features"] <= 2
    assert torch.allclose(decoder.norm(dim=0), torch.ones(4), atol=1e-6)
    assert record["kind"] == "report" and record["data"] == data
    assert record["step"] == 5 and record["seconds"] >= 0
    assert len(list_results(sink.run_dir)) == 1
    assert set(saved) == {"state_dict", "mode", "k", "layer", "unit_axis", "features", "width"}
    assert "Dictionary saved at artifacts/" in str(data)
    assert "Inputs cannot be shown as images" in str(data)

    # Reloading the artifact reproduces the reported replacement loss.
    dictionary = sae._Dictionary(torch.zeros(8, 4), saved["mode"], saved["k"])
    dictionary.load_state_dict(saved["state_dict"])
    with torch.no_grad():
        reconstructed, _ = dictionary(values)
    error = float((reconstructed - values).square().mean())
    assert tiles(data)["Original loss"] == 0
    assert tiles(data)["Reconstructed loss"] == pytest.approx(error)
    assert tiles(data)["Change in loss"] == pytest.approx(error)


def test_seed_determinism_and_distinct_artifacts(tmp_path):
    values, _ = sparse_data()
    sink = Sink(tmp_path / "run", step=5)
    net = identity(8)
    rng = torch.random.get_rng_state().clone()
    for _ in range(2):
        sae.sparse_autoencoder(
            sink,
            net,
            [values],
            "0",
            loss_fn=loss,
            features=4,
            k=2,
            steps=25,
            seed=12,
        )
    first, first_saved = artifact(sink, sink.recorded[0])
    second, second_saved = artifact(sink, sink.recorded[1])
    assert first["params"]["artifact"] != second["params"]["artifact"]
    assert tiles(first["data"]) == tiles(second["data"])
    for name, value in first_saved["state_dict"].items():
        assert torch.equal(value, second_saved["state_dict"][name])
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_initialization_keeps_the_last_available_direction():
    values = torch.eye(3)
    directions = sae._initial_directions(values, 3, torch.Generator().manual_seed(0))
    assert torch.equal(directions.abs().max(dim=1).values, torch.ones(3))


def test_l1_penalty_changes_sparsity_objective():
    values, _ = sparse_data()
    common = dict(loss_fn=loss, features=4, mode="l1", steps=80, seed=3)
    unpenalized = sae.sparse_autoencoder(None, identity(8), [values], "0", l1=0, **common)
    penalized = sae.sparse_autoencoder(None, identity(8), [values], "0", l1=1, **common)
    assert (
        tiles(penalized)["Average active features"] < tiles(unpenalized)["Average active features"]
    )
    assert (
        tiles(penalized)["Mean squared reconstruction error"]
        > tiles(unpenalized)["Mean squared reconstruction error"]
    )
    assert "No dictionary was saved" in str(penalized)


def test_top_examples_alignment_images_and_metric(tmp_path):
    values = torch.tensor([[1.0, 0], [4.0, 0], [0.0, 2], [0.0, 3]])
    sink = Sink(tmp_path / "run", step=5)
    data = sae.sparse_autoencoder(
        sink,
        identity(2),
        [values[:1], values[1:]],
        "0",
        metric=lambda output: output,
        features=2,
        k=1,
        steps=1,
        top_k=1,
        render=lambda x: x.reshape(-1, 1, 2) / 4,
    )
    tables = {block["title"]: block["rows"] for block in data["blocks"] if block["type"] == "table"}
    best = {row[0]: row[1] for row in tables["Top examples"]}
    for feature, unit, similarity, frequency in tables["Alignment with individual units"]:
        assert best[feature] == (1 if unit == "unit 0 of layer 0" else 3)
        assert similarity > 0.999
        assert frequency == 0.5
    assert tiles(data)["Original metric"] == pytest.approx(1.25)
    assert tiles(data)["Change in metric"] == pytest.approx(0, abs=1e-6)
    record, _ = artifact(sink)
    assert len(record["images"]) == 2
    for path in record["images"]:
        assert (sink.run_dir / "artifacts" / path).read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("shape", [(4, 2, 2, 3), (4, 3, 2)])
def test_spatial_and_sequence_positions_are_reconstructed(shape):
    values = torch.arange(torch.tensor(shape).prod()).reshape(shape).float() / 10
    data = sae.sparse_autoencoder(
        None,
        torch.nn.Sequential(torch.nn.Identity()),
        [values],
        "0",
        loss_fn=loss,
        features=2,
        k=2,
        steps=5,
        max_activations=8,
    )
    assert tiles(data)["Original loss"] == 0
    assert tiles(data)["Reconstructed loss"] >= 0
    assert "8 activation vectors" in data["summary"]


def test_zero_variance_dead_and_dense_features():
    data = sae.sparse_autoencoder(
        None,
        identity(2),
        [torch.zeros(4, 2)],
        "0",
        loss_fn=loss,
        features=2,
        k=1,
        steps=1,
    )
    assert tiles(data)["Fraction of variance unexplained"] is None
    assert tiles(data)["Dead features"] == 2
    assert tiles(data)["Dense features"] == 0
    assert "Variance is zero" in str(data)


def test_model_unchanged_after_success_and_exception():
    net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    net.train()
    net[1].eval()
    net[0].bias.requires_grad_(False)
    net[0].weight.grad = torch.full_like(net[0].weight, 7)
    modes = [module.training for module in net.modules()]
    flags = [parameter.requires_grad for parameter in net.parameters()]
    grads = [None if p.grad is None else p.grad.clone() for p in net.parameters()]
    weights = {name: value.clone() for name, value in net.state_dict().items()}

    def check():
        assert [module.training for module in net.modules()] == modes
        assert [parameter.requires_grad for parameter in net.parameters()] == flags
        for parameter, grad in zip(net.parameters(), grads, strict=True):
            assert parameter.grad is None if grad is None else torch.equal(parameter.grad, grad)
        assert all(torch.equal(weights[name], value) for name, value in net.state_dict().items())
        assert all(not module._forward_hooks for module in net.modules())

    values = torch.ones(4, 2)
    sae.sparse_autoencoder(None, net, [values], "0", loss_fn=loss, steps=2)
    check()
    calls = 0

    def fail_during_replacement(output):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("replacement failed")
        return output

    with pytest.raises(RuntimeError, match="replacement failed"):
        sae.sparse_autoencoder(
            None,
            net,
            [values],
            "0",
            metric=fail_during_replacement,
            steps=1,
        )
    check()


def test_step_time_sample_and_feature_budgets(tmp_path):
    sink = Sink(tmp_path / "run", step=5)
    data = sae.sparse_autoencoder(
        sink,
        identity(2),
        [torch.ones(8, 2)],
        "0",
        loss_fn=loss,
        steps=5,
        max_seconds=1e-12,
        features=10,
        max_features=3,
        max_samples=4,
        max_batches=1,
        max_activations=2,
    )
    assert tiles(data)["Training steps"] == 0
    assert "Limits:" in data["summary"]
    _, saved = artifact(sink)
    assert saved["features"] == 3
    assert torch.allclose(saved["state_dict"]["decoder"].norm(dim=0), torch.ones(3))


def test_training_device_failure_retries_on_cpu(monkeypatch):
    original = sae._train
    devices = []

    def train(*args):
        devices.append(args[-2])
        if len(devices) == 1:
            raise NotImplementedError("operator unavailable")
        return original(*args)

    monkeypatch.setattr(sae, "_train", train)
    # Model transfers remain CPU-only; the simulated accelerator fails only in training.
    monkeypatch.setattr(sae, "to_device", lambda values, _device: values)
    score = sae._score
    monkeypatch.setattr(
        sae,
        "_score",
        lambda model, batches, _device, loss_fn, metric: score(
            model, batches, "cpu", loss_fn, metric
        ),
    )
    data = sae.sparse_autoencoder(
        None,
        identity(2),
        [torch.ones(4, 2)],
        "0",
        device="unavailable",
        loss_fn=loss,
        steps=2,
    )
    assert devices == ["unavailable", "cpu"]
    assert "trained on CPU after a device operation failed" in str(data)


def test_entry_point_and_missing_requirements(tmp_path):
    sink = Sink(tmp_path / "run", step=5)
    net = identity(2)
    ctx = Context(net, "cpu", loader=[torch.ones(4, 2)], layers=["0"], loss_fn=loss)
    sae.ANALYSES["sparse_autoencoder"](ctx, sink, {"steps": 1})
    assert len(list_results(sink.run_dir)) == 1
    with pytest.raises(Skip):
        sae.ANALYSES["sparse_autoencoder"](Context(net, "cpu"), sink, {})
    ctx.loss_fn = None
    with pytest.raises(Skip, match="loss_fn or metric"):
        sae.ANALYSES["sparse_autoencoder"](ctx, sink, {})
    ctx.loss_fn = loss
    with pytest.raises(ValueError, match="max_layers"):
        sae.ANALYSES["sparse_autoencoder"](ctx, sink, {"max_layers": 0})


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "other"},
        {"steps": 0},
        {"k": 0},
        {"features": 0},
        {"max_features": 401},
        {"max_samples": 0},
        {"max_activations": 0},
        {"max_seconds": float("nan")},
        {"learning_rate": float("inf")},
        {"l1": -1},
        {"dense_threshold": 0},
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        sae.sparse_autoencoder(None, identity(2), [torch.ones(4, 2)], "0", loss_fn=loss, **options)


def test_invalid_data_and_missing_metric():
    net = identity(2)
    with pytest.raises(ValueError, match="loss_fn or metric"):
        sae.sparse_autoencoder(None, net, [torch.ones(4, 2)], "0")
    with pytest.raises(ValueError, match="no examples"):
        sae.sparse_autoencoder(None, net, [], "0", loss_fn=loss)
    with pytest.raises(ValueError, match="finite"):
        sae.sparse_autoencoder(None, net, [torch.full((4, 2), float("nan"))], "0", loss_fn=loss)
    with pytest.raises(ValueError, match="nonempty"):
        sae.sparse_autoencoder(
            None,
            torch.nn.Sequential(torch.nn.Identity()),
            [torch.empty(4, 0)],
            "0",
            loss_fn=loss,
        )
