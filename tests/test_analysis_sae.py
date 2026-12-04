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
    _, held_out = sae._split_batches([values], seed=5)
    with torch.no_grad():
        reconstructed, _ = dictionary(held_out[0])
    error = float((reconstructed - held_out[0]).square().mean())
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


def test_initialization_is_independent_of_training_vectors():
    directions = sae._initial_directions(torch.eye(3), 3, torch.Generator().manual_seed(0))
    other = sae._initial_directions(torch.ones(20, 3), 3, torch.Generator().manual_seed(0))
    assert torch.equal(directions, other)
    assert torch.allclose(directions.norm(dim=0), torch.ones(3))
    assert (directions.abs().max(dim=0).values < 0.999).all()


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


def test_top_examples_alignment_images_and_metric(tmp_path, monkeypatch):
    monkeypatch.setattr(sae, "_train", lambda *args: (sae._Dictionary(torch.eye(2), "topk", 1), 1))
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
        assert frequency == (1 if unit == "unit 0 of layer 0" else 0)
    assert tiles(data)["Original metric"] == pytest.approx(0.5)
    assert tiles(data)["Change in metric"] == pytest.approx(0, abs=1e-6)
    record, _ = artifact(sink)
    assert len(record["images"]) == 2
    for path in record["images"]:
        assert (sink.run_dir / "artifacts" / path).read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("spatial", [True, False])
def test_spatial_and_sequence_positions_are_reconstructed(spatial, monkeypatch):
    # Keep channels 0 and 1 and remove channel 2 at every position. Different
    # channel and position weights make a reversed or confused axis fail.
    sequence = torch.tensor([[[1.0, 2, 3], [4, 5, 6]]]).repeat(5, 1, 1)
    values = sequence.permute(0, 2, 1).unsqueeze(2) if spatial else sequence
    monkeypatch.setattr(
        sae, "_train", lambda *args: (sae._Dictionary(torch.eye(3)[:, :2], "topk", 2), 1)
    )

    def readout(output):
        positions = output.squeeze(2).permute(0, 2, 1) if spatial else output
        weights = torch.tensor([[1.0, 2, 4], [3, 5, 7]])
        return (positions * weights).sum((1, 2))

    data = sae.sparse_autoencoder(
        None,
        torch.nn.Sequential(torch.nn.Identity()),
        [values],
        "0",
        metric=readout,
        features=2,
        k=2,
        steps=5,
        max_activations=8,
    )
    assert tiles(data)["Original metric"] == 96
    assert tiles(data)["Reconstructed metric"] == 42
    assert tiles(data)["Change in metric"] == -54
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


def test_statistics_and_replacement_use_only_held_out_examples(tmp_path, monkeypatch):
    values = torch.arange(1, 61).reshape(20, 3).float()
    trained = []

    def train(rows, *args):
        trained.append(rows.clone())
        return sae._Dictionary(torch.tensor([[1.0, 0], [0, -1], [0, 0]]), "topk", 1), 1

    monkeypatch.setattr(sae, "_train", train)
    scored = []

    def labelled_loss(model, batch):
        x, targets = batch
        assert torch.equal(targets, x * 2)
        scored.append(x.clone())
        return (model(x) - targets).square().mean()

    sink = Sink(tmp_path / "run", step=5)
    data = sae.sparse_autoencoder(
        sink,
        identity(3),
        [(values[:10], values[:10] * 2), (values[10:], values[10:] * 2)],
        "0",
        loss_fn=labelled_loss,
        features=2,
        k=1,
        steps=1,
        seed=8,
    )
    training_ids = set(trained[0][:, 0].tolist())
    held_out = values[torch.tensor([float(row[0]) not in training_ids for row in values])]
    assert len(trained[0]) == 16 and len(held_out) == 4
    assert torch.equal(torch.cat(scored[: len(scored) // 2]), held_out)
    assert torch.equal(torch.cat(scored[len(scored) // 2 :]), held_out)
    reconstructed = held_out * torch.tensor([1.0, 0, 0])
    mse = float((reconstructed - held_out).square().mean())
    stats = tiles(data)
    assert stats["Mean squared reconstruction error"] == pytest.approx(mse)
    assert stats["Fraction of variance unexplained"] == pytest.approx(
        mse / float((held_out - held_out.mean(dim=0)).square().mean())
    )
    assert stats["Original loss"] == pytest.approx(float(held_out.square().mean()))
    assert stats["Reconstructed loss"] == pytest.approx(
        float((reconstructed - held_out * 2).square().mean())
    )
    assert stats["Average active features"] == 1
    assert stats["Dead features"] == 1 and stats["Dense features"] == 1
    assert "Fit on 16 vectors from 16 of 16 training examples" in data["summary"]
    assert "evaluated on 4 vectors from 4 of 4 held-out examples" in data["summary"]
    assert "Fewer than ten training vectors per feature" in data["summary"]


def test_position_sampling_covers_late_examples_and_batches(tmp_path, monkeypatch):
    values = torch.arange(1, 257).float()[:, None, None, None].expand(-1, 2, 28, 28)
    trained = []

    def train(rows, *args):
        trained.append(rows.clone())
        return sae._Dictionary(torch.eye(2), "topk", 1), 1

    monkeypatch.setattr(sae, "_train", train)
    sink = Sink(tmp_path / "run", step=5)
    data = sae.sparse_autoencoder(
        sink,
        torch.nn.Sequential(torch.nn.Identity()),
        list(values.split(64)),
        "0",
        loss_fn=loss,
        features=2,
        steps=1,
    )
    sources = trained[0][:, 0].unique()
    assert len(sources) > 180
    assert sources.min() < 20 and sources.max() > 240
    record, _ = artifact(sink)
    assert record["params"]["training_contributors"] == len(sources)
    assert record["params"]["training_vectors"] == 1638
    assert record["params"]["held_out_vectors"] == 410
    assert f"from {len(sources)} of 204 training examples" in data["summary"]


def test_activity_statistics_do_not_include_training_examples(monkeypatch):
    # Seed 0 holds out examples 4 and 1. Only those examples lack feature 0.
    values = torch.ones(10, 2)
    values[[1, 4]] = torch.tensor([0.0, 2])

    def train(rows, *args):
        assert torch.equal(rows, torch.ones(8, 2))
        return sae._Dictionary(torch.eye(2), "topk", 2), 1

    monkeypatch.setattr(sae, "_train", train)
    data = sae.sparse_autoencoder(
        None, identity(2), [values], "0", loss_fn=loss, features=2, k=2, steps=1
    )
    stats = tiles(data)
    assert stats["Average active features"] == 1
    assert stats["Dead features"] == 1
    assert stats["Dense features"] == 1
    alignment = next(
        block["rows"]
        for block in data["blocks"]
        if block.get("title") == "Alignment with individual units"
    )
    assert {row[0]: row[3] for row in alignment} == {0: 0, 1: 1}


def test_capture_before_inplace_relu_preserves_training_vectors(monkeypatch):
    net = torch.nn.Sequential(identity(2)[0], torch.nn.ReLU(inplace=True))
    values = torch.tensor([[-1.0, 2], [-3, 1], [-2, 5], [-4, 3], [-5, 4]])

    def train(rows, *args):
        assert (rows[:, 0] < 0).all()
        return sae._Dictionary(torch.eye(2), "topk", 2), 1

    monkeypatch.setattr(sae, "_train", train)
    data = sae.sparse_autoencoder(None, net, [values], "0", loss_fn=loss, features=2, steps=1)
    assert tiles(data)["Mean squared reconstruction error"] > 0
    assert tiles(data)["Change in loss"] == 0


def test_one_example_cannot_be_used_for_training_and_evaluation():
    with pytest.raises(Skip, match="at least two examples"):
        sae.sparse_autoencoder(None, identity(2), [torch.ones(1, 2)], "0", loss_fn=loss)


def test_early_stopped_dictionary_does_not_copy_inputs(tmp_path):
    values = torch.randn(64, 32, generator=torch.Generator().manual_seed(9))
    sink = Sink(tmp_path / "run", step=5)
    data = sae.sparse_autoencoder(
        sink, identity(32), [values], "0", loss_fn=loss, max_seconds=1e-12
    )
    _, saved = artifact(sink)
    decoder = saved["state_dict"]["decoder"]
    similarities = (values / values.norm(dim=1, keepdim=True)) @ decoder
    assert similarities.abs().max() < 0.999
    assert tiles(data)["Training steps"] == 0


def test_the_dictionary_is_named_saved_and_placed_with_the_store_held(tmp_path, monkeypatch):
    from training_tracker.store import trash

    home = tmp_path / "home"
    (home / "trash").mkdir(parents=True)
    root = home / "runs" / "r1"
    root.mkdir(parents=True)
    assert trash.run_store(root) == home
    held = []

    def watched(label, real):
        def call(*args, **kwargs):
            try:
                with trash.store_lock(home, 0):
                    held.append((label, False))
            except trash.StoreBusy:
                held.append((label, True))
            return real(*args, **kwargs)

        return call

    monkeypatch.setattr(sae, "unique_name", watched("name", sae.unique_name))
    monkeypatch.setattr(sae.torch, "save", watched("save", sae.torch.save))
    monkeypatch.setattr(sae, "durable_replace", watched("place", sae.durable_replace))
    values, _ = sparse_data()
    sink = Sink(root, step=5)

    def fit():
        sae.sparse_autoencoder(
            sink, identity(8), [values], "0", loss_fn=loss, features=4, k=2, steps=5, seed=12
        )

    fit()
    assert [label for label, _ in held] == ["name", "save", "place"]
    assert all(was for _, was in held)

    # Another analysis has saved its dictionary and not yet recorded its report: its name
    # is taken, and its file is left as it is.
    first = sink.recorded[0]
    (root / "analysis" / f"{first}.json").unlink()
    saved = root / "artifacts" / "analysis" / first / "dictionary.pt"
    before = saved.read_bytes()
    saved.write_bytes(b"another analysis's dictionary")
    fit()
    assert saved.read_bytes() == b"another analysis's dictionary" and before
    assert load_result(root, sink.recorded[1])["params"]["artifact"] != (
        f"artifacts/analysis/{first}/dictionary.pt"
    )

    # A lock file that cannot be opened is not taken for leave to write.
    def refused(*args, **kwargs):
        raise PermissionError("no lock file")

    monkeypatch.setattr(trash.os, "open", refused)
    with pytest.raises(trash.StoreBusy, match="cannot be taken"):
        sink.record("note", "unlocked", {"x": 1})


def test_a_training_script_records_without_the_stores_lock(tmp_path, monkeypatch):
    from training_tracker.store import trash

    home = tmp_path / "home"
    (home / "trash").mkdir(parents=True)
    root = home / "runs" / "r1"
    root.mkdir(parents=True)
    live = type("Run", (), {"dir": root, "_closed": False, "_is_owner": lambda self: True})()

    def refused(*args, **kwargs):
        raise PermissionError("no lock file")

    monkeypatch.setattr(trash.os, "open", refused)
    # The run is held by the process that trains it; its results need no lock.
    Sink(live, step=1).record("note", "during", {"x": 1})
    assert [r["name"] for r in list_results(root)] == ["during"]
    # The same directory, analysed after the run, is not written without it; nor is a
    # sink kept from before the run finished, or one made for anything else with a `dir`.
    with pytest.raises(trash.StoreBusy):
        Sink(root, step=1).record("note", "after", {"x": 1})
    kept = Sink(live, step=1)
    live._closed = True
    with pytest.raises(trash.StoreBusy):
        kept.record("note", "kept", {"x": 1})
    with pytest.raises(trash.StoreBusy):
        Sink(type("Other", (), {"dir": root})(), step=1).record("note", "other", {"x": 1})
