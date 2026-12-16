"""Checkpoint timelines use repeated measurements and restore the supplied model."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import Context, Sink, Skip  # noqa: E402
from training_tracker.analysis import timeline as timelines  # noqa: E402
from training_tracker.store.analysis import list_results, load_result  # noqa: E402


def _context(count=3):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.ReLU())
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2) * 9)
    trajectory = [
        (i * 10, {"0.weight": torch.diag(torch.tensor([float(i), 0.0]))}) for i in range(count)
    ]
    return Context(
        model,
        "cpu",
        layers=["1"],
        loader=[torch.ones(3, 2), torch.ones(2, 2)],
        metric=lambda output: output[:, 0],
        loss_fn=lambda model, batch: model(batch).square().mean(),
        trajectory=trajectory,
    )


def _series(data):
    return {entry["label"]: entry for entry in data["blocks"][0]["series"]}


def test_timeline_tracks_known_metric_loss_dead_counts_and_ablation(tmp_path):
    ctx = _context()
    ctx.model[1].eval()
    parameter = ctx.model[0].weight
    parameter.requires_grad_(False)
    parameter.grad = torch.ones_like(parameter)
    gradient = parameter.grad
    original = copy.deepcopy(ctx.model.state_dict())
    data = timelines.timeline(
        Sink(tmp_path / "run", step=5), ctx, ["metric", "loss", "dead_units", "ablation"]
    )
    series = _series(data)
    assert series["metric"]["x"] == [0, 10, 20]
    assert series["metric"]["y"] == [0, 1, 2]
    assert series["loss"]["y"] == [0, 0.5, 2]
    assert series["dead units in layer 1"]["y"] == [2, 1, 1]
    assert series["metric change: unit 0 of layer 1"]["y"] == [0, -1, -2]
    assert series["metric change: unit 1 of layer 1"]["y"] == [0, 0, 0]
    assert torch.equal(ctx.model.state_dict()["0.weight"], original["0.weight"])
    assert ctx.model.training and ctx.model[0].training and not ctx.model[1].training
    assert parameter.requires_grad is False and parameter.grad is gradient
    assert torch.equal(parameter.grad, torch.ones_like(parameter))
    assert all(not module._forward_hooks for module in ctx.model.modules())
    record = load_result(tmp_path / "run", "timeline-step5")
    assert record["kind"] == "report" and record["data"] == data
    assert record["params"]["analyses"] == ["metric", "loss", "dead_units", "ablation"]
    assert record["images"] == [] and len(list_results(tmp_path / "run")) == 1


def test_limits_include_early_and_late_checkpoints_and_same_bounded_data():
    ctx = _context(10)
    consumed = []

    def batches():
        for index in range(100):
            consumed.append(index)
            yield torch.ones(2, 2)

    ctx.loader = batches()
    data = timelines.timeline(
        None, ctx, ["metric"], max_checkpoints=3, max_batches=2, max_samples=3
    )
    assert _series(data)["metric"]["x"] == [0, 40, 90]
    assert consumed == [0, 1]
    assert "same 3 examples" in data["summary"] and "Limits applied" in data["summary"]
    ctx.loader = [torch.ones(1, 2)]
    data = timelines.timeline(None, ctx, ["metric"], max_checkpoints=1)
    assert _series(data)["metric"]["x"] == [90]


def test_exception_and_bad_checkpoint_restore_weights_flags_modes_and_gradients():
    ctx = _context()
    ctx.model[1].eval()
    original = copy.deepcopy(ctx.model.state_dict())
    ctx.model[0].weight.grad = torch.ones_like(ctx.model[0].weight)
    gradient = ctx.model[0].weight.grad

    def fail(_output):
        raise ValueError("intentional failure")

    ctx.metric = fail
    with pytest.raises(ValueError, match="intentional failure"):
        timelines.timeline(None, ctx, ["ablation"])
    assert torch.equal(ctx.model.state_dict()["0.weight"], original["0.weight"])
    assert ctx.model.training and not ctx.model[1].training
    assert ctx.model[0].weight.grad is gradient and torch.equal(gradient, torch.ones_like(gradient))
    assert all(not module._forward_hooks for module in ctx.model.modules())
    ctx.trajectory = [(0, {"0.weight": torch.ones(3, 3)})]
    with pytest.raises(RuntimeError):
        timelines.timeline(None, ctx, ["dead_units"])
    assert torch.equal(ctx.model.state_dict()["0.weight"], original["0.weight"])


def test_budget_is_checked_between_checkpoints(monkeypatch):
    ctx = _context()
    clock = iter([0.0, 0.0, 2.0, 2.0])
    monkeypatch.setattr(timelines.time, "perf_counter", lambda: next(clock))
    data = timelines.timeline(None, ctx, ["metric"], max_seconds=1.0)
    assert _series(data)["metric"]["x"] == [0]
    assert "1-second budget" in data["summary"]


def test_entrypoint_inputs_fallback_and_context_validation(tmp_path):
    sink = Sink(tmp_path / "run", step=5)
    bare = Context(torch.nn.Identity(), "cpu")
    with pytest.raises(Skip):
        timelines.ANALYSES["timeline"](bare, sink, {})
    ctx = _context()
    ctx.loader = None
    ctx.inputs = torch.ones(2, 2)
    timelines.ANALYSES["timeline"](ctx, sink, {"timeline_analyses": "metric,dead_units"})
    assert len(list_results(tmp_path / "run")) == 1
    ctx.inputs = None
    with pytest.raises(Skip, match="loader or inputs"):
        timelines.timeline(None, ctx)
    ctx.inputs = torch.ones(2, 2)
    with pytest.raises(ValueError, match="chosen from"):
        timelines.timeline(None, ctx, ["sae"])
    for kwargs in ({"max_seconds": 0}, {"max_batches": 0}, {"threshold": -1}):
        with pytest.raises(ValueError):
            timelines.timeline(None, ctx, **kwargs)


def test_loss_fallback_ablation_and_no_files_without_sink(tmp_path):
    ctx = _context()
    ctx.metric = None
    data = timelines.timeline(None, ctx, ["ablation"])
    assert _series(data)["loss change: unit 0 of layer 1"]["y"] == [0, -0.5, -2]
    assert list(tmp_path.iterdir()) == []


def test_dead_detection_uses_any_position_not_mean_cancellation():
    model = torch.nn.Sequential(torch.nn.Identity())
    ctx = Context(
        model,
        "cpu",
        layers=["0"],
        inputs=torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]]),
        trajectory=[(0, {})],
    )
    data = timelines.timeline(None, ctx)
    assert _series(data)["dead units in layer 0"]["y"] == [1]


@pytest.mark.parametrize(
    "batch",
    [
        torch.eye(3).flip(0),
        (torch.eye(3).flip(0),),
        (torch.eye(3).flip(0), "metadata"),
        (torch.eye(3).flip(0), torch.tensor([0, 1])),
    ],
)
def test_loader_never_borrows_context_targets(batch):
    model = torch.nn.Sequential(torch.nn.Identity())
    ctx = Context(
        model,
        "cpu",
        layers=["0"],
        inputs=torch.eye(3),
        targets=torch.arange(3),
        forward=model,
        loader=[batch],
        trajectory=[(0, {})],
    )
    for analyses in (["metric"], ["ablation"]):
        with pytest.raises(Skip, match="labelled loader"):
            timelines.timeline(None, ctx, analyses)
    assert not model[0]._forward_hooks


def test_loader_uses_its_own_labels_and_inputs_fallback_uses_context_labels():
    model = torch.nn.Sequential(torch.nn.Identity())
    ctx = Context(
        model,
        "cpu",
        layers=["0"],
        inputs=torch.eye(3),
        targets=torch.arange(3),
        forward=model,
        loader=[(torch.eye(3).flip(0), torch.tensor([2, 1, 0]))],
        trajectory=[(0, {})],
    )
    data = timelines.timeline(None, ctx, ["metric", "ablation"])
    assert _series(data)["metric"]["y"] == [1]
    for unit in range(3):
        assert _series(data)[f"metric change: unit {unit} of layer 0"]["y"] == pytest.approx(
            [-1 / 3]
        )
    # A labelled loader is sufficient without unrelated context targets.
    ctx.targets = None
    assert _series(timelines.timeline(None, ctx, ["metric"]))["metric"]["y"] == [1]
    ctx.loader, ctx.targets = None, torch.arange(3)
    assert _series(timelines.timeline(None, ctx, ["metric"]))["metric"]["y"] == [1]


def test_forward_without_targets_labels_loss_fallback_as_loss():
    ctx = _context()
    ctx.metric = None
    ctx.forward = ctx.model
    data = timelines.timeline(None, ctx, ["metric", "ablation"])
    series = _series(data)
    assert "metric" not in series
    assert series["loss"]["y"] == [0, 0.5, 2]
    assert series["loss change: unit 0 of layer 1"]["y"] == [0, -0.5, -2]


def test_dead_units_capture_precedes_inplace_relu():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.ReLU(inplace=True))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2))
    ctx = Context(
        model,
        "cpu",
        layers=["0"],
        inputs=-torch.ones(2, 2),
        trajectory=[(0, copy.deepcopy(model.state_dict()))],
    )
    data = timelines.timeline(None, ctx)
    assert _series(data)["dead units in layer 0"]["y"] == [0]


def test_a_checkpoint_that_is_the_model_s_own_state_dict_is_measured_as_it_was():
    # `model.state_dict()` hands out the model's live tensors, which loading the checkpoints
    # before it overwrites.
    ctx = _context()
    ctx.trajectory[-1] = (20, ctx.model.state_dict())
    data = timelines.timeline(None, ctx, ["metric"])
    assert _series(data)["metric"]["y"] == [0, 1, 9]
    assert torch.equal(ctx.model[0].weight, torch.eye(2) * 9)
