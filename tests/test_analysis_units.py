"""Known-answer tests for unit analysis, including state restoration."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import (  # noqa: E402
    Context,
    Sink,
    Skip,
    units,  # noqa: E402
)
from training_tracker.store.analysis import list_results, load_result  # noqa: E402


def model():
    net = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 1, bias=False))
    with torch.no_grad():
        net[0].weight.copy_(torch.eye(2))
        net[1].weight.copy_(torch.tensor([[1.0, 0.0]]))
    return net


def block(data, kind):
    return next(item for item in data["blocks"] if item["type"] == kind)


def snapshot(net):
    return (
        [m.training for m in net.modules()],
        [p.requires_grad for p in net.parameters()],
        [None if p.grad is None else p.grad.clone() for p in net.parameters()],
        {k: v.clone() for k, v in net.state_dict().items()},
    )


def assert_unchanged(net, state):
    modes, flags, grads, weights = state
    assert [m.training for m in net.modules()] == modes
    assert [p.requires_grad for p in net.parameters()] == flags
    for parameter, grad in zip(net.parameters(), grads, strict=True):
        assert parameter.grad is None if grad is None else torch.equal(parameter.grad, grad)
    assert all(torch.equal(weights[k], v) for k, v in net.state_dict().items())
    assert all(not m._forward_hooks for m in net.modules())


def test_top_examples_known_units_and_stored_report(tmp_path):
    net = model()
    inputs = torch.tensor([[1.0, 9], [4.0, 3], [2.0, 5]])
    sink = Sink(tmp_path / "run", step=5)
    data = units.top_examples(sink, net, [inputs[:2], inputs[2:]], "0", top_k=2)
    rows = block(data, "table")["rows"]
    assert [row[2] for row in rows] == [1, 2, 0, 2]
    assert [row[3] for row in rows] == [4.0, 2.0, 9.0, 5.0]
    stored = load_result(sink.run_dir, "top-examples-0-step5")
    assert stored["kind"] == "report" and stored["data"] == data
    assert stored["params"]["max_samples"] == 256 and stored["seconds"] >= 0
    assert len(list_results(sink.run_dir)) == 1


def test_top_examples_images_render_and_limits(tmp_path):
    net = torch.nn.Sequential(torch.nn.Identity())
    images = torch.arange(24).reshape(3, 1, 2, 4).float() / 24
    sink = Sink(tmp_path / "run", step=5)
    data = units.top_examples(sink, net, [images], "0", top_k=2, max_samples=2)
    assert len(block(data, "gallery")["groups"][0]["items"]) == 2
    stored = load_result(sink.run_dir, sink.recorded[-1])
    assert len(stored["images"]) == 2 and "Limits" in data["summary"]
    for image in stored["images"]:
        assert (sink.run_dir / "artifacts" / image).read_bytes().startswith(b"\x89PNG")
    flat = images.flatten(1)
    data = units.top_examples(
        None, net, [flat], "0", units=[0], top_k=1, render=lambda x: x.reshape(-1, 2, 4)
    )
    assert block(data, "gallery")


def test_attribution_gradient_and_integral_are_exact():
    net = model()
    inputs = torch.tensor([[2.0, 7.0], [4.0, 9.0]])
    gradient = units.unit_attribution(None, net, inputs, "0", unit=0)
    assert dict(block(gradient, "table")["rows"]) == {0: 1.0, 1: 0.0}
    integral = units.unit_attribution(
        None, net, inputs, "0", unit=1, baseline=torch.zeros_like(inputs), steps=8
    )
    assert dict(block(integral, "table")["rows"]) == {0: 0.0, 1: 8.0}


def test_ablation_zero_mean_whole_layer_and_metric():
    net = model()
    inputs = torch.tensor([[1.0, 3], [3.0, 9]])

    def loss(m, x):
        return m(x).square().mean()

    zero = units.ablation(None, net, [inputs], "0", loss_fn=loss)
    rows = block(zero, "table")["rows"]
    assert rows == [["unit 0 of layer 0", 0.0, -5.0], ["unit 1 of layer 0", 5.0, 0.0]]
    mean = units.ablation(None, net, [inputs], "0", loss_fn=loss, mode="mean")
    assert block(mean, "table")["rows"][0] == ["unit 0 of layer 0", 4.0, -1.0]
    whole = units.ablation(None, net, [inputs], "0", metric=lambda out: out, whole_layer=True)
    assert block(whole, "table")["rows"] == [["layer 0", 0.0, -2.0]]


def test_dead_units_counts_any_position_without_cancellation():
    net = torch.nn.Sequential(torch.nn.Identity())
    inputs = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]])
    data = units.dead_units(None, net, [inputs], "0")
    assert block(data, "tiles")["items"][0]["value"] == 1
    assert [item["value"] for item in block(data, "bars")["items"]] == [0.5, 0.0]


def test_feature_visualization_improves_activation_and_is_deterministic(tmp_path):
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1, bias=False))
    with torch.no_grad():
        net[0].weight.fill_(1)
    sink = Sink(tmp_path / "run", step=5)
    kwargs = dict(
        input_shape=(1, 4, 4),
        steps=12,
        learning_rate=0.1,
        seed=4,
        total_variation=0.05,
        norm_penalty=0.001,
        jitter=1,
    )
    first = units.feature_visualization(sink, net, "0", **kwargs)
    second = units.feature_visualization(sink, net, "0", **kwargs)
    assert first == second
    assert block(first, "table")["rows"][0][1] > 0.9
    records = [load_result(sink.run_dir, name) for name in sink.recorded]
    assert (sink.run_dir / "artifacts" / records[0]["images"][0]).read_bytes() == (
        sink.run_dir / "artifacts" / records[1]["images"][0]
    ).read_bytes()


def test_success_and_failure_leave_mixed_modes_flags_gradients_and_weights_unchanged():
    net = model()
    net.train()
    net[1].eval()
    net[0].weight.grad = torch.ones_like(net[0].weight) * 7
    net[1].weight.requires_grad_(False)
    before = snapshot(net)
    inputs = torch.ones(3, 2)
    units.unit_attribution(None, net, inputs, "0", baseline=torch.zeros_like(inputs))
    units.top_examples(None, net, [inputs], "0")
    units.dead_units(None, net, [inputs], "0")
    units.ablation(None, net, [inputs], "0", metric=lambda output: output)
    assert_unchanged(net, before)

    def fail(_output):
        raise RuntimeError("test failure")

    with pytest.raises(RuntimeError, match="test failure"):
        units.ablation(None, net, [inputs], "0", metric=fail)
    with pytest.raises(ValueError, match="unit is outside"):
        units.unit_attribution(None, net, inputs, "0", unit=99)
    assert_unchanged(net, before)


def test_entry_points_record_and_skip_missing_context(tmp_path):
    net = model()
    inputs = torch.ones(3, 2)
    ctx = Context(
        net, "cpu", loader=[inputs], inputs=inputs, layers=["0"], metric=lambda output: output
    )
    sink = Sink(tmp_path / "run", step=5)
    for name in ("top_examples", "unit_attribution", "ablation", "dead_units"):
        units.ANALYSES[name](ctx, sink, {"max_units": 2})
    assert len(list_results(sink.run_dir)) == 4
    for function in units.ANALYSES.values():
        with pytest.raises(Skip):
            function(Context(net, "cpu"), sink, {})


def test_invalid_limits_and_empty_data():
    net = model()
    with pytest.raises(ValueError, match="no examples"):
        units.top_examples(None, net, [], "0")
    with pytest.raises(ValueError, match="units must"):
        units.top_examples(None, net, [torch.ones(2, 2)], "0", units=[2])
    with pytest.raises(ValueError, match="input_shape"):
        units.feature_visualization(None, net, "0", (2,))


def test_capped_work_and_unequal_batch_weighting():
    net = model()
    batches = [torch.ones(1, 2), torch.ones(3, 2) * 3]
    result = units.ablation(
        None, net, batches, "0", loss_fn=lambda m, x: m(x).square().mean(), max_units=1
    )
    assert block(result, "tiles")["items"][0]["value"] == 7.0
    assert "Limits" in result["summary"]
