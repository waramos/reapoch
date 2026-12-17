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
    assert [row[2] for row in rows] == [0, 2, 1, 2]
    assert [row[3] for row in rows] == [9.0, 5.0, 4.0, 2.0]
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
    assert [item["value"] for item in block(data, "bars")["items"]] == [0.5]


def test_feature_visualization_improves_activation_and_is_deterministic(tmp_path):
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1, bias=False))
    with torch.no_grad():
        net[0].weight.fill_(1)
    sink = Sink(tmp_path / "run", step=5)
    kwargs = dict(
        input_shape=(1, 4, 4),
        inputs=torch.ones(2, 1, 4, 4),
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
    units.unit_attribution(None, net, inputs, "0", unit=0, baseline=torch.zeros_like(inputs))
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


def _count_forwards(net):
    calls = {"n": 0}
    forward = net.forward

    def counted(*args, **kwargs):
        calls["n"] += 1
        return forward(*args, **kwargs)

    net.forward = counted
    return calls


def _three_layers():
    torch.manual_seed(3)
    return torch.nn.Sequential(
        torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, 5), torch.nn.Linear(5, 1)
    )


def test_unit_analyses_share_one_pass_over_the_data(tmp_path):
    torch.manual_seed(4)
    loader = [torch.randn(5, 4), torch.randn(3, 4)]
    layers = ["0", "1", "2"]
    net = _three_layers()
    before = snapshot(net)
    calls = _count_forwards(net)
    ctx = Context(net, "cpu", loader=loader, layers=layers, metric=lambda output: output)
    sink = Sink(tmp_path / "run", step=5)
    units.ANALYSES["top_examples"](ctx, sink, {})
    units.ANALYSES["dead_units"](ctx, sink, {})
    # Two batches, read once for three layers and two analyses.
    assert calls["n"] == 2
    units.ANALYSES["ablation"](ctx, sink, {"max_units": 2})
    # Ablation scores a baseline and two units for each layer, and collects nothing again.
    assert calls["n"] == 2 + 3 * (1 + 2) * 2
    assert_unchanged(net, before)

    # Each record is the one the analysis gives when it reads the data by itself.
    alone = _three_layers()
    for layer in layers:
        for kind, function in (
            ("top-examples", units.top_examples),
            ("dead-units", units.dead_units),
        ):
            name = f"{kind}-{layer}-step5"
            expected = function(None, alone, loader, layer, max_samples=256)
            stored = load_result(sink.run_dir, name)["data"]
            assert stored["blocks"] == expected["blocks"], name
            assert stored["summary"] == expected["summary"], name


def test_a_shared_pass_reports_its_own_limits_and_a_layer_that_did_not_run():
    net = _three_layers()
    loader = [torch.ones(4, 4), torch.ones(4, 4), torch.ones(4, 4)]
    shared = units.collect(net, loader, ["0"], max_batches=2, max_samples=6)
    assert sum(len(batch) for batch in shared["batches"]) == 6 and shared["capped"]
    assert shared["stats"]["0"]["mean"].shape == (6, 6)
    result = units.dead_units(None, net, [], "0", shared=shared)
    assert "6 examples" in result["summary"] and "2 batches" in result["summary"]
    with pytest.raises(ValueError, match="did not run"):
        units.top_examples(None, net, [], "2", shared=shared)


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


@pytest.mark.parametrize("width,max_units", [(300, None), (4096, 300), (300, 8)])
def test_dead_units_entry_counts_the_whole_layer_and_only_caps_bars(tmp_path, width, max_units):
    net = torch.nn.Sequential(torch.nn.Identity())
    inputs = torch.zeros(3, width)
    inputs[0, :8] = 1
    ctx = Context(net, "cpu", loader=[inputs], layers=["0"])
    sink = Sink(tmp_path / "run", step=5)
    options = {} if max_units is None else {"max_units": max_units}
    units.ANALYSES["dead_units"](ctx, sink, options)
    data = load_result(sink.run_dir, "dead-units-0-step5")["data"]
    tiles = {item["label"]: item["value"] for item in block(data, "tiles")["items"]}
    assert tiles["Dead units"] == width - 8
    assert tiles["Total units"] == width
    assert f"{width - 8} of {width} units" in data["summary"]
    bars = block(data, "bars")["items"]
    assert len(bars) == 8
    assert all(item["value"] == pytest.approx(1 / 3) for item in bars)
    assert "Showing" in data["summary"]


@pytest.mark.parametrize(
    "name,inputs,reason",
    [
        ("unit_attribution", torch.ones(2, 4, dtype=torch.long), "floating point"),
        ("feature_visualization", torch.ones(2, 4, dtype=torch.long), "floating point"),
        ("feature_visualization", torch.ones(2, 4), "image inputs"),
        ("feature_visualization", torch.ones(2, 5, 4, 4), "image inputs"),
    ],
)
def test_entry_skips_unsupported_input_types(tmp_path, name, inputs, reason):
    ctx = Context(model(), "cpu", inputs=inputs, layers=["0"])
    with pytest.raises(Skip, match=reason):
        units.ANALYSES[name](ctx, Sink(tmp_path / "run", step=5), {})


def test_units_measure_layer_before_inplace_relu():
    net = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.ReLU(inplace=True))
    with torch.no_grad():
        net[0].weight.copy_(torch.eye(2))
    before = snapshot(net)
    inputs = torch.tensor([[-1.0, 2], [-3.0, 1], [-2.0, 5]])
    top = units.top_examples(None, net, [inputs], "0", units=[0])
    assert [row[3] for row in block(top, "table")["rows"]] == [-1, -2, -3]
    dead = units.dead_units(None, net, [inputs], "0")
    assert block(dead, "tiles")["items"][0]["value"] == 0
    gradient = units.unit_attribution(None, net, inputs, "0", unit=0)
    assert dict(block(gradient, "table")["rows"]) == {0: 1, 1: 0}
    integral = units.unit_attribution(
        None, net, inputs, "0", unit=0, baseline=torch.zeros_like(inputs)
    )
    assert dict(block(integral, "table")["rows"]) == {0: -2, 1: 0}
    mean = units.ablation(
        None,
        net,
        [torch.tensor([[-1.0, 0], [3.0, 0]])],
        "0",
        units=[0],
        mode="mean",
        metric=lambda out: out[:, 0],
    )
    assert block(mean, "table")["rows"] == [["unit 0 of layer 0", 1, -0.5]]
    assert_unchanged(net, before)


def test_feature_visualization_optimizes_before_inplace_relu():
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1, bias=False), torch.nn.ReLU(inplace=True))
    with torch.no_grad():
        net[0].weight.fill_(-1)
    before = snapshot(net)
    data = units.feature_visualization(
        None,
        net,
        "0",
        (1, 2, 2),
        inputs=torch.ones(2, 1, 2, 2),
        steps=30,
        learning_rate=1,
        jitter=0,
        total_variation=0,
        norm_penalty=0,
    )
    assert block(data, "table")["rows"][0][1] == pytest.approx(0)
    assert_unchanged(net, before)


def test_channel_reduction_has_known_top_examples_and_gradients():
    net = torch.nn.Sequential(torch.nn.Identity())
    inputs = torch.tensor([[[[1.0, 2, 3]], [[9.0, 12, 15]]], [[[4.0, 5, 6]], [[1.0, 2, 3]]]])
    top = units.top_examples(None, net, [inputs], "0", top_k=1)
    assert block(top, "table")["rows"] == [
        ["unit 1 of layer 0", 1, 0, 12],
        ["unit 0 of layer 0", 1, 1, 5],
    ]
    gradient = units.unit_attribution(None, net, inputs, "0", unit=0)
    assert dict(block(gradient, "table")["rows"]) == pytest.approx(
        {0: 1 / 3, 1: 1 / 3, 2: 1 / 3, 3: 0, 4: 0, 5: 0}
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_activity_selection_and_dead_requested_units(explicit):
    net = torch.nn.Sequential(torch.nn.Identity())
    inputs = torch.tensor([[0.0, -4.0, 2.0], [0.0, 4.0, 1.0]])
    selected = [0, 2] if explicit else None
    top = units.top_examples(None, net, [inputs], "0", units=selected, top_k=1)
    assert [r[0] for r in block(top, "table")["rows"]] == (
        ["unit 0 of layer 0", "unit 2 of layer 0"]
        if explicit
        else ["unit 1 of layer 0", "unit 2 of layer 0"]
    )
    ablation = units.ablation(None, net, [inputs], "0", units=selected, metric=lambda x: x)
    attribution = units.unit_attribution(None, net, inputs, "0", unit=0 if explicit else None)
    for report in (top, ablation, attribution):
        assert ("Requested units inactive on these" if explicit else "skipped 1") in report[
            "summary"
        ]
    if not explicit:
        assert "unit 1" in attribution["summary"]


@pytest.mark.parametrize("explicit", [False, True])
def test_all_dead_layers_only_emit_text(explicit):
    net = torch.nn.Sequential(torch.nn.ReLU())
    inputs = -torch.ones(2, 1, 2, 2)
    selection = [0] if explicit else None
    reports = [
        units.top_examples(None, net, [inputs], "0", units=selection),
        units.ablation(None, net, [inputs], "0", units=selection, metric=lambda x: x),
        units.unit_attribution(None, net, inputs, "0", unit=0 if explicit else None),
        units.feature_visualization(None, net, "0", (1, 2, 2), inputs=inputs, units=selection),
    ]
    for report in reports:
        assert "Every unit" in report["summary"]
        assert [item["type"] for item in report["blocks"]] == ["text"]


def test_spatial_activity_does_not_cancel_and_weights_examples():
    net = torch.nn.Sequential(torch.nn.Identity())
    inputs = torch.tensor([[[[4.0, -4.0]], [[1.0, 1.0]]], [[[0.0, 0.0]], [[1.0, 1.0]]]])
    data = units.top_examples(None, net, [inputs[:1], inputs[1:]], "0", top_k=1)
    assert block(data, "table")["rows"][0][0] == "unit 0 of layer 0"
    assert "Chose the 2 most active units." in data["summary"] and "skipped" not in data["summary"]


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 1, 3, 4), (2, 3, 3, 4), (1, 1, 201, 202)])
def test_image_attribution_signed_heatmap_and_original_pixel_coordinates(shape):
    class Weighted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output = torch.nn.Identity()

        def forward(self, x):
            weights = torch.arange(x.shape[-2] * x.shape[-1]).reshape(x.shape[-2:]) - 2
            return self.output((x * weights).flatten(1).sum(1, keepdim=True))

    inputs = torch.ones(shape)
    report = units.unit_attribution(None, Weighted(), inputs, "output")
    heatmap = block(report, "heatmap")
    assert heatmap["signed"] is True
    assert len(heatmap["rows"]) == min(shape[-2], 200)
    assert len(heatmap["cols"]) == min(shape[-1], 200)
    rows = block(report, "table")["rows"]
    assert len(rows) == 10
    assert rows[0] == [shape[-2] - 1, shape[-1] - 1, shape[-2] * shape[-1] - 3]
    if shape[-1] < 200:
        assert heatmap["matrix"][0][0] == -2


def test_flat_attribution_default_cap():
    report = units.unit_attribution(
        None, torch.nn.Sequential(torch.nn.Identity()), torch.ones(2, 100), "0"
    )
    assert len(block(report, "table")["rows"]) == 50


def test_dead_unit_ranges_and_rare_alive_limit():
    net = torch.nn.Sequential(torch.nn.Identity())
    inputs = torch.zeros(2, 100)
    inputs[0, 10:90] = 1
    inputs[:, 90:] = 1
    report = units.dead_units(None, net, [inputs], "0")
    assert "10 dead units: 0–9" in block(report, "text")["text"]
    bars = block(report, "bars")
    assert bars["max"] == 1
    assert len(bars["items"]) == 50
    assert bars["items"][0]["label"] == "unit 10 of layer 0"
    assert all(item["value"] == 0.5 for item in bars["items"])


def test_units_are_ranked_in_a_stable_order_and_only_living_ones_are_listed():
    # Ties keep the order of the units. NaN, zero and negative zero are not activity.
    activity = torch.tensor([0.5, 0.0, 2.0, 0.5, float("nan"), 2.0, -0.0, 1.0])
    assert units._chosen(None, activity, max_units=200)[:2] == ([2, 5, 7, 0, 3], False)
    assert units._chosen(None, activity, max_units=4)[:2] == ([2, 5, 7, 0], True)
    # Fractions of examples: 0, 3/4, 1/4, 1, 1/4 and 1/2. The least active living units come
    # first, and a unit active on every example is not shown.
    inputs = torch.tensor(
        [
            [0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ]
    )
    net = torch.nn.Sequential(torch.nn.Identity())
    for limit, shown in ((200, [2, 4, 5, 1]), (3, [2, 4, 5])):
        report = units.dead_units(None, net, [inputs], "0", max_units=limit)
        labels = [item["label"] for item in block(report, "bars")["items"]]
        assert labels == [f"unit {unit} of layer 0" for unit in shown]


def test_feature_selection_uses_analysis_inputs_and_explicit_override(tmp_path):
    net = torch.nn.Sequential(torch.nn.Identity())
    inputs = torch.ones(2, 3, 2, 2)
    inputs[:, 0] = 0
    inputs[:, 2] = 2
    ctx = Context(net, "cpu", inputs=inputs, layers=["0"])
    sink = Sink(tmp_path / "run", step=1)
    units.ANALYSES["feature_visualization"](ctx, sink, {"steps": 1, "max_units": 1})
    record = load_result(sink.run_dir, sink.recorded[-1])
    assert record["params"]["units"] == [2]
    assert "skipped 1" in record["data"]["summary"]
    explicit = units.feature_visualization(
        None, net, "0", (3, 2, 2), inputs=inputs, units=[0], steps=1
    )
    assert "Requested units inactive on these" in explicit["summary"]
    assert block(explicit, "table")["rows"][0][0] == "unit 0 of layer 0"
