"""Activation interventions on tiny networks with exactly known effects."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import (  # noqa: E402
    Context,
    Sink,
    Skip,
    patching,  # noqa: E402
)
from training_tracker.store.analysis import list_results, load_result  # noqa: E402


class Branches(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.signal = torch.nn.Linear(2, 2, bias=False)
        self.unused = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.signal.weight.copy_(torch.eye(2))
            self.unused.weight.copy_(torch.eye(2))
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        used = self.signal(inputs)
        self.unused(inputs)
        return used[..., 0]


def _rows(data):
    return next(block["rows"] for block in data["blocks"] if block["type"] == "table")


def _snapshot(model):
    return (
        copy.deepcopy(model.state_dict()),
        [module.training for module in model.modules()],
        [parameter.requires_grad for parameter in model.parameters()],
        [parameter.grad for parameter in model.parameters()],
        [
            None if parameter.grad is None else parameter.grad.clone()
            for parameter in model.parameters()
        ],
    )


def _unchanged(model, before):
    state, modes, flags, gradients, values = before
    assert all(torch.equal(model.state_dict()[key], value) for key, value in state.items())
    assert [module.training for module in model.modules()] == modes
    assert [parameter.requires_grad for parameter in model.parameters()] == flags
    for parameter, gradient, value in zip(model.parameters(), gradients, values, strict=True):
        assert parameter.grad is gradient
        if value is not None:
            assert torch.equal(parameter.grad, value)
    assert all(not module._forward_hooks for module in model.modules())


def test_real_patching_restores_only_the_causal_branch_and_unit(tmp_path):
    model = Branches()
    model.signal.eval()
    model.unused.weight.requires_grad_(False)
    model.signal.weight.grad = torch.full_like(model.signal.weight, 7)
    before = _snapshot(model)
    clean, corrupted = torch.tensor([[2.0, 9.0], [4.0, 7.0]]), torch.zeros(2, 2)
    sink = Sink(tmp_path / "run", step=5)
    data = patching.activation_patching(
        sink, model, clean, corrupted, ["signal", "unused"], lambda output: output
    )
    assert _rows(data) == [["layer signal", 3.0, 1.0], ["layer unused", 0.0, 0.0]]
    units = patching.activation_patching(
        None, model, clean, corrupted, ["signal"], lambda output: output, units=[0, 1]
    )
    assert _rows(units) == [
        ["unit 0 of layer signal", 3.0, 1.0],
        ["unit 1 of layer signal", 0.0, 0.0],
    ]
    record = load_result(tmp_path / "run", "activation-patching-step5")
    assert record["kind"] == "report" and record["data"] == data
    assert record["params"]["max_samples"] == 32 and record["seconds"] >= 0
    assert len(list_results(tmp_path / "run")) == 1
    _unchanged(model, before)


def test_attribution_equals_real_patching_for_linear_model_in_two_forwards(tmp_path):
    model = Branches()
    model.signal.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = torch.ones_like(parameter)
    before = _snapshot(model)
    clean, corrupted = torch.ones(3, 2), torch.zeros(3, 2)
    actual = patching.activation_patching(
        None, model, clean, corrupted, ["signal", "unused"], lambda output: output
    )
    calls = model.calls
    data = patching.attribution_patching(
        Sink(tmp_path / "run", step=5),
        model,
        clean,
        corrupted,
        ["signal", "unused"],
        lambda output: output,
        real_patching=actual,
    )
    assert model.calls - calls == 2
    for approximate, real in zip(_rows(data), _rows(actual), strict=True):
        assert approximate[0] == real[0]
        assert approximate[1:] == pytest.approx(real[1:])
    comparison = [block for block in data["blocks"] if block["type"] == "table"][1]
    assert all(row[3] < 1e-7 for row in comparison["rows"])
    assert load_result(tmp_path / "run", "attribution-patching-step5")["data"] == data
    _unchanged(model, before)


def test_positions_respect_sequence_and_channel_axes():
    class SequenceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = torch.nn.Identity()

        def forward(self, inputs):
            return self.features(inputs)[:, 1, 0]

    sequence = SequenceModel()
    clean = torch.ones(2, 3, 2)
    data = patching.activation_patching(
        None,
        sequence,
        clean,
        torch.zeros_like(clean),
        ["features"],
        lambda output: output,
        units=[0],
        positions=[0, 1],
    )
    assert [row[-1] for row in _rows(data)] == [0, 1]

    class ImageModel(SequenceModel):
        def forward(self, inputs):
            return self.features(inputs)[:, 0, 1, 2]

    images = ImageModel()
    clean = torch.ones(2, 3, 4, 5)
    data = patching.attribution_patching(
        None,
        images,
        clean,
        torch.zeros_like(clean),
        ["features"],
        lambda output: output,
        units=[0, 1],
        positions=[(1, 2)],
    )
    assert [row[-1] for row in _rows(data)] == [1, 0]


@pytest.mark.parametrize("function", [patching.activation_patching, patching.attribution_patching])
def test_equal_metrics_report_undefined_recovery_and_caps(function):
    model = Branches()
    clean = torch.ones(5, 2)
    data = function(
        None,
        model,
        clean,
        clean.clone(),
        ["signal", "unused"],
        lambda output: output,
        max_samples=2,
        max_layers=1,
        units=[0, 1],
        max_units=1,
    )
    assert len(_rows(data)) == 1 and _rows(data)[0][-1] is None
    assert "undefined" in data["summary"] and "Limits applied" in data["summary"]


@pytest.mark.parametrize("function", [patching.activation_patching, patching.attribution_patching])
def test_errors_leave_modes_flags_gradients_and_hooks_unchanged(function):
    model = Branches()
    model.signal.eval()
    model.signal.weight.requires_grad_(False)
    model.signal.weight.grad = torch.ones_like(model.signal.weight)
    before = _snapshot(model)

    def fail(output):
        raise ValueError("intentional metric failure")

    with pytest.raises(ValueError, match="intentional"):
        function(None, model, torch.ones(2, 2), torch.zeros(2, 2), ["signal"], fail)
    _unchanged(model, before)


def test_patching_checks_shapes_units_positions_and_limits():
    model = Branches()
    inputs = torch.ones(2, 2)
    with pytest.raises(ValueError, match="matching shapes"):
        patching.activation_patching(None, model, inputs, inputs[:1], ["signal"], lambda x: x)
    for kwargs in ({"units": [2]}, {"positions": [0]}, {"max_samples": 0}):
        with pytest.raises(ValueError):
            patching.activation_patching(
                None, model, inputs, inputs * 0, ["signal"], lambda x: x, **kwargs
            )
    assert all(not module._forward_hooks for module in model.modules())


def test_steering_has_computable_linear_effect_and_gallery(tmp_path):
    model = Branches()
    model.signal.eval()
    before = _snapshot(model)
    data = patching.steering(
        Sink(tmp_path / "run", step=5),
        model,
        torch.zeros(2, 2),
        torch.tensor([[2.0, 0.0]]),
        torch.zeros(1, 2),
        "signal",
        lambda output: output,
        strengths=[-1, 0, 1, 2],
        render=lambda output: torch.sigmoid(output[:, None, None].expand(-1, 3, 3)),
    )
    assert _rows(data) == [[-1.0, -2.0, -2.0], [0.0, 0.0, 0.0], [1.0, 2.0, 2.0], [2.0, 4.0, 4.0]]
    record = load_result(tmp_path / "run", "steering-step5")
    assert record["data"] == data and len(record["images"]) == 8
    assert all(
        (tmp_path / "run" / "artifacts" / path).read_bytes().startswith(b"\x89PNG")
        for path in record["images"]
    )
    _unchanged(model, before)


def test_steering_shows_the_first_tensor_of_an_output_without_a_render_function():
    class Pictures(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.signal = torch.nn.Identity()

        def forward(self, x):
            x = self.signal(x)
            return torch.sigmoid(x).reshape(-1, 1, 2, 2), x.sum(dim=1)

    data = patching.steering(
        None,
        Pictures(),
        torch.zeros(3, 4),
        torch.ones(1, 4),
        torch.zeros(1, 4),
        "signal",
        lambda output: output[1],
        strengths=[0, 1],
        max_images=2,
    )
    # One channel of an `(N, 1, H, W)` tensor is a grey picture.
    (gallery,) = [item for item in data["blocks"] if item["type"] == "gallery"]
    assert [len(group["items"]) for group in gallery["groups"]] == [2, 2]


def test_steering_without_image_output_and_failure_cleanup():
    model = Branches()
    before = _snapshot(model)
    data = patching.steering(
        None,
        model,
        torch.zeros(2, 2),
        torch.ones(2, 2),
        torch.zeros(2, 2),
        "signal",
        lambda output: output,
        strengths=[0, 1, 2],
        max_strengths=2,
    )
    assert "Limits applied" in data["summary"]
    assert any("not images" in block.get("text", "") for block in data["blocks"])
    with pytest.raises(ValueError):
        patching.steering(
            None,
            model,
            torch.zeros(2, 3, 2),
            torch.ones(2, 2),
            torch.zeros(2, 2),
            "signal",
            lambda output: output,
        )
    _unchanged(model, before)


def test_entrypoints_require_context_and_share_real_patch_comparison(tmp_path):
    model = Branches()
    sink = Sink(tmp_path / "run", step=5)
    bare = Context(model, "cpu")
    for entry in patching.ANALYSES.values():
        with pytest.raises(Skip):
            entry(bare, sink, {})
    ctx = Context(
        model,
        "cpu",
        layers=["signal", "unused"],
        metric=lambda output: output,
        clean_inputs=torch.ones(2, 2),
        corrupted_inputs=torch.zeros(2, 2),
        inputs=torch.zeros(2, 2),
        positive_inputs=torch.ones(2, 2),
        negative_inputs=torch.zeros(2, 2),
    )
    for entry in patching.ANALYSES.values():
        entry(ctx, sink, {})
    assert len(list_results(tmp_path / "run")) == 3
    result = load_result(tmp_path / "run", "attribution-patching-step5")
    assert result["params"]["compared_real_patching"] is True


def test_context_loss_and_target_score_fallbacks(tmp_path):
    model = torch.nn.Sequential(torch.nn.Identity())
    common = dict(layers=["0"], clean_inputs=torch.ones(2, 2), corrupted_inputs=torch.zeros(2, 2))
    sink = Sink(tmp_path / "run", step=5)
    loss_ctx = Context(model, "cpu", loss_fn=lambda model, batch: model(batch).mean(), **common)
    patching.ANALYSES["activation_patching"](loss_ctx, sink, {})
    score_ctx = Context(model, "cpu", forward=model, targets=torch.tensor([0, 1]), **common)
    patching.ANALYSES["attribution_patching"](score_ctx, sink, {})
    assert _rows(load_result(tmp_path / "run", "activation-patching-step5")["data"])[0][-1] == 1
    assert _rows(load_result(tmp_path / "run", "attribution-patching-step5")["data"])[0][-1] == 1


def test_cpu_operation_fallback_is_reported(monkeypatch):
    original = torch.where
    calls = 0

    def unsupported_once(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise NotImplementedError("simulated unsupported operator")
        return original(*args)

    monkeypatch.setattr(torch, "where", unsupported_once)
    data = patching.activation_patching(
        None,
        Branches(),
        torch.ones(2, 2),
        torch.zeros(2, 2),
        ["signal"],
        lambda output: output,
        units=[0],
    )
    assert _rows(data)[0][-1] == 1
    assert any("CPU" in block.get("text", "") for block in data["blocks"])


def test_sink_none_writes_no_files(tmp_path):
    model = Branches()
    clean, corrupted = torch.ones(2, 2), torch.zeros(2, 2)
    patching.activation_patching(None, model, clean, corrupted, ["signal"], lambda output: output)
    patching.attribution_patching(None, model, clean, corrupted, ["signal"], lambda output: output)
    patching.steering(None, model, corrupted, clean, corrupted, "signal", lambda output: output)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("function", [patching.activation_patching, patching.attribution_patching])
def test_recovery_is_undefined_for_float32_rounding_gap(function):
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        model[0].weight.fill_(1)
    corrupted = torch.ones(2, 1)
    clean = corrupted + torch.finfo(torch.float32).eps
    data = function(None, model, clean, corrupted, ["0"], lambda out: out)
    assert _rows(data)[0][-1] is None
    assert "rounding error" in data["summary"]
    # A small absolute score with a meaningful relative gap still has a recovery.
    data = function(None, model, clean * 1e-15, corrupted * 0, ["0"], lambda out: out)
    assert _rows(data)[0][-1] == pytest.approx(1)


def test_whole_layer_replacement_does_not_alias_the_saved_clean_tensor():
    clean = torch.tensor([[-2.0, 3]])
    replacement = patching._replacement(torch.zeros_like(clean), clean, None, None, [])
    torch.relu_(replacement)
    assert torch.equal(clean, torch.tensor([[-2.0, 3]]))


@pytest.mark.parametrize("function", [patching.activation_patching, patching.attribution_patching])
def test_inplace_residual_patching_restores_half_the_difference(function):
    class Residual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.layer.weight.fill_(1)

        def forward(self, inputs):
            output = self.layer(inputs)
            output += inputs
            return output

    model = Residual()
    before = _snapshot(model)
    data = function(None, model, torch.full((2, 1), 2.0), torch.ones(2, 1), ["layer"], lambda x: x)
    assert _rows(data) == [["layer layer", 3, 0.5]]
    _unchanged(model, before)


def test_attribution_uses_corrupted_gradient_before_inplace_nonlinearity():
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False), torch.nn.ReLU(inplace=True))
    with torch.no_grad():
        model[0].weight.fill_(1)
    before = _snapshot(model)
    clean, corrupted = torch.full((2, 1), 3.0), -torch.ones(2, 1)
    actual = patching.activation_patching(None, model, clean, corrupted, ["0"], lambda x: x)
    estimated = patching.attribution_patching(None, model, clean, corrupted, ["0"], lambda x: x)
    assert _rows(actual) == [["layer 0", 3, 1]]
    assert _rows(estimated) == [["layer 0", 0, 0]]
    steering = patching.steering(
        None,
        model,
        torch.ones(2, 1),
        -torch.ones(2, 1),
        -torch.full((2, 1), 3.0),
        "0",
        lambda x: x,
        strengths=[0, 1],
    )
    assert _rows(steering) == [[0, 1, 0], [1, 3, 2]]
    _unchanged(model, before)


def test_full_recovery_explanation_is_only_for_whole_layers():
    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity())
    inputs = torch.ones(2, 2)
    report = patching.activation_patching(None, model, inputs, inputs * 0, ["0", "1"], lambda x: x)
    assert any("sequential model" in item.get("text", "") for item in report["blocks"])
    partial = patching.activation_patching(
        None, model, inputs, inputs * 0, ["0"], lambda x: x[:, 0], units=[0]
    )
    assert not any("sequential model" in item.get("text", "") for item in partial["blocks"])


def test_nonlinear_estimate_marks_unreliable_rows_and_names_them():
    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.ReLU())
    clean, corrupted = torch.ones(2, 1), -torch.ones(2, 1)
    actual = patching.activation_patching(None, model, clean, corrupted, ["0", "1"], lambda x: x)
    report = patching.attribution_patching(
        None, model, clean, corrupted, ["0", "1"], lambda x: x, real_patching=actual
    )
    comparison = [item for item in report["blocks"] if item["type"] == "table"][1]
    assert comparison["rows"][0][-1] == "linear estimate unreliable here"
    assert comparison["rows"][1][-1] == ""
    assert "Linear estimate unreliable here: layer 0." in report["summary"]


def test_steering_labels_from_context_and_options(tmp_path):
    ctx = Context(
        Branches(),
        "cpu",
        layers=["signal"],
        metric=lambda x: x,
        inputs=torch.zeros(2, 2),
        positive_inputs=torch.ones(2, 2),
        negative_inputs=torch.zeros(2, 2),
        extra={"positive_label": "digit 1", "negative_label": "digit 0"},
    )
    sink = Sink(tmp_path / "run", step=1)
    patching.ANALYSES["steering"](ctx, sink, {"negative_label": "digit 2"})
    record = load_result(sink.run_dir, sink.recorded[-1])
    assert "digit 1 minus digit 2" in record["data"]["summary"]
    assert record["params"]["positive_label"] == "digit 1"
