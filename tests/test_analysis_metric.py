"""Batch-aware metrics preserve legacy specs and detect displaced masks."""

from functools import partial
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import (  # noqa: E402  # noqa: E402
    Context,
    Sink,
    patching,
    prepare_metric,
    runner,
    spec,
    timeline,
    units,
)
from training_tracker.store.analysis import load_result  # noqa: E402


class CallableMetric:
    def __call__(self, output, batch):
        return output + batch


class UnreadableMetric:
    @property
    def __signature__(self):
        raise ValueError("no signature")

    def __call__(self, output):
        return output


def positional(output, batch, /):
    return output + batch


def weighted(weight, output, batch):
    return weight * output + batch


@pytest.mark.parametrize(
    "metric, expected",
    [
        (lambda output: output, 3),
        (lambda output, batch: output + batch, 10),
        (lambda output, batch=None: output + batch, 10),
        (lambda output, *, batch=None: output, 3),
        (lambda output, *args: output + args[0], 10),
        (CallableMetric(), 10),
        (partial(weighted, 2), 13),
        (partial(weighted, 2, batch=9), 15),
        (positional, 10),
        (UnreadableMetric(), 3),
    ],
)
def test_metric_signature_decides_whether_to_pass_batch(metric, expected):
    call = prepare_metric(metric)
    assert call(3, 7) == expected
    assert prepare_metric(call) is call


def test_signature_is_read_once_and_metric_type_errors_are_not_retried(monkeypatch):
    from training_tracker import analysis

    original = analysis.inspect.signature
    seen = []

    def signature(metric):
        seen.append(metric)
        return original(metric)

    monkeypatch.setattr(analysis.inspect, "signature", signature)
    call = prepare_metric(lambda output, batch: output)
    for _ in range(4):
        assert call(3, 7) == 3
    assert len(seen) == 1

    def broken(output, batch):
        raise TypeError("inside the metric")

    with pytest.raises(TypeError, match="inside the metric"):
        prepare_metric(broken)(3, 7)


def circles():
    y, x = torch.meshgrid(torch.arange(160), torch.arange(160), indexing="ij")
    truth = ((x - 55).square() + (y - 80).square() <= 40**2).float()[None, None]
    return truth, truth.roll(40, dims=-1)


def segmentation(images, masks, **options):
    return spec.segmentation(
        SimpleNamespace(device="cpu", state=None),
        torch.nn.Identity(),
        images,
        masks,
        loss=torch.nn.functional.mse_loss,
        from_logits=False,
        **options,
    )


def test_two_circles_have_equal_area_but_dice_is_point_39():
    truth, moved = circles()
    ctx = segmentation(truth.repeat(2, 1, 1, 1), truth.repeat(2, 1, 1, 1))
    assert ctx.metric(truth).item() == ctx.metric(moved).item()
    assert ctx.metric(truth, (truth, truth)).item() == 1
    assert round(ctx.metric(moved, (truth, truth)).item(), 2) == 0.39
    assert torch.equal(ctx.targets, truth.repeat(2, 1, 1, 1))


@pytest.mark.parametrize("from_logits", [True, False])
def test_empty_masks_thresholds_and_fallback(from_logits):
    probabilities = torch.tensor([[[[0.0, 0.5, 0.0]]], [[[0.75, 0.5, 0.0]]]])
    masks = torch.tensor([[[[0.0, 0.5, 0.0]]], [[[1.0, 0.0, 0.0]]]])
    ctx = segmentation(probabilities, masks)
    if from_logits:
        ctx = spec.segmentation(
            SimpleNamespace(device="cpu", state=None),
            torch.nn.Identity(),
            probabilities,
            masks,
            loss=torch.nn.functional.mse_loss,
        )
    output = torch.logit(probabilities) if from_logits else probabilities
    assert ctx.metric(output, (probabilities, masks)).tolist() == [1, 1]
    for batch in (None, probabilities, (probabilities, None)):
        assert torch.allclose(ctx.metric(output, batch), probabilities.flatten(1).mean(1))
    assert ctx.metric(output, (probabilities, torch.zeros_like(masks))).tolist() == [1, 0]
    judge = lambda output: output.mean()  # noqa: E731
    assert segmentation(probabilities, masks, metric=judge).metric is judge


class ShiftMask(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Conv2d(1, 1, 1, bias=False)
        with torch.no_grad():
            self.gate.weight.fill_(1)

    def forward(self, inputs):
        present = self.gate(inputs).mean(dim=(1, 2, 3), keepdim=True) > 0
        return torch.where(present, inputs, inputs.roll(40, dims=-1))


def rows(report):
    return next(block["rows"] for block in report["blocks"] if block["type"] == "table")


def test_ablation_detects_a_shift_that_preserves_area():
    truth, _ = circles()
    images = truth.repeat(2, 1, 1, 1)
    ctx = segmentation(images, images)
    model = ShiftMask()
    measured = units.ablation(None, model, [(images, images)], "gate", metric=ctx.metric)
    area = units.ablation(
        None, model, [(images, images)], "gate", metric=lambda out: out.flatten(1).mean(1)
    )
    assert rows(area)[0][2] == 0
    assert rows(measured)[0][1] == pytest.approx(0.39, abs=0.005)
    assert rows(measured)[0][2] == pytest.approx(-0.61, abs=0.005)


@pytest.mark.parametrize(
    "name",
    [
        "ablation",
        "sparse_autoencoder",
        "activation_patching",
        "attribution_patching",
        "steering",
        "timeline",
    ],
)
def test_legacy_and_batch_metrics_agree_through_every_analysis(tmp_path, name):
    inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    targets = torch.full((4,), 2.0)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2))
    calls = []

    def aware(output, batch):
        x, y = batch
        assert len(x) == len(y) == len(output)
        assert torch.equal(y, targets[: len(x)])
        calls.append(x.clone())
        return output[:, 0] - y

    ctx = Context(
        model,
        "cpu",
        loader=[(inputs[:2], targets[:2]), (inputs[2:], targets[2:])],
        inputs=inputs,
        targets=targets,
        layers=["0"],
        clean_inputs=inputs,
        corrupted_inputs=torch.zeros_like(inputs),
        positive_inputs=inputs,
        negative_inputs=torch.zeros_like(inputs),
        trajectory=[(0, {k: v.clone() for k, v in model.state_dict().items()})],
    )
    options = {
        "steps": 2,
        "max_samples": 3,
        "max_units": 1,
        "max_layers": 1,
        "max_batches": 2,
        "features": 2,
        "top_features": 1,
        "strengths": [0, 1],
        "timeline_analyses": ["metric", "ablation"],
    }
    reports = []
    for index, metric in enumerate((lambda output: output[:, 0] - 2, aware)):
        ctx.metric = metric
        sink = Sink(tmp_path / str(index))
        runner.ANALYSES[name](ctx, sink, options)
        reports.append([load_result(sink.run_dir, result)["data"] for result in sink.recorded])
    assert calls
    assert reports[0] == reports[1]
    if name in ("activation_patching", "attribution_patching"):
        assert any(not x.any() for x in calls)
    elif name == "steering":
        assert all(torch.equal(x, inputs[:3]) for x in calls)


def test_patching_cpu_fallback_moves_output_and_batch_together():
    calls = []

    def metric(output, batch):
        calls.append(batch)
        if len(calls) == 1:
            raise NotImplementedError("device operator")
        return output - batch[1]

    notes = []
    output = torch.tensor([3.0])
    assert (
        patching._score(output, prepare_metric(metric), notes, (output, torch.tensor([2.0]))).item()
        == 1
    )
    assert len(calls) == 2 and len(notes) == 1


def test_timeline_context_without_targets_passes_a_pair():
    inputs = torch.ones(2, 2)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    calls = []

    def metric(output, batch):
        assert torch.equal(batch[0], inputs[:1]) and batch[1] is None
        calls.append(batch)
        return output[:, 0]

    ctx = Context(model, "cpu", inputs=inputs, metric=metric, trajectory=[(0, model.state_dict())])
    timeline.timeline(None, ctx, ["metric"], max_samples=1)
    assert len(calls) == 1


def test_old_share_results_stay_labelled_and_new_timeline_uses_dice(tmp_path):
    images = torch.ones(2, 1, 2, 2)
    old_about = {
        "interventions are judged by": "the share of each image that is predicted as foreground"
    }
    sink = Sink(tmp_path, about=old_about)
    sink.record("report", "old-share", {"summary": "old area measurement", "blocks": []})
    ctx = segmentation(images, images)
    ctx.trajectory = [(0, {}), (1, {})]
    timeline.timeline(Sink(tmp_path, about=ctx.about), ctx, ["metric"])
    old = load_result(tmp_path, "old-share")
    new = load_result(tmp_path, "timeline")
    assert old["params"]["spec"] == old_about
    assert old["data"]["summary"] == "old area measurement"
    assert new["params"]["spec"]["interventions are judged by"].startswith("the Dice")
    curve = next(b for b in new["data"]["blocks"] if b["type"] == "curves")
    assert curve["series"][0]["y"] == [1, 1]


def test_timeline_flags_mixed_dice_and_foreground_share():
    images = torch.full((2, 1, 2, 2), 0.25)
    ctx = segmentation(images, torch.zeros_like(images))
    ctx.loader = [(images[:1], ctx.targets[:1]), (images[1:], None)]
    ctx.trajectory = [(0, {}), (1, {})]
    report = timeline.timeline(None, ctx, ["metric"])
    assert "Mixed target availability" in str(report)
    assert "Do not compare this combined measurement as Dice" in str(report)


def test_attribution_patching_gets_a_dice_with_a_gradient():
    """A thresholded mask has no gradient; attribution patching is given soft Dice instead."""
    images = torch.rand(2, 1, 4, 4, generator=torch.Generator().manual_seed(0))
    masks = (images > 0.5).float()
    ctx = segmentation(images, masks)
    # The helper's model outputs probabilities. At 0.5 everywhere, soft Dice is
    # 2 * 0.5 * |truth| / (0.5 * 16 + |truth|).
    output = torch.full((2, 1, 4, 4), 0.5, requires_grad=True)
    soft = ctx.metric(output, (images, masks))
    assert soft.requires_grad
    truth = masks.flatten(1).sum(dim=1)
    assert torch.allclose(soft, truth / (8 + truth))
    hard = ctx.metric(output.detach() + 0.1, (images, masks))
    assert not hard.requires_grad  # the thresholded form, as on a training curve
    assert torch.allclose(hard, 2 * truth / (16 + truth))
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1))
    report = patching.attribution_patching(
        None, model, images, images * 0, ["0"], ctx.metric, targets=masks
    )
    assert report is not None


@pytest.mark.parametrize("name", ["activation_patching", "attribution_patching", "steering"])
def test_context_interventions_pass_none_when_there_are_no_targets(tmp_path, name):
    inputs = torch.ones(2, 2)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    calls = []

    def metric(output, batch):
        assert batch[0].shape == (1, 2)
        assert batch[1] is None
        calls.append(batch)
        return output[:, 0]

    ctx = Context(
        model,
        "cpu",
        metric=metric,
        inputs=inputs,
        layers=["0"],
        clean_inputs=inputs,
        corrupted_inputs=inputs * 0,
        positive_inputs=inputs,
        negative_inputs=inputs * 0,
    )
    runner.ANALYSES[name](ctx, Sink(tmp_path), {"max_samples": 1})
    assert calls
