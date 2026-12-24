"""The ready-made analysis specs, and the table that says what each analysis needs.

Needs PyTorch. Run with `pixi run -e torch test-torch`.
"""

from __future__ import annotations

import importlib.util
import json
import textwrap
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402
from training_tracker.analysis import Context, Sink, Skip, runner, spec  # noqa: E402
from training_tracker.store import RunReader  # noqa: E402
from training_tracker.store.analysis import list_results, load_result  # noqa: E402
from training_tracker.torch import save_checkpoint  # noqa: E402


def request(state=None, step=None):
    return SimpleNamespace(
        device=torch.device("cpu"),
        state=state,
        step=step,
        checkpoint="step-000000007.pt" if state is not None else None,
    )


def classifier():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Linear(4 * 6 * 6, 3),
    )


def class_data(count=30):
    generator = torch.Generator().manual_seed(1)
    images = torch.rand(count, 1, 6, 6, generator=generator)
    labels = torch.arange(count) % 3
    return images, labels


def segmenter():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(4, 1, 1)
    )


def mask_data(count=20):
    generator = torch.Generator().manual_seed(2)
    images = torch.rand(count, 1, 6, 6, generator=generator)
    return images, (images > 0.5).float()


def dice_loss(outputs, masks):
    predicted = torch.sigmoid(outputs)
    return 1 - 2 * (predicted * masks).sum() / (predicted.sum() + masks.sum() + 1e-6)


# --- the factories ------


def test_default_layers_are_the_blocks_with_weights():
    assert spec.default_layers(classifier()) == ["0", "3"]
    wrapped = torch.nn.Sequential(classifier())
    assert spec.default_layers(wrapped) == ["0.0", "0.3"]
    many = torch.nn.Sequential(*[torch.nn.Linear(2, 2) for _ in range(20)])
    assert spec.default_layers(many, limit=3) == ["0", "10", "19"]


def test_classification_fills_the_context_from_a_model_data_and_labels():
    images, labels = class_data()
    trained = classifier()
    with torch.no_grad():
        trained[3].bias.fill_(0.5)
    model = classifier()
    ctx = spec.classification(
        request({"model": trained.state_dict()}, step=7),
        model,
        images,
        labels,
        class_names=["a", "b", "c"],
        examples=6,
        background=5,
        batch_size=8,
    )
    assert isinstance(ctx, Context) and ctx.model is model
    assert torch.equal(model[3].bias, torch.full((3,), 0.5)), "the checkpoint was loaded"
    assert not model.training
    # Two examples of each class, and the background is other examples.
    assert sorted(ctx.targets.tolist()) == [0, 0, 1, 1, 2, 2]
    assert ctx.inputs.shape == (6, 1, 6, 6) and ctx.background.shape == (5, 1, 6, 6)
    shown = {tuple(image.flatten().tolist()) for image in ctx.inputs}
    assert not shown & {tuple(image.flatten().tolist()) for image in ctx.background}
    assert [len(batch[0]) for batch in ctx.loader] == [8, 8, 8, 6]
    assert torch.equal(ctx.labelled_loader[0][1], labels[:8])
    assert ctx.layers == ["0", "3"] and ctx.cam_layer == "0"
    assert ctx.metric is None, "the class score and the loss judge interventions"
    assert ctx.forward(images[:2]).shape == (2, 3)
    loss = ctx.loss_fn(model, ctx.loader[0])
    assert loss.dim() == 0 and float(loss) > 0
    assert ctx.extra["class_names"] == ["a", "b", "c"]
    assert ctx.about["task"] == "classification"
    assert ctx.about["weights"] == "checkpoint step-000000007.pt (step 7)"
    assert ctx.about["examples"] == "6 examples, taken from each group in turn"
    assert ctx.about["loss"] == "cross_entropy"
    assert ctx.about["probes tell apart"] == "a, b, c"


def test_what_the_caller_gives_wins_and_a_wrong_name_is_refused():
    images, labels = class_data()
    judge = lambda output: output.sum(dim=1)  # noqa: E731
    ctx = spec.classification(
        request(),
        classifier(),
        images,
        labels,
        layers=["3"],
        metric=judge,
        cam_layer=None,
        about={"note": "mine"},
        extra={"pairs": 1},
    )
    assert ctx.layers == ["3"] and ctx.metric is judge and ctx.cam_layer is None
    assert ctx.about["weights"] == "as constructed: the run has no checkpoint"
    assert ctx.about["note"] == "mine" and ctx.extra == {"pairs": 1}
    with pytest.raises(TypeError, match="not fields of an analysis Context: layres"):
        spec.classification(request(), classifier(), images, labels, layres=["3"])


@pytest.mark.parametrize("count", [5, torch.tensor(5), (class_data()[1] == 0).sum()])
def test_the_background_is_a_field_too_and_none_gives_no_extras(count):
    images, labels = class_data()
    typical = torch.zeros(4, 1, 6, 6)
    ctx = spec.classification(request(), classifier(), images, labels, background=typical)
    assert ctx.background is typical
    assert ctx.about["background"] == "4 examples given by the spec"
    # A number is still how many of the other examples to take, and None takes none.
    counted = spec.classification(request(), classifier(), images, labels, background=count)
    assert counted.background.shape == (int(count), 1, 6, 6)
    assert counted.about["background"] == f"{int(count)} other examples, spread evenly"
    expected = spec.classification(request(), classifier(), images, labels, background=int(count))
    assert torch.equal(counted.background, expected.background)
    ctx = spec.classification(request(), classifier(), images, labels, background=None)
    assert ctx.background is None and ctx.about["background"] == "none"
    ctx = spec.classification(
        request(), classifier(), images, labels, class_names=["a", "b", "c"], extra=None, about=None
    )
    assert ctx.extra == {"class_names": ["a", "b", "c"]}
    assert ctx.about["task"] == "classification"


def test_a_layer_is_named_whole_and_a_name_the_model_lacks_is_refused():
    from collections import OrderedDict

    images, labels = class_data()

    def named():
        torch.manual_seed(0)
        return torch.nn.Sequential(
            OrderedDict(
                enc1=torch.nn.Conv2d(1, 4, 3, padding=1),
                flat=torch.nn.Flatten(),
                head=torch.nn.Linear(4 * 6 * 6, 3),
            )
        )

    ctx = spec.classification(request(), named(), images, labels, layers="enc1")
    assert ctx.layers == ["enc1"] and ctx.about["layers"] == "enc1"
    # Every form the analyses accept passes: an entry of a mapping output, a module for
    # Grad-CAM, and no Grad-CAM at all.
    model = named()
    ctx = spec.classification(
        request(), model, images, labels, layers=["enc1", "head:logits"], cam_layer=model.enc1
    )
    assert ctx.layers == ["enc1", "head:logits"] and ctx.cam_layer is model.enc1
    assert spec.classification(request(), named(), images, labels, cam_layer=None).cam_layer is None
    with pytest.raises(ValueError, match="layers: the model has no layer named 'nonexistent'"):
        spec.classification(request(), named(), images, labels, layers=["enc1", "nonexistent"])
    with pytest.raises(ValueError, match="cam_layer: the model has no layer named 5"):
        spec.classification(request(), named(), images, labels, cam_layer=5)
    with pytest.raises(ValueError, match="cam_layer: the model has no layer named 'enc9'"):
        spec.classification(request(), named(), images, labels, cam_layer="enc9")


def test_a_factory_says_when_it_cannot_load_or_the_data_does_not_match():
    images, labels = class_data()
    with pytest.raises(ValueError, match="no 'model' entry"):
        spec.classification(request({"weights": {}}), classifier(), images, labels)
    kept = classifier()
    before = {key: value.clone() for key, value in kept.state_dict().items()}
    ctx = spec.classification(request({"weights": {}}), kept, images, labels, load=False)
    assert ctx.about["weights"] == "loaded by the spec"
    assert all(torch.equal(before[key], value) for key, value in kept.state_dict().items())
    with pytest.raises(ValueError, match="30 inputs but 29 targets"):
        spec.classification(request(), classifier(), images, labels[:29])
    with pytest.raises(ValueError, match="contrast names two groups"):
        spec.regression(request(), classifier(), images, labels.float(), contrast=(0, 1))


def test_segmentation_judges_by_dice_and_renders_masks():
    images, masks = mask_data()
    kinds = (torch.arange(len(images)) % 4 == 0).long()

    def invert(examples):
        return 1 - examples

    ctx = spec.segmentation(
        request(),
        segmenter(),
        images,
        masks,
        loss=dice_loss,
        groups=kinds,
        group_names=["plain", "rare"],
        corrupt=invert,
        contrast=(1, 0),
        examples=4,
    )
    assert ctx.forward(images[:3]).shape == (3,)
    share = ctx.metric(ctx.model(images[:3]))
    assert share.shape == (3,) and bool(((share >= 0) & (share <= 1)).all())
    assert ctx.targets.shape == (4, 1, 6, 6)
    assert ctx.render(ctx.model(images[:3])).shape == (3, 6, 6)
    assert ctx.render(torch.rand(2, 3, 6, 6)).shape == (2, 6, 6, 3)
    assert torch.equal(ctx.corrupted_inputs, 1 - ctx.clean_inputs)
    assert len(ctx.positive_inputs) == 5 and len(ctx.negative_inputs) == 15
    assert ctx.about["interventions are judged by"].startswith("the Dice of each image")
    assert ctx.about["patching undoes"] == "invert of the examples"
    assert ctx.about["steering direction"] == "from plain towards rare"
    assert ctx.about["loss"] == "dice_loss"
    # The kinds of image are not the model's output classes: attribution must not caption
    # every picture, rare ones included, with the first kind's name.
    assert ctx.extra == {"group_names": ["plain", "rare"]}


def test_regression_explains_and_judges_by_the_prediction():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
    inputs = torch.randn(12, 4)
    ctx = spec.regression(request(), model, inputs, torch.randn(12, 2))
    expected = model(inputs[:3]).mean(dim=1)
    assert torch.allclose(ctx.forward(inputs[:3]), expected)
    assert torch.allclose(ctx.metric(model(inputs[:3])), expected)
    assert ctx.about["loss"] == "mse_loss" and ctx.labelled_loader is None


# --- what each analysis needs ------

# Small enough to run every analysis in a few seconds.
QUICK = {
    "points": 3,
    "max_batches": 1,
    "max_samples": 8,
    "max_units": 2,
    "max_layers": 1,
    "steps": 4,
    "max_seconds": 5,
    "samples": 8,
    "power_iterations": 2,
    "trace_samples": 1,
    "top_k": 2,
    "epochs": 2,
    "max_timepoints": 3,
    "kernel_shap.grid": 2,
    "kernel_shap.samples": 16,
}


def _trajectory(model, count=3):
    states = []
    for index in range(count):
        state = {key: value.clone() for key, value in model.state_dict().items()}
        for key in state:
            if state[key].is_floating_point():
                state[key] = state[key] + 0.01 * index
        states.append((index * 10, state))
    return states


def _contexts():
    images, labels = class_data()
    masks_x, masks_y = mask_data()
    kinds = (torch.arange(len(masks_x)) % 2).long()
    full = spec.classification(
        request(), classifier(), images, labels, corrupt=lambda x: 1 - x, contrast=(0, 1)
    )
    full.trajectory = _trajectory(full.model)
    segmentation = spec.segmentation(
        request(), segmenter(), masks_x, masks_y, loss=dice_loss, groups=kinds
    )
    torch.manual_seed(0)
    table = torch.rand(24, 5, generator=torch.Generator().manual_seed(3))
    mlp = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
    return {
        "bare": Context(model=classifier(), device="cpu"),
        "classification": spec.classification(request(), classifier(), images, labels),
        "classification with patching, steering and checkpoints": full,
        "segmentation": segmentation,
        "regression on a table": spec.regression(
            request(), mlp, table, table.sum(dim=1, keepdim=True)
        ),
    }


def test_every_analysis_has_its_needs_listed():
    assert set(runner.NEEDS) == set(runner.ANALYSES) == set(runner.ORDER)
    for name, needs in runner.NEEDS.items():
        assert needs, name
        for need in needs:
            if need in ("judge", "history") or need.startswith(("checkpoints:", "extra.")):
                continue
            if need.startswith("inputs:"):
                assert need in runner._INPUT_SHAPES, (name, need)
                continue
            for field in need.split("|"):
                assert field in Context.__dataclass_fields__, (name, field)


@pytest.mark.parametrize("which", list(_contexts()))
def test_the_check_agrees_with_what_the_analyses_do(tmp_path, which):
    """An analysis the check calls ready runs; one it says lacks something is skipped."""
    ctx = _contexts()[which]
    plan = runner.check(ctx)
    sink = Sink(tmp_path / "run", step=1)
    have_captum = importlib.util.find_spec("captum") is not None
    for name, lacking in plan.items():
        options = runner._analysis_options(QUICK, name)
        if lacking or (name == "deep_shap" and not have_captum):
            with pytest.raises(Skip):
                runner.ANALYSES[name](ctx, sink, options)
        else:
            runner.ANALYSES[name](ctx, sink, options)  # raising Skip here fails the test
    ready = {name for name, lacking in plan.items() if not lacking}
    if which == "bare":
        assert not ready
    if which == "classification":
        assert {"sharpness", "attribution", "gradient_shap", "probe", "ablation"} <= ready
        assert plan["activation_patching"] == ["corrupted_inputs"]
        assert plan["steering"] == ["positive_inputs", "negative_inputs"]
        assert plan["trajectory"] == ["3 checkpoints (the run has 0)"]
        assert plan["m_phate"][0].startswith("activations recorded during training")
    if which.endswith("checkpoints"):
        assert {"activation_patching", "steering", "trajectory", "timeline", "m_phate"} <= ready
    if which.endswith("table"):
        # A table has no image to draw a map on: the check says so before anything runs.
        assert {"sharpness", "ablation", "dead_units", "unit_attribution"} <= ready
        wanted = "inputs shaped (N, C, H, W) or (N, H, W) (the spec's are (N, 5))"
        for name in ("attribution", "gradient_shap", "kernel_shap", "deep_shap"):
            assert plan[name] == [wanted]
        assert plan["feature_visualization"] == [
            "inputs shaped (N, 1 or 3, H, W) (the spec's are (N, 5))"
        ]


def test_the_check_counts_the_runs_checkpoints_and_recorded_activations():
    images, labels = class_data()
    ctx = spec.classification(request(), classifier(), images, labels)
    assert runner.missing(ctx, "trajectory", checkpoints=3) == []
    assert runner.missing(ctx, "interpolation", checkpoints=1) == ["2 checkpoints (the run has 1)"]
    assert runner.missing(ctx, "m_phate", recorded_steps=3) == []
    assert runner.missing(ctx, "m_phate", checkpoints=3) == []
    assert runner.missing(Context(model=ctx.model, device="cpu"), "m_phate", checkpoints=3)
    assert runner.missing(Context(model=ctx.model, device="cpu"), "embedding") == [
        "layers",
        "labelled_loader or loader",
    ]


# --- through the runner ------

SPEC = """
    import torch
    from training_tracker.analysis import spec

    def make_model():
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.ReLU(), torch.nn.Linear(12, 3))

    def build(request):
        generator = torch.Generator().manual_seed(1)
        x = torch.randn(96, 6, generator=generator)
        return spec.classification(request, make_model(), x, x[:, :3].argmax(dim=1))
"""


@pytest.fixture
def trained(store, tmp_path, monkeypatch):
    monkeypatch.setenv("TT_BACKEND", "cpu")
    path = tmp_path / "analysis_spec.py"
    path.write_text(textwrap.dedent(SPEC), encoding="utf-8")
    namespace: dict = {}
    exec(textwrap.dedent(SPEC), namespace)  # noqa: S102 - the test's own source
    run = tt.init(project="p", config={}, argv=[])
    save_checkpoint(run, 5, namespace["make_model"](), metrics={"val/loss": 1.0})
    run.finish()
    return RunReader(run.dir), path


def _analyze(reader, path, *extra):
    return runner.main(["--run-dir", str(reader.paths.root), "--spec", str(path), *extra])


def test_check_prints_what_the_spec_provides_for_and_analyses_nothing(trained, capsys):
    reader, path = trained
    assert _analyze(reader, path, "--check") == 0
    output = capsys.readouterr().out
    assert "analyses have what they need from this spec" in output
    assert "interpolation" in output and "2 checkpoints (the run has 1)" in output
    assert "task" in output and "classification" in output
    assert list_results(reader.paths.root) == []

    assert _analyze(reader, path, "--check", "--json", "--what", "sharpness,probe,steering") == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["analyses"] == {
        "sharpness": [],
        "probe": [],
        "steering": ["positive_inputs", "negative_inputs"],
    }
    assert answer["about"]["weights"] == "checkpoint step-000000005.pt (step 5)"


def test_each_result_stores_what_the_spec_chose(trained):
    reader, path = trained
    assert _analyze(reader, path, "--what", "sharpness", "--option", "max_batches=1") == 0
    stored = load_result(reader.paths.root, "sharpness-step5")["params"]["spec"]
    assert stored["task"] == "classification"
    assert stored["interventions are judged by"] == "the explained score of each example's target"
    # A spec written by hand says nothing about itself, and nothing is added for it.
    sink = Sink(reader.paths.root, step=5)
    assert "spec" not in sink.record("report", "plain", {}, params={"a": 1})["params"]


def test_identical_inputs_show_no_gap_under_dice_in_attribution_patching(tmp_path):
    from training_tracker.analysis import patching

    images, masks = mask_data()
    ctx = spec.segmentation(
        request(), segmenter(), images, masks, loss=dice_loss, corrupt=lambda x: x.clone()
    )
    names = ctx.layers[:1]
    result = patching.attribution_patching(
        None,
        ctx.model,
        ctx.clean_inputs,
        ctx.corrupted_inputs,
        names,
        ctx.metric,
        targets=ctx.targets,
    )
    tiles = {
        tile["label"]: tile["value"]
        for block in result["blocks"]
        if block.get("type") == "tiles"
        for tile in block["items"]
    }
    # A hard Dice at one end and a soft Dice at the other would differ on the same images.
    assert abs(tiles["clean metric"] - tiles["corrupted metric"]) < 1e-6, tiles
    rows = [
        row for block in result["blocks"] if block.get("type") == "table" for row in block["rows"]
    ]
    assert rows and all(row[-1] is None for row in rows), "no gap, so recovery is undefined"
    texts = [block["text"] for block in result["blocks"] if block.get("type") == "text"]
    assert any("differentiable form" in text for text in texts)


def test_a_supervised_spec_judged_by_its_loss_gives_the_loss_its_targets(tmp_path):
    from training_tracker.analysis import patching

    images, labels = class_data()
    ctx = spec.supervised(
        request(),
        classifier(),
        images,
        labels,
        loss=torch.nn.functional.cross_entropy,
        corrupt=lambda x: 1 - x,
    )
    # Attribution is not handed class targets it was not asked to explain.
    assert ctx.targets is None and len(ctx.intervention_targets) == len(ctx.clean_inputs)
    from collections import namedtuple

    Output = namedtuple("Output", "logits extra")
    graph = torch.ones(2, requires_grad=True) * 2
    cut = patching._detached(Output(graph, [graph, "text"]))
    assert isinstance(cut, Output) and not cut.logits.requires_grad
    assert not cut.extra[0].requires_grad and cut.extra[1] == "text"
    patching.ANALYSES["activation_patching"](ctx, Sink(tmp_path / "run", step=3), {})
    assert load_result(tmp_path / "run", "activation-patching-step3")["data"]["blocks"]


def test_attribution_patching_treats_both_ends_alike_whatever_the_model_returns(tmp_path):
    from collections import namedtuple

    from training_tracker.analysis import patching

    Output = namedtuple("Output", "logits extra")

    class Pooled(torch.nn.Module):
        """No weights at all, and an output in a container of its own."""

        def __init__(self):
            super().__init__()
            self.pool = torch.nn.AvgPool2d(1)

        def forward(self, x):
            return Output(self.pool(x) * 4 - 2, "text")

    seen = []

    def metric(output):
        seen.append(output.logits.requires_grad)
        soft = torch.sigmoid(output.logits)
        return (soft if output.logits.requires_grad else (soft > 0.5).float()).mean()

    torch.manual_seed(0)
    images = torch.rand(4, 1, 4, 4)
    result = patching.attribution_patching(None, Pooled(), images, images.clone(), ["pool"], metric)
    # Scored with a gradient at both ends; once more without, to look for a second form of
    # the metric, which the clean end already shows.
    assert seen == [True, False, True]
    text = " ".join(str(block) for block in result["blocks"])
    assert "differentiable form" in text


def test_a_steering_group_larger_than_the_targets_is_run_for_its_activations(tmp_path):
    from training_tracker.analysis import patching

    images, labels = class_data()
    ctx = spec.supervised(
        request(),
        classifier(),
        images,
        labels,
        loss=torch.nn.functional.cross_entropy,
        corrupt=lambda x: 1 - x,
    )
    call, metric = patching._context_call(ctx)
    more = torch.cat([ctx.clean_inputs, ctx.clean_inputs, ctx.clean_inputs[:1]])
    assert len(more) > len(ctx.intervention_targets)
    # The loss is never quietly replaced by the model's output: too few targets is an error
    # wherever the result is scored.
    with pytest.raises(ValueError):
        call(more)
    assert call(ctx.clean_inputs).dim() == 0
    # Steering runs its two groups through the model alone.
    result = patching.steering(
        None,
        ctx.model,
        ctx.clean_inputs,
        more,
        1 - more,
        ctx.layers[0],
        metric,
        forward=call,
        group_forward=patching._group_call(ctx, call),
    )
    assert result["blocks"]
    # A context judged through its own forward runs the groups through that forward too.
    import dataclasses

    seen = []

    def narrowed(inputs):
        seen.append(len(inputs))
        return ctx.model(inputs)

    own = dataclasses.replace(
        ctx,
        loss_fn=None,
        forward=narrowed,
        targets=ctx.intervention_targets,
        inputs=ctx.clean_inputs,
        positive_inputs=more,
        negative_inputs=1 - more,
    )
    own_call, _ = patching._context_call(own)
    assert patching._group_call(own, own_call) is own_call
    patching.ANALYSES["steering"](own, Sink(tmp_path / "own", step=1), {})
    assert seen[:2] == [len(more), len(more)]
