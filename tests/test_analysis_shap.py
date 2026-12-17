"""The SHAP methods, checked against models whose Shapley values are known (CPU only)."""

from __future__ import annotations

import builtins
import itertools
import math
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from training_tracker.analysis import Context, Sink, Skip  # noqa: E402
from training_tracker.analysis import attribution as attr  # noqa: E402
from training_tracker.store.analysis import load_result  # noqa: E402

W = torch.tensor([1.0, -2.0, 0.5])
X = torch.tensor([[2.0, 3.0, 4.0], [-1.0, 0.0, 2.0]])
BASE = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, -1.0]])


def linear(x: torch.Tensor) -> torch.Tensor:
    return x @ W + 7.0


def interacting(x: torch.Tensor) -> torch.Tensor:
    """Not additive: a feature's contribution depends on the others."""
    return x[:, 0] * x[:, 1] + x[:, 1] * x[:, 2] ** 2 + x[:, 0]


def shapley_by_definition(forward, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Average each feature's marginal contribution over every order of adding the features."""
    count = x.numel()
    result = torch.zeros(count)
    for order in itertools.permutations(range(count)):
        mixed = base.clone()
        before = forward(mixed).mean()
        for feature in order:
            mixed[:, feature] = x[feature]
            after = forward(mixed).mean()
            result[feature] += (after - before) / math.factorial(count)
            before = after
    return result


@pytest.fixture
def stand_in_captum(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `captum.attr.DeepLiftShap` that is exact for linear models, and checks how it is called."""

    class DeepLiftShap:
        def __init__(self, module: nn.Module) -> None:
            assert isinstance(module, nn.Module)
            self.module = module

        def attribute(self, inputs: torch.Tensor, baselines: torch.Tensor) -> torch.Tensor:
            leaf = inputs.detach().clone().requires_grad_(True)
            (grad,) = torch.autograd.grad(self.module(leaf).sum(), leaf)
            return grad * (inputs - baselines.mean(dim=0))

    package = types.ModuleType("captum")
    module = types.ModuleType("captum.attr")
    module.DeepLiftShap = DeepLiftShap
    package.attr = module
    monkeypatch.setitem(sys.modules, "captum", package)
    monkeypatch.setitem(sys.modules, "captum.attr", module)


# --- the three methods on a linear model -----------------------------------------------------


@pytest.mark.parametrize("name", ["gradient_shap", "kernel_shap", "deep_shap"])
def test_a_linear_model_gets_weight_times_distance_from_the_background(
    name: str, stand_in_captum: None
) -> None:
    values, delta, expected = getattr(attr, name)(linear, X, BASE)
    assert torch.allclose(values, W * (X - BASE.mean(dim=0)), atol=1e-5)
    assert torch.allclose(expected, linear(BASE).mean().expand(2), atol=1e-5)
    assert delta.abs().max() < 1e-5
    assert values.device.type == "cpu" and values.shape == X.shape


@pytest.mark.parametrize("name", ["gradient_shap", "kernel_shap", "deep_shap"])
def test_the_target_class_is_the_one_explained(name: str, stand_in_captum: None) -> None:
    def classifier(x: torch.Tensor) -> torch.Tensor:
        return torch.stack((linear(x), -linear(x)), dim=1)

    values, delta, expected = getattr(attr, name)(classifier, X, BASE, torch.tensor([0, 1]))
    sign = torch.tensor([[1.0], [-1.0]])
    assert torch.allclose(values, sign * W * (X - BASE.mean(dim=0)), atol=1e-5)
    assert torch.allclose(expected, sign[:, 0] * linear(BASE).mean(), atol=1e-5)
    assert delta.abs().max() < 1e-5


@pytest.mark.parametrize("name", ["gradient_shap", "kernel_shap", "deep_shap"])
def test_nothing_is_left_changed(name: str, stand_in_captum: None) -> None:
    model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Dropout(0.5), nn.Linear(4, 2))
    model.train()
    x = X.clone().requires_grad_(True)
    state = torch.random.get_rng_state()
    getattr(attr, name)(model, x, BASE)
    assert model.training and all(module.training for module in model.modules())
    assert all(p.grad is None for p in model.parameters())
    assert x.requires_grad and x.grad is None and not BASE.requires_grad
    assert torch.equal(state, torch.random.get_rng_state())
    assert all(
        not module._forward_hooks and not module._backward_hooks for module in model.modules()
    )


@pytest.mark.parametrize("name", ["gradient_shap", "kernel_shap", "deep_shap"])
def test_the_background_is_scored_in_one_pass_for_every_input(
    name: str, stand_in_captum: None
) -> None:
    # No value here is also an input's, so only a pass over the background is made of its rows.
    background = torch.tensor([[0.5, -0.5, 0.25], [1.5, 2.5, -1.5], [-2.5, -1.25, 0.75]])
    rows = {tuple(row) for row in background.tolist()}
    passes = []

    def classifier(x: torch.Tensor) -> torch.Tensor:
        if all(tuple(row) in rows for row in x.tolist()):
            passes.append(len(x))
        return torch.stack((linear(x), -linear(x)), dim=1)

    targets = torch.tensor([0, 1, 1, 0])
    inputs = torch.cat((X, X + 1))
    _, _, expected = getattr(attr, name)(classifier, inputs, background, targets, batch=2)
    assert passes == [2, 1]
    # Each input's expected score is read from that pass for its own target.
    sign = torch.tensor([1.0, -1.0, -1.0, 1.0])
    assert torch.allclose(expected, sign * linear(background).mean(), atol=1e-5)


def test_max_background_takes_examples_spread_over_the_batch() -> None:
    # A background sorted by kind: the first two alone would leave the third kind out.
    sorted_by_kind = torch.cat((BASE[:1], torch.full((1, 3), 100.0), BASE[1:]))
    for function in (attr.gradient_shap, attr.kernel_shap):
        values, _, expected = function(linear, X, sorted_by_kind, max_background=2)
        assert torch.allclose(values, W * (X - BASE.mean(dim=0)), atol=1e-5)
        assert torch.allclose(expected, linear(BASE).mean().expand(2), atol=1e-5)


def test_background_must_match_the_inputs() -> None:
    for function in (attr.gradient_shap, attr.kernel_shap):
        with pytest.raises(ValueError, match="background examples are"):
            function(linear, X, torch.zeros(2, 4))
        with pytest.raises(ValueError, match="at least one background"):
            function(linear, X, torch.zeros(0, 3))


# --- GradientSHAP ----------------------------------------------------------------------------


def test_gradient_shap_is_seeded_and_converges_on_a_model_with_interactions() -> None:
    x = torch.tensor([[2.0, 3.0, 1.0]])
    base = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    few, few_delta, _ = attr.gradient_shap(interacting, x, base, samples=8, seed=3)
    again, _, _ = attr.gradient_shap(interacting, x, base, samples=8, seed=3)
    other, _, _ = attr.gradient_shap(interacting, x, base, samples=8, seed=4)
    assert torch.equal(few, again) and not torch.equal(few, other)
    many, many_delta, _ = attr.gradient_shap(interacting, x, base, samples=4096, seed=3)
    # The residual is the sampling error, which falls with the square root of the samples.
    assert many_delta.abs().max() < 0.3 < few_delta.abs().max()
    a, _, _ = attr.gradient_shap(interacting, x, base, samples=64, batch=5, seed=1)
    b, _, _ = attr.gradient_shap(interacting, x, base, samples=64, batch=64, seed=1)
    assert torch.allclose(a, b, atol=1e-5)


# --- KernelSHAP ------------------------------------------------------------------------------


@pytest.mark.parametrize(("samples", "batch"), [(10, 4), (5, 16), (7, 3)])
def test_gradient_shap_takes_any_number_of_samples(samples: int, batch: int) -> None:
    # A last group of draws that is not full once took more background examples than positions.
    background = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, -1.0], [2.0, -1.0, 0.5]])
    values, _, expected = attr.gradient_shap(linear, X, background, samples=samples, batch=batch)
    assert values.shape == X.shape
    assert torch.allclose(expected, linear(background).mean().expand(2))


def test_kernel_shap_with_every_coalition_equals_the_definition() -> None:
    x = torch.tensor([[2.0, 3.0, 1.0]])
    base = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    values, delta, expected = attr.kernel_shap(interacting, x, base)
    assert torch.allclose(values[0], shapley_by_definition(interacting, x[0], base), atol=1e-5)
    assert expected[0] == pytest.approx(float(interacting(base).mean()))
    assert delta.abs().max() < 1e-5


def test_kernel_shap_sampled_coalitions_approach_the_definition() -> None:
    x = torch.tensor([[2.0, 3.0, 1.0]])
    base = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    exact = shapley_by_definition(interacting, x[0], base)
    # Thirteen features are too many to enumerate, and only the first three matter.
    wide_x = torch.cat((x, torch.ones(1, 10)), dim=1)
    wide_base = torch.cat((base, torch.zeros(2, 10)), dim=1)
    values, delta, _ = attr.kernel_shap(interacting, wide_x, wide_base, samples=4096, seed=4)
    assert torch.allclose(values[0, :3], exact, atol=0.25)
    assert values[0, 3:].abs().max() < 0.25
    # The fit is constrained to account for the whole difference.
    assert delta.abs().max() < 1e-4
    again, _, _ = attr.kernel_shap(interacting, wide_x, wide_base, samples=4096, seed=4)
    assert torch.equal(values, again)
    small, _, _ = attr.kernel_shap(interacting, wide_x, wide_base, samples=4096, seed=4, batch=3)
    assert torch.allclose(values, small, atol=1e-4)


def test_kernel_shap_refuses_fewer_samples_than_regions() -> None:
    with pytest.raises(ValueError, match="at least as many samples as regions"):
        attr.kernel_shap(linear.__call__, torch.zeros(1, 20), torch.zeros(2, 20), samples=10)


def test_kernel_shap_shares_an_image_region_between_its_pixels() -> None:
    x = torch.arange(1.0, 17.0).reshape(1, 1, 4, 4)
    base = torch.zeros(2, 1, 4, 4)

    def total(batch: torch.Tensor) -> torch.Tensor:
        return batch.flatten(1).sum(dim=1)

    values, delta, expected = attr.kernel_shap(total, x, base, grid=(2, 2))
    # Each 2 by 2 block is worth the sum of its pixels, split four ways.
    blocks = torch.tensor([[3.5, 5.5], [11.5, 13.5]])
    assert torch.allclose(values[0, 0], blocks.repeat_interleave(2, 0).repeat_interleave(2, 1))
    assert delta.abs().max() < 1e-5 and float(expected[0]) == 0.0
    whole, _, _ = attr.kernel_shap(total, x, base, grid=1)
    assert torch.allclose(whole, torch.full_like(whole, float(x.sum()) / 16))
    # A grid finer than the image is one region for each pixel, shared by the channels.
    rgb = torch.rand(1, 3, 2, 2)
    fine, _, _ = attr.kernel_shap(total, rgb, torch.zeros(2, 3, 2, 2), grid=8)
    assert torch.allclose(fine[0], (rgb[0].sum(dim=0) / 3).expand(3, 2, 2), atol=1e-5)


# --- DeepSHAP --------------------------------------------------------------------------------


def test_deep_shap_hands_captum_a_module_that_holds_the_model(stand_in_captum: None) -> None:
    model = nn.Linear(3, 2)
    seen = []
    original = sys.modules["captum.attr"].DeepLiftShap

    class Recording(original):
        def __init__(self, module: nn.Module) -> None:
            seen.append(module)
            super().__init__(module)

    sys.modules["captum.attr"].DeepLiftShap = Recording
    attr.deep_shap(lambda x: model(x), X, BASE, torch.tensor([1, 0]))
    # Captum hooks the layers it finds under the module it is given.
    assert all(model in list(module.modules()) for module in seen) and len(seen) == 2
    with pytest.raises(ValueError, match="two background"):
        attr.deep_shap(model, X, BASE[:1])


def test_deep_shap_is_skipped_without_captum(monkeypatch: pytest.MonkeyPatch) -> None:
    real = builtins.__import__

    def without_captum(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".")[0] == "captum":
            raise ModuleNotFoundError("No module named 'captum'", name="captum")
        return real(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "captum", raising=False)
    monkeypatch.delitem(sys.modules, "captum.attr", raising=False)
    monkeypatch.setattr(builtins, "__import__", without_captum)
    with pytest.raises(Skip, match="captum package"):
        attr.deep_shap(linear, X, BASE)


# --- records ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["gradient_shap", "kernel_shap", "deep_shap"])
def test_the_analysis_records_images_and_the_numbers_to_judge_them_by(
    name: str, stand_in_captum: None, tmp_path
) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.Flatten(), nn.Linear(2 * 8 * 8, 3))
    ctx = Context(
        model,
        "cpu",
        forward=model,
        inputs=torch.randn(5, 1, 8, 8),
        background=torch.randn(6, 1, 8, 8),
        extra={"class_names": ["a", "b", "c"]},
    )
    run = tmp_path / "run"
    attr.ANALYSES[name](ctx, Sink(run, step=3), {"max_items": 2, "samples": 64, "grid": 4})
    record = load_result(run, f"attr-{name.replace('_', '-')}-step3")
    assert record is not None and record["kind"] == "attribution"
    data = record["data"]
    assert data["method"] == name and len(data["items"]) == 2
    assert data["completeness_delta"] == pytest.approx(
        sum(abs(item["completeness_delta"]) for item in data["items"]) / 2
    )
    for item in data["items"]:
        assert item["label"] in ("a", "b", "c")
        assert isinstance(item["background_score"], float)
        for key in (item["image_key"], item["input_key"]):
            assert (run / "artifacts" / "analysis" / record["name"] / f"{key}.png").is_file()
        # The pictures lose the sign of the values. A coarse grid keeps it, and adds up.
        grid = torch.tensor(item["region_values"])
        assert grid.shape == (8, 8)
        gap = item["score"] - item["background_score"]
        assert float(grid.sum()) == pytest.approx(gap + item["completeness_delta"], abs=1e-3)
    # The record holds a few numbers for each image, never a value for each pixel.
    assert len(str(record)) < 6000
    if name == "kernel_shap":
        assert record["params"]["grid"] == 4 and data["completeness_delta"] < 1e-4


@pytest.mark.parametrize("name", ["gradient_shap", "kernel_shap", "deep_shap"])
def test_the_analysis_is_skipped_without_a_background_or_images(name: str, tmp_path) -> None:
    ctx = Context(nn.Identity(), "cpu", forward=linear, inputs=torch.ones(2, 1, 4, 4))
    with pytest.raises(Skip, match="background"):
        attr.ANALYSES[name](ctx, Sink(tmp_path), {})
    flat = Context(nn.Identity(), "cpu", forward=linear, inputs=X, background=BASE)
    with pytest.raises(Skip, match="record images"):
        attr.ANALYSES[name](flat, Sink(tmp_path), {})


def test_region_values_keep_the_sign_the_pictures_lose() -> None:
    weights = torch.zeros(1, 4, 4)
    weights[0, :2, :2], weights[0, 2:, 2:] = 1.0, -1.0

    def forward(batch: torch.Tensor) -> torch.Tensor:
        return (batch * weights).flatten(1).sum(dim=1)

    (data,) = attr.attribute_images(
        None, forward, torch.ones(1, 1, 4, 4), methods=["kernel_shap"],
        background=torch.zeros(2, 1, 4, 4), grid=2,
    )  # fmt: skip
    grid = torch.tensor(data["items"][0]["region_values"])
    assert torch.allclose(grid, weights[0], atol=1e-5)
    # A grid coarser than the image sums the cells it covers.
    assert attr._region_sums(torch.ones(1, 3, 5, 5), cells=2) == [[[27.0, 18.0], [18.0, 12.0]]]


def test_the_other_methods_do_not_need_a_background(tmp_path) -> None:
    model = nn.Sequential(nn.Flatten(), nn.Linear(16, 2))
    x = torch.randn(2, 1, 4, 4)
    assert attr.attribute_images(None, model, x, methods=["saliency"])[0]["items"][0].keys() == {
        "index",
        "target",
        "score",
        "label",
        "image_key",
        "input_key",
    }
    with pytest.raises(ValueError, match="need `background`"):
        attr.attribute_images(None, model, x, methods=["gradient_shap"])
