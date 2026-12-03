"""Attribution analyses, checked against models with known answers (CPU only)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from training_tracker.analysis import Context, Sink, Skip  # noqa: E402
from training_tracker.analysis import attribution as attr  # noqa: E402
from training_tracker.store.analysis import list_results, load_result  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"


# --- models ----------------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Dropout(0.5), nn.Linear(8, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.act = nn.ReLU()
        self.head = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.act(self.conv(x)).mean(dim=(2, 3)))


class TokenNet(nn.Module):
    """Patchify 4x4 images into 2x2 tokens, optionally with a class token in front."""

    def __init__(self, cls_token: bool) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.patch = nn.Conv2d(3, 5, 2, stride=2)
        self.tokens = nn.Identity()
        self.cls = nn.Parameter(torch.randn(1, 1, 5)) if cls_token else None
        self.head = nn.Linear(5, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.patch(x).flatten(2).transpose(1, 2)
        if self.cls is not None:
            seq = torch.cat([self.cls.expand(len(seq), -1, -1), seq], dim=1)
        return self.head(self.tokens(seq).mean(dim=1))


class EmbedNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(10, 4)
        self.lin = nn.Linear(4, 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.lin(self.emb(ids).mean(dim=1)).squeeze(1)


class PatchSum(nn.Module):
    """Scores one thing only: the pixel sum of the top-left 4x4 window."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :4, :4].sum(dim=(1, 2, 3))


def hooks_left(model: nn.Module) -> int:
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        for m in model.modules()
    )


def grads_left(model: nn.Module) -> int:
    return sum(p.grad is not None for p in model.parameters())


# --- gradient methods on a linear model ------------------------------------------------------


W = torch.tensor([1.0, -2.0, 0.5, 3.0])


def linear(x: torch.Tensor) -> torch.Tensor:
    return x @ W


def test_linear_model_known_answers() -> None:
    torch.manual_seed(1)
    x = torch.randn(5, 4)
    assert torch.allclose(attr.saliency(linear, x), W.abs().expand(5, 4))
    assert torch.allclose(attr.gradient_x_input(linear, x), W * x)
    ig, delta = attr.integrated_gradients(linear, x, steps=8)
    assert torch.allclose(ig, W * x, atol=1e-5)
    assert delta.abs().max() < 1e-4
    base = torch.randn(4)
    ig, delta = attr.integrated_gradients(linear, x, baseline=base, steps=8)
    assert torch.allclose(ig, W * (x - base), atol=1e-5)
    assert delta.abs().max() < 1e-4


def test_smoothgrad_on_linear_model_is_abs_weights() -> None:
    x = torch.randn(3, 4)
    out = attr.smoothgrad(linear, x, samples=4, noise=0.2)
    assert torch.allclose(out, W.abs().expand(3, 4), atol=1e-5)


# --- non-linear classifier ---------------------------------------------------------------------


def test_integrated_gradients_completeness_and_targets() -> None:
    model = MLP()
    x = torch.randn(4, 6)
    fwd = model
    _, coarse = attr.integrated_gradients(fwd, x, steps=2)
    ig, fine = attr.integrated_gradients(fwd, x, steps=128, batch=32)
    assert fine.abs().max() < coarse.abs().max()
    model.eval()
    with torch.no_grad():
        out = model(x)
        gap = out.max(dim=1).values - model(torch.zeros_like(x)).gather(
            1, out.argmax(1, keepdim=True)
        ).squeeze(1)
    assert (fine.abs() < 0.05 * gap.abs().clamp(min=0.1)).all()
    a0, _ = attr.integrated_gradients(fwd, x, targets=torch.zeros(4, dtype=torch.long), steps=8)
    a1, _ = attr.integrated_gradients(fwd, x, targets=torch.ones(4, dtype=torch.long), steps=8)
    assert not torch.allclose(a0, a1)
    best = out.argmax(1)
    default = attr.saliency(fwd, x)
    explicit = attr.saliency(fwd, x, targets=best)
    assert torch.allclose(default, explicit)
    other = attr.saliency(fwd, x, targets=(best + 1) % 3)
    assert not torch.allclose(default, other)


def test_smoothgrad_seeds_and_sign() -> None:
    model = MLP()
    x = torch.randn(3, 6)
    a = attr.smoothgrad(model, x, seed=1)
    assert torch.equal(a, attr.smoothgrad(model, x, seed=1))
    assert not torch.equal(a, attr.smoothgrad(model, x, seed=2))
    assert (a >= 0).all()
    assert a.shape == x.shape


def test_batch_size_does_not_change_results() -> None:
    model = MLP()
    x = torch.randn(3, 6)
    a, _ = attr.integrated_gradients(model, x, steps=10, batch=3)
    b, _ = attr.integrated_gradients(model, x, steps=10, batch=100)
    assert torch.allclose(a, b, atol=1e-5)


# --- occlusion -------------------------------------------------------------------------------


def test_occlusion_only_sees_the_patch() -> None:
    x = torch.rand(2, 1, 8, 8) + 0.5
    out = attr.occlusion(PatchSum(), x, window=4, stride=4)
    assert out.shape == (2, 8, 8)
    mask = torch.zeros(8, 8, dtype=torch.bool)
    mask[:4, :4] = True
    assert (out[:, ~mask] == 0).all()
    assert (out[:, mask] > 0).all()
    expected = x[:, :, :4, :4].sum(dim=(1, 2, 3))
    assert torch.allclose(out[:, 0, 0], expected, atol=1e-5)


def test_occlusion_overlap_and_rejects_non_images() -> None:
    x = torch.rand(1, 1, 7, 7) + 0.5
    out = attr.occlusion(PatchSum(), x, window=3, stride=4)
    assert out.shape == (1, 7, 7)
    assert (out[0, 4:, :] == 0).all() and (out[0, :, 4:] == 0).all()
    assert (out[0, :3, :3] > 0).all()
    with pytest.raises(ValueError):
        attr.occlusion(linear, torch.randn(2, 4))


# --- Grad-CAM ------------------------------------------------------------------------------


def test_grad_cam_conv() -> None:
    model = ConvNet()
    x = torch.randn(3, 1, 8, 8)
    by_module = attr.grad_cam(model, model.conv, model, x)
    by_name = attr.grad_cam(model, "conv", model, x)
    assert by_module.shape == (3, 8, 8)
    assert (by_module >= 0).all()
    assert torch.allclose(by_module, by_name)
    assert hooks_left(model) == 0
    with pytest.raises(KeyError, match="conv"):
        attr.grad_cam(model, "nope", model, x)


@pytest.mark.parametrize("cls_token", [False, True])
def test_grad_cam_tokens(cls_token: bool) -> None:
    model = TokenNet(cls_token)
    x = torch.randn(2, 3, 4, 4)
    out = attr.grad_cam(model, "tokens", model, x, grid=(2, 2))
    assert out.shape == (2, 4, 4)
    assert (out >= 0).all()
    inferred = attr.grad_cam(model, "tokens", model, x)
    assert torch.allclose(out, inferred)
    assert hooks_left(model) == 0
    with pytest.raises(ValueError):
        attr.grad_cam(model, "tokens", model, x, grid=(3, 3))


# --- attention rollout -----------------------------------------------------------------------


def test_attention_rollout() -> None:
    eye = torch.eye(5).expand(2, 3, 5, 5)
    out = attr.attention_rollout([eye, eye])
    assert out.shape == (2, 5, 5)
    assert torch.allclose(out, torch.eye(5).expand(2, 5, 5))
    torch.manual_seed(0)
    layers = [torch.softmax(torch.randn(2, 4, 5, 5), dim=-1) for _ in range(3)]
    for fusion in ("mean", "max", "min"):
        for residual in (True, False):
            rolled = attr.attention_rollout(layers, add_residual=residual, head_fusion=fusion)
            assert torch.allclose(rolled.sum(-1), torch.ones(2, 5), atol=1e-5)
    single = torch.softmax(torch.randn(2, 1, 5, 5), dim=-1)
    assert torch.allclose(attr.attention_rollout([single], add_residual=False), single[:, 0])
    heads = torch.softmax(torch.randn(1, 3, 4, 4), dim=-1)
    mean = attr.attention_rollout([heads], False, "mean")
    assert torch.allclose(mean, heads.mean(1))
    hi = attr.attention_rollout([heads], False, "max")
    lo = attr.attention_rollout([heads], False, "min")
    assert not torch.allclose(hi, lo)
    with pytest.raises(ValueError):
        attr.attention_rollout([heads], head_fusion="median")
    with pytest.raises(ValueError):
        attr.attention_rollout([])


# --- layer integrated gradients --------------------------------------------------------------


def test_layer_integrated_gradients_matches_analytic() -> None:
    model = EmbedNet()
    ids = torch.tensor([[3, 5, 0, 7], [1, 2, 9, 9]])
    out, delta = attr.layer_integrated_gradients(model, model.emb, ids, steps=8)
    assert out.shape == (2, 4)
    assert delta.shape == (2,)
    weight = model.emb.weight.detach()
    expected = ((weight[ids] - weight[0]) @ model.lin.weight.detach().squeeze(0)) / 4
    assert torch.allclose(out, expected, atol=1e-5)
    assert delta.abs().max() < 1e-4
    assert hooks_left(model) == 0
    base = torch.full_like(ids, 4)
    out, delta = attr.layer_integrated_gradients(
        model, model.emb, ids, baseline_inputs=base, steps=8
    )
    expected = ((weight[ids] - weight[4]) @ model.lin.weight.detach().squeeze(0)) / 4
    assert torch.allclose(out, expected, atol=1e-5)
    assert ids.requires_grad is False


# --- nothing left changed --------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    ["saliency", "gradient_x_input", "integrated_gradients", "smoothgrad", "occlusion", "grad_cam"],
)
def test_methods_leave_model_untouched(method: str) -> None:
    model = ConvNet()
    model.train()
    model.head.eval()  # mixed modes must come back exactly
    x = torch.randn(2, 1, 8, 8)
    calls = {
        "saliency": lambda: attr.saliency(model, x),
        "gradient_x_input": lambda: attr.gradient_x_input(model, x),
        "integrated_gradients": lambda: attr.integrated_gradients(model, x, steps=4),
        "smoothgrad": lambda: attr.smoothgrad(model, x, samples=4),
        "occlusion": lambda: attr.occlusion(model, x, window=4, stride=4),
        "grad_cam": lambda: attr.grad_cam(model, "conv", model, x),
    }
    calls[method]()
    assert model.training is True
    assert model.head.training is False
    assert hooks_left(model) == 0
    assert grads_left(model) == 0
    assert x.requires_grad is False


def test_mode_found_through_closure() -> None:
    model = MLP()
    model.train()
    x = torch.randn(2, 6)
    seen = []

    def fwd(inputs: torch.Tensor) -> torch.Tensor:
        seen.append(model.training)
        return model(inputs)

    attr.saliency(fwd, x)
    assert seen and not any(seen)
    assert model.training is True


def test_cleanup_when_forward_raises() -> None:
    model = TokenNet(False)
    model.train()
    x = torch.randn(2, 3, 4, 4)

    def broken(inputs: torch.Tensor) -> torch.Tensor:
        model(inputs)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        attr.grad_cam(model, "tokens", broken, x)
    assert hooks_left(model) == 0
    assert model.training is True
    assert grads_left(model) == 0

    emb = EmbedNet()
    emb.train()
    ids = torch.tensor([[1, 2, 3]])

    def broken_ids(inputs: torch.Tensor) -> torch.Tensor:
        emb(inputs)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        attr.layer_integrated_gradients(broken_ids, emb.emb, ids, model=emb)
    assert hooks_left(emb) == 0
    assert emb.training is True
    with pytest.raises(RuntimeError, match="boom"):
        attr.saliency(broken, x, model=model)
    assert model.training is True


# --- attribute_images ------------------------------------------------------------------------


def _png_exists(run, name: str, key: str) -> bool:
    path = run / "artifacts" / "analysis" / name / f"{key}.png"
    return path.is_file() and path.read_bytes().startswith(PNG)


def test_attribute_images_records_per_method(tmp_path) -> None:
    run = tmp_path / "run"
    sink = Sink(run, step=5)
    model = ConvNet()
    x = torch.randn(4, 1, 8, 8)
    methods = ["saliency", "gradient_x_input", "integrated_gradients", "smoothgrad", "occlusion"]
    methods.append("grad_cam")
    data = attr.attribute_images(
        sink,
        model,
        x,
        methods=methods,
        model=model,
        cam_layer="conv",
        labels=["a", "b", "c"],
        max_items=3,
        steps=4,
        samples=4,
    )
    assert [d["method"] for d in data] == methods
    results = {r["name"]: r for r in list_results(run)}
    assert len(results) == len(methods)
    for method, returned in zip(methods, data, strict=True):
        name = f"attr-{method.replace('_', '-')}-step5"
        record = load_result(run, name)
        assert record is not None and record["kind"] == "attribution"
        assert record["data"] == returned
        assert set(record["data"]) == {"method", "items", "completeness_delta"}
        assert len(record["data"]["items"]) == 3
        for i, item in enumerate(record["data"]["items"]):
            assert set(item) == {"index", "target", "score", "label", "image_key", "input_key"}
            assert item["index"] == i
            assert item["label"] == ["a", "b", "c"][item["target"]]
            assert _png_exists(run, name, item["image_key"])
            assert _png_exists(run, name, item["input_key"])
        delta = record["data"]["completeness_delta"]
        assert (delta is not None) == (method == "integrated_gradients")


def test_attribute_images_targets_rgb_and_no_sink(tmp_path) -> None:
    model = ConvNet()
    x = torch.randn(2, 1, 8, 8)
    out = attr.attribute_images(
        None, model, x, targets=torch.tensor([2, 1]), methods=["saliency"], model=model
    )
    assert [item["target"] for item in out[0]["items"]] == [2, 1]
    assert out[0]["items"][0]["label"] is None
    assert not (tmp_path / "run").exists()
    sink = Sink(tmp_path / "run", step=1)

    def rgb(inputs: torch.Tensor) -> torch.Tensor:
        return inputs.mean(dim=(2, 3))

    attr.attribute_images(sink, rgb, torch.rand(1, 3, 6, 6), methods=["saliency"])
    attr.attribute_images(sink, rgb, torch.rand(1, 5, 6, 6), methods=["saliency"])
    names = [r["name"] for r in list_results(tmp_path / "run")]
    assert names == ["attr-saliency-step1", "attr-saliency-step1-2"]
    assert _png_exists(tmp_path / "run", "attr-saliency-step1-2", "input-0")
    sink2 = Sink(tmp_path / "run2")
    attr.attribute_images(
        sink2, lambda t: t.mean(dim=(1, 2)), torch.rand(2, 6, 6), methods=["saliency"]
    )
    assert [r["name"] for r in list_results(tmp_path / "run2")] == ["attr-saliency"]


@pytest.mark.parametrize("name", ["magma", "inferno", "plasma", "cividis", "greys"])
def test_entrypoint_colormap_changes_baked_image(tmp_path, name):
    weights = torch.arange(16).reshape(1, 1, 4, 4).float()

    def forward(x):
        return (x * weights).sum(dim=(1, 2, 3))

    ctx = Context(model=torch.nn.Identity(), device="cpu", forward=forward, inputs=weights / 16)
    paths = []
    for selected in ("viridis", name):
        sink = Sink(tmp_path / selected)
        attr.ANALYSES["attribution"](ctx, sink, {"methods": ["saliency"], "colormap": selected})
        record = load_result(sink.run_dir, "attr-saliency")
        assert record["params"]["colormap"] == selected
        paths.append((sink.run_dir / "artifacts/analysis/attr-saliency/overlay-0.png").read_bytes())
    assert paths[0] != paths[1]


def test_unknown_colormap_falls_back_with_recorded_note(tmp_path):
    from training_tracker.analysis import colormap, overlay

    heat = torch.tensor([[0.0, 1.0]])
    with pytest.warns(UserWarning, match="Unknown colour map.*using viridis"):
        assert torch.equal(colormap(heat, "missing"), colormap(heat))
    with pytest.warns(UserWarning, match="Unknown colour map.*using viridis"):
        assert torch.equal(overlay(heat, heat, name="missing"), overlay(heat, heat))
    x = torch.arange(16).reshape(1, 1, 4, 4).float()
    sink = Sink(tmp_path / "run")
    with pytest.warns(UserWarning, match="Unknown colour map.*using viridis"):
        (data,) = attr.attribute_images(
            sink,
            lambda inputs: inputs.sum(dim=(1, 2, 3)),
            x,
            methods=["saliency"],
            colormap="missing",
        )
    record = load_result(sink.run_dir, "attr-saliency")
    assert record["params"]["colormap"] == "viridis"
    assert data["notes"] == ["Unknown colour map 'missing'; using viridis."]
    assert record["data"]["notes"] == data["notes"]


def test_greys_overlay_uses_requested_endpoints():
    from training_tracker.analysis import overlay

    heat = torch.tensor([[0.0, 1.0]])
    result = overlay(heat, heat, alpha=1, name="greys")
    assert torch.allclose(result, torch.tensor([[[18, 20, 24], [245, 247, 250]]]) / 255)


def test_attribute_images_errors(tmp_path) -> None:
    sink = Sink(tmp_path / "run")
    model = ConvNet()
    with pytest.raises(ValueError):
        attr.attribute_images(sink, model, torch.randn(4, 8))
    with pytest.raises(ValueError, match="cam_layer"):
        attr.attribute_images(sink, model, torch.randn(2, 1, 8, 8), methods=["grad_cam"])
    with pytest.raises(ValueError, match="unknown"):
        attr.attribute_images(sink, model, torch.randn(2, 1, 8, 8), methods=["nonsense"])
    assert not (tmp_path / "run").exists()


# --- attribute_tokens ------------------------------------------------------------------------


def test_attribute_tokens(tmp_path) -> None:
    run = tmp_path / "run"
    sink = Sink(run, step=2)
    model = EmbedNet()
    ids = torch.tensor([[3, 5, 0, 7], [1, 2, 9, 9], [4, 4, 4, 4]])
    words = [["a", "b", "c", "d"], ["e", "f", "g"], ["h", "i", "j", "k"]]
    items = attr.attribute_tokens(sink, model, model.emb, ids, tokens=words, max_items=2, steps=8)
    assert len(items) == 2
    record = load_result(run, "attr-tokens-step2")
    assert record["kind"] == "token_attribution"
    assert record["data"]["method"] == "integrated_gradients"
    for item, toks in zip(record["data"]["items"], words, strict=False):
        assert item["tokens"] == toks
        assert len(item["scores"]) == len(toks)
        assert max(abs(s) for s in item["scores"]) == pytest.approx(1.0)
        assert abs(item["delta"]) < 1e-3
        assert item["target"] is None
    plain = attr.attribute_tokens(None, model, model.emb, ids, steps=4)
    assert plain[0]["tokens"] == ["3", "5", "0", "7"]
    assert hooks_left(model) == 0


# --- entry points ----------------------------------------------------------------------------


def test_analyses_skip_without_context(tmp_path) -> None:
    sink = Sink(tmp_path / "run")
    ctx = Context(model=MLP(), device="cpu")
    with pytest.raises(Skip):
        attr.ANALYSES["attribution"](ctx, sink, {})
    with pytest.raises(Skip):
        attr.ANALYSES["token_attribution"](ctx, sink, {})


@pytest.mark.parametrize("shape", [(4, 6), (2, 1, 4, 4, 4)])
def test_attribution_skips_inputs_that_are_not_images(tmp_path, shape) -> None:
    """A table or a volume used to fail the whole `tt analyze` run with a ValueError."""
    sink = Sink(tmp_path / "run")
    ctx = Context(
        model=MLP(), device="cpu", forward=lambda x: x.flatten(1), inputs=torch.zeros(shape)
    )
    with pytest.raises(Skip, match="records images"):
        attr.ANALYSES["attribution"](ctx, sink, {})


def test_attribution_skips_keyword_inputs(tmp_path) -> None:
    sink = Sink(tmp_path / "run")
    ctx = Context(
        model=MLP(),
        device="cpu",
        forward=lambda x: x,
        inputs={"input_ids": torch.zeros(2, 4, dtype=torch.long)},
    )
    with pytest.raises(Skip, match="records images"):
        attr.ANALYSES["attribution"](ctx, sink, {})


def test_analyses_run_with_full_context(tmp_path) -> None:
    run = tmp_path / "run"
    sink = Sink(run, step=3)
    model = ConvNet()
    ctx = Context(
        model=model,
        device="cpu",
        forward=model,
        inputs=torch.randn(2, 1, 8, 8),
        cam_layer="conv",
        extra={"class_names": ["a", "b", "c"]},
    )
    attr.ANALYSES["attribution"](ctx, sink, {"steps": 4, "samples": 4, "occlusion": True})
    names = {r["name"] for r in list_results(run)}
    assert names == {
        "attr-saliency-step3",
        "attr-integrated-gradients-step3",
        "attr-smoothgrad-step3",
        "attr-grad-cam-step3",
        "attr-occlusion-step3",
    }
    attr.ANALYSES["attribution"](ctx, sink, {"methods": ["saliency"], "max_items": 1})
    assert len(load_result(run, "attr-saliency-step3-2")["data"]["items"]) == 1

    emb = EmbedNet()
    tctx = Context(
        model=emb,
        device="cpu",
        forward=emb,
        embedding_layer="emb",
        token_ids=torch.tensor([[1, 2, 3]]),
        tokens=[["x", "y", "z"]],
    )
    attr.ANALYSES["token_attribution"](tctx, sink, {"steps": 4})
    record = load_result(run, "attr-tokens-step3")
    assert record["data"]["items"][0]["tokens"] == ["x", "y", "z"]
    with pytest.raises(KeyError):
        tctx.embedding_layer = "missing"
        attr.ANALYSES["token_attribution"](tctx, sink, {})
