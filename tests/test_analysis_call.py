"""Training-style calls and mapping outputs on small CPU models."""

from collections import UserDict
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import (  # noqa: E402  # noqa: E402
    Context,
    Sink,
    batch_size,
    hooks,
    representation,
    runner,
    spec,
    timeline,
    to_device,
    units,
)


class KeywordModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(12, 4)
        self.hidden = torch.nn.Linear(4, 4)

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.hidden(self.embedding(input_ids)).mean(dim=1)


def context():
    model = KeywordModel()
    batch = {
        "input_ids": torch.arange(24).reshape(8, 3) % 12,
        "attention_mask": torch.ones(8, 3),
        "labels": torch.zeros(8, dtype=torch.long),
    }
    return Context(
        model,
        "cpu",
        loader=[batch],
        layers=["hidden"],
        call=lambda model, batch: model(**batch),
        metric=lambda output: output.square().mean(dim=1),
        trajectory=[(0, {k: v.clone() for k, v in model.state_dict().items()})],
    )


@pytest.mark.parametrize(
    "name",
    [
        "representation",
        "cka",
        "embedding",
        "top_examples",
        "dead_units",
        "ablation",
        "sparse_autoencoder",
        "timeline",
    ],
)
def test_keyword_calls_run_every_loader_analysis(tmp_path, name):
    ctx = context()
    sink = Sink(tmp_path)
    runner.ANALYSES[name](
        ctx,
        sink,
        {
            "steps": 2,
            "max_units": 1,
            "max_features": 4,
            "features": 4,
            "max_activations": 24,
            "timeline_analyses": ["metric", "dead_units", "ablation"],
        },
    )
    assert sink.recorded


def test_default_call_keeps_the_original_embedding_error():
    ctx = context()
    ctx.call = None
    with pytest.raises(TypeError, match="indices.*Tensor.*dict"):
        representation._features(ctx, {}, ctx.loader)


def test_non_dict_mapping_is_moved_counted_cut_and_collected():
    ctx = context()
    batch = UserDict(ctx.loader[0])
    moved = to_device(UserDict(nested=batch), "cpu")
    assert type(moved) is dict
    assert type(moved["nested"]) is dict
    assert batch_size(batch) == 8
    result = units.collect(ctx.model, [batch], ctx.layers, max_samples=3, call=ctx.call)
    assert result["stats"]["hidden"]["mean"].shape == (3, 4)
    ctx.loader = [batch]
    assert batch_size(timeline._batches(ctx, 1, 3)[0]) == 3


class Pool(torch.nn.Module):
    def forward(self, inputs):
        return UserDict(token_embeddings=inputs, sentence_embedding=inputs.mean(dim=1))


def test_output_entry_preserves_layer_name_and_intervenes_only_on_entry(tmp_path):
    model = torch.nn.Sequential(Pool())
    inputs = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    layer = "0:sentence_embedding"
    features = representation.extract(model, [inputs], [layer], "cpu")
    assert list(features) == [layer]
    torch.testing.assert_close(features[layer], inputs.mean(dim=1))
    with hooks.capture(model, [layer], detach=False) as seen:
        output = model(inputs.requires_grad_())
        torch.testing.assert_close(seen[layer], output["sentence_embedding"])
    with hooks.intervene(model, {layer: torch.zeros_like}):
        output = model(inputs)
    assert not output["sentence_embedding"].any()
    torch.testing.assert_close(output["token_embeddings"], inputs)
    sink = Sink(tmp_path)
    representation.representation_report(sink, features)
    assert sink.recorded


@pytest.mark.parametrize(
    "layer,model,error,match",
    [
        (
            "0",
            torch.nn.Sequential(Pool()),
            TypeError,
            "cannot read features.*layer:KEY.*sentence_embedding",
        ),
        (
            "0:missing",
            torch.nn.Sequential(Pool()),
            KeyError,
            "missing.*available keys.*sentence_embedding",
        ),
        (
            "0:missing",
            torch.nn.Sequential(torch.nn.Identity()),
            TypeError,
            "mapping.*available keys: none",
        ),
    ],
)
def test_output_entry_errors(layer, model, error, match):
    with pytest.raises(error, match=match):
        representation.extract(model, [torch.ones(2, 3, 4)], [layer], "cpu")
    assert not model[0]._forward_hooks


def test_factory_passes_call_through():
    def call(model, batch):
        return model(**batch)

    ctx = spec.classification(
        SimpleNamespace(device="cpu"),
        torch.nn.Linear(3, 2),
        torch.ones(4, 3),
        torch.zeros(4, dtype=torch.long),
        load=False,
        call=call,
    )
    assert ctx.call is call


@pytest.mark.parametrize("name", ["unit_attribution", "feature_visualization"])
def test_context_examples_use_the_adapter(tmp_path, name):
    class ImageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = torch.nn.Conv2d(1, 2, 1)
            with torch.no_grad():
                self.hidden.weight.fill_(1)
                self.hidden.bias.fill_(1)

        def forward(self, *, images):
            return self.hidden(images)

    ctx = Context(
        ImageModel(),
        "cpu",
        inputs=torch.ones(2, 1, 3, 3),
        layers=["hidden"],
        call=lambda model, batch: model(images=batch),
    )
    sink = Sink(tmp_path)
    runner.ANALYSES[name](ctx, sink, {"steps": 2, "max_units": 1, "units": [0]})
    assert sink.recorded

    # Patching and steering reach the model through the same adapter.
    from training_tracker.analysis import patching

    ctx.metric = lambda output: output.flatten(1).mean(dim=1)
    call, _ = patching._context_call(ctx)
    assert call(torch.ones(2, 1, 3, 3)).shape == (2, 2, 3, 3)
