"""Representation analysis and training-dynamics monitoring. CPU only."""

from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402
from training_tracker.analysis import Context, Sink, Skip  # noqa: E402
from training_tracker.analysis import representation as rep  # noqa: E402
from training_tracker.analysis.dynamics import GradientMonitor  # noqa: E402
from training_tracker.store import RunReader  # noqa: E402
from training_tracker.store.analysis import list_results, load_result  # noqa: E402
from training_tracker.torch import select_device  # noqa: E402
from training_tracker.trainer import Trainer  # noqa: E402


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def randn(*shape, seed=0):
    return torch.randn(*shape, generator=gen(seed))


def blobs(n_per=60, classes=3, dim=8, seed=0):
    g = gen(seed)
    centres = torch.randn(classes, dim, generator=g) * 6
    x = torch.cat([centres[c] + torch.randn(n_per, dim, generator=g) for c in range(classes)])
    y = torch.arange(classes).repeat_interleave(n_per)
    return x, y


# --- CKA ---------------------------------------------------------------------


def test_cka_identity_invariance_and_independence():
    x = randn(200, 10)
    assert rep.linear_cka(x, x) == pytest.approx(1.0, abs=1e-9)
    q, _ = torch.linalg.qr(randn(10, 10, seed=1))
    assert rep.linear_cka(x, x @ q) == pytest.approx(1.0, abs=1e-6)
    assert rep.linear_cka(x, 7.5 * x) == pytest.approx(1.0, abs=1e-6)
    assert rep.linear_cka(randn(2000, 4, seed=2), randn(2000, 4, seed=3)) < 0.05
    # The Gram form (D larger than N) agrees with identity too.
    wide = randn(10, 40, seed=4)
    assert rep.linear_cka(wide, wide) == pytest.approx(1.0, abs=1e-9)
    assert rep.linear_cka(x, torch.ones(200, 3)) == 0.0
    assert rep.linear_cka(torch.zeros(200, 3), x) == 0.0


def test_cka_matrix_self_is_symmetric_with_unit_diagonal():
    feats = {"a": randn(100, 6), "b": randn(100, 9, seed=1), "c": randn(100, 3, seed=2)}
    rows, cols, matrix = rep.cka_matrix(feats)
    assert rows == cols == ["a", "b", "c"] and matrix.shape == (3, 3)
    assert torch.allclose(matrix.diagonal(), torch.ones(3, dtype=torch.float64))
    assert torch.equal(matrix, matrix.T)
    rows, cols, cross = rep.cka_matrix({"a": feats["a"]}, {"b": feats["b"], "c": feats["c"]})
    assert (rows, cols, tuple(cross.shape)) == (["a"], ["b", "c"], (1, 2))


def test_cka_matrix_centres_each_layer_once_and_matches_linear_cka(monkeypatch):
    # Narrower and wider than N, so pairs take both forms, and a constant layer.
    feats = {
        "narrow": randn(12, 3),
        "square": randn(12, 12, seed=1),
        "wide": randn(12, 30, seed=2),
        "constant": torch.ones(12, 5),
    }
    pairs = torch.tensor(
        [[rep.linear_cka(feats[a], feats[b]) for b in feats] for a in feats], dtype=torch.float64
    )
    centred = []
    real = rep._centered
    monkeypatch.setattr(rep, "_centered", lambda x: centred.append(x.shape) or real(x))
    assert torch.equal(rep.cka_matrix(feats)[2], pairs)
    assert len(centred) == len(feats)
    centred.clear()
    assert torch.equal(rep.cka_matrix(feats, {"wide": feats["wide"]})[2], pairs[:, 2:3])
    assert len(centred) == len(feats) + 1


# --- rank and spectrum ---------------------------------------------------------


def _orthogonal_directions(n, k, seed=0):
    """N x k with orthonormal, zero-mean columns: k directions of equal variance."""
    q, _ = torch.linalg.qr(torch.cat([torch.ones(n, 1), randn(n, k, seed=seed)], dim=1))
    return q[:, 1:]


def test_effective_rank_matches_the_number_of_directions():
    assert rep.effective_rank(_orthogonal_directions(500, 5)) == pytest.approx(5.0, rel=1e-6)
    assert rep.participation_ratio(_orthogonal_directions(500, 5)) == pytest.approx(5.0, rel=1e-6)
    iso = randn(5000, 20)
    assert rep.effective_rank(iso) == pytest.approx(20, rel=0.1)
    assert rep.participation_ratio(iso) == pytest.approx(20, rel=0.1)
    assert rep.effective_rank(torch.zeros(10, 4)) == 0.0


def test_singular_spectrum_is_normalised_sorted_and_truncated():
    x = randn(100, 30) * torch.linspace(1, 5, 30)
    full = rep.singular_spectrum(x, top=1000)
    assert full.sum().item() == pytest.approx(1.0) and full.numel() == 30
    assert bool((full[:-1] >= full[1:]).all())
    short = rep.singular_spectrum(x, top=7)
    assert short.numel() == 7 and torch.equal(short, full[:7])


# --- alignment and uniformity ------------------------------------------------------


def test_alignment_and_uniformity():
    z = randn(300, 16)
    assert rep.alignment_uniformity(z, z)["alignment"] == pytest.approx(0.0, abs=1e-12)
    same = torch.ones(300, 16)
    assert rep.alignment_uniformity(same, same)["uniformity"] == pytest.approx(0.0, abs=1e-12)
    assert rep.alignment_uniformity(z, z)["uniformity"] < -1.0
    first = rep.alignment_uniformity(z, z + 0.1, max_pairs=50, seed=3)
    assert first == rep.alignment_uniformity(z, z + 0.1, max_pairs=50, seed=3)
    assert first["alignment"] > 0


# --- probes ------------------------------------------------------------------------


def test_probes_on_separable_blobs_and_random_labels():
    x, y = blobs()
    train_x, train_y, test_x, test_y = rep.split(x, y, 0.3, seed=1)
    assert rep.knn_probe(train_x, train_y, test_x, test_y) > 0.95
    assert rep.linear_probe(train_x, train_y, test_x, test_y) > 0.95
    random_labels = torch.randint(0, 4, (400,), generator=gen(5))
    features = randn(400, 8, seed=6)
    parts = rep.split(features, random_labels, 0.5, seed=0)
    assert abs(rep.knn_probe(*parts) - 0.25) < 0.12
    assert abs(rep.linear_probe(*parts) - 0.25) < 0.12


def test_knn_k_larger_than_training_set_and_split_guarantees():
    x, y = blobs(n_per=3, classes=2)
    train_x, train_y, test_x, test_y = rep.split(x, y, 0.5)
    assert 0.0 <= rep.knn_probe(train_x, train_y, test_x, test_y, k=500) <= 1.0
    a = rep.split(x, y, seed=4)
    b = rep.split(x, y, seed=4)
    assert all(torch.equal(p, q) for p, q in zip(a, b, strict=True))
    for fraction in (0.0, 0.001, 0.999, 1.0):
        parts = rep.split(x, y, fraction)
        assert parts[0].shape[0] >= 1 and parts[2].shape[0] >= 1
        assert parts[0].shape[0] + parts[2].shape[0] == 6


def test_pca_2d():
    t = torch.linspace(-1, 1, 50).unsqueeze(1)
    points, explained = rep.pca_2d(t * torch.tensor([[1.0, 2.0, -1.0]]))
    assert points.shape == (50, 2) and explained[0] == pytest.approx(1.0, abs=1e-9)
    points, explained = rep.pca_2d(randn(40, 5))
    assert points.shape == (40, 2) and 0 < explained[1] <= explained[0] <= 1


# --- latent helpers ----------------------------------------------------------------


def test_kl_and_active_units():
    zeros = torch.zeros(10, 4)
    assert torch.equal(rep.kl_per_dimension(zeros, zeros), torch.zeros(4, dtype=torch.float64))
    mu, log_var = torch.full((10, 3), 2.0), torch.full((10, 3), 0.5)
    expected = 0.5 * (4.0 + math.exp(0.5) - 0.5 - 1.0)
    kl = rep.kl_per_dimension(mu, log_var)
    assert kl.shape == (3,) and kl[0].item() == pytest.approx(expected)
    varied = torch.zeros(100, 4)
    varied[:, 0] = torch.linspace(-1, 1, 100)
    varied[:, 2] = 5.0  # constant, not active
    varied[:, 3] = torch.linspace(-0.01, 0.01, 100)  # variance far below threshold
    assert rep.active_units(varied) == 1


@pytest.mark.parametrize(
    ("shape", "image_shape", "expected"),
    [
        ((5, 6, 6), None, (12, 30)),
        ((5, 1, 6, 6), None, (12, 30)),
        ((5, 3, 6, 6), None, (12, 30, 3)),
        ((5, 36), None, (12, 30)),
        ((5, 24), (4, 6), (8, 30)),
    ],
)
def test_latent_traversal_shapes(shape, image_shape, expected):
    def decode(z):
        return torch.randn(z.shape[0], *shape[1:]) * 3

    image = rep.latent_traversal(decode, torch.zeros(4), [0, 2], steps=5, image_shape=image_shape)
    assert tuple(image.shape) == expected
    assert image.min() >= 0 and image.max() <= 1


def test_latent_traversal_sweeps_one_dimension_and_rejects_non_square_flat():
    seen = []

    def decode(z):
        seen.append(z.clone())
        return torch.zeros(z.shape[0], 4)

    z = torch.tensor([0.5, 1.0, 2.0])
    rep.latent_traversal(decode, z, [1], span=2.0, steps=3)
    assert seen[0][:, 1].tolist() == [-2.0, 0.0, 2.0]
    assert seen[0][:, 0].tolist() == [0.5] * 3 and z.tolist() == [0.5, 1.0, 2.0]
    with pytest.raises(ValueError):
        rep.latent_traversal(lambda z: torch.zeros(z.shape[0], 7), z, [0])


# --- extract -----------------------------------------------------------------------


class Tokens(torch.nn.Module):
    def forward(self, x):
        return x.unsqueeze(1).repeat(1, 3, 1)  # (N, 3, D)


class TupleOut(torch.nn.Module):
    def forward(self, x):
        return (x * 2, "extra")


def _net():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(6, 4),
        torch.nn.Dropout(0.5),
        TupleOut(),
    )


def _loader(n=10, batch=4, dim=6, labels=False):
    x = randn(n, dim)
    y = torch.arange(n)
    return [
        (x[i : i + batch], y[i : i + batch]) if labels else x[i : i + batch]
        for i in range(0, n, batch)
    ]


class Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(6, 4)
        self.drop = torch.nn.Dropout(0.5)
        self.tok = Tokens()
        self.tup = TupleOut()

    def forward(self, x):
        h = self.drop(self.lin(x))
        self.tok(h)
        self.tup(h)
        return h


def test_extract_pooling_shapes_labels_and_tuple_outputs():
    model = Wrapper()
    feats, labels = rep.extract(
        model, _loader(labels=True), ["lin", "tok", "tup"], "cpu", with_labels=True
    )
    assert feats["lin"].shape == (10, 4) and feats["lin"].dtype == torch.float32
    assert feats["tok"].shape == (10, 4) and feats["tup"].shape == (10, 4)
    assert labels.tolist() == list(range(10))
    assert rep.extract(model, _loader(), ["tok"], "cpu", pool="cls")["tok"].shape == (10, 4)
    assert rep.extract(model, _loader(), ["tok"], "cpu", pool="flatten")["tok"].shape == (10, 12)
    conv = torch.nn.Sequential(torch.nn.Conv2d(3, 5, 3))
    images = [torch.randn(4, 3, 8, 8), torch.randn(2, 3, 8, 8)]
    assert rep.extract(conv, images, ["0"], "cpu")["0"].shape == (6, 5)
    assert rep.extract(conv, images, ["0"], "cpu", pool="flatten")["0"].shape == (6, 5 * 36)
    with pytest.raises(ValueError):
        rep.extract(model, _loader(), ["lin"], "cpu", pool="max")


def test_extract_is_deterministic_in_eval_and_honours_max_batches_and_call():
    model = Wrapper()
    a = rep.extract(model, _loader(), ["lin"], "cpu", max_batches=2)["lin"]
    assert a.shape[0] == 8
    b = rep.extract(model, _loader(), ["lin"], "cpu", max_batches=2)["lin"]
    assert torch.equal(a, b)
    seen = []
    rep.extract(model, _loader(), ["lin"], "cpu", call=lambda m, x: seen.append(1) or m(x))
    assert len(seen) == 3


def test_extract_unknown_layer_lists_available_names():
    with pytest.raises(KeyError, match="available"):
        rep.extract(Wrapper(), _loader(), ["nope"], "cpu")


def test_extract_restores_hooks_modes_and_gradients_even_on_error():
    model = Wrapper()
    model.train()
    model.drop.eval()
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.25)
    modes = [m.training for m in model.modules()]
    rep.extract(model, _loader(), ["lin", "tok"], "cpu")
    assert [m.training for m in model.modules()] == modes
    assert all(len(m._forward_hooks) == 0 for m in model.modules())
    assert all(torch.equal(p.grad, torch.full_like(p, 0.25)) for p in model.parameters())

    class Boom(Wrapper):
        def forward(self, x):
            if x.shape[0] < 4:
                raise RuntimeError("boom")
            return super().forward(x)

    boom = Boom()
    boom.train()
    with pytest.raises(RuntimeError, match="boom"):
        rep.extract(boom, _loader(), ["lin"], "cpu")
    assert boom.training and boom.drop.training
    assert all(len(m._forward_hooks) == 0 for m in boom.modules())


# --- reports -----------------------------------------------------------------------


def _read(tmp_path, name):
    return load_result(tmp_path / "run", name)


def test_representation_report_flags_collapse(tmp_path):
    sink = Sink(tmp_path / "run", step=5)
    collapsed = randn(200, 1) @ randn(1, 40, seed=1)
    feats = {"healthy": randn(500, 20), "flat": collapsed}
    data = rep.representation_report(sink, feats, top=8)
    record = _read(tmp_path, "representation-step5")
    assert record["schema"] == 2
    assert record["kind"] == "representation" and record["seconds"] is not None
    assert set(record["data"]) == {"layers", "spectrum"} and record["data"] == data
    by_name = {entry["layer"]: entry for entry in data["layers"]}
    assert set(by_name["flat"]) == {
        "layer", "dim", "samples", "effective_rank", "participation_ratio", "collapsed",
        "attainable_rank", "collapse_reason"
    }  # fmt: skip
    assert by_name["flat"]["collapsed"] is True and by_name["healthy"]["collapsed"] is False
    assert len(data["spectrum"]["healthy"]) == 8


def test_cka_report(tmp_path):
    sink = Sink(tmp_path / "run", step=5)
    feats = {"a": randn(50, 4), "b": randn(50, 5, seed=1)}
    rep.cka_report(sink, feats)
    record = _read(tmp_path, "cka-step5")
    assert record["kind"] == "cka" and record["seconds"] is not None
    assert set(record["data"]) == {"rows", "cols", "matrix", "row_label", "col_label"}
    assert record["data"]["col_label"] == "layers" and record["data"]["matrix"][0][0] == 1.0
    data = rep.cka_report(None, feats, {"c": randn(50, 3, seed=2)}, "model A", "model B")
    assert data["row_label"] == "model A" and data["col_label"] == "model B"
    assert len(data["matrix"]) == 2 and len(data["matrix"][0]) == 1


def test_probe_report(tmp_path):
    sink = Sink(tmp_path / "run", step=5)
    x, y = blobs()
    rep.probe_report(sink, {"l1": x, "l2": x[:, :4]}, y, k=5)
    record = _read(tmp_path, "probe-step5")
    assert record["kind"] == "probe" and set(record["data"]) == {"probes"}
    probes = record["data"]["probes"]
    assert [(p["layer"], p["kind"]) for p in probes] == [
        ("l1", "linear"), ("l1", "knn"), ("l2", "linear"), ("l2", "knn")
    ]  # fmt: skip
    first = probes[0]
    assert set(first) == {"layer", "kind", "accuracy", "n_train", "n_test", "classes", "chance"}
    assert first["classes"] == 3 and first["n_train"] + first["n_test"] == 180
    assert 1 / 3 <= first["chance"] <= 0.6 and first["accuracy"] > 0.9
    only_knn = rep.probe_report(None, {"l": x}, y, linear=False)
    assert [p["kind"] for p in only_knn["probes"]] == ["knn"]


def test_embedding_report(tmp_path):
    sink = Sink(tmp_path / "run", step=5)
    x, y = blobs()
    rep.embedding_report(sink, {"first": x[:, :3], "last": x}, y, max_points=50, seed=1)
    record = _read(tmp_path, "embedding-step5")
    data = record["data"]
    assert record["kind"] == "embedding_2d"
    assert set(data) == {"layer", "method", "points", "labels", "explained"}
    assert data["layer"] == "last" and data["method"] == "pca"
    assert len(data["points"]) == 50 and len(data["points"][0]) == 2 and len(data["labels"]) == 50
    again = rep.embedding_report(None, {"first": x[:, :3], "last": x}, y, max_points=50, seed=1)
    assert again == data
    assert rep.embedding_report(None, {"a": x}, layer="a")["labels"] is None
    # The names of the groups go into the result, where the dashboard's legend reads them.
    named = rep.embedding_report(None, {"a": x}, y, label_names=["plain", "sweet", "sour"])
    assert named["label_names"] == ["plain", "sweet", "sour"]
    assert "label_names" not in rep.embedding_report(None, {"a": x}, label_names=["plain"])


def test_the_embedding_picture_is_given_the_groups_names(tmp_path):
    x, y = blobs()
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 4))
    batches = [(x[:90], y[:90]), (x[90:], y[90:])]
    for extra, expected in (
        ({"class_names": ["a", "b", "c"]}, ["a", "b", "c"]),
        # A spec whose `forward` scores something else than its groups names them apart.
        ({"class_names": ["one", "two"], "group_names": ["x", "y", "z"]}, ["x", "y", "z"]),
        ({}, None),
    ):
        root = tmp_path / str(len(extra))
        ctx = Context(model=model, device="cpu", layers=["0"], labelled_loader=batches, extra=extra)
        rep.ANALYSES["embedding"](ctx, Sink(root / "run", step=1), {})
        assert _read(root, "embedding-step1")["data"].get("label_names") == expected


def test_ssl_report_detects_collapse(tmp_path):
    sink = Sink(tmp_path / "run", step=5)
    z = randn(300, 32)
    good = rep.ssl_report(sink, z, z + 0.05 * randn(300, 32, seed=1))
    record = _read(tmp_path, "ssl-step5")
    assert record["kind"] == "ssl" and set(record["data"]) == {
        "alignment", "uniformity", "effective_rank", "dim", "samples", "collapsed",
        "attainable_rank", "collapse_reason"
    }  # fmt: skip
    assert good["collapsed"] is False and good["dim"] == 32 and good["samples"] == 300
    direction = randn(1, 32, seed=2)
    bad = rep.ssl_report(None, randn(300, 1, seed=3) @ direction, randn(300, 1, seed=4) @ direction)
    assert bad["collapsed"] is True


def test_latent_report_writes_the_traversal_image_and_flags_collapse(tmp_path):
    sink = Sink(tmp_path / "run", step=5)
    mu = torch.zeros(200, 6)
    mu[:, :2] = randn(200, 2)
    log_var = torch.zeros(200, 6)

    def decode(z):
        return torch.sigmoid(z[:, :1].repeat(1, 16))

    data = rep.latent_report(sink, mu, log_var, decode=decode, image_shape=(4, 4), dims=3, steps=5)
    record = _read(tmp_path, "latent-step5")
    assert record["kind"] == "latent" and record["data"] == data
    assert set(data) == {
        "latent_dim", "kl_per_dim", "active_units", "posterior_collapse", "traversal_key",
        "traversal_dims",
    }  # fmt: skip
    assert data["active_units"] == 2 and data["posterior_collapse"] is True
    assert data["traversal_key"] == "traversal" and len(data["traversal_dims"]) == 3
    assert set(data["traversal_dims"][:2]) == {0, 1}
    png = tmp_path / "run" / "artifacts" / "analysis" / "latent-step5" / "traversal.png"
    assert png.read_bytes().startswith(b"\x89PNG")
    healthy = rep.latent_report(None, randn(200, 4), torch.zeros(200, 4))
    assert healthy["posterior_collapse"] is False and healthy["traversal_key"] is None


def test_sink_none_writes_nothing(tmp_path):
    x, y = blobs(n_per=20)
    feats = {"l": x}
    rep.representation_report(None, feats)
    rep.cka_report(None, feats)
    rep.probe_report(None, feats, y)
    rep.embedding_report(None, feats, y)
    rep.ssl_report(None, x, x)
    rep.latent_report(None, x, torch.zeros_like(x))
    assert list(tmp_path.iterdir()) == []


# --- entry points ------------------------------------------------------------------


def _context(**fields):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.ReLU(), torch.nn.Linear(12, 5))
    return Context(model=model, device="cpu", **fields)


def test_analyses_skip_without_the_needed_context(tmp_path):
    sink = Sink(tmp_path / "run")
    bare = _context()
    for function in rep.ANALYSES.values():
        with pytest.raises(Skip):
            function(bare, sink, {})
    with pytest.raises(Skip):  # encode present, pairs absent
        rep.ANALYSES["ssl"](_context(encode=lambda x: x), sink, {})
    with pytest.raises(Skip):
        rep.ANALYSES["embedding"](_context(layers=["0"]), sink, {})
    assert set(rep.ANALYSES) == {"representation", "cka", "probe", "embedding", "ssl", "latent"}
    assert list_results(tmp_path / "run") == []


def _count_forwards(model):
    calls = {"n": 0}
    forward = model.forward

    def counted(*args, **kwargs):
        calls["n"] += 1
        return forward(*args, **kwargs)

    model.forward = counted
    return calls


def test_analyses_that_read_the_same_data_run_the_model_over_it_once(tmp_path):
    x, y = blobs(n_per=30, classes=3, dim=8)
    batches = [x[i : i + 16] for i in range(0, 90, 16)]
    labelled = [(x[i : i + 16], y[i : i + 16]) for i in range(0, 90, 16)]
    ctx = _context(loader=batches, labelled_loader=labelled, layers=["0", "2"])
    calls = _count_forwards(ctx.model)
    sink = Sink(tmp_path / "run", step=1)
    opts = {"max_batches": 4, "seed": 1, "k": 5, "test_fraction": 0.25}
    rep.ANALYSES["representation"](ctx, sink, opts)
    assert calls["n"] == 4
    rep.ANALYSES["cka"](ctx, sink, opts)
    assert calls["n"] == 4  # the same loader, layers and limits: nothing is run again
    rep.ANALYSES["probe"](ctx, sink, opts)
    rep.ANALYSES["embedding"](ctx, sink, opts)
    assert calls["n"] == 8  # one more pass, over the labelled loader, for the two of them
    rep.ANALYSES["cka"](ctx, sink, {**opts, "max_batches": 2})
    assert calls["n"] == 10  # another limit is another pass

    # What is shared is what a pass of its own gives.
    alone = _context(loader=batches, labelled_loader=labelled, layers=["0", "2"])
    rep.ANALYSES["cka"](alone, Sink(tmp_path / "alone", step=1), opts)
    assert (
        load_result(tmp_path / "alone", "cka-step1")["data"]
        == load_result(tmp_path / "run", "cka-step1")["data"]
    )


def test_analyses_run_on_a_tiny_model(tmp_path):
    x, y = blobs(n_per=30, classes=3, dim=8)
    batches = [x[i : i + 16] for i in range(0, 90, 16)]
    labelled = [(x[i : i + 16], y[i : i + 16]) for i in range(0, 90, 16)]
    layers = ["0", "2"]
    ctx = _context(loader=batches, labelled_loader=labelled, layers=layers)
    model = ctx.model
    model.train()
    sink = Sink(tmp_path / "run", step=1)
    opts = {"max_batches": 4, "seed": 1, "k": 5, "test_fraction": 0.25}
    for name in ("representation", "cka", "probe", "embedding"):
        rep.ANALYSES[name](ctx, sink, opts)
    assert model.training and all(len(m._forward_hooks) == 0 for m in model.modules())
    names = {entry["name"] for entry in list_results(tmp_path / "run")}
    assert names == {"representation-step1", "cka-step1", "probe-step1", "embedding-step1"}
    assert len(_read(tmp_path, "representation-step1")["data"]["layers"]) == 2
    assert _read(tmp_path, "embedding-step1")["data"]["labels"] is not None

    encoder = model[0]
    pairs = [(x[:16], x[:16] + 0.1), (x[16:32], x[16:32] + 0.1)]
    rep.ANALYSES["ssl"](_context(encode=encoder, extra={"pairs": pairs}), sink, {})
    assert _read(tmp_path, "ssl-step1")["data"]["samples"] == 32

    posterior = lambda inputs: (inputs[:, :4], torch.zeros(inputs.shape[0], 4))  # noqa: E731
    latent = _context(
        loader=batches,
        posterior=posterior,
        decode=lambda z: torch.sigmoid(z.repeat(1, 4)),
        extra={"image_shape": (4, 4)},
    )
    rep.ANALYSES["latent"](latent, sink, {"dims": 2})
    data = _read(tmp_path, "latent-step1")["data"]
    assert data["latent_dim"] == 4 and len(data["traversal_dims"]) == 2


# --- GradientMonitor ---------------------------------------------------------------


def _mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, 2))


def _backward(model):
    model.zero_grad()
    model(randn(8, 4)).pow(2).mean().backward()


def _series(run):
    run.finish()
    return RunReader(run.dir).series()


def test_gradient_monitor_logs_norms_at_the_right_cadence(store):
    run = tt.init(project="p", argv=[])
    model = _mlp()
    monitor = GradientMonitor(run, model, every=2)
    for step in range(5):
        _backward(model)
        monitor.observe(step)
    series = _series(run)
    assert [s for s, _, _ in series["grad/norm"]] == [0, 2, 4]
    assert {"grad/0", "grad/2", "weights/norm"} <= set(series)
    expected = torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item()
    assert series["grad/norm"][-1][2] == pytest.approx(expected, rel=1e-5)
    assert series["weights/norm"][0][2] == pytest.approx(
        torch.cat([p.detach().flatten() for p in model.parameters()]).norm().item(), rel=1e-5
    )
    assert not any(key.startswith(("update/", "dead/")) for key in series)


def test_gradient_monitor_per_layer_names_and_limits(store):
    run = tt.init(project="p", argv=[])
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    model.add_module("blocks", torch.nn.Sequential(torch.nn.Linear(2, 2)))
    model(randn(8, 4)).sum().backward()
    monitor = GradientMonitor(run, model, every=1, max_layers=2)
    monitor.observe(0)
    flat = GradientMonitor(run, model, every=1, per_layer=False)
    flat.observe(1)
    series = _series(run)
    layers = {k for k in series if k.startswith("grad/") and k != "grad/norm"}
    assert layers == {"grad/0", "grad/1"}
    assert [s for s, _, _ in series["grad/0"]] == [0]
    assert GradientMonitor._key("grad", "blocks.0.0") == "grad/blocks_0_0"


def test_gradient_monitor_update_ratio(store):
    run = tt.init(project="p", argv=[])
    model = _mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    monitor = GradientMonitor(run, model, every=1, track_updates=True)
    for step in range(3):
        _backward(model)
        monitor.observe(step)
        optimizer.step()
    series = _series(run)
    ratios = series["update/ratio"]
    assert [s for s, _, _ in ratios] == [1, 2], "the first logged call has nothing to compare to"
    assert all(v > 0 for _, _, v in ratios)


def test_gradient_monitor_dead_units_and_hook_removal(store):
    run = tt.init(project="p", argv=[])
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.ReLU())
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(3))
        model[0].bias.zero_()
    monitor = GradientMonitor(run, model, every=1, track_dead=True)
    assert len(model[1]._forward_hooks) == 1
    out = model(-torch.ones(5, 3).abs())
    out.sum().backward()
    monitor.observe(0)
    assert _series(run)["dead/1"][0][2] == 1.0
    monitor.close()
    monitor.close()
    assert len(model[1]._forward_hooks) == 0
    run2 = tt.init(project="p", argv=[])
    live = GradientMonitor(run2, model, track_dead=True)
    live.on_run_end({})
    assert len(model[1]._forward_hooks) == 0
    run2.finish()


def test_gradient_monitor_nonfinite_gradient_event(store):
    run = tt.init(project="p", argv=[])
    model = _mlp()
    _backward(model)
    model[2].weight.grad[0, 0] = float("nan")
    monitor = GradientMonitor(run, model, every=1)
    monitor.observe(7)
    run.finish()
    reader = RunReader(run.dir)
    events = [e for e in reader.events() if e["type"] == "nonfinite_gradient"]
    assert len(events) == 1 and events[0]["layers"] == ["2"] and events[0]["step"] == 7
    series = reader.series()
    assert "grad/norm" not in series and "grad/2" not in series
    assert "grad/0" in series and "weights/norm" in series
    assert all(math.isfinite(v) for points in series.values() for _, _, v in points)


def test_gradient_monitor_skips_parameters_without_gradients(store):
    run = tt.init(project="p", argv=[])
    model = _mlp()
    monitor = GradientMonitor(run, model, every=1)
    monitor.observe(0)  # no gradients anywhere: nothing logged
    _backward(model)
    model[0].weight.grad = None
    model[0].bias.grad = None
    monitor.observe(1)
    series = _series(run)
    assert [s for s, _, _ in series["grad/norm"]] == [1]
    assert "grad/0" not in series and "grad/2" in series


def test_gradient_monitor_as_a_trainer_callback(store):
    run = tt.init(project="p", argv=[])
    model = _mlp()
    x, y = randn(32, 4), randn(32, 2, seed=1)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=8)

    def step(model, batch, ctx):
        inputs, targets = batch
        return torch.nn.functional.mse_loss(model(inputs), targets)

    monitor = GradientMonitor(run, model, every=2, track_dead=True)
    backend = select_device(run, backend="cpu", probe=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    Trainer(run, model, optimizer, step, backend=backend, log_every=1, callbacks=[monitor]).fit(
        loader, epochs=1
    )
    run.finish()
    series = RunReader(run.dir).series()
    assert len(series["grad/norm"]) == 2 and "weights/norm" in series and "dead/1" in series
    assert all(len(m._forward_hooks) == 0 for m in model.modules()), "hooks removed at run end"


@pytest.mark.parametrize("samples", [2, 32, 80, 160])
def test_collapse_respects_sample_rank(samples):
    width = 1472
    noise = randn(samples, width)
    low_rank = randn(samples, 1) @ randn(1, width, seed=1)
    layers = rep.representation_report(None, {"noise": noise, "low": low_rank})["layers"]
    for row in layers:
        assert row["samples"] == samples
        assert row["attainable_rank"] == min(samples - 1, width)
        if samples - 1 < 0.05 * width:
            assert row["collapsed"] is None
            assert row["collapse_reason"] == "insufficient_samples"
        else:
            assert row["collapsed"] is (row["layer"] == "low")
            assert row["collapse_reason"] is None
    ssl = rep.ssl_report(None, noise, noise)
    assert ssl["attainable_rank"] == samples - 1
    assert ssl["collapsed"] is (None if samples < 75 else False)


def test_old_rank_record_remains_readable(tmp_path):
    directory = tmp_path / "analysis"
    directory.mkdir()
    old = {
        "schema": 1,
        "kind": "representation",
        "data": {"layers": [{"samples": 32, "dim": 1472, "effective_rank": 30, "collapsed": True}]},
    }
    (directory / "old.json").write_text(json.dumps(old), encoding="utf-8")
    assert load_result(tmp_path, "old") == old
