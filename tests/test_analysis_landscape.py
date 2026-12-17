"""Loss-landscape and sharpness analyses, checked on problems with known answers."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import Context, Sink, Skip  # noqa: E402
from training_tracker.analysis import landscape as ls  # noqa: E402
from training_tracker.analysis import sharpness as sh  # noqa: E402
from training_tracker.store.analysis import list_results, load_result  # noqa: E402

DEVICE = "cpu"


# --- fixtures and helpers ------


class Quadratic(torch.nn.Module):
    """Loss 0.5 * w @ A @ w with a single vector parameter `w`."""

    def __init__(self, a: torch.Tensor, w0: torch.Tensor | None = None) -> None:
        super().__init__()
        self.a = a  # plain attribute: not part of the state dict
        self.w = torch.nn.Parameter(torch.zeros(a.shape[0]) if w0 is None else w0.clone())

    def forward(self) -> torch.Tensor:
        return 0.5 * self.w @ self.a @ self.w


def quad_loss(model, batch):
    return model()


QUAD_LOADER = [torch.zeros(1)]


def spd_matrix(n: int = 4, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    m = torch.randn(n, n, generator=g)
    return m @ m.T + 0.5 * torch.eye(n)


def indefinite_matrix() -> torch.Tensor:
    g = torch.Generator().manual_seed(3)
    q, _ = torch.linalg.qr(torch.randn(4, 4, generator=g))
    a = q @ torch.diag(torch.tensor([-6.0, 1.0, 2.0, 3.0])) @ q.T
    return (a + a.T) / 2


def make_mlp(training: bool) -> torch.nn.Module:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 6),
        torch.nn.BatchNorm1d(6),
        torch.nn.Tanh(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(6, 1),
    )
    model.train(training)
    model[0].bias.requires_grad_(False)
    return model


def make_loader() -> list:
    g = torch.Generator().manual_seed(1)
    batches = []
    for _ in range(3):
        x = torch.randn(8, 3, generator=g)
        batches.append((x, x.sum(dim=1, keepdim=True)))
    return batches


LOADER = make_loader()


def mse(model, batch):
    x, y = batch
    return ((model(x) - y) ** 2).mean()


def mlp_trajectory(model: torch.nn.Module, count: int = 4) -> list:
    g = torch.Generator().manual_seed(7)
    names = {name for name, _ in model.named_parameters()}
    states = []
    for i in range(count):
        state = {}
        for key, value in model.state_dict().items():
            if not isinstance(value, torch.Tensor):
                state[key] = copy.deepcopy(value)  # a module's extra state
                continue
            value = value.detach().clone()
            if key in names:
                value = value + 0.05 * (count - 1 - i) * torch.randn(value.shape, generator=g)
            state[key] = value
        states.append((i * 10, state))
    return states


class Boom(Exception):
    pass


def failing(after: int):
    calls = {"n": 0}

    def loss_fn(model, batch):
        calls["n"] += 1
        if calls["n"] > after:
            raise Boom("loss_fn failed")
        return mse(model, batch)

    return loss_fn


def counting(inner):
    calls = {"n": 0}

    def loss_fn(model, batch):
        calls["n"] += 1
        return inner(model, batch)

    return loss_fn, calls


def snapshot(model: torch.nn.Module) -> dict:
    return {
        "state": {
            k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
            for k, v in model.state_dict().items()
        },
        "requires_grad": [p.requires_grad for p in model.parameters()],
        "grads": [None if p.grad is None else p.grad.clone() for p in model.parameters()],
        "modes": [m.training for m in model.modules()],
    }


def assert_unchanged(model: torch.nn.Module, before: dict) -> None:
    after = snapshot(model)
    assert after["state"].keys() == before["state"].keys()
    for key, value in before["state"].items():
        if not isinstance(value, torch.Tensor):
            assert after["state"][key] == value, key
            continue
        assert after["state"][key].dtype == value.dtype
        assert torch.equal(after["state"][key], value), key
    assert after["requires_grad"] == before["requires_grad"]
    for now, then in zip(after["grads"], before["grads"], strict=True):
        assert (now is None) == (then is None)
        if now is not None:
            assert torch.equal(now, then)
    assert after["modes"] == before["modes"]


def plain_sink(tmp_path):
    return Sink(tmp_path / "run", step=5)


# analysis name -> callable(model, sink, loss_fn); small settings so the file stays fast.
RUNNERS = {
    "line_1d": lambda m, s, f: ls.line_1d(s, m, f, LOADER, DEVICE, points=3, max_batches=2),
    "plane_2d": lambda m, s, f: ls.plane_2d(s, m, f, LOADER, DEVICE, points=3, max_batches=2),
    "interpolate": lambda m, s, f: ls.interpolate(
        s, m, f, LOADER, DEVICE, *[t[1] for t in mlp_trajectory(m, 2)], points=3, max_batches=2
    ),
    "trajectory_pca": lambda m, s, f: ls.trajectory_pca(
        s, m, f, LOADER, DEVICE, mlp_trajectory(m), points=3, max_batches=2
    ),
    "sharpness": lambda m, s, f: sh.sharpness(
        s, m, f, LOADER, DEVICE, power_iterations=3, trace_samples=2, max_batches=2
    ),
}


# --- Hessian-based measures on a quadratic ------------------------------------------------------


def test_top_eigenvalue_matches_largest_eigenvalue():
    a = spd_matrix()
    model = Quadratic(a, torch.randn(4, generator=torch.Generator().manual_seed(2)))
    result = sh.top_eigenvalue(model, quad_loss, QUAD_LOADER, DEVICE, iterations=300, tol=1e-7)
    expected = float(torch.linalg.eigvalsh(a.double()).max())
    assert result["top_eigenvalue"] == pytest.approx(expected, rel=1e-3)
    assert result["converged"] is True
    assert 1 <= result["iterations"] <= 300


def test_top_eigenvalue_keeps_negative_sign():
    a = indefinite_matrix()
    model = Quadratic(a)
    result = sh.top_eigenvalue(model, quad_loss, QUAD_LOADER, DEVICE, iterations=300, tol=1e-7)
    assert result["top_eigenvalue"] == pytest.approx(-6.0, rel=1e-3)


def test_hvp_matches_matrix_product():
    a = spd_matrix()
    model = Quadratic(a)
    v = torch.arange(1.0, 5.0)
    (product,) = sh.hvp(model, quad_loss, QUAD_LOADER[0], [v])
    assert torch.allclose(product, a @ v, atol=1e-5)
    assert model.w.grad is None


def test_hessian_trace_within_sampling_error():
    a = spd_matrix()
    model = Quadratic(a)
    result = sh.hessian_trace(model, quad_loss, QUAD_LOADER, DEVICE, samples=100, seed=1)
    assert result["trace_std"] > 0
    assert abs(result["trace"] - float(a.trace())) <= 5 * result["trace_std"] + 1e-3


def test_hessian_trace_exact_for_diagonal():
    a = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    result = sh.hessian_trace(Quadratic(a), quad_loss, QUAD_LOADER, DEVICE, samples=5)
    assert result["trace"] == pytest.approx(6.0, abs=1e-4)
    assert result["trace_std"] == pytest.approx(0.0, abs=1e-4)


def test_sam_sharpness_nonnegative_and_exact_at_zero_gradient():
    a = spd_matrix()
    w0 = torch.ones(4)
    result = sh.sam_sharpness(Quadratic(a, w0), quad_loss, QUAD_LOADER, DEVICE, rho=0.1)
    assert result["sam_sharpness"] >= 0
    assert result["rho"] == 0.1
    assert result["loss"] == pytest.approx(0.5 * float(w0 @ a @ w0), rel=1e-5)
    flat = sh.sam_sharpness(Quadratic(a), quad_loss, QUAD_LOADER, DEVICE)
    assert flat["sam_sharpness"] == pytest.approx(0.0, abs=1e-7)


# --- landscape on a quadratic ------


def test_plane_center_is_grid_minimum_and_line_is_symmetric_parabola():
    a = spd_matrix()
    g = torch.Generator().manual_seed(5)
    d1, d2 = torch.randn(4, generator=g), torch.randn(4, generator=g)
    model = Quadratic(a)
    plane = ls.plane_2d(
        None, model, quad_loss, QUAD_LOADER, DEVICE, directions=([d1], [d2]), points=9
    )
    loss = torch.tensor(plane["loss"])
    mid = len(plane["x"]) // 2
    assert plane["x"][mid] == 0.0 and plane["y"][mid] == 0.0
    assert loss[mid, mid] == loss.min()
    line = ls.line_1d(None, model, quad_loss, QUAD_LOADER, DEVICE, direction=[d1], points=11)
    values = line["loss"]
    assert min(range(11), key=values.__getitem__) == 5
    for i in range(5):
        assert values[i] == pytest.approx(values[10 - i], rel=1e-5)
        assert values[i] > values[i + 1]
    expected = [0.5 * x * x * float(d1 @ a @ d1) for x in line["x"]]
    assert values == pytest.approx(expected, rel=1e-4, abs=1e-6)


def test_interpolation_barrier_zero_for_convex_quadratic():
    model = Quadratic(spd_matrix())
    state_a = {"w": torch.tensor([1.0, -1.0, 0.5, 2.0])}
    state_b = {"w": torch.tensor([-2.0, 1.0, 1.5, -1.0])}
    data = ls.interpolate(None, model, quad_loss, QUAD_LOADER, DEVICE, state_a, state_b)
    assert data["barrier"] == pytest.approx(0.0, abs=1e-5)
    assert data["x"][0] == pytest.approx(-0.25) and data["x"][-1] == pytest.approx(1.25)
    assert 0.0 in data["x"] and 1.0 in data["x"]


def test_interpolation_barrier_positive_for_double_well():
    class DoubleWell(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self):
            return ((self.w**2).sum() - 1.0) ** 2

    model = DoubleWell()
    states = [{"w": torch.tensor([-1.0])}, {"w": torch.tensor([1.0])}]
    data = ls.interpolate(
        None, model, quad_loss, QUAD_LOADER, DEVICE, *states, labels=("left", "right")
    )
    assert data["barrier"] > 0.5
    assert [m["label"] for m in data["markers"]] == ["left", "right"]
    assert data["loss"][data["x"].index(0.0)] == pytest.approx(0.0, abs=1e-6)


def test_interpolation_handles_batchnorm_buffers():
    torch.manual_seed(0)
    model = make_mlp(True)
    for batch in LOADER:
        model(batch[0])
    state_a = {k: v.clone() for k, v in model.state_dict().items()}
    other = make_mlp(True)
    torch.manual_seed(4)
    for batch in LOADER:
        other(batch[0] * 2)
        other(batch[0])
    state_b = {k: v.clone() for k, v in other.state_dict().items()}
    assert int(state_b["1.num_batches_tracked"]) != int(state_a["1.num_batches_tracked"])
    before = snapshot(model)
    seen = []

    def loss_fn(m, batch):
        seen.append(int(m[1].num_batches_tracked))
        return mse(m, batch)

    ls.interpolate(None, model, loss_fn, LOADER, DEVICE, state_a, state_b, points=5, max_batches=1)
    assert set(seen) == {int(state_a["1.num_batches_tracked"])}
    assert_unchanged(model, before)
    assert model[1].num_batches_tracked.dtype == torch.long


@pytest.mark.parametrize("live", ["state_a", "state_b"])
def test_interpolation_from_the_model_s_own_state_dict(live):
    # `model.state_dict()` hands out the tensors each point is written into: they must be
    # read as they were, not as the points before left them.
    model = make_mlp(False)
    other = mlp_trajectory(model, 2)[0][1]
    copied = {key: value.clone() for key, value in model.state_dict().items()}
    states = (copied, other) if live == "state_a" else (other, copied)
    expected = ls.interpolate(None, model, mse, LOADER, DEVICE, *states, points=5, extend=0.0)
    states = (model.state_dict(), other) if live == "state_a" else (other, model.state_dict())
    before = snapshot(model)
    data = ls.interpolate(None, model, mse, LOADER, DEVICE, *states, points=5, extend=0.0)
    assert data["loss"] == expected["loss"]
    assert_unchanged(model, before)


# --- state preservation ------


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("with_grads", [False, True])
@pytest.mark.parametrize("name", list(RUNNERS))
def test_model_unchanged_after_analysis(tmp_path, name, training, with_grads):
    model = make_mlp(training)
    if with_grads:
        mse(model, LOADER[0]).backward()
    before = snapshot(model)
    RUNNERS[name](model, plain_sink(tmp_path), mse)
    assert_unchanged(model, before)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("name", list(RUNNERS))
def test_model_unchanged_when_loss_fn_raises(tmp_path, name, training):
    model = make_mlp(training)
    mse(model, LOADER[0]).backward()
    before = snapshot(model)
    with pytest.raises(Boom):
        RUNNERS[name](model, plain_sink(tmp_path), failing(after=2))
    assert_unchanged(model, before)
    assert list_results(tmp_path / "run") == []


class Counted(torch.nn.Linear):
    """A layer with extra state: a dict, not a tensor, that each call changes in place."""

    def __init__(self) -> None:
        super().__init__(3, 1)
        self.seen = {"calls": 0}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen["calls"] += 1
        return super().forward(x)

    def get_extra_state(self) -> dict:
        return self.seen

    def set_extra_state(self, state: dict) -> None:
        self.seen = state


# The analyses that write other weights into the model and then put its own back.
@pytest.mark.parametrize("name", [name for name in RUNNERS if name != "sharpness"])
def test_a_module_s_extra_state_is_kept_and_put_back(tmp_path, name):
    model = torch.nn.Sequential(Counted())
    before = snapshot(model)
    RUNNERS[name](model, plain_sink(tmp_path), mse)
    assert_unchanged(model, before)
    assert model[0].seen == {"calls": 0}


def test_extra_state_loaded_from_the_states_given_is_a_copy():
    model = torch.nn.Sequential(Counted())
    trajectory = mlp_trajectory(model)
    first, last = trajectory[0][1], trajectory[-1][1]
    ls.interpolate(None, model, mse, LOADER, DEVICE, first, last, points=3, max_batches=1)
    ls.trajectory_pca(None, model, mse, LOADER, DEVICE, trajectory, points=3, max_batches=1)
    assert [state["0._extra_state"] for _, state in trajectory] == [{"calls": 0}] * 4
    assert model[0].seen == {"calls": 0}


class TensorCounted(torch.nn.Linear):
    """A layer whose extra state is a tensor that `forward` reads and updates in place."""

    def __init__(self, kind: str) -> None:
        super().__init__(3, 1)
        self.kind = kind
        self.state = self._encode(1.0, 0)
        self.loads = 0
        self.scales_seen: list[float] = []
        self.register_buffer("visits", torch.zeros(()))

    def _encode(self, scale: float, calls: int) -> torch.Tensor:
        if self.kind == "bytes":
            return torch.tensor(list(f"{scale}".encode("ascii")) + [calls], dtype=torch.uint8)
        return torch.tensor([scale, float(calls)])

    @property
    def scale(self) -> float:
        if self.kind == "bytes":
            return float(bytes(self.state[:-1].tolist()).decode("ascii"))
        return float(self.state[0])

    @property
    def calls(self) -> int:
        if self.kind == "bytes":
            return int(self.state[-1])
        return int(self.state[1])

    def set_scale(self, scale: float) -> None:
        encoded = self._encode(scale, self.calls)
        if self.kind == "live":
            self.state.copy_(encoded)
        else:
            self.state = encoded

    def get_extra_state(self) -> torch.Tensor:
        return self.state if self.kind == "live" else self.state.clone()

    def set_extra_state(self, state: torch.Tensor) -> None:
        self.loads += 1
        if self.kind == "live":
            self.state.copy_(state)
        else:
            self.state = state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.scale
        self.scales_seen.append(scale)
        if self.kind == "bytes":
            self.state[-1].add_(1)
        else:
            self.state[1].add_(1)
        self.visits.add_(1)
        return scale * super().forward(x)


@pytest.mark.parametrize("kind", ["fresh", "live", "bytes"])
@pytest.mark.parametrize("chunk", [1, 3])
@pytest.mark.parametrize("analysis", ["line_1d", "interpolate", "trajectory_pca"])
@pytest.mark.parametrize("fail_on", [None, 1, 2], ids=["success", "raises-first", "raises-later"])
def test_tensor_extra_state_is_loaded_and_restored(
    tmp_path, monkeypatch, kind, chunk, analysis, fail_on
):
    model = torch.nn.Sequential(TensorCounted(kind), torch.nn.Identity())
    model[1].eval()
    model[0].bias.requires_grad_(False)
    before = snapshot(model)
    before_tensor = model[0].state
    source = copy.deepcopy(model)
    trajectory = []
    for index, scale in enumerate([20.0, 30.0, 300.0]):
        source[0].set_scale(scale)
        with torch.no_grad():
            source[0].weight.fill_(index + 1)
        trajectory.append((index, copy.deepcopy(source.state_dict())))
    saved = copy.deepcopy(trajectory)
    first, last = trajectory[0][1], trajectory[-1][1]
    # PyTorch accepts the checkpoint even when the byte representation changes length.
    source.load_state_dict(first)
    assert source[0].scale == 20.0
    if kind == "bytes":
        assert first["0._extra_state"].numel() != before["state"]["0._extra_state"].numel()

    expected_scale = {"line_1d": 1.0, "interpolate": 20.0, "trajectory_pca": 300.0}[analysis]
    expected_loads = 1 if analysis == "line_1d" else 2
    points = 3 if analysis == "trajectory_pca" else 5

    real_stacked = ls._stacked_losses
    stacked_calls: list[int] = []

    def track_stacked(m, fn, loader, device, stacked, count, max_batches):
        stacked_calls.append(count)
        return real_stacked(m, fn, loader, device, stacked, count, max_batches)

    monkeypatch.setattr(ls, "_stacked_losses", track_stacked)

    loss_calls = 0

    def loss_fn(m, batch):
        nonlocal loss_calls
        loss_calls += 1
        loss = mse(m, batch)
        if fail_on is not None and loss_calls >= fail_on:
            raise Boom("loss_fn failed")
        return loss

    sink = plain_sink(tmp_path)

    def run(evaluation_chunk=chunk):
        options = dict(points=points, max_batches=1, chunk=evaluation_chunk)
        if analysis == "interpolate":
            return ls.interpolate(sink, model, loss_fn, LOADER, DEVICE, first, last, **options)
        if analysis == "trajectory_pca":
            return ls.trajectory_pca(sink, model, loss_fn, LOADER, DEVICE, trajectory, **options)
        return ls.line_1d(sink, model, loss_fn, LOADER, DEVICE, **options)

    if fail_on is not None:
        with pytest.raises(Boom, match="loss_fn failed"):
            run()
        assert model[0].loads == expected_loads
        if chunk > 1 and fail_on == 2:
            # The first chunk succeeded, so the error came from the chunked path without fallback.
            assert stacked_calls == [3, 3 if analysis == "trajectory_pca" else 2]
            assert loss_calls == 2
    else:
        data = run()
        result = load_result(tmp_path / "run", list_results(tmp_path / "run")[0]["name"])
        assert result["params"]["chunk"] == chunk
        assert model[0].loads == expected_loads
        if chunk > 1:
            expected = run(1)
            torch.testing.assert_close(torch.tensor(data["loss"]), torch.tensor(expected["loss"]))
    assert set(model[0].scales_seen) == {expected_scale}
    assert_unchanged(model, before)
    assert model[0].scale == 1.0 and model[0].calls == 0
    assert (model[0].state is before_tensor) == (kind == "live")
    for (_, state), (_, original) in zip(trajectory, saved, strict=True):
        for key, value in state.items():
            assert torch.equal(value, original[key]), key


class DerivedExtraState(torch.nn.Linear):
    """A layer whose extra state is a non-leaf tensor computed from a parameter."""

    def __init__(self) -> None:
        super().__init__(3, 1)
        self.loaded: list[torch.Tensor] = []

    def get_extra_state(self) -> torch.Tensor:
        return self.weight.norm()

    def set_extra_state(self, state: torch.Tensor) -> None:
        self.loaded.append(state)


def test_non_leaf_tensor_extra_state_is_copied_without_deepcopy():
    model = torch.nn.Sequential(DerivedExtraState())
    other = copy.deepcopy(model)
    with torch.no_grad():
        other[0].weight.fill_(2.0)
    # Taken with grad enabled, the derived extra state is not a graph leaf and refuses deepcopy.
    state_a = other.state_dict()
    state_b = model.state_dict()
    assert state_a["0._extra_state"].requires_grad and not state_a["0._extra_state"].is_leaf
    before = snapshot(model)

    ls.interpolate(None, model, mse, LOADER, DEVICE, state_a, state_b, points=3, max_batches=1)
    assert_unchanged(model, before)
    assert len(model[0].loaded) == 2
    assert torch.equal(model[0].loaded[0], state_a["0._extra_state"])
    assert torch.equal(model[0].loaded[1], before["state"]["0._extra_state"])
    assert all(not t.requires_grad for t in model[0].loaded)

    model[0].loaded.clear()
    ls.line_1d(None, model, mse, LOADER, DEVICE, points=3, max_batches=1)
    assert_unchanged(model, before)
    assert len(model[0].loaded) == 1
    assert torch.equal(model[0].loaded[0], before["state"]["0._extra_state"])
    assert not model[0].loaded[0].requires_grad


@pytest.mark.parametrize(
    "measure",
    [
        lambda m, f: sh.top_eigenvalue(m, f, LOADER, DEVICE, iterations=2, max_batches=1),
        lambda m, f: sh.hessian_trace(m, f, LOADER, DEVICE, samples=2, max_batches=1),
        lambda m, f: sh.sam_sharpness(m, f, LOADER, DEVICE, max_batches=1),
    ],
    ids=["top_eigenvalue", "hessian_trace", "sam_sharpness"],
)
def test_sharpness_clears_gradients_a_loss_fn_leaves(measure):
    def loss_fn(model, batch):
        loss = mse(model, batch)
        if torch.is_grad_enabled():
            loss.backward(retain_graph=True)  # as a training step's loss function might
        return loss

    model = make_mlp(True)
    before = snapshot(model)
    measure(model, loss_fn)
    assert_unchanged(model, before)


# --- random_direction ------


def make_conv_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3),
        torch.nn.BatchNorm2d(4),
        torch.nn.Flatten(),
        torch.nn.Linear(4 * 2 * 2, 3),
    )


def test_random_direction_filter_norms_and_biases():
    model = make_conv_model()
    direction = ls.random_direction(model, torch.Generator().manual_seed(0))
    params = list(model.parameters())
    assert len(direction) == len(params)
    for param, d in zip(params, direction, strict=True):
        assert d.shape == param.shape
        if param.dim() > 1:
            assert torch.allclose(d.flatten(1).norm(dim=1), param.flatten(1).norm(dim=1), rtol=1e-4)
        else:
            assert torch.count_nonzero(d) == 0


def test_random_direction_layer_none_and_bias_options():
    model = make_conv_model()
    layer = ls.random_direction(model, torch.Generator().manual_seed(0), "layer")
    for param, d in zip(model.parameters(), layer, strict=True):
        if param.dim() > 1:
            assert d.norm() == pytest.approx(float(param.norm()), rel=1e-4)
    raw = ls.random_direction(model, torch.Generator().manual_seed(0), "none", ignore_bias_bn=False)
    assert all(torch.count_nonzero(d) > 0 for d in raw)
    kept = ls.random_direction(model, torch.Generator().manual_seed(0), ignore_bias_bn=False)
    for param, d in zip(model.parameters(), kept, strict=True):
        if param.dim() == 1:
            assert d.norm() == pytest.approx(float(param.norm()), rel=1e-4)
    with pytest.raises(ValueError):
        ls.random_direction(model, torch.Generator().manual_seed(0), "bogus")


def test_random_direction_seeding():
    model = make_conv_model()
    one = ls.random_direction(model, torch.Generator().manual_seed(0))
    same = ls.random_direction(model, torch.Generator().manual_seed(0))
    other = ls.random_direction(model, torch.Generator().manual_seed(1))
    assert all(torch.equal(a, b) for a, b in zip(one, same, strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(one, other, strict=True))


def test_weight_helpers_round_trip_and_state_direction():
    model = make_mlp(False)
    weights = ls.get_weights(model)
    assert all(w.requires_grad is False for w in weights)
    other = make_mlp(False)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(1.0)
    ls.set_weights(model, ls.get_weights(other))
    assert all(
        torch.equal(a, b) for a, b in zip(ls.get_weights(model), ls.get_weights(other), strict=True)
    )
    direction = ls.state_direction(model, make_mlp(False).state_dict(), other.state_dict())
    assert len(direction) == len(list(model.parameters()))
    assert all(torch.allclose(d, torch.ones_like(d)) for d in direction)
    with pytest.raises(ValueError):
        ls.set_weights(model, weights[:-1])


# --- trajectory PCA ------


def line_trajectory(model: torch.nn.Module) -> list:
    direction = {
        k: torch.randn(v.shape, generator=torch.Generator().manual_seed(9))
        for k, v in model.named_parameters()
    }
    final = {k: v.detach().clone() for k, v in model.state_dict().items()}
    states = []
    for step, t in enumerate([4.0, 3.0, 1.0, 0.0]):
        state = {k: v.clone() for k, v in final.items()}
        for k, d in direction.items():
            state[k] = state[k] + t * d
        states.append((step * 100, state))
    return states


def test_trajectory_pca_random_walk():
    model = make_mlp(False)
    trajectory = mlp_trajectory(model, 5)
    data = ls.trajectory_pca(None, model, mse, LOADER, DEVICE, trajectory, points=5, max_batches=1)
    last = data["trajectory"][-1]
    assert last["x"] == pytest.approx(0.0, abs=1e-5) and last["y"] == pytest.approx(0.0, abs=1e-5)
    assert [t["step"] for t in data["trajectory"]] == [0, 10, 20, 30, 40]
    assert all(0.0 <= r <= 1.0 for r in data["explained"])
    assert sum(data["explained"]) <= 1.0 + 1e-6
    assert data["explained"][0] >= data["explained"][1]
    assert min(data["x"]) < min(t["x"] for t in data["trajectory"])
    assert max(data["x"]) > max(t["x"] for t in data["trajectory"])


def test_trajectory_pca_single_line_and_degenerate_grid():
    model = make_mlp(False)
    data = ls.trajectory_pca(
        None, model, mse, LOADER, DEVICE, line_trajectory(model), points=5, max_batches=1
    )
    assert data["explained"][0] == pytest.approx(1.0, abs=1e-5)
    assert data["explained"][1] == pytest.approx(0.0, abs=1e-5)
    assert all(t["y"] == 0.0 for t in data["trajectory"])
    assert len(data["y"]) == 5 and data["y"][0] < data["y"][-1]
    xs = [t["x"] for t in data["trajectory"]]
    assert xs[0] == pytest.approx(4 * (xs[0] / 4))  # oldest checkpoint is farthest along the line
    assert abs(xs[0]) > abs(xs[1]) > abs(xs[2]) > abs(xs[3]) == pytest.approx(0.0, abs=1e-5)


def test_trajectory_pca_identical_checkpoints_still_gives_a_grid():
    model = make_mlp(False)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    data = ls.trajectory_pca(
        None, model, mse, LOADER, DEVICE, [(0, state), (1, state), (2, state)], points=3
    )
    assert data["explained"] == [0.0, 0.0]
    assert data["x"][0] < data["x"][-1] and data["y"][0] < data["y"][-1]


def test_trajectory_pca_needs_three_checkpoints(tmp_path):
    model = make_mlp(False)
    sink = plain_sink(tmp_path)
    with pytest.raises(ValueError):
        ls.trajectory_pca(sink, model, mse, LOADER, DEVICE, mlp_trajectory(model, 2))
    assert list_results(tmp_path / "run") == []


# --- sharpness fallback ------


def test_sharpness_without_double_backward(monkeypatch):
    real_grad = torch.autograd.grad

    def fake_grad(*args, **kwargs):
        if kwargs.get("create_graph"):
            raise RuntimeError("double backward is not implemented\nsecond line of detail")
        return real_grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", fake_grad)
    model = make_mlp(False)
    data = sh.sharpness(None, model, mse, LOADER, DEVICE, max_batches=2)
    assert data["double_backward"] is False
    for key in (
        "top_eigenvalue",
        "top_eigenvalue_converged",
        "power_iterations",
        "trace",
        "trace_std",
    ):
        assert data[key] is None
    assert data["notes"] and "double backward is not implemented" in data["notes"][0]
    assert all("second line" not in note for note in data["notes"])
    assert isinstance(data["sam_sharpness"], float)


def test_sharpness_full_result():
    a = spd_matrix()
    model = Quadratic(a, torch.ones(4))
    data = sh.sharpness(
        None, model, quad_loss, QUAD_LOADER, DEVICE, power_iterations=100, trace_samples=50
    )
    assert data["double_backward"] is True and data["notes"] == []
    assert data["parameters"] == 4
    assert data["top_eigenvalue"] == pytest.approx(
        float(torch.linalg.eigvalsh(a.double()).max()), rel=1e-2
    )
    assert data["sam_sharpness"] > 0


# --- records ------


LINE_KEYS = {"x", "loss", "x_label", "direction", "markers"}
PLANE_KEYS = {"x", "y", "loss", "center", "directions", "trajectory"}
SHARP_KEYS = {
    "loss", "top_eigenvalue", "top_eigenvalue_converged", "power_iterations", "trace",
    "trace_std", "sam_sharpness", "rho", "parameters", "double_backward", "notes",
}  # fmt: skip


def test_records(tmp_path):
    model = make_mlp(False)
    run = tmp_path / "run"
    sink = Sink(run, step=5)
    trajectory = mlp_trajectory(model)
    ls.line_1d(sink, model, mse, LOADER, DEVICE, points=5, max_batches=1)
    ls.interpolate(
        sink,
        model,
        mse,
        LOADER,
        DEVICE,
        trajectory[0][1],
        trajectory[-1][1],
        points=5,
        max_batches=1,
    )
    ls.plane_2d(sink, model, mse, LOADER, DEVICE, points=3, max_batches=1)
    ls.trajectory_pca(sink, model, mse, LOADER, DEVICE, trajectory, points=3, max_batches=1)
    sh.sharpness(
        sink, model, mse, LOADER, DEVICE, power_iterations=2, trace_samples=2, max_batches=1
    )
    expected = {
        "landscape-1d-step5": ("landscape_1d", LINE_KEYS),
        "interpolation-step5": ("landscape_1d", LINE_KEYS | {"barrier"}),
        "landscape-2d-step5": ("landscape_2d", PLANE_KEYS),
        "trajectory-step5": ("landscape_2d", PLANE_KEYS | {"explained"}),
        "sharpness-step5": ("sharpness", SHARP_KEYS),
    }
    assert {r["name"] for r in list_results(run)} == set(expected)
    for name, (kind, keys) in expected.items():
        record = load_result(run, name)
        assert record["kind"] == kind and record["step"] == 5
        assert set(record["data"]) == keys, name
        assert record["params"], name
        assert record["seconds"] is not None and record["seconds"] >= 0
    line = load_result(run, "landscape-1d-step5")["data"]
    assert line["x_label"] == "offset along direction"
    assert line["direction"] == "random, filter-normalized"
    assert line["markers"] == [{"x": 0.0, "label": "current weights"}]
    assert len(line["x"]) == len(line["loss"]) == 5
    inter = load_result(run, "interpolation-step5")["data"]
    assert inter["x_label"] == "interpolation coefficient"
    assert inter["direction"] == "linear interpolation"
    assert [m["x"] for m in inter["markers"]] == [0.0, 1.0]
    for name, directions in (("landscape-2d-step5", "random, filter-normalized"),
                             ("trajectory-step5", "pca of training trajectory")):  # fmt: skip
        data = load_result(run, name)["data"]
        assert data["directions"] == directions
        assert len(data["loss"]) == len(data["y"]) == 3
        assert all(len(row) == len(data["x"]) == 3 for row in data["loss"])
        assert data["center"] == [0.0, 0.0]
    assert load_result(run, "landscape-2d-step5")["data"]["trajectory"] == []
    traj = load_result(run, "trajectory-step5")["data"]
    assert len(traj["trajectory"]) == 4 and len(traj["explained"]) == 2
    assert set(traj["trajectory"][0]) == {"x", "y", "step"}


def test_sink_none_returns_data_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = make_mlp(False)
    line = ls.line_1d(None, model, mse, LOADER, DEVICE, points=3, max_batches=1)
    assert set(line) == LINE_KEYS
    plane = ls.plane_2d(None, model, mse, LOADER, DEVICE, points=3, max_batches=1)
    assert set(plane) == PLANE_KEYS
    assert (
        set(sh.sharpness(None, model, mse, LOADER, DEVICE, power_iterations=2, trace_samples=2))
        == SHARP_KEYS
    )
    assert list(tmp_path.iterdir()) == []


def test_evaluation_counts(tmp_path):
    model = make_mlp(False)
    loss_fn, calls = counting(mse)
    ls.line_1d(None, model, loss_fn, LOADER, DEVICE, points=5, max_batches=2)
    assert calls["n"] == 5 * 2
    calls["n"] = 0
    ls.plane_2d(None, model, loss_fn, LOADER, DEVICE, points=3, max_batches=2)
    assert calls["n"] == 9 * 2
    calls["n"] = 0
    states = [t[1] for t in mlp_trajectory(model, 2)]
    ls.interpolate(None, model, loss_fn, LOADER, DEVICE, *states, points=7, max_batches=1)
    assert calls["n"] == 7
    calls["n"] = 0
    ls.trajectory_pca(
        None, model, loss_fn, LOADER, DEVICE, mlp_trajectory(model), points=3, max_batches=1
    )
    assert calls["n"] == 9


# --- several points in one call of the model ------


def conv_loader() -> list:
    g = torch.Generator().manual_seed(2)
    return [
        (torch.randn(4, 1, 4, 4, generator=g), torch.randn(4, 3, generator=g)) for _ in range(2)
    ]


def settled_conv_model() -> torch.nn.Module:
    """The conv model after a few training batches, so its running statistics are not the
    initial zeros and ones."""
    model = make_conv_model()
    model.train()
    for x, _ in conv_loader():
        model(x)
    return model.eval()


@pytest.mark.parametrize("chunk", [2, 4, 32])
def test_stacked_points_give_the_losses_of_one_at_a_time(chunk):
    model, loader = settled_conv_model(), conv_loader()
    serial = ls.plane_2d(None, model, mse, loader, DEVICE, points=4)
    before = snapshot(model)
    loss_fn, calls = counting(mse)
    stacked = ls.plane_2d(None, model, loss_fn, loader, DEVICE, points=4, chunk=chunk)
    assert torch.allclose(torch.tensor(stacked["loss"]), torch.tensor(serial["loss"]), atol=1e-5)
    # One call for each batch and group of points, not one for each point.
    assert calls["n"] == 2 * -(-16 // chunk)
    assert_unchanged(model, before)


def test_stacked_line_and_trajectory_agree_with_one_at_a_time():
    model = make_mlp(False)
    line = [ls.line_1d(None, model, mse, LOADER, DEVICE, points=7, chunk=c) for c in (1, 3)]
    assert line[1]["loss"] == pytest.approx(line[0]["loss"], abs=1e-5)
    path = [
        ls.trajectory_pca(None, model, mse, LOADER, DEVICE, mlp_trajectory(model), 3, chunk=c)
        for c in (1, 4)
    ]
    assert torch.allclose(torch.tensor(path[1]["loss"]), torch.tensor(path[0]["loss"]), atol=1e-5)


def test_stacked_interpolation_moves_the_batchnorm_statistics_too():
    model, loader = settled_conv_model(), conv_loader()
    state_a = {k: v.clone() for k, v in model.state_dict().items()}
    other = make_conv_model()
    other.train()
    for x, _ in loader:
        other(x * 3 + 1)
    state_b = {k: v.clone() for k, v in other.state_dict().items()}
    assert not torch.equal(state_a["1.running_mean"], state_b["1.running_mean"])
    runs = [
        ls.interpolate(None, model, mse, loader, DEVICE, state_a, state_b, points=6, chunk=c)
        for c in (1, 3)
    ]
    assert runs[1]["loss"] == pytest.approx(runs[0]["loss"], abs=1e-5)
    assert runs[1]["barrier"] == pytest.approx(runs[0]["barrier"], abs=1e-5)


def test_a_loss_that_cannot_be_stacked_is_evaluated_one_at_a_time(tmp_path):
    model = make_mlp(False)

    def branching(model, batch):
        loss = mse(model, batch)
        return loss if float(loss) >= 0 else -loss  # reads a value, which stacking cannot

    sink = plain_sink(tmp_path)
    stacked = ls.line_1d(sink, model, branching, LOADER, DEVICE, points=5, chunk=4)
    assert stacked["loss"] == ls.line_1d(None, model, mse, LOADER, DEVICE, points=5)["loss"]
    params = load_result(tmp_path / "run", "landscape-1d-step5")["params"]
    assert params["chunk"] == 1
    assert "one at a time" in params["note"]


def test_stacking_halves_the_group_when_memory_runs_out(monkeypatch):
    model = make_mlp(False)
    real = ls._stacked_losses
    sizes = []

    def short_of_memory(model, loss_fn, loader, device, stacked, count, max_batches):
        sizes.append(count)
        if count > 3:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real(model, loss_fn, loader, device, stacked, count, max_batches)

    monkeypatch.setattr(ls, "_stacked_losses", short_of_memory)
    halved = ls.line_1d(None, model, mse, LOADER, DEVICE, points=6, chunk=8)
    monkeypatch.setattr(ls, "_stacked_losses", real)
    assert halved["loss"] == pytest.approx(
        ls.line_1d(None, model, mse, LOADER, DEVICE, points=6)["loss"], abs=1e-5
    )
    assert sizes == [6, 3, 3]


def test_the_automatic_choice_stacks_only_where_it_was_measured_to_pay(monkeypatch):
    dense = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))
    assert not ls._stacking_pays(dense, "cpu")
    assert ls._stacking_pays(dense, "cuda:0")
    assert not ls._stacking_pays(make_conv_model(), "cuda:0")
    # On the CPU the automatic choice is one point at a time: one call for each point and batch.
    loss_fn, calls = counting(mse)
    assert ls.line_1d(None, dense, loss_fn, LOADER, DEVICE, points=5, chunk=0)
    assert calls["n"] == 5 * len(LOADER)
    # On a GPU it is what fits in a share of the free memory, within a ceiling.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1000, 8000))
    assert ls._auto_chunk("cuda:0", 100) == 4
    assert ls._auto_chunk("cuda:0", 1) == ls._MAX_CHUNK
    assert ls._auto_chunk("cuda:0", 5000) == 1
    assert ls._auto_chunk("mps", 100) == ls._CHUNK_ELSEWHERE


def test_chunk_must_not_be_negative():
    with pytest.raises(ValueError, match="chunk"):
        ls.line_1d(None, make_mlp(False), mse, LOADER, DEVICE, points=3, chunk=-1)


# --- ANALYSES entry points ------


def test_analyses_registry_names():
    assert set(ls.ANALYSES) == {"landscape_1d", "landscape_2d", "trajectory", "interpolation"}
    assert set(sh.ANALYSES) == {"sharpness"}


@pytest.mark.parametrize("registry", [ls.ANALYSES, sh.ANALYSES])
def test_analyses_skip_without_loss_fn_or_loader(tmp_path, registry):
    model = make_mlp(False)
    trajectory = mlp_trajectory(model)
    sink = plain_sink(tmp_path)
    for ctx in (
        Context(model=model, device=DEVICE, loader=LOADER, trajectory=trajectory),
        Context(model=model, device=DEVICE, loss_fn=mse, trajectory=trajectory),
    ):
        for run in registry.values():
            with pytest.raises(Skip):
                run(ctx, sink, {})
    assert list_results(tmp_path / "run") == []


def test_trajectory_analyses_skip_on_short_trajectory(tmp_path):
    model = make_mlp(False)
    sink = plain_sink(tmp_path)
    trajectory = mlp_trajectory(model)
    empty = Context(model=model, device=DEVICE, loss_fn=mse, loader=LOADER)
    for name in ("trajectory", "interpolation"):
        with pytest.raises(Skip):
            ls.ANALYSES[name](empty, sink, {})
    one = Context(model=model, device=DEVICE, loss_fn=mse, loader=LOADER, trajectory=trajectory[:1])
    with pytest.raises(Skip):
        ls.ANALYSES["interpolation"](one, sink, {})
    two = Context(model=model, device=DEVICE, loss_fn=mse, loader=LOADER, trajectory=trajectory[:2])
    with pytest.raises(Skip):
        ls.ANALYSES["trajectory"](two, sink, {})
    ls.ANALYSES["interpolation"](two, sink, {"points": 3, "max_batches": 1})
    assert (
        load_result(tmp_path / "run", "interpolation-step5")["data"]["markers"][1]["label"]
        == "step 10"
    )


def test_analyses_run_with_full_context(tmp_path):
    model = make_mlp(True)
    before = snapshot(model)
    ctx = Context(
        model=model, device=DEVICE, loss_fn=mse, loader=LOADER, trajectory=mlp_trajectory(model)
    )
    run = tmp_path / "run"
    sink = Sink(run, step=5)
    options = {
        "span": 0.5,
        "points": 3,
        "max_batches": 1,
        "seed": 2,
        "power_iterations": 2,
        "trace_samples": 2,
        "rho": 0.01,
    }
    for registry in (ls.ANALYSES, sh.ANALYSES):
        for runner in registry.values():
            runner(ctx, sink, dict(options))
    assert sorted(sink.recorded) == sorted(
        [
            "landscape-1d-step5",
            "landscape-2d-step5",
            "trajectory-step5",
            "interpolation-step5",
            "sharpness-step5",
        ]
    )
    assert load_result(run, "landscape-1d-step5")["data"]["x"] == [-0.5, 0.0, 0.5]
    assert load_result(run, "sharpness-step5")["data"]["rho"] == 0.01
    assert load_result(run, "interpolation-step5")["data"]["markers"][0]["label"] == "step 0"
    assert_unchanged(model, before)


def test_default_max_batches_is_four(tmp_path):
    loader = [LOADER[0]] * 6
    model = make_mlp(False)
    loss_fn, calls = counting(mse)
    ctx = Context(model=model, device=DEVICE, loss_fn=loss_fn, loader=loader)
    ls.ANALYSES["landscape_1d"](ctx, plain_sink(tmp_path), {"points": 3})
    assert calls["n"] == 3 * 4
    assert copy.copy(calls)["n"] == 12
