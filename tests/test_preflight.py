"""CPU-only pre-flight accounts with supplied capacities."""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from training_tracker.torch import preflight as pf  # noqa: E402


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_HOME", str(tmp_path / "store"))
    monkeypatch.delenv("TT_PREFLIGHT", raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("GPU device call")

    for name in ("init", "is_available", "get_device_properties", "current_device"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    monkeypatch.setattr("training_tracker.torch.select_device", forbidden)


@pytest.fixture
def hardware():
    return {
        "gpu_total_bytes": 8 * 1024**3,
        "gpu_used_bytes": 1024**3,
        "system_available_bytes": 16 * 1024**3,
        "disk_free_bytes": 20 * 1024**3,
        "amp_supported": True,
        "source": "supplied fixture",
    }


def linear():
    return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))


@pytest.mark.parametrize(
    "optimizer,copies", [("sgd", 0), ("sgd_momentum", 1), ("adam", 2), ("adamw", 2), ("rmsprop", 2)]
)
def test_exact_account_and_line(hardware, optimizer, copies):
    model = linear()
    model.register_buffer("counter", torch.zeros(3, dtype=torch.int64))
    model[0].bias.requires_grad_(False)
    report = pf.estimate(
        model, torch.ones(4, 3), batch_size=10, optimizer=optimizer, hardware=hardware
    )
    assert report["parts"]["weights"] == (3 * 4 + 4 + 4 * 2 + 2) * 4 + 3 * 8
    assert report["parts"]["gradients"] == (3 * 4 + 4 * 2 + 2) * 4
    assert report["parts"]["optimizer"] == report["parts"]["gradients"] * copies
    assert report["activations"]["measured_bytes"] == [16, 32]
    assert report["activations"]["fixed_bytes"] == 0
    assert report["activations"]["bytes"] == 160
    # ReLU keeps 4 floats/example; both linear layers use that same storage.
    # The batch is 3 floats/example; the largest forward storage is 4 floats/example.
    assert report["parts"]["batch"] == 10 * 3 * 4
    assert report["parts"]["backward_working"] == 2 * 10 * 4 * 4
    assert report["parts"]["gpu_context"] == 512 * pf.MB
    assert report["low_bytes"] == sum(report["parts"].values())
    assert report["high_bytes"] == math.ceil(report["allocator_bytes"] * 1.3) + 512 * pf.MB


def test_real_optimizer_layout_and_lazy_momentum(hardware):
    model = linear()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    batch = torch.ones(4, 3)
    report = pf.estimate(model, batch, batch_size=4, optimizer=optimizer, hardware=hardware)
    assert report["parts"]["optimizer"] == report["parts"]["gradients"]
    model(batch).sum().backward()
    optimizer.step()
    optimizer.state[next(model.parameters())]["extra"] = torch.ones(7, dtype=torch.float64)
    report = pf.estimate(model, batch, batch_size=4, optimizer=optimizer, hardware=hardware)
    assert report["parts"]["optimizer"] == report["parts"]["gradients"] + 56


def test_amp_convolution_and_single_example(hardware):
    model = torch.nn.Conv2d(1, 2, 3)
    batch = torch.ones(4, 1, 5, 5)
    plain = pf.estimate(model, batch, batch_size=8, hardware=hardware)
    amp = pf.estimate(model, batch, batch_size=8, precision="amp", hardware=hardware)
    assert plain["activations"]["bytes"] == 0
    assert amp["activations"]["bytes"] == plain["activations"]["bytes"] / 2
    assert plain["parts"]["weights"] == amp["parts"]["weights"]
    single = pf.estimate(model, batch[:1], batch_size=8, hardware=hardware)
    assert "could not be separated" in pf.format_report(single)


def test_mapping_embedding_and_custom_loss(hardware):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(10, 3)

        def forward(self, input_ids, labels=None):
            return {"logits": self.embed(input_ids)}

    model = Model()
    batch = {"input_ids": torch.ones(4, 2, dtype=torch.int64)}
    report = pf.estimate(model, batch, batch_size=3, hardware=hardware)
    assert report["activations"]["bytes"] == 0
    loss_report = pf.estimate(
        model,
        (batch["input_ids"], torch.zeros(4)),
        batch_size=3,
        loss_fn=lambda m, b: m(b[0])["logits"].sum(),
        hardware=hardware,
    )
    assert loss_report["activations"] == report["activations"]


def test_model_state_and_rng_restored_on_success_and_failure(hardware):
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(3), torch.nn.Dropout(), torch.nn.Linear(3, 1))
    batch = torch.ones(4, 3)
    model(batch).sum().backward()
    states = {k: v.clone() for k, v in model.state_dict().items()}
    grads = [p.grad for p in model.parameters()]
    rng = torch.get_rng_state().clone()
    report = pf.estimate(model, batch, batch_size=8, hardware=hardware)
    assert report["activations"]["sample_sizes"] == [2, 4]
    for key, value in model.state_dict().items():
        assert torch.equal(value, states[key])
    assert all(p.grad is g for p, g in zip(model.parameters(), grads, strict=True))
    assert torch.equal(rng, torch.get_rng_state())

    def broken(m, b):
        m(b)
        raise RuntimeError("failure")

    with pytest.raises(RuntimeError, match="failure"):
        pf.estimate(model, batch, batch_size=8, loss_fn=broken, hardware=hardware)
    assert not any(m._forward_hooks for m in model.modules())
    for key, value in model.state_dict().items():
        assert torch.equal(value, states[key])


@pytest.mark.parametrize(
    "resource,key",
    [("gpu", "gpu_total_bytes"), ("system", "system_available_bytes"), ("disk", "disk_free_bytes")],
)
def test_verdicts_and_largest_batch(hardware, resource, key):
    hardware["gpu_used_bytes"] = 0
    model, batch = linear(), torch.ones(4, 3)
    report = pf.estimate(model, batch, batch_size=100, hardware=hardware)
    needed = report["resources"][resource]["needed_low_bytes"]
    for free, status in [
        (needed - 1, "does not fit"),
        (needed, "tight"),
        (needed * 2, "fits"),
    ]:
        hardware[key] = free
        report = pf.estimate(model, batch, batch_size=100, hardware=hardware)
        assert report["resources"][resource]["status"] == status
    if resource == "gpu":
        size = report["largest_batch_size"]
        at = pf.estimate(model, batch, batch_size=size, hardware=hardware)
        above = pf.estimate(model, batch, batch_size=size + 1, hardware=hardware)
        assert at["resources"]["gpu"]["status"] == "fits"
        assert above["resources"]["gpu"]["status"] != "fits"
        hardware[key] = 1
        failed = pf.estimate(model, batch, batch_size=100, hardware=hardware)
        assert "No batch size fits" in pf.format_report(failed)
        assert "mixed precision alone" in pf.format_report(failed)


def test_unknown_and_invalid_inputs(hardware):
    model, batch = linear(), torch.ones(4, 3)
    unknown = pf.estimate(model, batch, batch_size=4, hardware={})
    assert all(r["status"] == "unknown" for r in unknown["resources"].values())
    for options in (
        {"batch_size": 0},
        {"batch_size": 1, "optimizer": "typo"},
        {"batch_size": 1, "precision": "fp64"},
        {"batch_size": 1, "hardware": {"disk_free_bytes": float("nan")}},
    ):
        with pytest.raises(ValueError):
            pf.estimate(model, batch, **options)


def test_data_scan():
    dataset = torch.utils.data.TensorDataset(torch.ones(5, 3), torch.ones(5, dtype=torch.int64))
    loader = torch.utils.data.DataLoader(dataset, batch_size=2)
    data = pf.scan_data(loader, next(iter(loader)))
    assert data["examples"] == 5 and data["batches"] == 3
    assert data["bytes_per_example"] == 20 and data["bytes_per_batch"] == 40
    assert data["resident_bytes"] == 100
    assert data["example"][0] == {"shape": [3], "dtype": "torch.float32"}


def test_hardware_scan_uses_probes_and_closes(monkeypatch, tmp_path):
    closed = []
    probe = SimpleNamespace(close=lambda: closed.append(True))
    monkeypatch.setattr("training_tracker.probes.default_probes", lambda: [probe])
    monkeypatch.setattr(
        "training_tracker.probes.sample_once",
        lambda p: {
            "gpu/vram_total_mb": 1000,
            "gpu/vram_used_mb": 400,
            "ram/total_mb": 2000,
            "ram/used_mb": 1000,
            "ram/limit_mb": 700,
            "ram/cgroup_used_mb": 200,
        },
    )
    monkeypatch.setattr(
        "training_tracker.probes.preflight.shutil.disk_usage", lambda p: SimpleNamespace(free=1234)
    )
    result = pf.scan_hardware()
    assert result["gpu_total_bytes"] - result["gpu_used_bytes"] == 600 * pf.MB
    assert result["system_available_bytes"] == 500 * pf.MB
    assert result["disk_free_bytes"] == 1234 and closed == [True]


def fake_run():
    events = []
    return SimpleNamespace(
        checkpoints=SimpleNamespace(
            keep_last=3, best_metric=None, keep_every=0, keep_improved=False
        ),
        event=lambda kind, **kw: events.append((kind, kw)),
        events=events,
    )


def test_check_raise_warn_off_and_retention(hardware, monkeypatch, capsys):
    run = fake_run()
    hardware["gpu_total_bytes"] = 1
    hardware["gpu_used_bytes"] = 0
    with pytest.raises(pf.PreflightError):
        pf.check(run, linear(), torch.ones(4, 3), batch_size=4, hardware=hardware)
    assert run.events[0][0] == "preflight"
    assert run.events[0][1]["report"]["checkpoint_retention"]["copies_including_temporary"] == 4
    assert "biggest part" in capsys.readouterr().out
    monkeypatch.setenv("TT_PREFLIGHT", "warn")
    with pytest.warns(
        RuntimeWarning,
        match=(
            r"does not fit;.*environment variable TT_PREFLIGHT is set to warn "
            r"\(unset, the check stops the run\)"
        ),
    ):
        pf.check(run, linear(), torch.ones(4, 3), batch_size=4, hardware=hardware)
    monkeypatch.setenv("TT_PREFLIGHT", "off")
    assert pf.check(run, None, None, batch_size=0) is None
    assert len(run.events) == 3
    assert run.events[1][0] == "preflight_refused"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_model_already_in_half_precision_is_not_measured_and_says_so(
    hardware, monkeypatch, capsys, dtype
):
    # The check runs the model on the CPU, where half precision has no fast path: on a large
    # model it never came back. It must answer at once, and never reach the measurement.
    monkeypatch.setattr(
        pf, "estimate", lambda *a, **k: pytest.fail("a half-precision model was measured")
    )
    run = fake_run()
    model = linear().to(dtype)
    assert pf.check(run, model, torch.ones(4, 3), batch_size=4, hardware=hardware) is None
    name = str(dtype).removeprefix("torch.")
    assert run.events == [
        ("preflight_skipped", {"reason": run.events[0][1]["reason"], "dtype": name})
    ]
    out = capsys.readouterr().out
    assert f"The model's weights are {name}" in out and "not checked" in out


def test_compare_records_measured_ratio(monkeypatch, tmp_path):
    run = fake_run()
    run.dir = tmp_path
    run.flush = lambda: None
    reader = SimpleNamespace(system=lambda: [{"m": {"gpu/torch_peak_mb": 2}}], scalars=lambda: [])
    monkeypatch.setattr("training_tracker.store.reader.RunReader", lambda p: reader)
    result = pf.compare(
        run,
        {
            "allocator_bytes": pf.MB,
            "low_bytes": pf.MB + pf.CONTEXT_BYTES,
            "high_bytes": 2 * pf.MB + pf.CONTEXT_BYTES,
        },
    )
    assert result["allocator_measured_to_estimated_ratio"] == 2
    assert run.events[0][0] == "preflight_comparison"


@pytest.mark.parametrize(("peak_mb", "said"), [(4, True), (1.2, False)])
def test_compare_says_when_training_used_far_more_than_the_estimate(
    monkeypatch, tmp_path, capsys, peak_mb, said
):
    """An estimate made from a sample smaller than the real batches is called out in words."""
    run = fake_run()
    run.dir = tmp_path
    run.flush = lambda: None
    reader = SimpleNamespace(
        system=lambda: [{"m": {"gpu/torch_peak_mb": peak_mb}}], scalars=lambda: []
    )
    monkeypatch.setattr("training_tracker.store.reader.RunReader", lambda p: reader)
    result = pf.compare(
        run,
        {
            "allocator_bytes": pf.MB,
            "low_bytes": pf.MB + pf.CONTEXT_BYTES,
            "high_bytes": 2 * pf.MB + pf.CONTEXT_BYTES,
            "high_factor": pf.HIGH_FACTOR,
        },
    )
    out = capsys.readouterr().out
    assert ("note" in result) is said
    assert ("note" in run.events[0][1]) is said
    if said:
        assert "4.0 times the estimate" in out
        assert "a sample of the largest ones" in out
        assert result["note"] in out
    else:
        assert out == ""


@pytest.mark.parametrize("as_json", [False, True])
def test_command_with_temporary_spec(tmp_path, monkeypatch, capsys, as_json):
    import json

    from training_tracker.analysis import preflight_runner

    spec = tmp_path / "analysis_spec.py"
    spec.write_text(
        "import torch\n"
        "from training_tracker.analysis import spec\n"
        "from training_tracker.torch import preflight\n"
        "preflight.scan_hardware = lambda: {\n"
        " 'gpu_total_bytes': 8 * 1024**3, 'gpu_used_bytes': 1024**3,\n"
        " 'system_available_bytes': 16 * 1024**3, 'disk_free_bytes': 20 * 1024**3}\n"
        "def build(request):\n"
        "    assert request.device.type == 'cpu' and request.state is None\n"
        "    print('spec diagnostic')\n"
        "    return spec.classification(request, torch.nn.Linear(request.config.width, 2),\n"
        "        torch.ones(4, request.config.width), torch.zeros(4, dtype=torch.long))\n",
        encoding="utf-8",
    )
    # The spec replaces the scan only for this test, never reaching real probes.
    monkeypatch.setattr(pf, "scan_hardware", pf.scan_hardware)
    code = preflight_runner.main(
        ["--spec", str(spec), "--batch-size", "8", "--eval-batch-size", "32", "--option", "width=3"]
        + (["--json"] if as_json else [])
    )
    assert code == 0
    out = capsys.readouterr()
    assert "spec diagnostic" in out.err
    if as_json:
        report = json.loads(out.out)
        assert report["evaluation"]["batch_size"] == 32
        assert report["batch_size"] == 8 and report["data"]["examples"] == 4
    else:
        assert "Pre-flight: batch size 8" in out.out


def test_cli_subprocess_with_spec(tmp_path, monkeypatch, capfd):
    import json

    from training_tracker.launcher import cli

    spec = tmp_path / "analysis_spec.py"
    spec.write_text(
        "import torch\n"
        "from training_tracker.analysis import Context\n"
        "from training_tracker.torch import preflight\n"
        "def forbidden(*a, **kw):\n"
        "    raise AssertionError('GPU call')\n"
        "torch.cuda.is_available = forbidden\n"
        "torch.cuda.init = forbidden\n"
        "torch.cuda.get_device_properties = forbidden\n"
        "preflight.scan_hardware = lambda: {'gpu_total_bytes': 1, 'gpu_used_bytes': 0}\n"
        "def build(request):\n"
        "    return Context(model=torch.nn.Linear(3, 2), inputs=torch.ones(4, 3),\n"
        "                   device=request.device)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "training_tracker.launcher.preflight_cli.scan_hardware",
        lambda **kw: {
            "gpu_total_bytes": 1,
            "gpu_used_bytes": 0,
            "system_available_bytes": None,
            "disk_free_bytes": None,
            "source": "fixture",
            "amp_supported": None,
        },
    )
    assert cli.main(["preflight", "--spec", str(spec), "--batch-size", "8", "--json"]) == 9
    report = json.loads(capfd.readouterr().out)
    assert report["resources"]["gpu"]["status"] == "does not fit"


def test_fixed_activations_and_mixed_precision_advice(hardware):
    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(3))

        def forward(self, x):
            return {"variable": (x * self.weight).square(), "fixed": self.weight.exp().square()}

    model = Fixed()
    batch = torch.ones(4, 3)
    plain = pf.estimate(model, batch, batch_size=100_000, hardware=hardware)
    assert plain["activations"]["fixed_bytes"] == 12
    assert plain["activations"]["bytes_per_example"] == 12
    amp = pf.estimate(model, batch, batch_size=100_000, precision="amp", hardware=hardware)
    # Increase the variable account until half-sized activations overcome the high allowance.
    size = 100_000_000
    plain = pf.estimate(model, batch, batch_size=size, hardware=hardware)
    amp = pf.estimate(model, batch, batch_size=size, precision="amp", hardware=hardware)
    hardware["gpu_used_bytes"] = 0
    hardware["gpu_total_bytes"] = amp["high_bytes"] / pf.FITS_SHARE
    failed = pf.estimate(model, batch, batch_size=size, hardware=hardware)
    assert failed["resources"]["gpu"]["status"] in {"does not fit", "tight"}
    assert "which fits" in pf.format_report(failed)


def test_unknown_disk_retention_and_dataset_ram(hardware):
    run = fake_run()
    run.checkpoints.keep_every = 2
    dataset = torch.utils.data.TensorDataset(torch.ones(5, 3))
    loader = torch.utils.data.DataLoader(dataset, batch_size=2)
    batch = next(iter(loader))
    report = pf.check(run, linear(), batch, batch_size=4, loader=loader, hardware=hardware)
    assert report["checkpoint_retention"]["bytes"] is None
    assert report["resources"]["disk"]["status"] == "unknown"
    assert report["data"]["resident_bytes"] == 60


def test_no_backend_import_or_device_during_estimation(monkeypatch, hardware):
    import builtins

    from training_tracker.backends.cuda import CudaBackend

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if "backends" in name:
            raise AssertionError("backend import during estimate")
        return original_import(name, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("backend device selected")

    monkeypatch.setattr(CudaBackend, "device", forbidden)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    pf.estimate(linear(), torch.ones(4, 3), batch_size=4, hardware=hardware)


def test_compare_missing_and_nonfinite_peak(monkeypatch, tmp_path):
    run = fake_run()
    run.dir = tmp_path
    run.flush = lambda: None
    reader = SimpleNamespace(
        system=lambda: [{"m": {"gpu/torch_peak_mb": "NaN"}}], scalars=lambda: []
    )
    monkeypatch.setattr("training_tracker.store.reader.RunReader", lambda p: reader)
    result = pf.compare(
        run,
        {
            "allocator_bytes": pf.MB,
            "low_bytes": pf.MB + pf.CONTEXT_BYTES,
            "high_bytes": 2 * pf.MB + pf.CONTEXT_BYTES,
        },
    )
    assert result["measured_peak_bytes"] is None
    assert result["allocator_measured_to_estimated_ratio"] is None


def test_unknown_optimizer_with_readable_state(hardware):
    model = linear()
    optimizer = SimpleNamespace(
        param_groups=[{"params": list(model.parameters())}],
        state={p: {"custom": torch.zeros_like(p)} for p in model.parameters()},
    )
    report = pf.estimate(
        model, torch.ones(4, 3), batch_size=4, hardware=hardware, optimizer=optimizer
    )
    assert report["parts"]["optimizer"] == report["parts"]["gradients"]


@pytest.mark.parametrize("kind", ["tuple", "dict", "object"])
def test_outputs_use_training_loss_only(hardware, kind):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(3))

        def forward(self, x):
            y = x * self.weight
            loss = y.square().sum()
            if kind == "tuple":
                return (loss,)
            if kind == "dict":
                return {"loss": loss, "unused": y.exp()}
            return SimpleNamespace(loss=loss, unused=y.exp())

    report = pf.estimate(Model(), torch.ones(4, 3), batch_size=3, hardware=hardware)
    # Only square's input is saved: 3 floats/example. Exp's output is unrelated to loss.
    assert report["parts"]["activations_retained"] == 3 * 3 * 4


@pytest.mark.parametrize("kind", ["frozen", "last", "float", "detached"])
def test_frozen_and_non_differentiable_losses(hardware, kind):
    model = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    model.requires_grad_(False)
    if kind != "frozen":
        model[-1].requires_grad_(True)
    loss_fn = None
    if kind == "float":

        def loss_fn(m, b):
            return float(m(b).detach().sum())
    elif kind == "detached":

        def loss_fn(m, b):
            return m(b).detach().sum()

    r = pf.estimate(model, torch.ones(4, 3), batch_size=1, loss_fn=loss_fn, hardware=hardware)
    assert r["parts"]["activations_retained"] == (64 * 4 if kind == "last" else 0)
    assert r["parts"]["backward_working"] == 2 * 64 * 4


def test_aliases_and_python_function(hardware):
    class Saved(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x, x.flatten(), x.transpose(0, 1), x[:, :1])
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            return grad

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(3, 4)
            self.relu = torch.nn.ReLU(inplace=True)

        def forward(self, x):
            y = self.relu(self.layer(x))
            z = Saved.apply(y)
            return {"one": z, "alias": (z.flatten(), z.transpose(0, 1), z[:, :1])}

    r = pf.estimate(Model(), torch.ones(4, 3), batch_size=3, hardware=hardware)
    # ReLU and Python Function save the same 4 floats/example, despite all the views.
    assert r["parts"]["activations_retained"] == 3 * 4 * 4
    assert r["parts"]["batch"] == 3 * 3 * 4
    assert r["parts"]["backward_working"] == 2 * 3 * 4 * 4


def test_sample_copy_and_sparse_output(hardware):
    whole = torch.ones(100, 3)
    sample = pf._cut(whole[:4], 1)
    assert sample.untyped_storage().nbytes() == 12
    assert sample.untyped_storage().data_ptr() != whole.untyped_storage().data_ptr()

    class Sparse(torch.nn.Module):
        def forward(self, x):
            return x.to_sparse()

    r = pf.estimate(Sparse(), whole[:1], batch_size=1, hardware=hardware)
    assert r["parts"]["activations_retained"] == 0
    assert r["parts"]["batch"] == 12


def test_deep_graph_is_iterative(hardware):
    class Deep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            y = x * self.weight
            for _ in range(4000):
                y = y + 1
            return y.square()

    r = pf.estimate(Deep(), torch.ones(2, 1), batch_size=1, hardware=hardware)
    assert r["parts"]["activations_retained"] == 4


@pytest.mark.parametrize("precision", ["fp32", "amp"])
@pytest.mark.parametrize("target", ["gpu", "cpu"])
@pytest.mark.parametrize(
    "model", [linear, lambda: torch.nn.Conv2d(1, 2, 1), lambda: torch.nn.Embedding(8, 3)]
)
def test_largest_batch_verdict_boundary(hardware, target, model, precision):
    m = model()
    b = torch.ones(4, 3)
    if isinstance(m, torch.nn.Conv2d):
        b = torch.ones(4, 1, 3, 3)
    elif isinstance(m, torch.nn.Embedding):
        b = torch.ones(4, 3, dtype=torch.long)
    hardware.update(
        gpu_total_bytes=pf.CONTEXT_BYTES + 10000, gpu_used_bytes=0, system_available_bytes=10000
    )
    resource = "system" if target == "cpu" else "gpu"
    r = pf.estimate(m, b, batch_size=100, hardware=hardware, target=target, precision=precision)
    n = r["largest_batch_size"]
    if target == "gpu":
        # Context alone must leave 15 percent headroom too.
        hardware["gpu_total_bytes"] = 2 * pf.CONTEXT_BYTES
        r = pf.estimate(m, b, batch_size=100, hardware=hardware, target=target, precision=precision)
        n = r["largest_batch_size"]
    assert n > 0
    assert (
        pf.estimate(m, b, batch_size=n, hardware=hardware, target=target, precision=precision)[
            "resources"
        ][resource]["status"]
        == "fits"
    )
    assert (
        pf.estimate(m, b, batch_size=n + 1, hardware=hardware, target=target, precision=precision)[
            "resources"
        ][resource]["status"]
        != "fits"
    )


def test_cpu_target_and_report(hardware, capsys):
    hardware.update(gpu_total_bytes=0, gpu_used_bytes=0)
    run = fake_run()
    run.backend_name = "cpu"
    r = pf.check(run, linear(), torch.ones(4, 3), batch_size=4, hardware=hardware)
    assert r["resources"]["gpu"]["status"] == "not used"
    assert r["parts"]["gpu_context"] == 0
    text = capsys.readouterr().out
    assert "not used (training on the CPU)" in text
    assert "Where the training memory goes" in text
    hardware["system_available_bytes"] = r["allocator_bytes"]
    r = pf.estimate(linear(), torch.ones(4, 3), batch_size=4, hardware=hardware, target="cpu")
    assert "system memory" in " ".join(r["suggestions"])
    assert "Why it is tight" in pf.format_report(r)
    with pytest.raises(ValueError, match="target"):
        pf.estimate(linear(), torch.ones(4, 3), batch_size=4, target="typo")


@pytest.mark.parametrize("status", ["does not fit", "tight", "fits"])
def test_report_verdict_sentences(hardware, status):
    r = pf.estimate(linear(), torch.ones(4, 3), batch_size=100, hardware=hardware)
    hardware.update(
        gpu_used_bytes=0,
        gpu_total_bytes={
            "does not fit": r["low_bytes"] - 1,
            "tight": r["low_bytes"],
            "fits": 2 * r["high_bytes"],
        }[status],
    )
    r = pf.estimate(linear(), torch.ones(4, 3), batch_size=100, hardware=hardware)
    text = pf.format_report(r)
    assert f"GPU memory     {status}" in text
    assert "MiB" in text and " bytes" not in text
    if status != "fits":
        assert ("Why it does not fit" if status == "does not fit" else "Why it is tight") in text
        assert "What would fit" in text


def test_cpu_command_ignores_unusable_gpu(tmp_path, monkeypatch, capsys):
    import json

    from training_tracker.analysis import preflight_runner

    monkeypatch.setattr(
        pf,
        "scan_hardware",
        lambda **kw: {
            "gpu_total_bytes": 0,
            "gpu_used_bytes": 0,
            "system_available_bytes": 1024**3,
            "disk_free_bytes": 1024**3,
        },
    )
    spec = tmp_path / "spec.py"
    spec.write_text(
        "import torch\nfrom training_tracker.analysis import Context\n"
        "def build(request):\n"
        "    return Context(model=torch.nn.Linear(3, 2), inputs=torch.ones(2, 3),\n"
        "                   device=request.device)\n",
        encoding="utf-8",
    )
    assert (
        preflight_runner.main(
            ["--spec", str(spec), "--batch-size", "4", "--backend", "cpu", "--json"]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["resources"]["gpu"]["status"] == "not used"


def test_cpu_resident_dataset_updates_batch_advice(hardware):
    batch = torch.ones(4, 3)
    hardware["system_available_bytes"] = 10000
    r = pf.estimate(linear(), batch, batch_size=200, target="cpu", hardware=hardware)
    pf.include_data(r, torch.ones(100, 3), batch)
    n = r["largest_batch_size"]
    for size, status in [(n, "fits"), (n + 1, "tight")]:
        again = pf.estimate(linear(), batch, batch_size=size, target="cpu", hardware=hardware)
        pf.include_data(again, torch.ones(100, 3), batch)
        assert again["resources"]["system"]["status"] == status
    assert f"batch size of {n}" in " ".join(r["suggestions"])


def test_cpu_resident_dataset_updates_evaluation_batch_advice(hardware):
    batch = torch.ones(4, 3)
    hardware["system_available_bytes"] = 40000

    def report(eval_batch_size):
        r = pf.estimate(
            linear(),
            batch,
            batch_size=2,
            eval_batch_size=eval_batch_size,
            target="cpu",
            hardware=hardware,
        )
        pf.include_data(r, torch.ones(100, 3), batch)
        return r

    n = report(1000)["largest_eval_batch_size"]
    assert n > 0
    for size, status in [(n, "fits"), (n + 1, "tight")]:
        again = report(size)
        assert again["deciding_phase"] == "evaluation"
        assert again["resources"]["system"]["status"] == status


@pytest.mark.parametrize(
    "model", [linear, lambda: torch.nn.Conv2d(1, 2, 1), lambda: torch.nn.Embedding(8, 3)]
)
def test_mixed_precision_advice_matches_verdict(hardware, model):
    m = model()
    batch = torch.ones(4, 3)
    if isinstance(m, torch.nn.Conv2d):
        batch = torch.ones(4, 1, 3, 3)
    elif isinstance(m, torch.nn.Embedding):
        batch = torch.ones(4, 3, dtype=torch.long)
    hardware.update(gpu_total_bytes=2 * pf.CONTEXT_BYTES, gpu_used_bytes=0)
    plain = pf.estimate(m, batch, batch_size=10_000_000, hardware=hardware)
    half = pf.estimate(m, batch, batch_size=10_000_000, hardware=hardware, precision="amp")
    advice = " ".join(plain["suggestions"])
    assert plain["resources"]["gpu"]["status"] != "fits"
    if half["resources"]["gpu"]["status"] == "fits":
        assert "which fits" in advice
    else:
        assert f"allows a batch size of {half['largest_batch_size']}" in advice
    n = plain["largest_batch_size"]
    assert f"A batch size of {n} or less gets the verdict fits" in pf.format_report(plain)


def test_sparse_differentiable_output(hardware):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(3))

        def forward(self, x):
            return (x * self.weight).to_sparse()

    report = pf.estimate(Model(), torch.ones(2, 3), batch_size=1, hardware=hardware)
    assert report["parts"]["activations_retained"] == 0


def test_gpu_host_account_and_cpu_arithmetic(hardware):
    model = torch.nn.Linear(1, 1, bias=False)
    batch = torch.ones(2, 1)
    hardware["system_available_bytes"] = 4 * 1024**3
    report = pf.estimate(torch.nn.Linear(1, 64), batch, batch_size=10_000_000, hardware=hardware)
    assert report["low_bytes"] > hardware["system_available_bytes"]
    assert report["resources"]["system"]["status"] == "fits"
    report = pf.estimate(model, batch, batch_size=3, hardware=hardware)
    # Weight and gradient are 4 bytes each; at size 2, input is 8 and working is 16.
    assert report["cpu_pass_bytes"] == 4 + 8 + 16
    needed = pf.PROCESS_BYTES + 4 + 28 + 2 * 4 * 3
    assert report["resources"]["system"]["needed_low_bytes"] == needed
    assert report["resources"]["system"]["needed_high_bytes"] == math.ceil(needed * pf.HIGH_FACTOR)
    cpu = pf.estimate(model, batch, batch_size=3, hardware=hardware, target="cpu")
    assert (
        cpu["resources"]["system"]["needed_low_bytes"] == cpu["allocator_bytes"] == 4 * 4 + 3 * 12
    )
    assert "full training allocator" in cpu["sources"]["system"]


def test_refusal_is_short_and_carries_report(hardware, capsys):
    run = fake_run()
    hardware.update(gpu_total_bytes=2 * pf.CONTEXT_BYTES, gpu_used_bytes=0)
    with pytest.raises(pf.PreflightError) as caught:
        pf.check(run, linear(), torch.ones(2, 3), batch_size=100_000_000, hardware=hardware)
    error = caught.value
    assert capsys.readouterr().out.count("Pre-flight:") == 1
    assert len(str(error)) <= 300
    assert "TT_PREFLIGHT=warn" in str(error) and "Try batch" in str(error)
    assert error.report is run.events[0][1]["report"]
    assert run.events[1][1]["suggestions"] == error.report["suggestions"]
    assert "If your script can accumulate gradients:" in " ".join(error.report["suggestions"])
    assert "If your script and backend offer mixed precision:" in " ".join(
        error.report["suggestions"]
    )


def test_dataset_caps_largest_batch(hardware):
    batch = torch.ones(2, 3)
    report = pf.estimate(linear(), batch, batch_size=2, hardware=hardware)
    pf.include_data(report, torch.ones(60, 3), batch)
    assert report["largest_batch_size"] == 60
    assert "Any batch size up to the data's size (60 examples) fits." in pf.format_report(report)


@pytest.mark.parametrize(
    "value", [None, "broken", "[]", '{"gpu_total_bytes":true}', '{"source":"fixture"}']
)
def test_malformed_hardware_falls_back(value, tmp_path, monkeypatch, capsys, hardware):
    import json

    from training_tracker.analysis import preflight_runner

    if value is None:
        monkeypatch.delenv("TT_PREFLIGHT_HARDWARE", raising=False)
    else:
        monkeypatch.setenv("TT_PREFLIGHT_HARDWARE", value)
    calls = []
    monkeypatch.setattr(pf, "scan_hardware", lambda: calls.append(True) or hardware)
    spec = tmp_path / "spec.py"
    spec.write_text(
        "import torch\nfrom training_tracker.analysis import Context\n"
        "def build(r):\n"
        "    return Context(model=torch.nn.Linear(1, 1), inputs=torch.ones(2, 1),\n"
        "                   device=r.device)\n",
        encoding="utf-8",
    )
    assert preflight_runner.main(["--spec", str(spec), "--batch-size", "2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["hardware"] == hardware
    assert calls == [True]


@pytest.mark.parametrize("access", ["r.config.base", "r.config['base']"])
@pytest.mark.parametrize("as_json", [False, True])
def test_missing_setting_usage(tmp_path, monkeypatch, capsys, as_json, access):
    import json

    from training_tracker.analysis import preflight_runner

    spec = tmp_path / "spec.py"
    spec.write_text(f"def build(r):\n    return {access}\n", encoding="utf-8")
    monkeypatch.delenv("TT_PREFLIGHT_CONFIG", raising=False)
    assert (
        preflight_runner.main(
            ["--spec", str(spec), "--batch-size", "1"] + (["--json"] if as_json else [])
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "base=32" in captured.err and "--like RUN" in captured.err and "no run" in captured.err
    assert "Traceback" not in captured.err
    if as_json:
        assert json.loads(captured.out)["error"]["kind"] == "usage"


@pytest.mark.parametrize("metric", ["gpu/vram_used_mb", "proc/vram_mb"])
def test_comparison_card_and_allocator(monkeypatch, tmp_path, metric):
    run = fake_run()
    run.dir = tmp_path
    run.flush = lambda: None
    reader = SimpleNamespace(
        system=lambda: [{"m": {"gpu/torch_peak_mb": 3, metric: 600}}],
        scalars=lambda: [],
    )
    monkeypatch.setattr("training_tracker.store.reader.RunReader", lambda p: reader)
    result = pf.compare(
        run, {"allocator_bytes": 2 * pf.MB, "low_bytes": 514 * pf.MB, "high_bytes": 515 * pf.MB}
    )
    assert result["allocator_measured_to_estimated_ratio"] == 1.5
    assert result["estimated_allocator_bytes"] == 2 * pf.MB
    assert "estimated_bytes" not in result and "measured_to_estimated_ratio" not in result
    assert result["card"]["measured_peak_bytes"] == 600 * pf.MB
    assert result["card"]["estimated_low_bytes"] == 514 * pf.MB


def test_launcher_handoff_reports_gpu_and_like_override(tmp_path, monkeypatch, capsys):
    import json
    import os

    from training_tracker.analysis import preflight_runner
    from training_tracker.launcher import cli, preflight_cli

    spec = tmp_path / "spec.py"
    spec.write_text(
        "import torch\nfrom training_tracker.analysis import Context\n"
        "def build(r):\n"
        "    assert r.config.base == 32 and r.config.nested.width == 2\n"
        "    return Context(model=torch.nn.Linear(1, 1), inputs=torch.ones(4, 1),\n"
        "                   device=r.device)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        cli, "_resolve", lambda ref: SimpleNamespace(config=lambda: {"base": 16, "nested": 5})
    )

    def scan(**kw):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        return {
            "gpu_total_bytes": 8 * 1024**3 if visible else None,
            "gpu_used_bytes": 0 if visible else None,
            "system_available_bytes": 16 * 1024**3,
            "disk_free_bytes": None,
            "amp_supported": None,
            "source": "fixture",
        }

    monkeypatch.setattr(preflight_cli, "scan_hardware", scan)
    monkeypatch.setattr(pf, "scan_hardware", lambda: pytest.fail("child scanned"))

    def child(argv, **kwargs):
        with monkeypatch.context() as child_env:
            for key, value in kwargs["env"].items():
                child_env.setenv(key, value)
            assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
            return SimpleNamespace(returncode=preflight_runner.main(argv[3:]))

    monkeypatch.setattr(preflight_cli.subprocess, "run", child)
    assert (
        cli.main(
            [
                "preflight",
                "--spec",
                str(spec),
                "--batch-size",
                "4",
                "--like",
                "sample",
                "--json",
                "base=32",
                "nested.width=2",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["resources"]["gpu"]["status"] == "fits"
    assert report["largest_batch_size"] == 4


class EvalShape(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, x):
        return x.new_ones(x.shape[0], self.width)


def test_evaluation_skip_live_peak():
    class Skip(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = EvalShape(4)
            self.middle = EvalShape(3)
            self.decoder = EvalShape(5)
            self.join = torch.nn.Identity()

        def forward(self, x):
            skip = self.encoder(x)
            hidden = self.middle(skip)
            decoded = self.decoder(hidden)
            return self.join((skip, hidden, decoded))

    measured = pf._measure_eval(Skip().eval(), torch.ones(2, 1), None, None)
    # Encoder (4), middle (3) and decoder (5) wait together: 12 floats/example.
    assert measured == {
        "eval_live": 2 * (4 + 3 + 5) * 4,
        "eval_live_amp": 2 * (4 + 3 + 5) * 2,
        "eval_largest": 2 * 5 * 4,
        "eval_largest_amp": 2 * 5 * 2,
    }


def test_evaluation_chain_and_freed_storage():
    chain = torch.nn.Sequential(EvalShape(4), EvalShape(6), EvalShape(3)).eval()
    measured = pf._measure_eval(chain, torch.ones(2, 1), None, None)
    # Only neighbours coexist: max(4+6, 6+3) floats/example, not 4+6+3.
    assert measured["eval_live"] == 2 * (4 + 6) * 4

    class Drop(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.early = EvalShape(9)
            self.later = torch.nn.Sequential(EvalShape(5), EvalShape(6))

        def forward(self, x):
            early = self.early(x)
            del early
            return self.later(x)

    measured = pf._measure_eval(Drop().eval(), torch.ones(2, 1), None, None)
    # The dropped 9-float tensor is gone when the 5+6 pair is observed.
    assert measured["eval_live"] == 2 * (5 + 6) * 4


def test_evaluation_aliases_and_excluded_storages():
    class Views(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = EvalShape(6)
            self.identity = torch.nn.Identity()
            self.weight = torch.nn.Parameter(torch.ones(10))
            self.register_buffer("buffer", torch.ones(12))

        def forward(self, x):
            value = self.layer(x)
            return self.identity([value, value[:, :2], self.weight, self.buffer, x])

    measured = pf._measure_eval(Views().eval(), torch.ones(2, 1), None, None)
    assert measured["eval_live"] == 2 * 6 * 4
    assert measured["eval_largest"] == 2 * 6 * 4


@pytest.mark.parametrize("eval_size,phase", [(1, "training"), (10000000, "evaluation")])
def test_evaluation_account_and_deciding_phase(hardware, eval_size, phase):
    model = linear()
    batch = torch.ones(4, 3)
    report = pf.estimate(model, batch, batch_size=8, eval_batch_size=eval_size, hardware=hardware)
    evaluation = report["evaluation"]
    assert report["deciding_phase"] == phase
    assert evaluation["parts"]["optimizer"] == report["parts"]["optimizer"]
    assert "gradients" not in evaluation["parts"]
    assert evaluation["parts"]["batch"] == eval_size * 3 * 4
    # The first linear output and ReLU output coexist: 4+4 floats/example.
    assert evaluation["measured_live_bytes"] == [32, 64]
    assert evaluation["parts"]["activations_live"] == eval_size * 8 * 4
    assert evaluation["parts"]["forward_working"] == eval_size * 4 * 4
    assert report["allocator_bytes"] == report[phase]["allocator_bytes"]
    assert report["resources"]["gpu"]["needed_high_bytes"] == report[phase]["high_bytes"]
    amp = pf.estimate(
        model, batch, batch_size=8, eval_batch_size=eval_size, precision="amp", hardware=hardware
    )
    for part in ("batch", "activations_live", "forward_working"):
        assert amp["evaluation"]["parts"][part] == evaluation["parts"][part] / 2
    assert amp["evaluation"]["parts"]["weights"] == evaluation["parts"]["weights"]
    if phase == "evaluation":
        hardware["gpu_used_bytes"] = 0
        hardware["gpu_total_bytes"] = report["evaluation"]["low_bytes"] - 1
        failed = pf.estimate(
            model, batch, batch_size=8, eval_batch_size=eval_size, hardware=hardware
        )
        assert failed["resources"]["gpu"]["status"] == "does not fit"
        assert "Evaluation decides" in pf.format_report(failed)
        size = failed["largest_eval_batch_size"]
        assert size > 0
        for n, fits in [(size, True), (size + 1, False)]:
            result = pf.estimate(model, batch, batch_size=8, eval_batch_size=n, hardware=hardware)
            assert (result["resources"]["gpu"]["status"] == "fits") is fits


@pytest.mark.parametrize("broken", [False, True])
def test_evaluation_restores_state(hardware, broken):
    class Stateful(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(3, 3)
            self.register_buffer("counter", torch.zeros(1))

        def forward(self, x):
            self.counter.add_(1)
            torch.rand(1)
            if not self.training:
                assert not torch.is_grad_enabled()
                assert not self.layer.training
                if broken:
                    raise RuntimeError("evaluation failure")
            return self.layer(x)

    model = Stateful()
    model.layer.eval()
    model.layer.weight.grad = torch.ones_like(model.layer.weight)
    grad = model.layer.weight.grad
    original = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    if broken:
        with pytest.raises(RuntimeError, match="evaluation failure"):
            pf.estimate(
                model, torch.ones(4, 3), batch_size=8, eval_batch_size=32, hardware=hardware
            )
    else:
        pf.estimate(model, torch.ones(4, 3), batch_size=8, eval_batch_size=32, hardware=hardware)
    assert model.training and not model.layer.training
    assert all(torch.equal(original[k], v) for k, v in model.state_dict().items())
    assert model.layer.weight.grad is grad
    assert torch.equal(torch.get_rng_state(), rng)
    assert not any(m._forward_hooks for m in model.modules())


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_eval_batch_size(hardware, value):
    with pytest.raises(ValueError, match="eval_batch_size"):
        pf.estimate(
            linear(), torch.ones(2, 3), batch_size=2, eval_batch_size=value, hardware=hardware
        )


def test_evaluation_fixed_line_and_integer_amp(hardware):
    class Mixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.observe = torch.nn.Identity()

        def forward(self, x):
            return self.observe((x.new_ones(x.shape[0], 3), torch.ones(7, dtype=torch.int64)))

    model = Mixed()
    for precision, width in [("fp32", 4), ("amp", 2)]:
        report = pf.estimate(
            model,
            torch.ones(4, 1),
            batch_size=2,
            eval_batch_size=10,
            precision=precision,
            hardware=hardware,
        )
        parts = report["evaluation"]["parts"]
        assert parts["activations_live"] == 10 * 3 * width + 7 * 8
        assert parts["forward_working"] == 7 * 8
        assert report["evaluation"]["fixed"] == 2 * 7 * 8


@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_check_evaluation_refusal_and_resident_data(hardware, target, capsys):
    model, batch = linear(), torch.ones(4, 3)
    probe = pf.estimate(
        model, batch, batch_size=2, eval_batch_size=10000000, hardware=hardware, target=target
    )
    capacity = probe["low_bytes"] - 1
    hardware.update(gpu_total_bytes=capacity, gpu_used_bytes=0, system_available_bytes=capacity)
    events = []
    run = SimpleNamespace(
        backend_name=target,
        event=lambda *a, **k: events.append((a, k)),
        checkpoints=SimpleNamespace(
            keep_last=1, keep_every=0, keep_improved=False, best_metric=None
        ),
    )
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(batch), batch_size=2)
    with pytest.raises(pf.PreflightError, match="Try evaluation batch") as exc:
        pf.check(
            run,
            model,
            batch,
            batch_size=2,
            eval_batch_size=10000000,
            loader=loader,
            hardware=hardware,
            target=target,
        )
    report = exc.value.report
    assert report["deciding_phase"] == "evaluation"
    assert report["largest_batch_size"] == 4
    assert report["largest_eval_batch_size"] > 0
    assert "Evaluation decides" in " ".join(report["suggestions"])
    assert not any("accumulate" in text for text in report["suggestions"])
    assert events[-1][0] == ("preflight_refused",)
    if target == "cpu":
        assert (
            report["resources"]["system"]["needed_low_bytes"]
            == probe["low_bytes"] + batch.numel() * 4
        )


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, "bfloat16", "bf16", torch.float16, "float16", "fp16"]
)
def test_autocast_spellings(dtype, hardware):
    report = pf.check(
        fake_run(),
        linear(),
        torch.ones(4, 3),
        batch_size=4,
        precision="amp",
        autocast_dtype=dtype,
        hardware=hardware,
    )
    expected = "bfloat16" if dtype in (torch.bfloat16, "bfloat16", "bf16") else "float16"
    assert report["autocast"] == {
        "autocast_dtype": expected,
        "native": None,
        "probe_passed": None,
        "compute_capability": None,
    }
    assert report["precision"] == "amp"
    assert "Warning:" not in pf.format_report(report)


def test_autocast_invalid(hardware):
    with pytest.raises(ValueError, match="torch.bfloat16.*torch.float16.*bf16.*fp16"):
        pf.check(
            fake_run(),
            linear(),
            torch.ones(4, 3),
            batch_size=4,
            autocast_dtype="float32",
            hardware=hardware,
        )


@pytest.mark.parametrize(
    "native,passed,warning",
    [
        (False, True, True),
        (False, False, True),
        (True, True, False),
        (None, True, False),
        (True, False, True),
    ],
)
@pytest.mark.parametrize("mode", ["error", "warn", "off"])
def test_autocast_warning(monkeypatch, tmp_path, hardware, capsys, native, passed, warning, mode):
    import json
    import warnings

    path = tmp_path / "provenance.json"
    path.write_text(
        json.dumps(
            {
                "backend": {
                    "capabilities": {"bf16_native": native, "bf16": passed},
                    "compute_capability": "7.5",
                }
            }
        ),
        encoding="utf-8",
    )
    run = fake_run()
    run.backend_name = "cuda"
    run.paths = SimpleNamespace(provenance_json=path)
    monkeypatch.setenv("TT_PREFLIGHT", mode)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = pf.check(
            run,
            linear(),
            torch.ones(4, 3),
            batch_size=4,
            precision="amp",
            autocast_dtype="bf16",
            hardware=hardware,
        )
    out = capsys.readouterr().out
    if mode == "off":
        assert report is None and not caught and out == "" and run.events == []
        return
    assert bool(caught) is warning
    assert ("warning" in report["autocast"]) is warning
    if warning:
        assert caught[0].category is RuntimeWarning
        text = report["autocast"]["warning"]
        assert text in out
        assert "Warning:" in out.split("GPU memory", 1)[1].split("System memory", 1)[0]
        if native is False:
            assert all(
                word in text
                for word in ("7.5", "8.0", "13.7 GiB", "6.5 GiB", "2026-11-18", "gradient scaler")
            )
        if passed is False:
            assert "did not compute correctly" in text
    else:
        assert "Warning:" not in out


@pytest.mark.parametrize("peak,warning", [(4, True), (4, False), (1, True)])
def test_compare_precision_warning(monkeypatch, tmp_path, peak, warning):
    run = fake_run()
    run.dir = tmp_path
    run.flush = lambda: None
    reader = SimpleNamespace(
        system=lambda: [{"m": {"gpu/torch_peak_mb": peak}}], scalars=lambda: []
    )
    monkeypatch.setattr("training_tracker.store.reader.RunReader", lambda p: reader)
    result = pf.compare(
        run,
        {
            "allocator_bytes": pf.MB,
            "low_bytes": pf.MB,
            "high_bytes": 2 * pf.MB,
            "precision": "amp",
            **({"autocast": {"warning": "caution"}} if warning else {}),
        },
    )
    if peak > pf.HIGH_FACTOR:
        note = result["note"]
        assert ("emulated bfloat16" in note) is warning
        if warning:
            assert note.index("emulated bfloat16") < note.index("sample")
    else:
        assert "note" not in result


def test_precision_metadata_keeps_legacy_text(hardware):
    legacy = pf.check(fake_run(), linear(), torch.ones(4, 3), batch_size=4, hardware=hardware)
    before = pf.format_report(legacy)
    assert legacy["precision"] == "fp32" and "autocast" not in legacy
    assert "Warning:" not in before
    legacy["autocast"] = {
        "autocast_dtype": "bfloat16",
        "native": True,
        "probe_passed": True,
        "compute_capability": "8.0",
    }
    assert pf.format_report(legacy) == before


def test_no_backend_ignores_previous_declaration(tmp_path, hardware):
    import json

    path = tmp_path / "provenance.json"
    path.write_text(
        json.dumps({"backend": {"capabilities": {"bf16_native": False, "bf16": True}}}),
        encoding="utf-8",
    )
    run = fake_run()
    run.paths = SimpleNamespace(provenance_json=path)
    run.backend_name = None
    report = pf.check(
        run, linear(), torch.ones(4, 3), batch_size=4, hardware=hardware, autocast_dtype="bf16"
    )
    assert report["autocast"]["native"] is None
    assert "warning" not in report["autocast"]


def test_float16_ignores_bfloat16_warning(tmp_path, hardware):
    import json

    path = tmp_path / "provenance.json"
    path.write_text(
        json.dumps(
            {
                "backend": {
                    "capabilities": {"bf16_native": False, "bf16": False, "fp16": True},
                    "compute_capability": "7.5",
                }
            }
        ),
        encoding="utf-8",
    )
    run = fake_run()
    run.backend_name = "cuda"
    run.paths = SimpleNamespace(provenance_json=path)
    report = pf.check(
        run, linear(), torch.ones(4, 3), batch_size=4, hardware=hardware, autocast_dtype="fp16"
    )
    assert report["autocast"] == {
        "autocast_dtype": "float16",
        "native": None,
        "probe_passed": True,
        "compute_capability": "7.5",
    }
    assert report["precision"] == "fp32"


def test_data_already_in_memory_is_not_asked_for_twice(hardware, monkeypatch):
    model, batch = linear(), torch.ones(4, 3)
    data = torch.ones(4096, 3)
    held = data.numel() * data.element_size()
    alone = pf.estimate(model, batch, batch_size=2, target="cpu", hardware=hardware)
    need = alone["resources"]["system"]["needed_high_bytes"]
    # Free memory as the process reads it once the data is loaded: room for training, and
    # less than the data's own size.
    after_loading = dict(hardware, system_available_bytes=math.ceil(need / pf.FITS_SHARE) + 1)
    assert after_loading["system_available_bytes"] < need + held
    monkeypatch.setattr(pf, "scan_hardware", lambda **kwargs: after_loading)
    events = []
    run = SimpleNamespace(
        backend_name="cpu",
        event=lambda *a, **k: events.append((a, k)),
        checkpoints=SimpleNamespace(
            keep_last=1, keep_every=0, keep_improved=False, best_metric=None
        ),
    )
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data), batch_size=2)
    report = pf.check(run, model, batch, batch_size=2, loader=loader)
    assert report["resources"]["system"]["status"] == "fits"
    assert report["data"]["resident_bytes"] == held
    assert report["data"]["resident_in_account"] is False
    assert "already out of the free reading" in report["sources"]["system"]
    assert "plus resident data" not in pf.format_report(report)
    # A reading taken before the data was loaded still has to make room for it.
    supplied = pf.estimate(model, batch, batch_size=2, target="cpu", hardware=after_loading)
    pf.include_data(supplied, loader, batch)
    assert supplied["data"]["resident_in_account"] is True
    assert "plus resident data" in supplied["sources"]["system"]
    assert supplied["resources"]["system"]["status"] != "fits"
