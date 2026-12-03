"""Tests that need PyTorch: backend selection, checkpoints, Trainer, ONNX export.

Skipped where torch is not installed. Run with `pixi run -e torch test-torch`.
"""

from __future__ import annotations

import json
import time
import warnings

import pytest

from training_tracker.settings import global_config_path

torch = pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402
from training_tracker import backends  # noqa: E402
from training_tracker.sdk.callbacks import Callback  # noqa: E402
from training_tracker.store import RunReader  # noqa: E402
from training_tracker.torch import (  # noqa: E402
    BackendUnavailable,
    _watch_cpu_fallback,
    load_checkpoint,
    save_checkpoint,
    select_device,
)
from training_tracker.torch.capabilities import get_capabilities, probe_in_process  # noqa: E402
from training_tracker.trainer import Trainer  # noqa: E402


def _cpu(run, **kwargs):
    """CPU backend without the capability probe, which starts a child process."""
    return select_device(run, backend="cpu", probe=False, **kwargs)


def _data(n=256, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=generator)
    y = x[:, :2].sum(dim=1, keepdim=True)
    return x, y


def _loader(x, y, batch_size=32):
    dataset = torch.utils.data.TensorDataset(x, y)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)


def _model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))


def _step(model, batch, ctx):
    x, y = batch
    return torch.nn.functional.mse_loss(model(x), y)


# --- backend selection -----------------------------------------------------


def test_select_device_records_the_backend_on_the_run(store):
    run = tt.init(project="p", argv=[])
    info = _cpu(run)
    assert info.name == "cpu" and info.device.type == "cpu"
    assert info.selected_by == "explicit" and info.fallback_from is None
    info.synchronize()
    run.finish()
    recorded = RunReader(run.dir).provenance()["backend"]
    assert recorded["backend"] == "cpu" and recorded["requested"] == "cpu"
    assert recorded["framework"] == f"torch {torch.__version__}"


def test_unavailable_backend_falls_back_and_is_flagged(store, capsys):
    assert not backends.get("directml").available(), "this environment has no torch-directml"
    run = tt.init(project="p", argv=[])
    info = select_device(run, backend="directml", probe=False)
    run.finish()
    assert info.name != "directml" and info.fallback_from == "directml"
    reader = RunReader(run.dir)
    assert "backend_fallback" in [e["type"] for e in reader.events()]
    assert reader.provenance()["backend"]["fallback_from"] == "directml"
    assert "not available" in capsys.readouterr().err


def test_strict_mode_raises_instead_of_falling_back(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    with pytest.raises(BackendUnavailable) as exc_info:
        select_device(run, backend="directml", strict=True, probe=False)
    assert "available: cpu" in str(exc_info.value) and "\n" not in str(exc_info.value)
    with pytest.raises(KeyError) as key_info:
        select_device(run, backend="quantum", strict=True, probe=False)
    assert "unknown backend 'quantum'" in str(key_info.value)
    assert "available in this environment: cpu" in str(key_info.value)
    monkeypatch.setenv("TT_BACKEND", "directml")
    monkeypatch.setenv("TT_STRICT_DEVICE", "1")
    with pytest.raises(BackendUnavailable):
        select_device(run, probe=False)
    run.finish()


def test_backend_comes_from_the_environment_then_the_config(store, monkeypatch):
    run = tt.init(project="p", config={"backend": "cpu"}, argv=[])
    assert select_device(run, probe=False).requested == "cpu"
    monkeypatch.setenv("TT_BACKEND", "cpu")
    assert select_device(run, probe=False).selected_by == "explicit"
    run.finish()


def test_machine_preference_is_used_when_nothing_is_requested(store):
    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_text('[backends]\npreference = ["cpu"]\n', encoding="utf-8")
    info = select_device(None, probe=False)
    assert (info.name, info.selected_by) == ("cpu", "machine_preference")


def test_cpu_fallback_warnings_become_events(store):
    run = tt.init(project="p", argv=[])
    previous = warnings.showwarning
    try:
        _watch_cpu_fallback(run)
        message = (
            "The operator 'aten::_foreach_lerp_.Scalar' is not currently supported on the DML "
            "backend and will fall back to run on the CPU. This may have performance implications."
        )
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning(message, UserWarning, "adam.py", 1)
            warnings.showwarning(message, UserWarning, "adam.py", 1)  # same operator again
            warnings.showwarning("something unrelated", UserWarning, "x.py", 1)
    finally:
        warnings.showwarning = previous
    run.finish()
    events = [e for e in RunReader(run.dir).events() if e["type"] == "op_cpu_fallback"]
    assert [e["op"] for e in events] == ["aten::_foreach_lerp_.Scalar"], "recorded once per op"


@pytest.mark.parametrize("fails", [False, True])
def test_smoke_trains_a_small_cnn_and_fails_when_the_device_cannot(store, monkeypatch, fails):
    """AMD's ROCm 10.1.0 passed every other check on a Radeon RX 5700 XT, and then could
    not run batch normalisation in the first real model."""
    from training_tracker.torch import smoke

    # The mixed precision checks stay out of the test process: see the test below.
    monkeypatch.setattr(smoke, "probe", lambda *args, **kwargs: {})
    monkeypatch.setattr(smoke, "amp_benchmark", lambda info: {})
    real, calls = smoke._train_convnet, []

    def train_convnet(device, steps=20):
        calls.append(device)
        if fails and len(calls) > 1:  # the reference on the CPU ran; the device cannot
            raise RuntimeError("miopenStatusUnknownError")
        return real(device, steps)

    monkeypatch.setattr(smoke, "_train_convnet", train_convnet)
    result = smoke.run_smoke("cpu")
    check = result["checks"]["convnet_parity"]
    assert result["checks"]["training_parity"]["ok"] is True
    assert result["ok"] is not fails and check["ok"] is not fails
    if fails:
        assert check["detail"] == "RuntimeError: miopenStatusUnknownError"
    else:
        losses = real(torch.device("cpu"))
        assert losses[-1] < losses[0], "the model learns, so a device that does not is seen"


def test_capability_probe_in_process_on_cpu():
    backend = backends.get("cpu")
    # Only the checks asserted on. The mixed and low precision checks can end
    # the interpreter with an illegal instruction on some CPUs, which is why
    # `probe` runs them in a child. Run here, they took the whole test session
    # with them on some Windows CI runners.
    capabilities = probe_in_process(backend, backend.device(0), only=["fp32", "memory_api"])
    assert set(capabilities) == {"fp32", "memory_api"}
    assert capabilities["fp32"] is True
    assert capabilities["memory_api"] is False, "the CPU backend has no memory counters"


def test_capabilities_are_probed_in_a_child_process_and_cached(store):
    backend = backends.get("cpu")
    device = backend.device(0)
    description = {"device_name": "test-cpu", "driver": None}
    first = get_capabilities(backend, device, description, "torch test")
    assert first["fp32"] is True and first["sync"] is True and first["compile"] is None
    cached = list((store / "capabilities").glob("*.json"))
    assert len(cached) == 1
    # Tamper with the cache: a second call must read it rather than probe again.
    record = json.loads(cached[0].read_text(encoding="utf-8"))
    record["capabilities"]["fp32"] = "from-cache"
    cached[0].write_text(json.dumps(record), encoding="utf-8")
    assert get_capabilities(backend, device, description, "torch test")["fp32"] == "from-cache"
    # A different framework build is a different cache entry.
    assert get_capabilities(backend, device, description, "torch other")["fp32"] is True


# --- checkpoints -----------------------------------------------------------


def test_torch_checkpoint_round_trip(store):
    run = tt.init(project="p", argv=[])
    model = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    x, y = _data(32)
    _step(model, (x, y), {}).backward()
    optimizer.step()
    path = save_checkpoint(run, 5, model, optimizer, metrics={"val/loss": 0.5}, epoch=1)
    run.finish()

    state = load_checkpoint(path)
    assert state["step"] == 5 and state["epoch"] == 1
    assert all(t.device.type == "cpu" for t in state["model"].values())
    restored = _model(seed=99)
    restored.load_state_dict(state["model"])
    assert torch.equal(restored(x), model(x))
    (entry,) = RunReader(run.dir).checkpoints()
    assert entry["file"].endswith(".pt") and entry["metrics"] == {"val/loss": 0.5}


# --- Trainer ---------------------------------------------------------------


def test_trainer_trains_logs_evaluates_and_checkpoints(store):
    run = tt.init(project="p", argv=[], timing_every=2)
    model = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    x, y = _data()
    trainer = Trainer(run, model, optimizer, _step, backend=_cpu(run), log_every=1)
    result = trainer.fit(_loader(x, y), _loader(*_data(64, seed=1)), epochs=3)
    run.finish()

    assert result["epochs"] == 3 and result["steps"] == 24 and not result["stopped_early"]
    reader = RunReader(run.dir)
    series = reader.series()
    losses = [v for _, _, v in series["train/loss"]]
    assert len(losses) == 24 and losses[-1] < losses[0] * 0.5, "the loss must go down"
    assert len(series["val/loss"]) == 3 and "lr" in series
    assert result["best"] == min(v for _, _, v in series["val/loss"])
    assert [c["step"] for c in reader.checkpoints()][-1] == 24
    timing = reader.timing()
    assert timing and {"transfer", "compute"} <= set(timing[-1]["phases"])
    assert reader.state() == "finished"


def test_trainer_matches_a_hand_written_loop_exactly(store):
    x, y = _data()

    manual_model = _model()
    manual_optimizer = torch.optim.SGD(manual_model.parameters(), lr=0.05)
    manual = []
    for _ in range(2):
        for batch in _loader(x, y):
            loss = _step(manual_model, batch, {})
            manual_optimizer.zero_grad()
            loss.backward()
            manual_optimizer.step()
            manual.append(loss.item())

    run = tt.init(project="p", argv=[])
    model = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    Trainer(run, model, optimizer, _step, backend=_cpu(run), log_every=1).fit(
        _loader(x, y), epochs=2
    )
    run.finish()
    logged = [v for _, _, v in RunReader(run.dir).series()["train/loss"]]
    assert logged == pytest.approx(manual, rel=1e-6, abs=1e-7)


def test_gradient_accumulation_matches_a_larger_batch(store):
    x, y = _data(128)

    def final_weights(batch_size, grad_accum):
        run = tt.init(project="p", argv=[])
        model = _model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        trainer = Trainer(run, model, optimizer, _step, backend=_cpu(run), grad_accum=grad_accum)
        trainer.fit(_loader(x, y, batch_size), epochs=1)
        run.finish()
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    large = final_weights(batch_size=32, grad_accum=1)
    accumulated = final_weights(batch_size=16, grad_accum=2)
    assert torch.allclose(large, accumulated, atol=1e-5)


def test_trainer_resumes_from_its_checkpoint(store, monkeypatch):
    x, y = _data()
    run = tt.init(project="p", argv=[])
    model = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    Trainer(run, model, optimizer, _step, backend=_cpu(run), log_every=1).fit(
        _loader(x, y), epochs=2
    )
    weights = [p.detach().clone() for p in model.parameters()]
    run.finish(status="failed")

    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    time.sleep(0.05)
    resumed_run = tt.init(project="p", argv=[])
    fresh = _model(seed=123)
    fresh_optimizer = torch.optim.SGD(fresh.parameters(), lr=0.05, momentum=0.9)
    trainer = Trainer(resumed_run, fresh, fresh_optimizer, _step, backend=_cpu(resumed_run),
                      log_every=1)  # fmt: skip
    assert (trainer.epoch, trainer.step) == (2, 16)
    assert all(torch.equal(a, b) for a, b in zip(fresh.parameters(), weights, strict=True))
    assert "momentum_buffer" in next(iter(fresh_optimizer.state.values()))
    result = trainer.fit(_loader(x, y), epochs=3)
    resumed_run.finish()
    assert result["epochs"] == 3 and result["steps"] == 24, "only the missing epoch is trained"
    steps = [s for s, _, _ in RunReader(run.dir).series()["train/loss"]]
    assert steps == list(range(24)), "one continuous series across the resume"


def test_early_stopping_after_patience_epochs_without_improvement(store):
    run = tt.init(project="p", argv=[])
    model = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    def constant_eval(model, batch, ctx):
        return torch.tensor(1.0)

    trainer = Trainer(run, model, optimizer, _step, eval_step=constant_eval, backend=_cpu(run),
                      patience=2)  # fmt: skip
    result = trainer.fit(_loader(*_data(64)), _loader(*_data(32, seed=1)), epochs=20)
    run.finish()
    assert result["stopped_early"] and result["epochs"] == 3, "one best epoch, then two stale"
    assert "early_stop" in [e["type"] for e in RunReader(run.dir).events()]


def test_step_may_return_a_dict_and_callbacks_fire(store):
    seen = {"epochs": 0, "steps": 0, "evals": 0, "checkpoints": 0, "epoch_ends": []}

    class Counter(Callback):
        def on_epoch_start(self, ctx):
            seen["epochs"] += 1

        def on_step_end(self, ctx):
            seen["steps"] += 1

        def on_eval_end(self, ctx):
            seen["evals"] += 1
            assert "val/loss" in ctx["metrics"]

        def on_epoch_end(self, ctx):
            # After the epoch's evaluation and before its checkpoint.
            seen["epoch_ends"].append((ctx["step"], seen["evals"], seen["checkpoints"]))
            assert "val/loss" in ctx["metrics"]

        def on_checkpoint(self, ctx):
            seen["checkpoints"] += 1

    def step(model, batch, ctx):
        x, y = batch
        error = model(x) - y
        return {"loss": error.pow(2).mean(), "mae": error.abs().mean()}

    run = tt.init(project="p", argv=[])
    model = _model()
    trainer = Trainer(run, model, torch.optim.SGD(model.parameters(), lr=0.05), step,
                      backend=_cpu(run), log_every=1, callbacks=[Counter()])  # fmt: skip
    trainer.fit(_loader(*_data(64)), _loader(*_data(32, seed=1)), epochs=2)
    run.finish()
    assert seen.pop("epoch_ends") == [(2, 1, 0), (4, 2, 1)]
    assert seen == {"epochs": 2, "steps": 4, "evals": 2, "checkpoints": 2}
    series = RunReader(run.dir).series()
    assert "train/mae" in series and "val/mae" in series


def test_amp_request_on_a_backend_without_it_is_recorded_not_ignored(store):
    run = tt.init(project="p", argv=[])
    backend = _cpu(run)
    backend.capabilities = {"amp": False}
    model = _model()
    trainer = Trainer(run, model, torch.optim.SGD(model.parameters(), lr=0.05), _step,
                      backend=backend, amp=True)  # fmt: skip
    assert trainer.autocast_type is None
    trainer.fit(_loader(*_data(64)), epochs=1)
    run.finish()
    assert "amp_unavailable" in [e["type"] for e in RunReader(run.dir).events()]


def test_optimizer_that_does_not_hold_the_models_parameters_is_refused(store):
    """Guards against the DirectML trap: `.to(device)` there replaces the parameters,
    so an optimizer built beforehand trains nothing and no error is ever raised."""
    run = tt.init(project="p", argv=[])
    model = _model()
    stale = torch.optim.SGD(_model().parameters(), lr=0.05)  # parameters of another module
    with pytest.raises(ValueError, match="does not reference this model's parameters"):
        Trainer(run, model, stale, _step, backend=_cpu(run))
    run.finish()


def test_optimizer_factory_is_called_after_the_model_is_on_the_device(store):
    run = tt.init(project="p", argv=[])
    model = _model()
    before = [p.detach().clone() for p in model.parameters()]
    trainer = Trainer(
        run, model, lambda params: torch.optim.SGD(params, lr=0.05), _step, backend=_cpu(run)
    )
    trainer.fit(_loader(*_data(64)), epochs=1)
    run.finish()
    assert isinstance(trainer.optimizer, torch.optim.SGD)
    changed = [not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True)]
    assert all(changed), "training must actually change the weights"


def test_stop_request_ends_training_between_steps(store):
    run = tt.init(project="p", argv=[])
    model = _model()

    class StopAfterThree(Callback):
        def on_step_end(self, ctx):
            if ctx["step"] == 3:
                run.paths.stop_file.touch()
                run._stop_checked_at = 0.0  # do not wait for the rate limit in a test

    trainer = Trainer(run, model, torch.optim.SGD(model.parameters(), lr=0.05), _step,
                      backend=_cpu(run), callbacks=[StopAfterThree()])  # fmt: skip
    result = trainer.fit(_loader(*_data()), epochs=5)
    run.finish()
    assert result["stop_requested"] and result["steps"] == 3 and result["epochs"] == 0
    assert RunReader(run.dir).state() == "stopped"


# --- ONNX export -----------------------------------------------------------


def test_onnx_export_records_a_passing_fidelity_check(store):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from training_tracker.torch.export import export_onnx

    run = tt.init(project="p", argv=[])
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 10))
    fidelity = export_onnx(run, model, torch.randn(4, 8), name="clf.onnx")
    run.finish()

    assert fidelity["checked"] and fidelity["passed"]
    (output,) = fidelity["outputs"]
    assert output["cosine"] > 0.9999 and output["top"]["top1"] == 1.0
    reader = RunReader(run.dir)
    files = {a["file"]: a["kind"] for a in reader.artifacts()}
    assert files == {"clf.onnx": "model", "clf.onnx.fidelity.json": "data"}
    events = {e["type"]: e for e in reader.events()}
    assert events["onnx_export"]["passed"] is True and "onnx_fidelity_failed" not in events


def test_fidelity_check_fails_for_a_model_that_computes_something_else(store):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from training_tracker.torch.export import check_fidelity, export_onnx

    run = tt.init(project="p", argv=[])
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 10))
    example = torch.randn(4, 8)
    export_onnx(run, model, example, name="clf.onnx")
    path = run.paths.artifacts_dir / "clf.onnx"

    torch.manual_seed(1)
    different = torch.nn.Sequential(
        torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 10)
    )
    fidelity = check_fidelity(different, path, example)
    run.finish()
    assert fidelity["checked"] and fidelity["passed"] is False
    assert fidelity["outputs"][0]["cosine"] < 0.999


@pytest.mark.parametrize("works", [True, False, "fails at its step"])
def test_float16_autocast_is_used_only_with_a_working_gradient_scaler(
    store, monkeypatch, capsys, works
):
    from training_tracker.backends.mps import MpsBackend

    real = torch.amp.GradScaler
    asked = []

    def make(name):
        asked.append(name)
        if not works:
            raise RuntimeError("no float64 on this device")
        scaler = real("cpu")
        if works is not True:
            # A scaler that constructs and then cannot unscale, as on a device with no float64.
            def unscale(optimizer):
                raise RuntimeError("no float64 on this device")

            scaler.unscale_ = unscale
        return scaler

    monkeypatch.setattr(torch.amp, "GradScaler", make)
    run = tt.init(project="p", argv=[])
    backend = _cpu(run)
    backend.name, backend._backend, backend.capabilities = "mps", MpsBackend(), {"amp": True}
    model = _model()
    # Made with gradients switched off, as a script might: the check still needs them.
    with torch.no_grad():
        trainer = Trainer(run, model, torch.optim.SGD(model.parameters(), lr=0.05), _step,
                          backend=backend, amp=True)  # fmt: skip
    run.finish()
    events = [e for e in RunReader(run.dir).events() if e["type"] == "amp_unavailable"]
    assert asked and set(asked) == {"mps"}
    if works is True:
        assert trainer.autocast_type == "mps" and trainer.scaler is not None and not events
    else:
        # Float16 without a scaler lets small gradients round to zero: full precision instead.
        assert trainer.autocast_type is None and trainer.scaler is None
        assert events and "float64" in events[0]["grad_scaler_reason"]
        assert "mixed precision is off" in capsys.readouterr().err
