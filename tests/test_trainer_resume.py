"""Accumulation and epoch-boundary checkpoint continuity on CPU."""

from __future__ import annotations

import random
import sys
from types import SimpleNamespace

import pytest
from trainer_support import make_trainer

torch = pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402
from training_tracker.sdk.callbacks import Callback  # noqa: E402
from training_tracker.store import RunReader  # noqa: E402
from training_tracker.torch import load_checkpoint, save_checkpoint  # noqa: E402
from training_tracker.trainer import Trainer  # noqa: E402


@pytest.mark.parametrize("count", [1, 2, 3, 5, 6, 7, 8])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("scaled", [False, True])
def test_short_accumulation_uses_the_mean_of_actual_batches(store, count, stream, scaled):
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run, grad_accum=4, max_grad_norm=100.0)
    if scaled:
        trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    batches = [torch.tensor([[float(value)]]) for value in range(1, count + 1)]
    trainer.fit(iter(batches) if stream else batches)
    expected = -sum(
        sum(range(start, min(start + 4, count + 1))) / min(4, count + 1 - start)
        for start in range(1, count + 1, 4)
    )
    assert trainer.model.weight.item() == pytest.approx(expected)
    run.finish()


@pytest.mark.parametrize("scaled", [False, True])
def test_callbacks_see_the_true_gradient_and_the_step_takes_it_clipped(store, scaled):
    run = tt.init(project="p", argv=[])
    seen = []

    class Watch(Callback):
        def on_before_optimizer_step(self, ctx):
            seen.append(ctx["trainer"].model.weight.grad.item())

    trainer = make_trainer(run, max_grad_norm=0.5, callbacks=[Watch()])
    if scaled:
        trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    trainer.fit([torch.tensor([[3.0]])])
    assert seen == [3.0]
    assert trainer.model.weight.item() == pytest.approx(-0.5, rel=1e-5)
    run.finish()


def test_stop_discards_pending_gradients_without_saving_an_incomplete_epoch(store):
    run = tt.init(project="p", argv=[])

    class StopAfterFive(Callback):
        def on_step_end(self, ctx):
            if ctx["step"] == 5:
                run.paths.stop_file.touch()
                run._stop_checked_at = 0.0

    trainer = make_trainer(run, grad_accum=4, callbacks=[StopAfterFive()])
    result = trainer.fit([torch.tensor([[float(i)]]) for i in range(1, 9)])
    assert result["stop_requested"] and result["epochs"] == 0
    assert trainer.model.weight.item() == pytest.approx(-2.5)
    assert trainer.model.weight.grad is None
    assert run.checkpoints.latest() is None
    run.finish()


@pytest.mark.parametrize("saved_epochs", [2, 3])
def test_patience_carries_over_resume_including_an_exhausted_budget(
    store, monkeypatch, saved_epochs
):
    options = {"patience": 2, "eval_step": lambda model, batch, ctx: torch.tensor(1.0)}
    batches = [torch.ones(1, 1)]
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run, **options)
    trainer.fit(batches, batches, epochs=saved_epochs)
    run.finish(status="failed")
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    trainer = make_trainer(resumed, **options)
    assert trainer._stale_epochs == saved_epochs - 1
    result = trainer.fit(batches, batches, epochs=10)
    assert result["stopped_early"] and result["epochs"] == 3
    assert result["steps"] == 3
    resumed.finish()


def test_early_stopping_saves_the_epoch_it_stops_at(store):
    options = {"patience": 1, "eval_step": lambda model, batch, ctx: torch.tensor(1.0)}
    batches = [torch.ones(1, 1)]
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run, checkpoint_every=10, **options)
    result = trainer.fit(batches, batches, epochs=100)
    assert result["stopped_early"] and result["epochs"] == 2
    saved = [entry["step"] for entry in RunReader(run.paths.root).checkpoints()]
    assert saved == [2]
    run.finish()


def test_scaler_state_carries_over_trainer_resume(store, monkeypatch):
    original_resume = Trainer._resume

    def resume_with_cpu_scaler(self):
        self.scaler = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=1)
        original_resume(self)

    monkeypatch.setattr(Trainer, "_resume", resume_with_cpu_scaler)
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run)
    trainer.fit([torch.ones(1, 1)])
    expected = trainer.scaler.state_dict()
    assert expected["scale"] == 16.0
    assert load_checkpoint(run.checkpoints.latest())["scaler"] == expected
    run.finish(status="failed")
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    assert make_trainer(resumed).scaler.state_dict() == expected
    resumed.finish()


def test_checkpoint_without_new_state_keys_still_resumes(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run)
    path = save_checkpoint(
        run,
        2,
        trainer.model,
        trainer.optimizer,
        capture_rng=False,
        epoch=1,
        best=0.5,
    )
    state = load_checkpoint(path)
    assert not {"rng_state", "scaler", "stale_epochs"} & state.keys()
    run.finish(status="failed")
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    restored = make_trainer(resumed)
    assert (restored.epoch, restored.step, restored.best, restored._stale_epochs) == (1, 2, 0.5, 0)
    assert restored.fit([torch.ones(1, 1)], epochs=2)["epochs"] == 2
    resumed.finish()


def test_checkpoint_restores_global_generators_without_unsafe_pickle(store):
    numpy = pytest.importorskip("numpy")
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run)
    random.seed(71)
    torch.manual_seed(71)
    numpy.random.seed(71)
    path = save_checkpoint(run, 0, trainer.model)
    expected = (random.random(), torch.rand(3), numpy.random.random(3))
    load_checkpoint(path, restore_rng=True)
    assert random.random() == expected[0]
    assert torch.equal(torch.rand(3), expected[1])
    assert numpy.array_equal(numpy.random.random(3), expected[2])
    before = torch.get_rng_state().clone()
    load_checkpoint(path)
    assert torch.equal(before, torch.get_rng_state()), "inspection must not reset generators"
    run.finish()


def test_checkpoint_does_not_import_numpy_to_capture_generators(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run)
    monkeypatch.delitem(sys.modules, "numpy", raising=False)
    path = save_checkpoint(run, 0, trainer.model)
    assert "numpy" not in sys.modules
    assert "numpy" not in load_checkpoint(path)["rng_state"]
    run.finish()


def test_accelerator_generator_states_round_trip_when_supported(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run)
    saved = [torch.tensor([1, 2], dtype=torch.uint8), torch.tensor([3, 4], dtype=torch.uint8)]
    restored = {}
    fake = SimpleNamespace(
        is_available=lambda: True,
        get_rng_state=lambda index: saved[index],
        device_count=lambda: 2,
        set_rng_state=lambda state, index: restored.update({index: state}),
    )
    monkeypatch.setattr(torch, "xpu", fake, raising=False)
    # CPU models must not initialise XPU merely to save a checkpoint.
    model = SimpleNamespace(
        state_dict=trainer.model.state_dict,
        parameters=lambda: iter([SimpleNamespace(device=SimpleNamespace(type="xpu"))]),
        buffers=lambda: iter([]),
    )
    path = save_checkpoint(run, 0, model)
    load_checkpoint(path, restore_rng=True)
    assert all(torch.equal(restored[i], value) for i, value in enumerate(saved))
    run.finish()


def test_resume_reproduces_global_rng_shuffle_at_an_epoch_boundary(store, monkeypatch):
    def loader():
        return torch.utils.data.DataLoader(
            torch.arange(1.0, 10.0).reshape(-1, 1), batch_size=2, shuffle=True
        )

    def noisy_step(model, batch, ctx):
        return model(batch).mean() * (random.random() + torch.rand(()))

    reference = tt.init(project="p", argv=[])
    uninterrupted = make_trainer(reference)
    uninterrupted.training_step = noisy_step
    random.seed(71)
    torch.manual_seed(71)
    uninterrupted.fit(loader(), epochs=3)
    expected = uninterrupted.model.weight.detach().clone()
    reference.finish()

    run = tt.init(project="p", argv=[])
    first = make_trainer(run)
    first.training_step = noisy_step
    random.seed(71)
    torch.manual_seed(71)
    first.fit(loader(), epochs=1)
    run.finish(status="failed")
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    second = make_trainer(resumed)
    second.training_step = noisy_step
    second.fit(loader(), epochs=3)
    assert torch.equal(second.model.weight, expected)
    resumed.finish()
