"""Step and epoch stop semantics inside the optional PyTorch Trainer."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402
from training_tracker.sdk.callbacks import Callback  # noqa: E402
from training_tracker.store import RunReader  # noqa: E402
from training_tracker.store.control import cancel_stop, request_stop  # noqa: E402
from training_tracker.torch import select_device  # noqa: E402
from training_tracker.trainer import Trainer  # noqa: E402


def make_trainer(run, **kwargs):
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    return Trainer(
        run,
        model,
        lambda p: torch.optim.SGD(p, lr=1.0),
        lambda model, batch, ctx: model(batch).mean(),
        backend=select_device(run, backend="cpu", probe=False),
        **kwargs,
    )


def test_epoch_stop_evaluates_when_due_forces_checkpoint_and_resumes(store, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("training_tracker.sdk.run.time.monotonic", lambda: clock[0])

    run = tt.init(project="p", argv=[])

    class RequestEpochAtStepTwo(Callback):
        def on_step_end(self, ctx):
            if ctx["step"] == 2:
                request_stop(run.paths.stop_file, "epoch")
                clock[0] += 0.6

    train_batches = [torch.tensor([[1.0]]) for _ in range(3)]
    val_batches = [torch.tensor([[2.0]])]

    def eval_fn(model, batch, ctx):
        return model(batch).mean()

    trainer = make_trainer(
        run,
        checkpoint_every=4,
        eval_every=1,
        eval_step=eval_fn,
        callbacks=[RequestEpochAtStepTwo()],
    )
    result = trainer.fit(train_batches, val_batches, epochs=5)
    assert result["epochs"] == 1
    assert result["steps"] == 3
    assert result["stop_requested"] is True
    assert result["stop_kind"] == "epoch"
    assert "val/loss" in result["metrics"]
    assert run.checkpoints.latest_step() == 3
    run.finish()
    assert RunReader(run.dir).status()["state"] == "stopped"

    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    resumed_trainer = make_trainer(resumed, checkpoint_every=4, eval_every=1, eval_step=eval_fn)
    assert resumed_trainer.epoch == 1
    assert resumed_trainer.step == 3
    resumed_result = resumed_trainer.fit(train_batches, val_batches, epochs=5)
    assert resumed_result["epochs"] == 5
    assert resumed_result["steps"] == 15
    assert resumed_result["stop_requested"] is False
    assert resumed_result["stop_kind"] is None
    resumed.finish()
    assert RunReader(resumed.dir).status()["state"] == "finished"


def test_epoch_stop_skips_validation_when_eval_every_skips_epoch(store, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("training_tracker.sdk.run.time.monotonic", lambda: clock[0])

    run = tt.init(project="p", argv=[])
    eval_calls = 0

    def eval_fn(model, batch, ctx):
        nonlocal eval_calls
        eval_calls += 1
        return model(batch).mean()

    class RequestEpochOnFirstStep(Callback):
        def on_step_end(self, ctx):
            if ctx["step"] == 1:
                request_stop(run.paths.stop_file, "epoch")
                clock[0] += 0.6

    trainer = make_trainer(
        run,
        checkpoint_every=5,
        eval_every=3,
        eval_step=eval_fn,
        callbacks=[RequestEpochOnFirstStep()],
    )
    result = trainer.fit([torch.ones(1, 1), torch.ones(1, 1)], [torch.ones(1, 1)], epochs=5)
    assert eval_calls == 0
    assert result["metrics"] == {}
    assert result["epochs"] == 1
    assert result["steps"] == 2
    assert result["stop_requested"] is True
    assert result["stop_kind"] == "epoch"
    assert run.checkpoints.latest_step() == 2
    run.finish()


def test_step_stop_discards_gradients_logs_event_and_prints_repeated_steps(
    store, monkeypatch, capsys
):
    clock = [100.0]
    monkeypatch.setattr("training_tracker.sdk.run.time.monotonic", lambda: clock[0])

    run = tt.init(project="p", argv=[])

    class StopAtStepSeven(Callback):
        def on_step_end(self, ctx):
            if ctx["step"] == 7:
                request_stop(run.paths.stop_file, "step")
                clock[0] += 0.6

    batches = [torch.tensor([[float(i)]]) for i in range(1, 5)]
    trainer = make_trainer(
        run,
        grad_accum=2,
        checkpoint_every=1,
        callbacks=[StopAtStepSeven()],
    )
    capsys.readouterr()
    result = trainer.fit(batches, epochs=3)
    out_lines = [line for line in capsys.readouterr().out.splitlines() if "repeat" in line]

    assert result["epochs"] == 1
    assert result["steps"] == 7
    assert result["stop_requested"] is True
    assert result["stop_kind"] == "step"
    assert trainer.model.weight.grad is None
    assert run.checkpoints.latest_step() == 4
    assert len(out_lines) == 1
    assert "3 step(s)" in out_lines[0]

    run.finish()
    discarded = [e for e in RunReader(run.dir).events() if e["type"] == "stop_discarded"]
    assert len(discarded) == 1
    assert discarded[0]["steps"] == 3
    assert discarded[0]["checkpoint_step"] == 4


def test_trainer_cancelled_epoch_stop_finishes_all_epochs(store, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("training_tracker.sdk.run.time.monotonic", lambda: clock[0])

    run = tt.init(project="p", argv=[])

    class RequestThenCancel(Callback):
        def on_step_end(self, ctx):
            if ctx["step"] == 1:
                request_stop(run.paths.stop_file, "epoch")
                clock[0] += 0.6
                assert run.should_stop() is False
            elif ctx["step"] == 2:
                cancel_stop(run.paths.stop_file)
                clock[0] += 0.6

    trainer = make_trainer(run, callbacks=[RequestThenCancel()])
    result = trainer.fit([torch.ones(1, 1) for _ in range(3)], epochs=3)
    assert result["epochs"] == 3
    assert result["steps"] == 9
    assert result["stop_requested"] is False
    assert result["stop_kind"] is None
    run.finish()
    reader = RunReader(run.dir)
    assert reader.status()["state"] == "finished"
    assert "stop_cancelled" in [e["type"] for e in reader.events()]
