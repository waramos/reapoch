"""The Trainer declares its monitored metric as the primary one."""

from __future__ import annotations

import pytest
from trainer_support import make_trainer

pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402


@pytest.mark.parametrize(
    ("monitor", "mode", "split"),
    [("val/loss", "min", "val"), ("val/dice", "max", "val"), ("score", "max", None)],
)
def test_trainer_declares_its_monitor_and_mode(store, monitor, mode, split):
    run = tt.init(project="p", argv=[])
    make_trainer(run, monitor=monitor, mode=mode)
    run.finish()
    from training_tracker.store import RunReader

    found = RunReader(run.dir).declarations()
    assert found["primary"] == monitor
    assert found["metrics"][monitor]["direction"] == mode
    assert found["metrics"][monitor]["split"] == split
    assert found["metrics"][monitor]["source"] == "declared"


def test_a_backend_handed_to_the_trainer_is_the_one_the_run_records(store):
    import torch

    from training_tracker.store import RunReader
    from training_tracker.torch import select_device
    from training_tracker.trainer import Trainer

    run = tt.init(project="p", argv=[])
    chosen = select_device(None, backend="cpu", probe=False)  # before, and without, the run
    assert RunReader(run.dir).provenance().get("backend") is None

    def build():
        return Trainer(
            run,
            torch.nn.Linear(1, 1),
            lambda p: torch.optim.SGD(p, lr=1.0),
            lambda model, batch, ctx: model(batch).mean(),
            backend=chosen,
        )

    build()
    recorded = RunReader(run.dir).provenance()
    assert recorded["backend"]["backend"] == "cpu" and run._backend_name == "cpu"
    assert run._timer.sync is not None
    # Handed over again, it is not recorded as a change.
    build()
    assert RunReader(run.dir).provenance().get("backend_history") in (None, [])
    assert "backend_changed" not in [e["type"] for e in RunReader(run.dir).events()]
    run.finish()


def test_a_backend_handed_over_is_watched_and_its_fallback_recorded(store):
    import dataclasses

    from training_tracker import torch as tt_torch
    from training_tracker.store import RunReader

    run = tt.init(project="p", argv=[])
    chosen = tt_torch.select_device(None, backend="cpu", probe=False)
    handed = dataclasses.replace(chosen, name="directml", fallback_from="rocm")
    tt_torch.register_backend(run, handed)
    assert run in tt_torch._fallback_seen
    events = [e for e in RunReader(run.dir).events() if e["type"] == "backend_fallback"]
    assert [(e["requested"], e["used"]) for e in events] == [("rocm", "directml")]
    run.finish()
