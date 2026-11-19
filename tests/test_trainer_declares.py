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
