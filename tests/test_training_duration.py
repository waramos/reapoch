from types import SimpleNamespace

import pytest

from training_tracker.store.summary import training_duration


@pytest.mark.parametrize(
    "events,state,expected",
    [
        ([("run_start", 10), ("run_end", 20), ("resume", 100), ("run_end", 120)], "finished", 30),
        ([], "finished", 110),
        ([("run_start", 10), ("resume", 100), ("run_end", 120)], "finished", 110),
        ([("run_start", 10), ("run_end", 20), ("resume", 100)], "running", 40),
        ([("run_start", 10)], "stale", 110),
    ],
)
def test_training_stretches(events, state, expected, monkeypatch):
    monkeypatch.setattr("training_tracker.store.summary.time.time", lambda: 130)
    reader = SimpleNamespace(
        events=lambda: [{"type": kind, "t": stamp} for kind, stamp in events],
        state=lambda: state,
    )
    assert training_duration(reader, 110) == expected
