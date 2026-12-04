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


ABORTED = [
    ("run_start", 10),
    ("run_end", 20),
    # An hour later a resume did not finish starting; under the launcher it writes no
    # `run_end` of its own, without it it does.
    ("resume", 3620),
    ("resume_aborted", 3621),
]


@pytest.mark.parametrize(
    "events,expected",
    [
        (ABORTED, [(10, 20)]),
        ([*ABORTED, ("run_end", 3622)], [(10, 20)]),
        ([*ABORTED, ("resume", 4000), ("run_end", 4030)], [(10, 20), (4000, 4030)]),
        (
            [*ABORTED, ("run_end", 3622), ("resume", 4000), ("run_end", 4030)],
            [(10, 20), (4000, 4030)],
        ),
    ],
)
def test_a_resume_that_was_withdrawn_is_no_stretch_of_training(events, expected):
    from training_tracker.store.energy import training_stages

    reader = SimpleNamespace(
        events=lambda: [{"type": kind, "t": stamp} for kind, stamp in events],
        state=lambda: "failed",
    )
    assert training_stages(reader) == expected
    assert training_duration(reader, 5000) == sum(end - start for start, end in expected)
