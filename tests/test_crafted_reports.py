"""Reports and log entries of crafted runs: a value of the wrong type is not recorded.

`tt report` and `tt log-entry` read nearly every file of a run, and a run brought in by
`tt import` or `tt pull` can hold any JSON. Each case is a store with a run of this
machine's own and one imported from a bundle whose files hold such values. Both commands
must write their documents, and show what they cannot read as a dash or as not recorded.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
from crafted_support import CRAFTED, GOOD, HUGE, lines, two_runs

from training_tracker.launcher import cli
from training_tracker.paths import runs_dir

# One profiled step whose parts are each a float, and whose sum in milliseconds is not.
HUGE_STEP = {
    "step": 1,
    "t": 1.0,
    "total": 3e305,
    "data": 1e305,
    "phases": {"compute": 1e305},
    "other": 1e305,
    "synced": True,
    "session": 0,
}

# Half of a surrogate pair: JSON can hold one, and UTF-8 cannot encode it.
LONE_SURROGATE = "a\ud800b"

REPORT_CASES: dict[str, dict[str, Any]] = {
    "event_times_of_other_types": {
        "events.jsonl": lines(
            {"type": "run_start", "t": "x"},
            {"type": "note", "t": None, "n": 1},
            {"type": "note", "t": [1], "n": 2},
            {"type": "note", "t": HUGE, "n": 3},
            '{"type": "note", "t": 1e309, "n": 4}',
            {"type": "note", "t": 100.0, "n": 5},
            {"type": "note", "t": 105.0, "n": 6},
        )
    },
    "samples_of_other_types": {
        "metrics/system.jsonl": lines(
            {"t": "x", "m": {"gpu/util": 10.0}},
            {"t": 1.0, "m": 7},
            {"t": [1], "m": {"gpu/util": 20.0}},
            {"t": 2.0, "m": {"gpu/util": HUGE, "gpu/power_w": "x"}},
            {"t": 3.0, "m": {"gpu/util": 50.0}},
            {"t": 4.0, "m": {"gpu/util": 60.0}},
        )
    },
    "sample_time_too_large": {
        "metrics/system.jsonl": lines(
            {"t": HUGE, "m": {"gpu/util": 10.0}},
            {"t": 1.0, "m": {"gpu/util": 50.0}},
            {"t": 2.0, "m": {"gpu/util": 60.0}},
        )
    },
    "sample_times_too_far_apart": {
        "metrics/system.jsonl": lines(
            {"t": 0.0, "m": {"gpu/util": 10.0}},
            {"t": -1.7e308, "m": {"gpu/util": 20.0}},
            {"t": 1.7e308, "m": {"gpu/util": 30.0}},
        )
    },
    "metric_step_too_large": {
        "metrics/scalars.jsonl": lines(
            {"step": 1, "t": 1.0, "m": {"loss": 1.0}},
            {"step": HUGE, "t": 2.0, "m": {"loss": 0.7}},
            {"step": 2, "t": 3.0, "m": {"loss": 0.5}},
        )
    },
    "metric_values_too_far_apart": {
        "metrics/scalars.jsonl": lines(
            {"step": 1, "t": 1.0, "m": {"loss": -1.7e308}},
            {"step": 2, "t": 2.0, "m": {"loss": 1.7e308}},
        )
    },
    "metric_values_too_close": {
        "metrics/scalars.jsonl": lines(
            {"step": 1, "t": 1.0, "m": {"loss": 0.0}},
            {"step": 2, "t": 2.0, "m": {"loss": 1e-323}},
        )
    },
    "duration_infinite": {
        "status.json": {"state": "finished", "started_at": -1e308, "ended_at": 1e308}
    },
    "step_time_too_large_to_add_up": {"metrics/timing.jsonl": lines(HUGE_STEP)},
    "text_utf_8_cannot_encode": {"run.json": {"name": LONE_SURROGATE}},
}


def _report(store: Path, tmp_path: Path, capsys, *runs: str) -> tuple[str, str]:
    """Writes the report of these runs, checks that nothing failed, and returns both texts."""
    assert cli.main(["report", *runs, "-o", str(tmp_path / "report")]) == 0
    out, err = capsys.readouterr()
    assert "unexpected error" not in err
    assert not (store / "crashes").exists()
    html_path, md_path = out.splitlines()
    return Path(html_path).read_text(encoding="utf-8"), Path(md_path).read_text(encoding="utf-8")


@pytest.mark.parametrize("case", REPORT_CASES)
@pytest.mark.parametrize("runs", [(GOOD, CRAFTED), (CRAFTED,)], ids=["both", "alone"])
def test_report_reads_what_it_can(store, tmp_path, capsys, case, runs):
    two_runs(store, tmp_path, REPORT_CASES[case])
    html, md = _report(store, tmp_path, capsys, *runs)
    assert CRAFTED in html and CRAFTED in md
    # No chart is drawn at coordinates that are not numbers, as one scaled to an infinite
    # span would be.
    assert not re.search(r'="[^"]*\bnan\b', html)


def _event_row(t: str, kind: str, fields: str) -> str:
    return f'<td class="k">{t}</td><td class="k">{kind}</td><td class="v">{fields}</td>'


def test_an_event_whose_time_is_not_a_number_is_listed_with_a_dash(store, tmp_path, capsys):
    two_runs(store, tmp_path, REPORT_CASES["event_times_of_other_types"])
    html, _ = _report(store, tmp_path, capsys, CRAFTED)
    for n in range(1, 5):
        assert _event_row("—", "note", f"n={n}") in html
    # The first event's time cannot be read either: the others count from the first that can.
    assert _event_row("0 s", "note", "n=5") in html
    assert _event_row("5 s", "note", "n=6") in html


def test_an_event_further_from_the_first_than_a_float_holds_is_listed_with_a_dash(
    store, tmp_path, capsys
):
    events = lines({"type": "run_start", "t": -1.7e308}, {"type": "oom", "t": 1.7e308})
    two_runs(store, tmp_path, {"events.jsonl": events})
    html, _ = _report(store, tmp_path, capsys, CRAFTED)
    assert _event_row("—", "oom", "") in html


@pytest.mark.parametrize(
    ("case", "chart"),
    [
        ("samples_of_other_types", 'aria-label="gpu/util (0000-bad0 crafted)"'),
        ("sample_time_too_large", 'aria-label="gpu/util (0000-bad0 crafted)"'),
        ("metric_step_too_large", 'aria-label="loss"'),
        ("metric_values_too_close", 'aria-label="loss"'),
    ],
)
def test_a_chart_draws_the_points_it_can_read(store, tmp_path, capsys, case, chart):
    two_runs(store, tmp_path, REPORT_CASES[case])
    html, _ = _report(store, tmp_path, capsys, CRAFTED)
    assert chart in html


@pytest.mark.parametrize(
    ("case", "left_out"),
    [
        ("metric_values_too_far_apart", 'aria-label="loss"'),
        ("sample_times_too_far_apart", "<h2>System telemetry</h2>"),
    ],
)
def test_values_further_apart_than_a_float_holds_are_not_charted(
    store, tmp_path, capsys, case, left_out
):
    two_runs(store, tmp_path, REPORT_CASES[case])
    html, _ = _report(store, tmp_path, capsys, CRAFTED)
    assert left_out not in html


def test_an_infinite_duration_is_not_recorded(store, tmp_path, capsys):
    two_runs(store, tmp_path, REPORT_CASES["duration_infinite"])
    _, md = _report(store, tmp_path, capsys, CRAFTED)
    row = next(line for line in md.splitlines() if line.startswith(f"| {CRAFTED} |"))
    assert row.split(" | ")[6] == "—"


LOG_CASES: dict[str, dict[str, Any]] = {
    "question_not_text": {"run.json": {"question": [1]}},
    "prediction_not_text": {"run.json": {"prediction": {"x": 1}}},
    "commit_number": {"provenance.json": {"code": {"commit": 7, "dirty": True}}},
    "commit_too_large": {"provenance.json": {"code": {"commit": HUGE}}},
    "commit_true": {"provenance.json": {"code": {"commit": True}}},
    "commit_object": {"provenance.json": {"code": {"commit": {"x": 1}}}},
    "seed_list": {"provenance.json": {"seed": [1]}},
    "command_number": {"provenance.json": {"command": 7}},
    "argv_number": {"provenance.json": {"command": {"argv": 7}}},
    "config_sources_list": {"provenance.json": {"config_sources": [1]}},
    "overrides_list": {"provenance.json": {"config_sources": {"overrides": [1]}}},
    "duration_infinite": REPORT_CASES["duration_infinite"],
    "text_utf_8_cannot_encode": {"run.json": {"question": LONE_SURROGATE}},
}


def _log_entry(store: Path, tmp_path: Path, capsys, *args: str) -> Path:
    """Writes a log entry, checks that nothing failed, and returns its path."""
    assert cli.main(["log-entry", *args, "-o", str(tmp_path / "log")]) == 0
    out, err = capsys.readouterr()
    assert "unexpected error" not in err
    assert not (store / "crashes").exists()
    return Path(out.strip())


@pytest.mark.parametrize("case", LOG_CASES)
def test_log_entry_reads_what_it_can(store, tmp_path, capsys, case):
    two_runs(store, tmp_path, LOG_CASES[case])
    path = _log_entry(store, tmp_path, capsys, CRAFTED, "--baseline", GOOD)
    assert f"**Run:** `{CRAFTED}`" in path.read_text(encoding="utf-8")


def test_what_is_not_text_or_an_object_is_not_recorded_in_the_log_entry(store, tmp_path, capsys):
    run = {"question": [1], "prediction": {"x": 1}}
    provenance = {"code": {"commit": [1], "dirty": True}, "seed": [1], "command": {"argv": 7}}
    provenance["config_sources"] = {"overrides": [1]}
    two_runs(store, tmp_path, {"run.json": run, "provenance.json": provenance})
    text = _log_entry(store, tmp_path, capsys, CRAFTED).read_text(encoding="utf-8")
    assert "## Question\n\n<state the question this run answers>\n" in text
    assert "_No prediction was recorded before this run." in text
    assert "**Commit:** `none (uncommitted changes)`" in text
    assert "**Seed:** `not recorded`" in text
    assert "```\n(command not recorded)\n```" in text
    assert "or mattered: none overridden" in text


def test_a_launch_command_that_is_not_a_list_gives_way_to_the_recorded_one(store, tmp_path, capsys):
    """`tt import` and `tt pull` move a run's command aside; a damaged local record can hold any."""
    two_runs(store, tmp_path, {"provenance.json": {"command": {"argv": ["python", "train.py"]}}})
    launch = runs_dir(store) / CRAFTED / "launch.json"
    launch.write_text(json.dumps({"imported": True, "command": 7}), encoding="utf-8")
    text = _log_entry(store, tmp_path, capsys, CRAFTED).read_text(encoding="utf-8")
    assert "```\npython train.py\n```" in text


@pytest.mark.parametrize(
    "name", [HUGE, [1], "n" * 300], ids=["number_too_large", "list", "too_long_for_a_file"]
)
def test_a_log_entry_is_named_after_the_run_when_its_name_cannot_name_a_file(
    store, tmp_path, capsys, name
):
    two_runs(store, tmp_path, {"run.json": {"name": name, "created": 1e9}})
    path = _log_entry(store, tmp_path, capsys, CRAFTED)
    day = datetime.fromtimestamp(1e9).date().isoformat()
    assert path.name == f"{day}-{CRAFTED}.md"
    # A name that is text still titles the entry, however long it is.
    title = name if isinstance(name, str) else CRAFTED
    assert path.read_text(encoding="utf-8").splitlines()[0] == f"# {day} — {title}"


@pytest.mark.parametrize(
    "created",
    [HUGE, float("inf"), float("nan"), 1e17, -1e12, True],
    ids=["too_large", "infinite", "nan", "past_year_9999", "before_year_1", "true"],
)
def test_a_creation_time_that_names_no_date_dates_the_entry_today(store, tmp_path, capsys, created):
    two_runs(store, tmp_path, {"run.json": {"created": created}})
    before = date.today()
    path = _log_entry(store, tmp_path, capsys, CRAFTED)
    days = {before.isoformat(), date.today().isoformat()}
    assert path.name[:10] in days
    assert path.read_text(encoding="utf-8").splitlines()[0][2:12] in days


def test_text_utf_8_cannot_encode_is_written_as_a_question_mark(store, tmp_path, capsys):
    two_runs(store, tmp_path, {"run.json": {"name": LONE_SURROGATE, "created": 1e9}})
    html, md = _report(store, tmp_path, capsys, GOOD, CRAFTED)
    assert "0000-bad0 a?b" in html and "| a?b |" in md
    path = _log_entry(store, tmp_path, capsys, CRAFTED)
    day = datetime.fromtimestamp(1e9).date().isoformat()
    assert path.name == f"{day}-a-b.md"
    assert path.read_text(encoding="utf-8").splitlines()[0] == f"# {day} — a?b"
