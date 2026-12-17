"""Tests for the static report and the experiment-log draft."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import pytest

import training_tracker as tt
from training_tracker.report import _free_path, write_log_entry, write_report
from training_tracker.report.common import fmt_duration, nice_ticks
from training_tracker.report.svg import Series, line_chart, stacked_bars
from training_tracker.report.text import log_filename
from training_tracker.store import RunReader


def make_run(monkeypatch, tmp_path, name, losses, **init_kwargs):
    monkeypatch.setenv("TT_HOME", str(tmp_path / "home"))
    for var in ("TT_RUN_DIR", "TT_RESUME", "TT_RESUME_FROM", "TT_SUPERVISED", "TT_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    init_kwargs.setdefault("argv", [])
    run = tt.init(project="demo", name=name, config={"lr": 0.1, "layers": 2}, **init_kwargs)
    for step, loss in enumerate(losses):
        run.log({"train/loss": loss, "acc": 1 - loss}, step=step)
    run.finish()
    return RunReader(run.dir)


def read(path):
    return path.read_text(encoding="utf-8")


def test_single_run_report(monkeypatch, tmp_path):
    reader = make_run(monkeypatch, tmp_path, "alpha", [1.0, 0.8, 0.6, 0.5])
    html_path, md_path = write_report([reader], tmp_path / "out")
    html, md = read(html_path), read(md_path)
    assert html_path.suffix == ".html" and md_path.suffix == ".md"
    assert "<svg" in html and "alpha" in html and "train/loss" in html
    assert "<script" not in html
    assert any(line.startswith("| train/loss |") for line in md.splitlines())


def test_two_run_report_marks_differences(monkeypatch, tmp_path):
    account = "report-privacy-account-7f3b"
    home = tmp_path / "report-privacy-home-7f3b"
    home.mkdir()
    for key in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        monkeypatch.setenv(key, account)
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(home))
    monkeypatch.chdir(home)
    a = make_run(monkeypatch, tmp_path, "run-a", [1.0, 0.8, 0.6])
    b = make_run(monkeypatch, tmp_path, "run-b", [1.0, 0.7, 0.4], argv=["lr=0.5"])
    assert a.provenance()["local"]["user"] == account
    assert a.provenance()["local"]["cwd"] == str(home)
    html_path, md_path = write_report([a, b], tmp_path / "out")
    html, md = read(html_path), read(md_path)
    assert "run-a" in html and "run-b" in html
    assert "train/loss" in html and "<svg" in html and "<script" not in html
    assert "What differs: config" in html
    assert 'class="diff"' in html
    assert str(tmp_path) not in html and str(tmp_path) not in md
    for output in (html, md):
        for private in (account, str(home), home.as_posix(), json.dumps(str(home))[1:-1]):
            assert private not in output
    assert any(line.startswith("| train/loss |") for line in md.splitlines())
    assert "What differs" in md


def test_two_run_report_shows_the_data_that_differs(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_HOME", str(tmp_path / "home"))
    for var in ("TT_RUN_DIR", "TT_RESUME", "TT_RESUME_FROM", "TT_SUPERVISED", "TT_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    readers = []
    for name, examples in (("run-a", 100), ("run-b", 50)):
        run = tt.init(project="demo", name=name, config={"lr": 0.1}, argv=[])
        run.data_selection("train", "subset", examples, 100)
        run.log({"train/loss": 1.0}, step=0)
        run.finish()
        readers.append(RunReader(run.dir))
    html_path, _ = write_report(readers, tmp_path / "out")
    html = read(html_path)
    headline = html.split("What differs:")[1].split("<")[0]
    assert "data" in headline
    # The headline says data differs; the page has to show which data.
    assert "<h3>Data</h3>" in html


def test_a_report_reads_each_run_for_one_comparison(monkeypatch, tmp_path):
    """The page and the Markdown share one comparison, and say what each says on its own."""
    import training_tracker.report as report
    from training_tracker.report.page import build_html
    from training_tracker.report.text import build_markdown

    readers = [
        make_run(monkeypatch, tmp_path, "run-a", [1.0, 0.8, 0.6]),
        make_run(monkeypatch, tmp_path, "run-b", [1.0, 0.7, 0.4], argv=["lr=0.5"]),
    ]
    calls = {"annotations": 0, "timing": 0}
    for name in calls:
        read_file = getattr(RunReader, name)

        def counted(self, name=name, read_file=read_file):
            calls[name] += 1
            return read_file(self)

        monkeypatch.setattr(RunReader, name, counted)
    monkeypatch.setattr(report, "timestamp", lambda: "2026-01-02_030405")
    html_path, md_path = write_report(readers, tmp_path / "out")
    # A summary reads the annotations, and a step-time breakdown the timing records: once
    # each per run. Each document used to compare the runs, and read them again for timing.
    assert calls == {"annotations": len(readers), "timing": len(readers)}
    assert read(html_path) == build_html(readers, "2026-01-02 030405")
    assert read(md_path) == build_markdown(readers, "2026-01-02 030405")


@pytest.mark.parametrize("count", [30, 31])
def test_the_page_says_how_many_events_it_leaves_out(monkeypatch, tmp_path, count):
    reader = make_run(monkeypatch, tmp_path, "events", [1.0, 0.5])
    with open(reader.paths.events, "a", encoding="utf-8", newline="\n") as handle:
        for index in range(count):
            handle.write(json.dumps({"t": 1.0, "type": "note", "index": index}) + "\n")
    html_path, _ = write_report([reader], tmp_path / "out")
    # The page lists the first 30.
    assert (f"Showing 30 of {count} events." in read(html_path)) == (count > 30)


def test_nan_in_series(monkeypatch, tmp_path):
    reader = make_run(monkeypatch, tmp_path, "nan", [1.0, 0.9, float("nan"), 0.7, 0.6])
    html_path, md_path = write_report([reader], tmp_path / "out")
    assert "<svg" in read(html_path)
    assert md_path.exists()


def test_name_is_escaped(monkeypatch, tmp_path):
    reader = make_run(monkeypatch, tmp_path, "<b>&", [1.0, 0.5])
    html_path, _ = write_report([reader], tmp_path / "out")
    html = read(html_path)
    assert "<b>&" not in html
    assert "&lt;b&gt;&amp;" in html


def test_output_forms(monkeypatch, tmp_path):
    reader = make_run(monkeypatch, tmp_path, "paths", [1.0, 0.5, 0.25])
    directory = tmp_path / "reports" / "nested"
    html_path, md_path = write_report([reader], directory)
    assert html_path.parent == directory and html_path.name.startswith("tt-report_")
    assert md_path.parent == directory

    target = tmp_path / "deep" / "custom.html"
    html_path, md_path = write_report([reader], target)
    assert html_path == target and md_path == target.with_suffix(".md")
    assert html_path.exists() and md_path.exists()

    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    html_path, md_path = write_report([reader])
    assert html_path.parent == work and html_path.exists() and md_path.exists()


def test_log_entry(monkeypatch, tmp_path):
    base = make_run(monkeypatch, tmp_path, "base", [1.0, 0.8, 0.6])
    reader = make_run(
        monkeypatch,
        tmp_path,
        "My Run 2",
        [1.0, 0.5, 0.25],
        question="Does a smaller lr help?",
        prediction="Loss ends below 0.3",
        argv=["lr=0.01"],
    )
    out = tmp_path / "log"
    path = write_log_entry(reader, base, out)
    text = read(path)
    assert path.parent == out and path.name.endswith("-my-run-2.md")
    assert "Does a smaller lr help?" in text
    assert "Loss ends below 0.3" in text
    assert reader.id in text
    assert "| Metric | Baseline | This run |" in text
    assert "lr=0.01" in text
    assert "| train/loss | 0.6 | 0.25 |" in text
    assert "| acc | 0.4 | 0.75 |" in text
    for heading in ("## Question", "## Result", "## Prediction vs. result", "## Next"):
        assert heading in text

    nobase = write_log_entry(reader, None, out)
    assert nobase != path
    assert "| train/loss | — | 0.25 |" in read(nobase)
    third = write_log_entry(reader, None, out)
    assert len({path, nobase, third}) == 3 and read(path) == text


def test_log_entry_default_location(monkeypatch, tmp_path):
    reader = make_run(monkeypatch, tmp_path, "plain", [1.0, 0.5])
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    path = write_log_entry(reader)
    assert path.parent == work / "docs" / "log"
    assert "No prediction was recorded" in read(path)


def test_run_without_metrics(monkeypatch, tmp_path):
    reader = make_run(monkeypatch, tmp_path, "empty", [])
    html_path, md_path = write_report([reader], tmp_path / "out")
    assert html_path.exists() and md_path.exists()
    entry = write_log_entry(reader, None, tmp_path / "log")
    assert "| Metric | Baseline | This run |" in read(entry)


def test_ticks_for_spans_a_float_cannot_hold_or_divide():
    """A metric can log values further apart than a float holds, or closer than it divides."""
    for low, high in [(-1e308, 1e308), (1.7e308, 1.7e308), (0.0, 1e-323), (0.0, 4e-323)]:
        assert nice_ticks(low, high) == [0.0, 1.0]
    assert nice_ticks(0.0, 10.0) == [0.0, 2.5, 5.0, 7.5, 10.0]


def test_a_chart_of_values_further_apart_than_a_float_holds_is_not_drawn():
    far = [(0.0, -1.7e308), (1.0, 1.7e308)]
    assert line_chart("loss", [Series("a", 0, far)], "step", "loss") == ""
    assert line_chart("loss", [Series("a", 0, [(y, x) for x, y in far])], "step", "loss") == ""
    # Each part of the step is a float, and their sum is not.
    assert stacked_bars("step time", [("a", [("data", 1e308), ("compute", 1e308)])], "ms") == ""
    assert "<svg" in line_chart("loss", [Series("a", 0, [(0.0, 1.0), (1.0, 0.5)])], "step", "loss")


def test_a_duration_too_long_for_a_float_is_not_recorded():
    assert fmt_duration(math.inf) == fmt_duration(-math.inf) == fmt_duration(None) == "—"
    assert (fmt_duration(5.0), fmt_duration(90.0), fmt_duration(3725.0)) == (
        "5.0 s",
        "1m 30s",
        "1h 02m 05s",
    )


def test_a_long_name_names_the_log_entry_until_the_file_name_would_be_too_long(
    monkeypatch, tmp_path
):
    """255 characters is the longest file name that Linux, macOS and Windows all take."""
    fits = make_run(monkeypatch, tmp_path, "n" * 241, [1.0])
    day = datetime.fromtimestamp(fits.meta()["created"]).date().isoformat()
    assert log_filename(fits) == f"{day}-{'n' * 241}.md"
    assert len(log_filename(fits)) == 255
    longer = make_run(monkeypatch, tmp_path, "n" * 242, [1.0])
    day = datetime.fromtimestamp(longer.meta()["created"]).date().isoformat()
    assert log_filename(longer) == f"{day}-{longer.id}.md"
    path = write_log_entry(longer, None, tmp_path / "log")
    assert path.name == log_filename(longer)


def test_the_counter_of_a_taken_name_keeps_it_as_short_as_a_file_name_must_be(monkeypatch):
    """A second entry of a run whose name is as long as a file name can be still gets one."""
    taken = Path("log") / f"2026-01-02-{'n' * 241}.md"
    # Faked, because a whole path that long is too long for Windows without long paths.
    monkeypatch.setattr(Path, "exists", lambda path: path == taken)
    assert _free_path(taken).name == f"2026-01-02-{'n' * 239}-2.md"
    short = Path("log") / "2026-01-02-alpha.md"
    monkeypatch.setattr(Path, "exists", lambda path: path == short)
    assert _free_path(short).name == "2026-01-02-alpha-2.md"
