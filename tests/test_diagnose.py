"""`tt diagnose`: facts with evidence, built from runs written through the SDK or by hand."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest

import training_tracker as tt
from training_tracker._util import atomic_write_json
from training_tracker.launcher import cli
from training_tracker.store import RunReader
from training_tracker.store.diagnose import data, diagnose, last_quarter
from training_tracker.store.reader import process_started

BANNED = re.compile(r"overfit|underfit|converge|plateau|healthy|problem", re.IGNORECASE)
SECTION_KEYS = {
    "schema",
    "run",
    "completion",
    "numbers",
    "backend",
    "declared",
    "validation",
    "curves",
    "step_time",
    "not_assessed",
    "checks",
}
TRACE = (
    "Traceback (most recent call last):\n"
    '  File "/project/train.py", line 12, in fit\n'
    "    loss = step(batch)\n"
    '  File "/usr/lib/python3.12/site-packages/torch/nn.py", line 5, in forward\n'
    "RuntimeError: shape mismatch\n"
)


def _run(name="demo", declare=(), primary=None, task=None, values=None, steps=None):
    """A finished run; `declare` holds (name, direction, split), `values` maps names to lists."""
    run = tt.init(project="proj", name=name, argv=[])
    if task:
        run.declare_task(task)
    for metric, direction, split in declare:
        run.declare_metric(metric, direction, split=split, primary=metric == primary)
    values = values or {}
    count = max((len(v) for v in values.values()), default=0)
    for index in range(count):
        step = steps[index] if steps else index
        run.log({k: v[index] for k, v in values.items() if index < len(v)}, step=step)
    run.finish()
    return RunReader(run.dir)


def _text(capsys, *words):
    assert cli.main(["diagnose", *words]) == 0
    return capsys.readouterr().out


def _json(capsys, run_id):
    def refuse(token):
        raise AssertionError(token)

    assert cli.main(["diagnose", run_id, "--json"]) == 0
    return json.loads(capsys.readouterr().out, parse_constant=refuse)


def _fact(section, id_):
    return next(f for f in section["facts"] if f["id"] == id_)


def _checkpoint(reader, step, *, delete=False):
    reader.paths.checkpoints_dir.mkdir(exist_ok=True)
    name = f"step-{step:06d}.pt"
    manifest = reader.paths.checkpoint_manifest
    if delete:
        record = {"deleted": name, "t": 2.0}
    else:
        (reader.paths.checkpoints_dir / name).write_bytes(b"x")
        record = {"file": name, "step": step, "size": 1, "t": 1.0}
    with manifest.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _mark(reader, state, **status):
    current = reader.status()
    current.update(state=state, **status)
    atomic_write_json(reader.paths.status_json, current)


def test_finished_run_with_declared_metrics_and_a_kept_checkpoint(store, capsys):
    reader = _run(
        declare=[("val/loss", "min", "val")],
        primary="val/loss",
        task="regression",
        values={"val/loss": [0.9, 0.5, 0.7, 0.6]},
    )
    _checkpoint(reader, 1)
    _checkpoint(reader, 3)
    report = diagnose(reader)
    metric = _fact(report["declared"], "metric")
    assert metric["first"] == {"value": 0.9, "step": 0}
    assert metric["best"] == {"value": 0.5, "step": 1}
    assert metric["last"] == {"value": 0.6, "step": 3}
    assert metric["last_minus_best"] == pytest.approx(0.1)
    check = _fact(report["declared"], "checkpoint")
    assert check["exists"] is True and check["step"] == 1
    assert check["source"] == "checkpoints/manifest.jsonl"
    out = _text(capsys, reader.id)
    assert "A checkpoint exists at step 1" in out
    assert "Completion says nothing about whether the model learned." in out


def test_best_checkpoint_removed_by_retention_names_the_nearest(store):
    reader = _run(
        declare=[("val/loss", "min", "val")],
        primary="val/loss",
        values={"val/loss": [0.9, 0.5, 0.7, 0.6, 0.8]},
    )
    for step in (1, 3, 4):
        _checkpoint(reader, step)
    _checkpoint(reader, 1, delete=True)
    check = _fact(diagnose(reader)["declared"], "checkpoint")
    assert check["exists"] is False and check["was_saved"] is True
    assert check["nearest"] == {"step": 3, "file": "step-000003.pt"}
    assert "no longer there" in check["text"] and "step 3" in check["text"]
    assert "newest few" in check["text"]
    assert "checkpoints.best_metric" in check["text"]
    assert "0.6" in check["text"]


def test_best_step_never_saved_and_no_checkpoints_at_all(store):
    reader = _run(declare=[("a", "max", None)], primary="a", values={"a": [1, 3, 2]})
    check = _fact(diagnose(reader)["declared"], "checkpoint")
    assert check["exists"] is False and check["was_saved"] is False
    assert "recorded no checkpoints" in check["text"]
    _checkpoint(reader, 0)
    check = _fact(diagnose(reader)["declared"], "checkpoint")
    assert "No checkpoint was saved at step 1" in check["text"] and check["nearest"]["step"] == 0


def test_failed_run_with_a_traceback_in_captured_output(store, capsys):
    reader = _run(values={"loss": [1.0]})
    _mark(
        reader, "failed", exit_code=1, failure={"type": "RuntimeError", "message": "shape mismatch"}
    )
    reader.paths.stderr.write_text(TRACE, encoding="utf-8")
    report = diagnose(reader)
    completion = report["completion"]
    assert completion["failure"] == {"type": "RuntimeError", "message": "shape mismatch"}
    frame = _fact(completion, "failure_location")
    assert frame["frame"] == {"file": "/project/train.py", "line": 12, "function": "fit"}
    assert frame["source"] == "stderr.log"
    out = _text(capsys, reader.id)
    assert "exit code 1" in out and 'RuntimeError: "shape mismatch"' in out
    assert "/project/train.py, line 12, in fit" in " ".join(out.split())


def test_failed_run_with_only_a_recorded_failure(store):
    reader = _run(values={"loss": [1.0]})
    _mark(reader, "failed", exit_code=1, failure={"type": "ValueError", "message": "bad"})
    report = diagnose(reader)
    assert _fact(report["completion"], "failure")["type"] == "ValueError"
    skipped = [s for s in report["not_assessed"] if s["check"] == "completion.failure_location"]
    assert skipped and "not captured" in skipped[0]["reason"]
    # With a traceback recorded by the SDK the location comes from status.json.
    _mark(reader, "failed", failure={"type": "ValueError", "message": "bad", "traceback": TRACE})
    report = diagnose(reader)
    assert _fact(report["completion"], "failure_location")["source"] == "status.json"


def test_run_recorded_as_running_whose_process_is_gone(store):
    reader = _run(values={"loss": [1.0]})
    _mark(reader, "running", pid=2**22 + 12345)
    status = reader.status()
    status.pop("ended_at", None)
    status.pop("host", None)
    atomic_write_json(reader.paths.status_json, status)
    for path in (reader.paths.system, reader.paths.scalars, reader.paths.stdout):
        if path.exists():
            os.utime(path, (1, 1))
    os.utime(reader.paths.status_json, (1, 1))
    report = diagnose(reader)
    fact = _fact(report["completion"], "process_gone")
    assert fact["process_alive"] is False and "process is gone" in fact["text"]


def test_stopped_on_request(store):
    run = tt.init(project="proj", name="s", argv=[])
    run.log({"loss": 1.0}, step=0)
    run.paths.stop_file.parent.mkdir(exist_ok=True)
    run.paths.stop_file.write_text('{"kind":"step"}', encoding="utf-8")
    run.finish(status="stopped")
    fact = _fact(diagnose(RunReader(run.dir))["completion"], "stop")
    assert fact["requested"] is True and fact["kind"] == "step"
    assert "stopped on request" in fact["text"]


def test_nan_from_a_known_step(store, capsys):
    reader = _run(values={"loss": [1.0, 0.5, float("nan"), float("inf")], "acc": [1, 2, 3, 4]})
    report = diagnose(reader)
    assert report["numbers"]["nonfinite"] == [
        {"metric": "loss", "count": 2, "of": 4, "first_step": 2}
    ]
    assert "first is at step 2" in _text(capsys, reader.id)
    clean = _run("clean", values={"loss": [1.0, 0.5]})
    fact = _fact(diagnose(clean)["numbers"], "nonfinite")
    assert fact["text"] == "No non-finite values in 1 metric."


def test_backend_unverified_fallback_and_operators(store):
    unverified = _run("u", values={"loss": [1.0]})
    backend = diagnose(unverified)["backend"]
    assert backend["verified"] is False and "not verified" in backend["facts"][0]["text"]
    assert "GPU" not in backend["facts"][0]["text"]

    run = tt.init(project="proj", name="fb", argv=[])
    run.register_backend(
        {"backend": "cpu", "requested": "rocm", "fallback_from": "rocm", "framework": "torch"}
    )
    for op in ("aten::a", "aten::b", "aten::a", "aten::c", "aten::d", "aten::e", "aten::f"):
        run.event("op_cpu_fallback", op=op)
    run.finish()
    backend = diagnose(RunReader(run.dir))["backend"]
    assert backend["status"] == "fallback" and backend["verified"] is False
    text = backend["facts"][0]["text"]
    assert "requested rocm" in text and "fallback" in text and "not verified" in text
    ops = _fact(backend, "operator_fallbacks")
    assert ops["count"] == 7
    assert ops["first_operators"] == ["aten::a", "aten::b", "aten::c", "aten::d", "aten::e"]

    run = tt.init(project="proj", name="ok", argv=[])
    run.register_backend(
        {
            "backend": "cpu",
            "framework": "torch",
            "device": "cpu",
            "capabilities": {"fp32": True, "device_checked": "cpu"},
        }
    )
    run.finish()
    backend = diagnose(RunReader(run.dir))["backend"]
    assert backend["verified"] is True


def test_run_that_declares_nothing_lists_every_dependent_check(store, capsys):
    reader = _run(values={"loss": [1.0, 0.8, 0.6, 0.5, 0.4]})
    report = diagnose(reader)
    reasons = {s["check"]: s["reason"] for s in report["not_assessed"]}
    for check in (
        "declared.best_values",
        "declared.checkpoint",
        "curves.last_quarter",
        "curves.split_gap",
    ):
        assert reasons[check] == "no metric has a declared direction"
    assert (
        "validation.logged" in reasons
        and "cannot tell which metrics" in reasons["validation.logged"]
    )
    assert "run.declare_metric" in _fact(report["declared"], "nothing_declared")["text"]
    assert report["checks"]["ran"] < report["checks"]["total"]
    out = _text(capsys, reader.id)
    assert f"{report['checks']['ran']} of {report['checks']['total']} checks could run" in out


def test_run_without_a_validation_metric(store):
    reader = _run(
        declare=[("train/loss", "min", "train")], values={"train/loss": [1.0, 0.9, 0.8, 0.7]}
    )
    validation = diagnose(reader)["validation"]
    assert validation["validation_metrics"] == [] and validation["evaluations"] == 0
    assert "No metric is declared with split val or test" in validation["facts"][0]["text"]
    declared_but_silent = _run(
        "silent", declare=[("val/acc", "max", "val")], values={"loss": [1.0]}
    )
    validation = diagnose(declared_but_silent)["validation"]
    assert validation["evaluations"] == 0
    assert "never logged" in validation["facts"][0]["text"]


def test_curve_numbers_match_values_worked_by_hand(store):
    train = [1.0, 0.8, 0.6, 0.5, 0.45, 0.4, 0.38, 0.35]
    val = [1.1, 0.9, 0.7, 0.6, 0.62, 0.65, 0.7, 0.75]
    reader = _run(
        declare=[("train/loss", "min", "train"), ("val/loss", "min", "val")],
        primary="val/loss",
        values={"train/loss": train, "val/loss": val},
    )
    curves = diagnose(reader)["curves"]
    # Eight points: a quarter is 2, so the change is the last value minus the one two earlier.
    assert curves["last_quarter"]["train/loss"]["change"] == pytest.approx(0.35 - 0.4)
    assert curves["last_quarter"]["val/loss"]["change"] == pytest.approx(0.75 - 0.65)
    assert curves["last_quarter"]["val/loss"]["from_step"] == 5
    (gap,) = curves["split_gaps"]
    assert gap["last"]["val_minus_train"] == pytest.approx(0.75 - 0.35)
    # The validation loss is best at step 3 (0.6); the training loss there is 0.5.
    assert gap["at_val_best"]["step"] == 3
    assert gap["at_val_best"]["val_minus_train"] == pytest.approx(0.6 - 0.5)


def test_last_quarter_needs_four_finite_points_and_skips_the_rest():
    points = [(i, float(i), v) for i, v in enumerate([5.0, 4.0, float("nan"), 3.0])]
    assert last_quarter(points) is None
    five = [(i, float(i), float(i * i)) for i in range(5)]
    assert last_quarter(five)["change"] == 16 - 9  # a quarter of five points is one


def test_split_gap_not_assessed_when_reductions_differ(store):
    run = tt.init(project="proj", name="r", argv=[])
    run.declare_metric("train/loss", "min", split="train", reduction="mean per batch")
    run.declare_metric("val/loss", "min", split="val", reduction="mean per sample")
    for step in range(4):
        run.log({"train/loss": 1.0 - step / 10, "val/loss": 1.0}, step=step)
    run.finish()
    report = diagnose(RunReader(run.dir))
    skipped = [s for s in report["not_assessed"] if s["check"] == "curves.split_gap"]
    assert skipped and "different reductions" in skipped[0]["reason"]


def test_step_time_shares_and_not_recorded(store):
    reader = _run(values={"loss": [1.0]})
    assert diagnose(reader)["step_time"]["recorded"] is False
    record = {
        "step": 1,
        "t": 1.0,
        "n": 10,
        "mean_total": 0.5,
        "total": 0.5,
        "data": 0.1,
        "phases": {"transfer": 0.05, "compute": 0.3},
        "other": 0.05,
        "synced": True,
    }
    reader.paths.timing.parent.mkdir(exist_ok=True)
    reader.paths.timing.write_text(json.dumps(record) + "\n", encoding="utf-8")
    fact = _fact(diagnose(reader)["step_time"], "step_time")
    assert fact["shares"]["data"] == pytest.approx(0.2)
    assert fact["shares"]["transfer"] == pytest.approx(0.1)
    assert fact["shares"]["compute"] == pytest.approx(0.6)


def test_text_from_training_is_printed_as_data(store, capsys):
    reader = _run(values={"loss": [1.0]})
    _mark(
        reader,
        "failed",
        exit_code=1,
        failure={"type": "Err", "message": "line one\n\x1b[2Jline two"},
    )
    out = _text(capsys, reader.id)
    assert "\x1b" not in out
    assert "line one\\n\\x1b[2Jline two" in out
    assert data("a" * 1000).endswith("...") and len(data("a" * 1000)) == 303


def _every_kind_of_run():
    runs = [
        _run(
            "a",
            declare=[("train/loss", "min", "train"), ("val/loss", "min", "val")],
            primary="val/loss",
            task="regression",
            values={"train/loss": [1, 0.9, 0.8, 0.7, 0.6], "val/loss": [1, 0.8, 0.9, 0.95, 1.0]},
        ),
        _run("b", values={"loss": [1.0, float("nan")]}),
        _run("c", declare=[("acc", "max", None)], primary="acc", values={"acc": [0.1, 0.2]}),
    ]
    failed = _run("d", values={"loss": [1.0]})
    _mark(failed, "failed", exit_code=1, failure={"type": "RuntimeError", "message": "x"})
    failed.paths.stderr.write_text(TRACE, encoding="utf-8")
    return [*runs, failed]


def test_no_verdict_words_in_text_or_json_and_json_is_strict(store, capsys):
    for reader in _every_kind_of_run():
        out = _text(capsys, reader.id)
        assert not BANNED.search(out), reader.id
        report = _json(capsys, reader.id)
        assert not BANNED.search(json.dumps(report)), reader.id
        assert set(report) >= SECTION_KEYS
        assert max(len(line) for line in out.splitlines()) <= 80
        assert re.search(r"\d+ of \d+ checks could run", out)
        for section in ("completion", "numbers", "backend", "declared", "validation", "curves"):
            assert {"facts", "not_assessed"} <= set(report[section])
            for fact in report[section]["facts"]:
                assert fact["text"] and fact["source"] and fact["id"]
            for item in report[section]["not_assessed"]:
                assert item["reason"] and item["check"]
        assert report["checks"]["ran"] <= report["checks"]["total"]


def test_errors_follow_the_read_commands_contract(store, capsys):
    reader = _run(values={"loss": [1.0]})
    assert cli.main(["diagnose", "nothing-like-this", "--json"]) == 3
    captured = capsys.readouterr()
    assert json.loads(captured.out)["error"]["kind"] == "not_found"
    with pytest.raises(SystemExit) as raised:
        cli.main(["diagnose", reader.id, "extra", "--json"])
    assert raised.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "usage"


def test_diagnosing_imports_no_framework(store, tmp_path):
    env = {**os.environ, "TT_HOME": str(tmp_path / "empty")}
    code = (
        "import sys, training_tracker.store.diagnose, training_tracker.launcher.diagnose_cli;"
        "assert not {'torch','numpy','transformers'} & set(sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_split_gap_reduction_wording_not_assessed_labels_and_next_line(store, capsys):
    reader = _run(
        "gap",
        declare=[("train/loss", "min", "train"), ("val/loss", "min", "val")],
        values={"train/loss": [1.0, 0.8], "val/loss": [1.2, 1.1]},
    )
    out = _text(capsys, reader.id)
    assert "neither metric says how it was averaged" in out
    assert "may not be comparable" in " ".join(out.split())
    assert "curves.split_gap" not in out
    assert "curves.last_quarter" not in out
    assert "metric change over the final quarter" in out
    assert f"tt metrics {reader.id} NAME" in out
    assert f"tt compare {reader.id} OTHER" in out
    assert max(len(line) for line in out.splitlines()) <= 80

    report = _json(capsys, reader.id)
    assert "curves.last_quarter" in {item["check"] for item in report["not_assessed"]}

    # When both metrics declare a reduction, the caveat is not printed.
    reduced = tt.init(project="proj", name="reduced", argv=[])
    reduced.declare_metric("train/loss", "min", split="train", reduction="mean")
    reduced.declare_metric("val/loss", "min", split="val", reduction="mean")
    for step in range(2):
        reduced.log({"train/loss": 1.0 - step * 0.2, "val/loss": 1.1 - step * 0.1}, step=step)
    reduced.finish()
    assert "may not be comparable" not in _text(capsys, reduced.id)


@pytest.mark.parametrize("imported", [False, True])
def test_missing_output_explanation_for_bundle(store, imported):
    reader = _run()
    atomic_write_json(
        reader.paths.status_json,
        {"state": "failed", "failure": {"type": "OutOfMemoryError", "message": "out of memory"}},
    )
    atomic_write_json(reader.paths.launch_json, {"imported": imported})
    report = diagnose(reader)["completion"]
    text = " ".join(item["reason"] for item in report["not_assessed"])
    if imported:
        assert "bundle that does not hold its output" in text
        assert "tt export --include-logs" in text
        assert "probably not started" not in text
    else:
        assert "probably not started" in text
    failure = _fact(report, "failure")
    assert failure["type"] == "OutOfMemoryError"
    assert failure["message"] == "out of memory"


@pytest.mark.skipif(
    process_started(os.getpid()) is None, reason="a process's start time is not read here"
)
def test_a_process_id_now_held_by_another_program_is_not_the_run(store):
    reader = _run(values={"loss": [1.0]})
    # This test's own process: alive, but begun long after the run says its session did.
    _mark(reader, "running", pid=os.getpid())
    status = reader.status()
    status.pop("ended_at", None)
    status.pop("host", None)
    status["started_at"] = status["session_started_at"] = 1_000_000.0
    atomic_write_json(reader.paths.status_json, status)
    for path in (reader.paths.system, reader.paths.scalars, reader.paths.stdout):
        if path.exists():
            os.utime(path, (1, 1))
    os.utime(reader.paths.status_json, (1, 1))
    fact = _fact(diagnose(reader)["completion"], "process_gone")
    assert fact["process_alive"] is False


def test_step_time_shows_every_phase_and_what_is_left_over(store):
    reader = _run(values={"loss": [1.0]})
    record = {
        "step": 1,
        "t": 1.0,
        "n": 10,
        "mean_total": 1.0,
        "total": 1.0,
        "data": 0.1,
        "phases": {"forward": 0.3, "backward": 0.4, "other": 0.05},
        "other": 0.15,
        "synced": True,
    }
    reader.paths.timing.parent.mkdir(exist_ok=True)
    reader.paths.timing.write_text(json.dumps(record) + "\n", encoding="utf-8")
    fact = _fact(diagnose(reader)["step_time"], "step_time")
    shares = fact["shares"]
    assert shares["forward"] == pytest.approx(0.3) and shares["backward"] == pytest.approx(0.4)
    assert shares["other (phase)"] == pytest.approx(0.05) and shares["other"] == pytest.approx(0.15)
    assert shares["transfer"] is None and shares["compute"] is None
    assert sum(v for v in shares.values() if v is not None) == pytest.approx(1.0)
    for piece in ("data 10.0%", "forward 30.0%", "backward 40.0%", "other 15.0%"):
        assert piece in fact["text"]


@pytest.mark.parametrize("first", ["data", "data (phase)"])
def test_a_renamed_phase_does_not_take_the_name_of_another(store, first):
    reader = _run(values={"loss": [1.0]})
    seconds = {"data": 0.2, "data (phase)": 0.3}
    second = next(name for name in seconds if name != first)
    record = {
        "step": 1,
        "t": 1.0,
        "n": 10,
        "mean_total": 1.0,
        "total": 1.0,
        "data": 0.1,
        "phases": {first: seconds[first], second: seconds[second]},
        "other": 0.4,
        "synced": True,
    }
    reader.paths.timing.parent.mkdir(exist_ok=True)
    reader.paths.timing.write_text(json.dumps(record) + "\n", encoding="utf-8")
    shares = _fact(diagnose(reader)["step_time"], "step_time")["shares"]
    assert shares["data"] == pytest.approx(0.1)
    assert shares["data (phase)"] == pytest.approx(0.3)
    assert shares["data (phase) (phase)"] == pytest.approx(0.2)
    assert sum(v for v in shares.values() if v is not None) == pytest.approx(1.0)
