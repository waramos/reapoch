"""Where the tool shows metrics it uses what the run declared: ls, show, compare, reader."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

import training_tracker as tt
from training_tracker.launcher import cli
from training_tracker.sdk import run as sdk
from training_tracker.store import RunReader
from training_tracker.store.shareable import shareable_status


def _run(name, declare, values, task=None, status="finished"):
    run = tt.init(project="proj", name=name, argv=[])
    if task:
        run.declare_task(task)
    for item in declare:
        if len(item) == 4:
            metric, direction, split, primary = item
            reduction = None
        else:
            metric, direction, split, primary, reduction = item
        run.declare_metric(metric, direction, split=split, primary=primary, reduction=reduction)
    for step in range(max((len(v) for v in values.values()), default=0)):
        run.log({k: v[step] for k, v in values.items() if step < len(v)}, step=step)
    run.finish(status=status)
    return RunReader(run.dir)


@pytest.fixture
def three(store):
    declared = _run(
        "declared",
        [("val/loss", "min", "val", True), ("train/loss", "min", "train", False)],
        {"val/loss": [0.9, 0.4, 0.6], "train/loss": [1.0, 0.7, 0.5]},
        task="regression",
    )
    plain = _run("plain", [], {"loss": [1.0, 0.8, 0.9]})
    other = _run("other", [("val/loss", "min", "val", True)], {"val/loss": [0.8, 0.3, 0.35]})
    return declared, plain, other


def test_reader_declarations_and_best(three):
    declared, plain, _ = three
    found = declared.declarations()
    assert found["task"] == "regression" and found["primary"] == "val/loss"
    assert found["metrics"]["val/loss"]["split"] == "val"
    assert declared.best("val/loss") == {
        "value": 0.4,
        "step": 1,
        "direction": "min",
        "source": "declared",
    }
    assert declared.best("not-a-metric") is None
    assert plain.declarations() == {"task": None, "primary": None, "metrics": {}}
    assert plain.best("loss") is None


def test_ls_shows_the_best_of_a_declared_primary_and_the_last_otherwise(three, capsys):
    assert cli.main(["ls"]) == 0
    rows = {line.split()[1]: line for line in capsys.readouterr().out.splitlines()[2:]}
    assert "best val/loss=0.4" in rows["declared"]
    assert "loss=0.9" in rows["plain"] and "best" not in rows["plain"]
    assert "best val/loss=0.3" in rows["other"]


def test_ls_json_gains_a_headline_and_loses_no_key(three, capsys):
    assert cli.main(["ls", "--json"]) == 0
    runs = {r["name"]: r for r in json.loads(capsys.readouterr().out)}
    assert runs["declared"]["headline"] == {
        "metric": "val/loss",
        "value": 0.4,
        "step": 1,
        "kind": "best",
    }
    assert runs["plain"]["headline"]["kind"] == "last"
    assert runs["plain"]["headline"]["value"] == 0.9
    from training_tracker.store.summary import summarize

    stored = summarize(RunReader(three[0].paths.root))
    assert set(stored) <= set(runs["declared"])


def test_show_prints_the_declarations_block(three, capsys):
    declared, plain, _ = three
    assert cli.main(["show", declared.id]) == 0
    out = capsys.readouterr().out
    block = out[out.index("declared metrics") :].split("\n\n")[0]
    assert "task         regression" in block
    row = next(line for line in block.splitlines() if line.strip().startswith("val/loss"))
    assert row.split()[:5] == ["val/loss", "min", "val", "0.4", "1"] and "primary" in row
    train = next(line for line in block.splitlines() if line.strip().startswith("train/loss"))
    assert "primary" not in train
    assert cli.main(["show", plain.id]) == 0
    out = capsys.readouterr().out
    assert "no metric has a declared direction" in out and "run.declare_metric" in out


def test_show_json_has_a_declarations_key(three, capsys):
    declared, plain, _ = three
    assert cli.main(["show", declared.id, "--json"]) == 0
    found = json.loads(capsys.readouterr().out)["declarations"]
    assert found["task"] == "regression" and found["primary"] == "val/loss"
    entry = found["metrics"]["val/loss"]
    assert entry["primary"] is True and entry["best"]["value"] == 0.4 and entry["split"] == "val"
    assert found["metrics"]["train/loss"]["primary"] is False
    assert cli.main(["show", plain.id, "--json"]) == 0
    empty = json.loads(capsys.readouterr().out)["declarations"]
    assert empty == {"task": None, "primary": None, "metrics": {}}


def test_compare_prints_the_declared_block_and_its_cautions(three, capsys):
    declared, plain, other = three
    assert cli.main(["compare", declared.id, other.id]) == 0
    out = capsys.readouterr().out
    block = out[out.index("declared metrics (best value and step)") :]
    row = next(line for line in block.splitlines() if line.startswith("val/loss"))
    assert "0.4 @1 (min)" in row and "0.3 @1 (min)" in row
    assert row.rstrip().endswith(other.id[-9:])  # the best run on a minimised metric
    assert "Runs declare different tasks" in out
    assert cli.main(["compare", declared.id, plain.id]) == 0
    out = capsys.readouterr().out
    assert "undeclared" in out and "has a declared direction for some runs" in out
    assert cli.main(["compare", plain.id, plain.id]) == 0
    assert "declared metrics" not in capsys.readouterr().out


SCRIPT = textwrap.dedent(
    """
    import training_tracker as tt

    def fit():
        raise ValueError("boom")

    run = tt.init(project="proj", name="crash", argv=[])
    run.log({"loss": 1.0}, step=0)
    fit()
    """
)


def _crash(tmp_path, script=SCRIPT):
    path = tmp_path / "crash.py"
    path.write_text(script, encoding="utf-8")
    home = tmp_path / "subprocess-home"
    env = {**os.environ, "TT_HOME": str(home), "TT_CONFIG_DIR": str(tmp_path / "cfg")}
    for name in ("TT_RUN_DIR", "TT_SUPERVISED"):
        env.pop(name, None)
    done = subprocess.run(
        [sys.executable, str(path)], env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 1
    (run_dir,) = (home / "runs").iterdir()
    return home, RunReader(run_dir)


def test_unsupervised_crash_records_its_traceback(tmp_path, monkeypatch, capsys):
    home, reader = _crash(tmp_path)
    failure = reader.status()["failure"]
    assert failure["type"] == "ValueError" and failure["message"] == "boom"
    assert failure["traceback"].startswith("Traceback (most recent call last):")
    assert "in fit" in failure["traceback"]
    # The run_end event keeps the summary only, so the traceback is not stored twice.
    end = [e for e in reader.events() if e["type"] == "run_end"][-1]
    assert "traceback" not in end["failure"]
    monkeypatch.setenv("TT_HOME", str(home))
    assert cli.main(["logs", reader.id, "--traceback", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["source"] == "status.json" and result["frame"]["function"] == "fit"
    assert cli.main(["diagnose", reader.id, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    frame = next(f for f in report["completion"]["facts"] if f["id"] == "failure_location")
    assert frame["frame"]["function"] == "fit"
    # `tt ls` and the index see the summary only.
    assert cli.main(["ls", "--json"]) == 0
    assert "traceback" not in json.loads(capsys.readouterr().out)[0]["failure"]


def test_a_long_traceback_is_cut_from_the_front(tmp_path):
    # Distinct functions, since Python prints a repeated frame once with a count.
    chain = "\n".join(f"def step_{i}():\n    step_{i + 1}()\n" for i in range(150))
    script = (
        "import training_tracker as tt\n"
        + chain
        + "def step_150():\n    1 / 0\n"
        + 'tt.init(project="proj", name="deep", argv=[])\nstep_0()\n'
    )
    _, reader = _crash(tmp_path, script)
    trace = reader.status()["failure"]["traceback"]
    assert len(trace) <= sdk.TRACEBACK_LIMIT + len("[truncated]\n")
    assert trace.startswith("[truncated]") and trace.rstrip().endswith(
        "ZeroDivisionError: division by zero"
    )


def test_exports_leave_the_traceback_out_of_status():
    status = {"state": "failed", "failure": {"type": "E", "message": "m", "traceback": "T"}}
    assert "traceback" not in shareable_status(status)["failure"]
    assert shareable_status(status, keep_log_excerpt=True)["failure"]["traceback"] == "T"


def test_compare_calls_a_tie_a_tie_and_names_one_run_in_either_order(store, capsys):
    one = _run("one", [("val/loss", "min", "val", True)], {"val/loss": [0.5]})
    two = _run("two", [("val/loss", "min", "val", True)], {"val/loss": [0.5]})
    first = min(one.id, two.id)
    for order in ([one.id, two.id], [two.id, one.id]):
        assert cli.main(["compare", *order, "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["declared"]["metrics"]["val/loss"]["best_run"] == first
        assert cli.main(["compare", *order]) == 0
        assert "a tie at 0.5" in capsys.readouterr().out


def test_compare_excludes_failed_and_stale_runs_from_best(store, capsys, monkeypatch):
    from training_tracker._util import atomic_write_json

    good = _run("good", [("val/loss", "min", "val", True)], {"val/loss": [1.0]})
    crash = _run(
        "crash", [("val/loss", "min", "val", True)], {"val/loss": [0.001]}, status="failed"
    )
    stale = _run("stale", [("val/loss", "min", "val", True)], {"val/loss": [0.0005]})
    status = stale.status()
    status.update(state="running", pid=2**22 + 12345, supervisor_pid=None)
    status.pop("ended_at", None)
    atomic_write_json(stale.paths.status_json, status)
    monkeypatch.setattr("training_tracker.store.reader.STALE_AFTER_S", -60.0)

    assert cli.main(["compare", good.id, crash.id, stale.id, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    entry = payload["declared"]["metrics"]["val/loss"]
    assert entry["best_run"] == good.id
    assert entry["best"] == [
        {"value": 1.0, "step": 0},
        {"value": 0.001, "step": 0},
        {"value": 0.0005, "step": 0},
    ]
    assert entry["excluded"] == [
        {"run": crash.id, "kind": "failed", "reason": "run failed"},
        {
            "run": stale.id,
            "kind": "stale",
            "reason": "recorded as running with no live process",
        },
    ]

    assert cli.main(["compare", good.id, crash.id, stale.id]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == f"best val/loss (min): {good.id} at 1"
    assert "0.001 @0 (min)" in out and "0.0005 @0 (min)" in out
    expected = (
        f"val/loss: left out of best run: {crash.id} (run failed), "
        f"{stale.id} (recorded as running with no live process)"
    )
    assert expected in out


def test_compare_when_every_run_failed_has_no_best_run(store, capsys):
    first = _run("f1", [("val/loss", "min", "val", True)], {"val/loss": [0.5]}, status="failed")
    second = _run("f2", [("val/loss", "min", "val", True)], {"val/loss": [0.1]}, status="failed")

    assert cli.main(["compare", first.id, second.id, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    entry = payload["declared"]["metrics"]["val/loss"]
    assert entry["best_run"] is None
    assert entry["best"] == [{"value": 0.5, "step": 0}, {"value": 0.1, "step": 0}]
    assert entry["excluded"] == [
        {"run": first.id, "kind": "failed", "reason": "run failed"},
        {"run": second.id, "kind": "failed", "reason": "run failed"},
    ]

    assert cli.main(["compare", first.id, second.id]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "best val/loss (min): no best run (all runs excluded)"
    assert "0.5 @0 (min)" in out and "0.1 @0 (min)" in out
    expected = f"val/loss: no best run; left out: {first.id} (run failed), {second.id} (run failed)"
    assert expected in out


def test_compare_stopped_run_stays_eligible_with_caution(store, capsys):
    finished = _run("fin", [("val/loss", "min", "val", True)], {"val/loss": [0.6]})
    stopped = _run(
        "stop", [("val/loss", "min", "val", True)], {"val/loss": [0.3]}, status="stopped"
    )

    assert cli.main(["compare", finished.id, stopped.id, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    entry = payload["declared"]["metrics"]["val/loss"]
    assert entry["best_run"] == stopped.id
    assert entry["excluded"] == []
    stopped_cautions = [c for c in payload["cautions"] if c["kind"] == "stopped"]
    assert stopped_cautions == [
        {
            "run": stopped.id,
            "section": "state",
            "kind": "stopped",
            "text": "This run was stopped on request and did not run to its end.",
        }
    ]

    assert cli.main(["compare", finished.id, stopped.id]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith(f"best val/loss (min): {stopped.id} at 0.3")
    expected = f"{stopped.id} (state): This run was stopped on request and did not run to its end."
    assert expected in out


def test_compare_different_splits_and_reductions_are_cautioned(store, capsys):
    eval_val = _run("evalval", [("score", "max", "val", True)], {"score": [0.8]})
    eval_test = _run("evaltest", [("score", "max", "test", True)], {"score": [0.95]})

    assert cli.main(["compare", eval_val.id, eval_test.id, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    entry = payload["declared"]["metrics"]["score"]
    assert entry["best_run"] is None
    assert entry["splits"] == ["val", "test"]
    split_cautions = [c for c in payload["cautions"] if c["kind"] == "split_differs"]
    assert len(split_cautions) == 1
    assert f"{eval_val.id}: val" in split_cautions[0]["text"]
    assert f"{eval_test.id}: test" in split_cautions[0]["text"]

    assert cli.main(["compare", eval_val.id, eval_test.id]) == 0
    out = capsys.readouterr().out
    assert not out.splitlines()[0].startswith("best score")
    assert "Runs declare different splits for score" in out

    red_mean = _run("rmean", [("score", "max", "val", True, "mean")], {"score": [0.7]})
    red_sum = _run("rsum", [("score", "max", "val", True, "sum")], {"score": [10.0]})

    assert cli.main(["compare", red_mean.id, red_sum.id, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["declared"]["metrics"]["score"]["best_run"] is None
    red_cautions = [c for c in payload["cautions"] if c["kind"] == "reduction_differs"]
    assert len(red_cautions) == 1
    assert f"{red_mean.id}: mean" in red_cautions[0]["text"]
    assert f"{red_sum.id}: sum" in red_cautions[0]["text"]

    assert cli.main(["compare", red_mean.id, red_sum.id]) == 0
    out = capsys.readouterr().out
    assert not out.splitlines()[0].startswith("best score")
    assert "Runs declare different reductions for score" in out

    # Runs that agree on split (and where only one declares a reduction) are unaffected.
    plain_val = _run("plainval", [("score", "max", "val", True)], {"score": [0.9]})
    assert cli.main(["compare", red_mean.id, plain_val.id, "--json"]) == 0
    agreed = json.loads(capsys.readouterr().out)
    assert agreed["declared"]["metrics"]["score"]["best_run"] == plain_val.id
    assert not [
        c for c in agreed["cautions"] if c["kind"] in ("split_differs", "reduction_differs")
    ]
