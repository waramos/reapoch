"""Read commands use synthetic files, with no SDK or device discovery."""

import json
import os
from pathlib import Path

import pytest

from training_tracker.launcher import cli, read_cli
from training_tracker.store import read_output
from training_tracker.store.reader import RunReader

RUN_KEYS = set(
    """summary_version id name project group tags note archived created state
stop_requested started_at ended_at duration_s exit_code failure last_step peaks question
prediction baseline instrumented remote backend backend_requested backend_status fallback_from
device_name framework gpu hardware_fingerprint environment environment_kind environment_fingerprint
commit dirty flags""".split()
)
SUMMARY_KEYS = set(
    "first first_step last last_step min min_step max max_step mean count nonfinite".split()
)


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.Path, "home", classmethod(lambda cls: tmp_path / "fake-home"))
    readers = []
    for name in ("alpha", "beta"):
        root = tmp_path / "runs" / name
        (root / "metrics").mkdir(parents=True)
        (root / "run.json").write_text(
            json.dumps({"name": name, "project": "demo", "created": 1}), encoding="utf-8"
        )
        (root / "status.json").write_text(
            json.dumps({"state": "finished", "started_at": 1, "ended_at": 4, "last_step": 3}),
            encoding="utf-8",
        )
        (root / "metrics" / "scalars.jsonl").write_text(
            "\n".join(
                json.dumps({"step": i, "t": i + 1, "m": {"loss": v, "val/score": i}})
                for i, v in enumerate((3, "NaN", -2, 9))
            )
            + '\n{"step":',
            encoding="utf-8",
        )
        readers.append(RunReader(root))
    return readers


def strict(capsys):
    captured = capsys.readouterr()

    def reject(token):
        raise AssertionError(token)

    return json.loads(captured.out, parse_constant=reject)


@pytest.mark.parametrize(
    "status",
    [
        {"state": "running", "started_at": 1e20},
        {"state": "running", "started_at": 1e12},
        {"state": "running", "started_at": -1e308},
        {"state": "running", "started_at": 10**30},
        {"state": "running", "started_at": -1},
        {"state": "finished", "started_at": -1e308, "ended_at": 1e308},
    ],
)
@pytest.mark.parametrize("selected", [True, False], ids=["one-run", "active-runs"])
def test_status_shows_a_time_no_date_can_hold_as_unknown(
    runs, monkeypatch, capsys, status, selected
):
    from datetime import datetime

    class Windows(datetime):
        @classmethod
        def fromtimestamp(cls, stamp, tz=None):
            if stamp < 0:
                raise OSError(22, "Invalid argument")
            return super().fromtimestamp(stamp, tz)

    monkeypatch.setattr(cli, "datetime", Windows)
    # Plain `tt status` lists only active runs, so check the same timestamps in a running state.
    alpha = status if selected else {**status, "state": "running"}
    for reader, record in zip(runs, [alpha, {"state": "running", "started_at": 1e9}], strict=True):
        reader.paths.status_json.write_text(json.dumps(record), encoding="utf-8")
    assert cli.main(["status", *(["alpha"] if selected else [])]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    rows = {line.split()[0]: line.split() for line in captured.out.splitlines()[2:]}
    assert rows["alpha"][4] == "-"
    if alpha["state"] == "finished":
        assert rows["alpha"][5] == "-"
    if not selected:
        assert rows["beta"][4] != "-"
    assert not list(runs[0].paths.root.parent.parent.rglob("*crash*"))


@pytest.mark.parametrize(
    "value", [None, float("nan"), float("inf"), float("-inf"), "12", True, 10**400]
)
def test_duration_text_shows_nonfinite_and_non_numbers_as_unknown(value):
    assert read_cli._duration_text(value) == "-"


@pytest.mark.parametrize(
    "command", ["ls", "show", "compare", "metrics", "logs", "wait", "status", "home"]
)
def test_json_contract(command, runs, capsys):
    words = {
        "ls": [],
        "show": ["alpha"],
        "compare": ["alpha", "beta"],
        "metrics": ["alpha"],
        "logs": ["alpha"],
        "wait": ["alpha", "beta"],
        "status": [],
        "home": [],
    }[command]
    assert cli.main([command, *words, "--json"]) == 0
    result = strict(capsys)
    if command == "ls":
        assert RUN_KEYS <= result[0].keys()
    elif command == "show":
        assert (
            set("run config provenance summary timing checkpoints artifacts events storage".split())
            <= result.keys()
        )
        assert RUN_KEYS <= result["run"].keys()
        assert SUMMARY_KEYS <= result["summary"]["loss"].keys()
        assert (
            set("checkpoints metrics logs artifacts other total".split())
            <= result["storage"].keys()
        )
    elif command == "compare":
        assert (
            set("runs config provenance what_changed cautions metrics timing".split())
            <= result.keys()
        )
        assert RUN_KEYS <= result["runs"][0].keys()
        assert set("code data environment hardware backend".split()) <= result["provenance"].keys()
        assert {"key", "values", "differs"} <= result["provenance"]["code"][0].keys()
        assert {"run", "section", "kind", "text"} <= result["cautions"][0].keys()
        assert {"key", "values"} <= result["metrics"][0].keys()
        assert SUMMARY_KEYS <= result["metrics"][0]["values"][0].keys()
    elif command == "metrics":
        assert {"run", "summary"} <= result.keys()
        assert SUMMARY_KEYS <= result["summary"]["loss"].keys()
        assert result["summary"]["loss"]["nonfinite"] == 1
    elif command == "logs":
        assert {"run", "streams"} <= result.keys()
        assert {"stdout", "stderr"} <= result["streams"].keys()
    elif command == "wait":
        assert {"runs", "pending", "timed_out", "exit_code"} <= result.keys()
        assert {"id", "state"} <= result["runs"][0].keys()
    elif command == "status":
        assert {"runs", "queue", "searches"} <= result.keys()
        assert {"worker_alive", "waiting"} <= result["queue"].keys()
    else:
        assert {"path", "source"} <= result.keys()
        assert result["source"] == "environment"


def test_summary_and_series_nonfinite(runs, capsys):
    summary = runs[0].summary()["loss"]
    assert summary == dict(
        first=3,
        first_step=0,
        last=9,
        last_step=3,
        min=-2,
        min_step=2,
        max=9,
        max_step=3,
        count=4,
        nonfinite=1,
        mean=10 / 3,
    )
    assert cli.main(["metrics", "alpha", "loss", "val/*", "--all", "--json"]) == 0
    result = strict(capsys)
    assert {"run", "metrics"} <= result.keys()
    metric = result["metrics"]["loss"]
    assert {"total", "count", "points"} <= metric.keys()
    assert metric["total"] == metric["count"] == 4
    assert metric["points"][1] == {"step": 1, "value": None, "finite": False}
    assert set(result["metrics"]) == {"loss", "val/score"}


def test_show_and_ls_nonfinite_metadata(runs, capsys):
    runs[0].paths.config_json.write_text('{"bad":NaN}', encoding="utf-8")
    runs[0].paths.status_json.write_text(
        '{"state":"finished","peaks":{"bad":Infinity}}', encoding="utf-8"
    )
    assert cli.main(["show", "alpha", "--json"]) == 0
    result = strict(capsys)
    assert result["config"] == {"bad": None}
    assert "/config/bad" in result["nonfinite_fields"]
    assert cli.main(["ls", "--json"]) == 0
    assert strict(capsys)[1]["nonfinite_fields"] == ["/peaks/bad"]


@pytest.mark.parametrize("datasets", [[{"files": 3}], "mnist", 5])
def test_show_lists_no_datasets_from_a_provenance_entry_that_is_not_an_object(
    runs, capsys, datasets
):
    # A run imported in a bundle holds files that someone else wrote.
    provenance = runs[0].paths.provenance_json
    provenance.write_text(json.dumps({"datasets": datasets}), encoding="utf-8")
    assert cli.main(["show", "alpha"]) == 0
    out = capsys.readouterr().out
    assert "\nprovenance\n" in out and "  dataset " not in out
    datasets = {"train": {"files": 3, "sha256": "ab" * 32}}
    provenance.write_text(json.dumps({"datasets": datasets}), encoding="utf-8")
    assert cli.main(["show", "alpha"]) == 0
    assert "  dataset      train: 3 files, abababababab\n" in capsys.readouterr().out


@pytest.mark.parametrize("name", [5, ["alpha"], True])
def test_ls_lists_a_run_whose_name_is_not_text(runs, capsys, name):
    meta = {"name": name, "project": "demo", "created": 1}
    runs[0].paths.run_json.write_text(json.dumps(meta), encoding="utf-8")
    assert cli.main(["ls"]) == 0
    captured = capsys.readouterr()
    assert "left out" not in captured.err
    rows = {line.split()[0]: line.split() for line in captured.out.splitlines()[2:]}
    assert rows["alpha"][:3] == ["alpha", "-", "demo"]
    assert rows["beta"][:3] == ["beta", "beta", "demo"]


def test_thinning_bounds_tail_and_empty_range(runs, capsys):
    points = [(i, i, -100 if i == 17 else 1000 if i == 73 else i) for i in range(1000)]
    kept = read_cli.thin(points, 200)
    assert len(kept) == 200
    assert {0, 17, 73, 999} <= {p[0] for p in kept}
    assert kept == sorted(kept)
    assert (
        cli.main(
            [
                "metrics",
                "alpha",
                "loss",
                "--tail",
                "2",
                "--from-step",
                "1",
                "--to-step",
                "2",
                "--json",
            ]
        )
        == 0
    )
    assert [p["step"] for p in strict(capsys)["metrics"]["loss"]["points"]] == [1, 2]
    assert cli.main(["metrics", "alpha", "loss", "--from-step", "99", "--json"]) == 0
    assert strict(capsys)["metrics"]["loss"]["points"] == []
    with pytest.raises(read_cli.ReadError):
        read_cli.thin(points, 2)


def test_thinning_splits_the_widest_gap_first_and_the_leftmost_of_equal_ones():
    def plainly(points, limit):
        """The rule as it reads: the anchors, then the middle of the widest gap, and again."""
        values = {i: p[2] for i, p in enumerate(points) if p[2] == p[2]}
        keep = {0, len(points) - 1, min(values, key=values.get), max(values, key=values.get)}
        while len(keep) < limit:
            ordered = sorted(keep)
            pairs = zip(ordered, ordered[1:], strict=False)
            left, right = max(pairs, key=lambda pair: pair[1] - pair[0])
            keep.add((left + right) // 2)
        return [points[i] for i in sorted(keep)]

    for count in (5, 16, 61, 100):
        # Ties, and a value that is not a number, which is never the minimum or maximum.
        points = [(i, i, float("nan") if i == 3 else float(i * 7 % 5)) for i in range(count)]
        for limit in range(4, count):
            assert read_cli.thin(points, limit) == plainly(points, limit), (count, limit)


@pytest.mark.parametrize(
    "words,code,kind,extra",
    [
        (["show", "absent"], 3, "not_found", {"hint": "tt ls"}),
        (["metrics", "alpha", "absent"], 3, "not_found", {"candidates": ["loss", "val/score"]}),
        (["logs", "alpha", "--follow"], 2, "usage", {}),
    ],
)
def test_json_errors(runs, capsys, words, code, kind, extra):
    assert cli.main([*words, "--json"]) == code
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert set(result) == {"error"}
    assert set(result["error"]) == {"kind", "message", *extra}
    assert result["error"]["kind"] == kind
    assert result["error"]["message"] in captured.err
    for key, value in extra.items():
        assert result["error"][key] == value


def test_ambiguous_and_general_error(runs, monkeypatch, capsys):
    for r in runs:
        r.paths.run_json.write_text('{"name":"duplicate"}', encoding="utf-8")
    assert cli.main(["show", "duplicate", "--json"]) == 4
    assert strict(capsys)["error"]["kind"] == "ambiguous"
    monkeypatch.setattr(
        read_cli, "find_run", lambda ref: (_ for _ in ()).throw(OSError("unreadable"))
    )
    assert cli.main(["metrics", "alpha", "--json"]) == 1
    assert strict(capsys)["error"]["kind"] == "error"


def test_home_absolute_and_default(runs, monkeypatch, tmp_path, capsys):
    from training_tracker import settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TT_HOME", "relative")
    assert cli.main(["home", "--path"]) == 0
    assert capsys.readouterr().out == str(tmp_path / "relative") + "\n"
    assert cli.main(["home"]) == 0
    assert capsys.readouterr().out == "relative (set by the TT_HOME environment variable)\n"

    home = tmp_path / "real_home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("TT_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("TT_HOME", raising=False)
    monkeypatch.chdir(home)
    settings._forget()
    assert cli.main(["home"]) == 0
    assert "(the default)" in capsys.readouterr().out
    assert cli.main(["home", "--json"]) == 0
    assert strict(capsys)["source"] == "default"

    cfg_path = settings.global_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text('store = "custom-store"\n', encoding="utf-8")
    settings._forget()
    assert cli.main(["home"]) == 0
    assert "(set in " in capsys.readouterr().out


def test_logs_progress_head_tail_and_bounds(runs, capsys):
    runs[0].paths.stdout.write_bytes(b"old\rnew\rfinal\r\nsecond\nthird\n")
    runs[0].paths.stderr.write_text("z" * 10000, encoding="utf-8")
    assert (
        cli.main(["logs", "alpha", "--lines", "2", "--head", "--stream", "stdout", "--json"]) == 0
    )
    assert strict(capsys)["streams"] == {"stdout": "final\nsecond"}
    assert cli.main(["logs", "alpha", "--lines", "2", "--json"]) == 0
    result = strict(capsys)["streams"]
    assert result["stdout"] == "second\nthird"
    assert result["stderr"].endswith("[truncated]") and len(result["stderr"]) <= 4096
    assert cli.main(["logs", "alpha", "--max-bytes", "50", "--json"]) == 0
    result = strict(capsys)["streams"]
    assert sum(len(v.encode()) for v in result.values()) <= 50
    assert "[truncated]" in result["stderr"]


def test_traceback_last_whole_and_frame(runs, capsys):
    text = (
        'Traceback (most recent call last):\n  File "/project/old.py", line 1, in old\n'
        "ValueError: old\nnoise\nTraceback (most recent call last):\n"
        '  File "/project/train.py", line 42, in train\n    call()\n'
        '  File "/env/lib/python3.14/site-packages/pkg.py", line 8, in call\n'
        "    fail()\nRuntimeError: broken\nafterwards\n"
    )
    runs[0].paths.stderr.write_text(text, encoding="utf-8")
    assert cli.main(["logs", "alpha", "--traceback", "--json"]) == 0
    result = strict(capsys)
    assert {"run", "traceback", "stream", "frame"} <= result.keys()
    assert result["frame"] == {"file": "/project/train.py", "line": 42, "function": "train"}
    assert result["stream"] == "stderr"
    assert result["traceback"].endswith("RuntimeError: broken")
    assert "old.py" not in result["traceback"] and "afterwards" not in result["traceback"]
    assert cli.main(["logs", "beta", "--traceback", "--json"]) == 0
    assert strict(capsys)["traceback"] is None


@pytest.mark.parametrize(
    "state,code", [("finished", 0), ("failed", 5), ("stopped", 6), ("stale", 5)]
)
def test_wait_final_codes(runs, monkeypatch, capsys, state, code):
    monkeypatch.setattr(RunReader, "state", lambda self: state)
    assert cli.main(["wait", "alpha", "beta", "--json"]) == code
    result = strict(capsys)
    assert result["exit_code"] == code and len(result["runs"]) == 2


def test_wait_polls_and_times_out(runs, monkeypatch, capsys):
    ticks = [0.0]
    monkeypatch.setattr(read_cli.time, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(
        read_cli.time, "sleep", lambda delay: ticks.__setitem__(0, ticks[0] + delay)
    )
    monkeypatch.setattr(RunReader, "state", lambda self: "running")
    assert cli.main(["wait", "alpha", "--timeout", "2", "--interval", ".5", "--json"]) == 7
    assert strict(capsys)["pending"] == ["alpha"]
    monkeypatch.setattr(RunReader, "state", lambda self: "finished" if ticks[0] >= 3 else "running")
    assert cli.main(["wait", "alpha"]) == 0
    assert capsys.readouterr().out.count("alpha finished") == 1


def test_status_dead_run_queue_search(runs, tmp_path, monkeypatch, capsys):
    import training_tracker.store.reader as reader_module

    monkeypatch.setattr(reader_module, "pid_alive", lambda pid: False)
    runs[0].paths.status_json.write_text(
        '{"state":"running","pid":1234,"started_at":1}', encoding="utf-8"
    )
    for path in (runs[0].paths.status_json, runs[0].paths.scalars):
        os.utime(path, (1, 1))
    (tmp_path / "queue").mkdir()
    (tmp_path / "queue" / "one.json").write_text('{"id":"one","state":"queued"}', encoding="utf-8")
    (tmp_path / "queue" / "worker.lock").write_text('{"pid":4321}', encoding="utf-8")
    (tmp_path / "sweeps").mkdir()
    (tmp_path / "sweeps" / "search.json").write_text(
        '{"id":"search","kind":"search","state":"running"}', encoding="utf-8"
    )
    assert cli.main(["status", "--json"]) == 0
    result = strict(capsys)
    row = result["runs"][0]
    assert (
        set(
            (
                "id name project state started_at elapsed_s last_step "
                "metric_age_s pid alive backend"
            ).split()
        )
        <= row.keys()
    )
    assert row["state"] == "stale" and row["alive"] is False and row["last_step"] == 3
    assert result["queue"] == {"worker_alive": False, "waiting": 1}
    assert result["searches"] == [{"id": "search", "state": "running"}]
    assert cli.main(["wait", "alpha", "--json"]) == 5
    assert strict(capsys)["runs"][0]["state"] == "stale"


def test_follow_appends_and_finishes(runs, monkeypatch, capsys):
    states = iter(["running", "failed"])
    monkeypatch.setattr(RunReader, "state", lambda self: next(states))

    def append(_):
        with runs[0].paths.stdout.open("ab") as handle:
            handle.write(b"new\rfinal\npartial")

    monkeypatch.setattr(read_output.time, "sleep", append)
    runs[0].paths.stdout.write_bytes(b"old\n")
    assert cli.main(["logs", "alpha", "--follow", "--stream", "stdout"]) == 5
    out = capsys.readouterr().out
    assert out.count("old") == 1 and "final\npartial" in out and "new" not in out


def test_follow_incomplete_snapshot_and_byte_cap(runs, monkeypatch, capsys):
    states = iter(["running", "finished"])
    monkeypatch.setattr(RunReader, "state", lambda self: next(states))
    runs[0].paths.stdout.write_bytes(b"before\npar")

    def append(_):
        with runs[0].paths.stdout.open("ab") as handle:
            handle.write(b"tial\n" + b"many more lines\n" * 100)

    monkeypatch.setattr(read_output.time, "sleep", append)
    assert cli.main(["logs", "alpha", "--follow", "--max-bytes", "64", "--stream", "stdout"]) == 0
    out = capsys.readouterr().out
    assert "partial" in out and "[truncated]" in out
    assert "\npar\n" not in out
    assert len(out.encode()) <= 64 + len("[stdout]\nbefore\n[stdout]\n\n")


def test_finite_extrema_ties_and_all_nonfinite(runs, capsys):
    runs[0].paths.scalars.write_text(
        "\n".join(json.dumps({"step": i, "m": {"bad": "NaN", "ties": 4}}) for i in range(3)) + "\n",
        encoding="utf-8",
    )
    assert cli.main(["show", "alpha", "--json"]) == 0
    result = strict(capsys)
    bad = result["summary"]["bad"]
    assert bad["first"] is bad["last"] is None and bad["nonfinite"] == 3
    assert not {"min", "max", "mean", "min_step", "max_step"} & bad.keys()
    assert result["summary"]["ties"]["min_step"] == result["summary"]["ties"]["max_step"] == 0
    assert "/summary/bad/first" in result["nonfinite_fields"]


def test_nested_contract_timing_manifests_and_matched(runs, capsys):
    r = runs[0]
    r.paths.timing.write_text(
        '{"total":1,"data":0.2,"other":0.1,"phases":{"compute":0.7}}\n', encoding="utf-8"
    )
    r.paths.checkpoints_dir.mkdir()
    r.paths.checkpoint_manifest.write_text(
        '{"file":"step.pt","step":3,"t":2,"size":10}\n', encoding="utf-8"
    )
    r.paths.artifacts_dir.mkdir()
    r.paths.artifact_manifest.write_text(
        '{"file":"plot.png","kind":"image","t":2}\n', encoding="utf-8"
    )
    r.paths.events.write_text('{"type":"note","t":2,"step":3}\n', encoding="utf-8")
    assert cli.main(["show", "alpha", "--json"]) == 0
    result = strict(capsys)
    timing = set(
        (
            "profiled_steps unprofiled_steps total data other phases "
            "outside_compute synced step_time_unprofiled"
        ).split()
    )
    assert timing | {"segments", "mixed_backends"} <= result["timing"].keys()
    assert (
        timing | {"backend", "framework", "device_name", "sessions"}
        <= result["timing"]["segments"][0].keys()
    )
    assert {"file", "step", "t", "size"} <= result["checkpoints"][0].keys()
    assert {"file", "kind", "t"} <= result["artifacts"][0].keys()
    assert {"type", "t", "step"} <= result["events"][0].keys()
    assert cli.main(["compare", "alpha", "--same", "project", "--json"]) == 0
    assert {"reference", "same", "found", "shown"} <= strict(capsys)["matched"].keys()


def test_status_never_imports_torch(runs, monkeypatch, capsys):
    import builtins

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert not (name == "torch" or name.startswith("torch."))
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert cli.main(["status", "--json"]) == 0
    assert strict(capsys)["runs"] == []


def test_text_summaries_and_empty_traceback(runs, capsys):
    assert cli.main(["metrics", "alpha"]) == 0
    assert "non-finite" in capsys.readouterr().out
    assert cli.main(["show", "alpha"]) == 0
    assert "non-finite" in capsys.readouterr().out
    assert cli.main(["logs", "alpha", "--traceback"]) == 0
    assert "No Python traceback found" in capsys.readouterr().out


def test_windows_traceback_paths_and_no_user_frame():
    text = (
        "Traceback (most recent call last):\n"
        '  File "C:\\project\\train.py", line 5, in main\n'
        '  File "C:\\Python\\Lib\\threading.py", line 6, in run\n'
        "ValueError: bad"
    )
    result = read_output.traceback_info({"modified": {"stderr": 1}, "streams": {"stderr": text}})
    assert result["frame"]["file"] == "C:\\project\\train.py"
    result = read_output.traceback_info(
        {
            "modified": {"stderr": 1},
            "streams": {"stderr": text.replace("C:\\project\\train.py", "<string>")},
        }
    )
    assert result["frame"] is None


@pytest.mark.parametrize(
    "words",
    [
        ["logs"],
        ["metrics", "alpha", "--points", "0"],
        ["wait", "alpha", "--interval", "nan"],
        ["metrics"],
    ],
)
def test_argument_errors_print_usage_and_exit_2(runs, capsys, words):
    with pytest.raises(SystemExit) as stopped:
        cli.main(words)
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("usage: tt " + words[0])
    assert f"tt {words[0]}: error: " in captured.err
    assert captured.out == ""
    with pytest.raises(SystemExit) as stopped:
        cli.main([*words, "--json"])
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    document = json.loads(captured.out)["error"]
    assert document["kind"] == "usage" and document["message"] in captured.err
    assert captured.err.startswith("usage: tt ")


def test_argument_errors_of_other_commands_print_no_document(runs, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["tag", "--json", "--bogus"])
    assert stopped.value.code == 2
    assert capsys.readouterr().out == ""


def test_error_kinds_come_from_types_not_wording(runs, monkeypatch, capsys):
    from training_tracker.store.reader import MetricNotFound, RunAmbiguous, RunNotFound

    for error, code, kind, extra in (
        (RunNotFound("reworded"), 3, "not_found", {"hint": "tt ls"}),
        (MetricNotFound("reworded"), 3, "not_found", {}),
        (RunAmbiguous("reworded"), 4, "ambiguous", {}),
        (LookupError("no run matches ambiguous"), 1, "error", {}),
    ):
        monkeypatch.setattr(
            read_cli, "find_run", lambda ref, error=error: (_ for _ in ()).throw(error)
        )
        assert cli.main(["metrics", "alpha", "--json"]) == code
        assert strict(capsys)["error"] == {"kind": kind, "message": str(error), **extra}


def test_status_with_nothing_running(runs, monkeypatch, capsys):
    for r in runs:
        r.paths.status_json.write_text('{"state": "finished"}', encoding="utf-8")
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "nothing is running"
    assert "queue (tt queue): nothing waiting, no worker running" in out
    assert cli.main(["status", "--json"]) == 0
    result = strict(capsys)
    assert result["runs"] == [] and result["queue"]["waiting"] == 0


def test_ls_of_a_project_without_runs_is_empty_not_an_error(runs, capsys):
    assert cli.main(["ls", "--project", "absent"]) == 0
    assert capsys.readouterr().out == "no runs in project absent\n"
    assert cli.main(["ls", "--project", "absent", "--json"]) == 0
    assert strict(capsys) == []


def test_metric_tables_are_narrow_and_round(runs, capsys):
    for words in (["metrics", "alpha"], ["show", "alpha"]):
        assert cli.main(words) == 0
        out = capsys.readouterr().out
        lines = out.splitlines()
        header = next(line for line in lines if line.split()[:2] == ["metric", "points"])
        assert header.split() == ["metric", "points", "first", "last", "min", "max", "non-finite"]
        row = next(line for line in lines if "val/score" in line)
        assert "@" in row and "first_step" not in out
        assert max(len(line) for line in lines if "loss" in line) < 80
        loss = next(line for line in lines if line.strip().startswith("loss"))
        assert "-2 @2" in loss and "9 @3" in loss
    # Without a non-finite value the last column is left out.
    runs[0].paths.scalars.write_text('{"step":0,"t":1,"m":{"x":0.123456789}}\n', encoding="utf-8")
    assert cli.main(["metrics", "alpha"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].split() == ["metric", "points", "first", "last", "min", "max"]
    assert "0.12346 @0" in out
    assert cli.main(["metrics", "alpha", "--json"]) == 0
    assert strict(capsys)["summary"]["x"]["min"] == 0.123456789


def test_logs_of_a_run_that_captured_nothing(runs, capsys):
    assert not runs[0].paths.stdout.exists()
    assert cli.main(["logs", "alpha"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "not captured" in out and "[stdout]" not in out
    assert cli.main(["logs", "alpha", "--json"]) == 0
    assert strict(capsys)["captured"] is False
    runs[0].paths.stdout.write_text("", encoding="utf-8")
    assert cli.main(["logs", "alpha", "--json"]) == 0
    assert strict(capsys)["captured"] is True


def test_traceback_falls_back_to_what_the_run_recorded(runs, capsys):
    trace = (
        'Traceback (most recent call last):\n  File "/project/train.py", line 7, in fit\n'
        "ValueError: bad\n"
    )
    assert cli.main(["logs", "alpha", "--traceback"]) == 0
    out = capsys.readouterr().out
    assert "not captured" in out and "No Python traceback found" in out
    # Only the type and message: that is not a traceback, but it is worth saying.
    runs[0].paths.status_json.write_text(
        json.dumps({"state": "failed", "failure": {"type": "ValueError", "message": "bad"}}),
        encoding="utf-8",
    )
    assert cli.main(["logs", "alpha", "--traceback"]) == 0
    assert "recorded the failure: ValueError: bad" in capsys.readouterr().out
    runs[0].paths.events.write_text(
        json.dumps({"t": 1, "type": "exception", "traceback": trace}) + "\n", encoding="utf-8"
    )
    assert cli.main(["logs", "alpha", "--traceback", "--json"]) == 0
    result = strict(capsys)
    assert result["source"] == "events.jsonl" and result["frame"]["function"] == "fit"
    runs[0].paths.status_json.write_text(
        json.dumps({"state": "failed", "failure": {"traceback": trace.replace("fit", "main")}}),
        encoding="utf-8",
    )
    assert cli.main(["logs", "alpha", "--traceback"]) == 0
    out = capsys.readouterr().out
    assert "status.json" in out and "in main" in out
    # Captured output wins over both.
    runs[0].paths.stderr.write_text(trace.replace("fit", "captured"), encoding="utf-8")
    assert cli.main(["logs", "alpha", "--traceback", "--json"]) == 0
    result = strict(capsys)
    assert result["source"] == "output" and result["stream"] == "stderr"


@pytest.mark.parametrize("state", ["finished", "failed", "stopped", "stale"])
def test_follow_exits_with_the_code_wait_gives(runs, monkeypatch, capsys, state):
    monkeypatch.setattr(RunReader, "state", lambda self: state)
    runs[0].paths.stdout.write_bytes(b"x\n")
    followed = cli.main(["logs", "alpha", "--follow", "--stream", "stdout"])
    assert followed == cli.main(["wait", "alpha"])
    assert followed == read_cli.wait_code([state])


def test_wait_and_show_stopped_report_last_step(runs, monkeypatch, capsys):
    monkeypatch.setattr(RunReader, "state", lambda self: "stopped")
    assert cli.main(["wait", "alpha"]) == 6
    wait_out = capsys.readouterr().out
    assert "alpha stopped (last step 3)" in wait_out
    assert cli.main(["show", "alpha"]) == 0
    show_out = capsys.readouterr().out
    assert "stopped at   step 3" in show_out


def test_show_result_line_matches_primary_declaration(store, capsys):
    import training_tracker as tt

    plain = tt.init(project="p", name="plain", argv=[])
    plain.log({"val/loss": 0.5}, step=1)
    plain.finish()
    assert cli.main(["show", plain.id]) == 0
    assert "\n  result" not in capsys.readouterr().out

    declared = tt.init(project="p", name="decl", argv=[])
    declared.declare_metric("val/acc", "max", split="val", primary=True)
    declared.log({"val/acc": 0.9}, step=1)
    declared.log({"val/acc": 0.8}, step=2)
    declared.finish()
    assert cli.main(["show", declared.id]) == 0
    out = capsys.readouterr().out
    assert "result" in out and "val/acc: best 0.9 at step 1, last 0.8" in out


def test_compare_primary_lead_and_single_run_seed_caution(store, capsys):
    import training_tracker as tt

    r1 = tt.init(project="p", name="r1", config={"lr": 0.1, "seed": 1}, argv=[])
    r1.declare_metric("val/acc", "max", split="val", primary=True)
    r1.log({"val/acc": 0.8}, step=0)
    r1.finish()

    r2 = tt.init(project="p", name="r2", config={"lr": 0.2, "seed": 1}, argv=[])
    r2.declare_metric("val/acc", "max", split="val", primary=True)
    r2.log({"val/acc": 0.9}, step=0)
    r2.finish()

    assert cli.main(["compare", r1.id, r2.id]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith(f"best val/acc (max): {r2.id}")
    assert "margin 0.1" in out.splitlines()[0]
    assert "within seed noise" in out and "tt sweep noise" in out

    # JSON output stays unchanged.
    assert cli.main(["compare", r1.id, r2.id, "--json"]) == 0
    payload = strict(capsys)
    assert all(c["section"] != "seeds" for c in payload["cautions"])

    # When two runs share every non-seed config key, omit the single-run caution.
    r3 = tt.init(project="p", name="r3", config={"lr": 0.2, "seed": 2}, argv=[])
    r3.declare_metric("val/acc", "max", split="val", primary=True)
    r3.log({"val/acc": 0.88}, step=0)
    r3.finish()
    assert cli.main(["compare", r2.id, r3.id]) == 0
    assert "tt sweep noise" not in capsys.readouterr().out


def test_ls_short_project_flag(runs, capsys):
    assert cli.main(["ls", "-p", "absent"]) == 0
    assert capsys.readouterr().out == "no runs in project absent\n"


def test_ls_time_excludes_pause_but_json_keeps_wall_time(runs, capsys):
    reader = runs[0]
    reader.paths.status_json.write_text(
        json.dumps({"state": "finished", "started_at": 10, "ended_at": 120}),
        encoding="utf-8",
    )
    (reader.paths.root / "events.jsonl").write_text(
        "".join(
            json.dumps({"type": kind, "t": stamp}) + "\n"
            for kind, stamp in [
                ("run_start", 10),
                ("run_end", 20),
                ("resume", 100),
                ("run_end", 120),
            ]
        ),
        encoding="utf-8",
    )
    assert cli.main(["ls"]) == 0
    assert "30s" in capsys.readouterr().out
    assert cli.main(["ls", "--json"]) == 0
    rows = strict(capsys)
    assert next(row for row in rows if row["id"] == reader.id)["duration_s"] == 110


@pytest.mark.parametrize("command", ["show", "ls", "status", "diagnose"])
def test_stale_duration_ends_at_last_activity(command, runs, monkeypatch, capsys):
    reader = runs[0]
    reader.paths.status_json.write_text(
        json.dumps({"state": "running", "started_at": 100, "pid": 123}), encoding="utf-8"
    )
    monkeypatch.setattr("training_tracker.store.reader.run_process_alive", lambda *args: False)
    monkeypatch.setattr("time.time", lambda: 1000)
    for path in (reader.paths.status_json, reader.paths.scalars):
        os.utime(path, (200, 200))
    reader.paths.stdout.write_text("last output\n", encoding="utf-8")
    os.utime(reader.paths.stdout, (300, 300))
    words = [command] if command == "ls" else [command, reader.id]
    assert cli.main(words) == 0
    text = capsys.readouterr().out
    assert "about" in text
    # A table cell holds the duration alone, so the other columns stay on the screen;
    # the age of the last write is in the sentence that `show` and `diagnose` print.
    assert ("last wrote" in text) == (command in ("show", "diagnose"))
    if command in ("ls", "status"):
        assert max(len(line) for line in text.splitlines()) < 140
    assert "3m20s" in text or "3m 20s" in text or "3 min 20 s" in text
    assert cli.main([*words, "--json"]) == 0
    result = strict(capsys)
    row = (
        next(item for item in result if item["id"] == reader.id)
        if command == "ls"
        else result["runs"][0]
        if command == "status"
        else result["completion"]
        if command == "diagnose"
        else result
    )
    if command == "show":
        row = row["run"]
    assert row["last_write_at"] == 300
    assert row["elapsed_s" if command == "status" else "duration_s"] == 900


T0 = 1_000_000  # an arbitrary start; the tests freeze the clock relative to it


def _live_run(tmp_path, *, epochs=40, logged=(1,), state="running", events=None, first_at=63):
    """A run that started at T0 and trained 63 s by the frozen clock (T0 + 63)."""
    root = tmp_path / "runs" / "live"
    (root / "metrics").mkdir(parents=True)
    (root / "run.json").write_text(json.dumps({"name": "live", "created": T0}), encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps({} if epochs is None else {"epochs": epochs}), encoding="utf-8"
    )
    (root / "status.json").write_text(
        json.dumps({"state": state, "started_at": T0, "last_step": 5}), encoding="utf-8"
    )
    stored = events or [{"type": "run_start", "t": T0}]
    (root / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in stored), encoding="utf-8"
    )
    (root / "metrics" / "scalars.jsonl").write_text(
        "".join(
            json.dumps({"step": i, "t": T0 + first_at + i, "m": {"epoch": n}}) + "\n"
            for i, n in enumerate(logged)
        ),
        encoding="utf-8",
    )
    for path in root.rglob("*"):
        os.utime(path, (T0 + 60, T0 + 60))
    return RunReader(root)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.Path, "home", classmethod(lambda cls: tmp_path / "fake-home"))
    monkeypatch.setattr("training_tracker.store.summary.time.time", lambda: T0 + 63)


def test_show_estimates_time_left_from_epochs_done(frozen, tmp_path, capsys):
    _live_run(tmp_path)
    assert cli.main(["show", "live"]) == 0
    # 63 s for one epoch, 39 to go: 2457 s, which rounds to 41 minutes.
    assert "about 41 min left (1 of 40 epochs took 1m03s; a rough guess)" in capsys.readouterr().out
    assert cli.main(["show", "live", "--json"]) == 0
    assert strict(capsys)["remaining"] == {
        "seconds": 2457.0,
        "epochs_done": 1,
        "epochs_total": 40,
        "training_s": 63.0,
    }


def test_estimate_ignores_a_pause_before_a_resume(frozen, tmp_path, capsys):
    # A 300 s pause before the resume: training time is 100 s before it and 63 s since, 163 s in
    # all, however long the run has been alive on the wall clock.
    events = [
        {"type": "run_start", "t": T0 - 400},
        {"type": "run_end", "t": T0 - 300},
        {"type": "resume", "t": T0},
    ]
    _live_run(tmp_path, logged=(1, 2), events=events)
    assert cli.main(["show", "live", "--json"]) == 0
    remaining = strict(capsys)["remaining"]
    assert remaining["training_s"] == 163.0
    assert remaining["seconds"] == pytest.approx(163 / 2 * 38)


@pytest.mark.parametrize(
    "options",
    [
        {"state": "finished"},
        {"state": "failed"},
        {"epochs": None},
        {"logged": ()},
        {"logged": (40,)},
        {"logged": (1, 41)},
    ],
)
def test_no_estimate_when_it_cannot_be_known(options, frozen, tmp_path, capsys):
    _live_run(tmp_path, **options)
    assert cli.main(["show", "live"]) == 0
    assert "left (" not in capsys.readouterr().out
    assert cli.main(["show", "live", "--json"]) == 0
    assert strict(capsys)["remaining"] is None


def test_no_estimate_for_a_stale_run(frozen, tmp_path, monkeypatch, capsys):
    _live_run(tmp_path)
    # Now far past the stale limit with no process to vouch for it.
    monkeypatch.setattr("training_tracker.store.reader.time.time", lambda: T0 + 10**6)
    assert cli.main(["show", "live", "--json"]) == 0
    assert strict(capsys)["remaining"] is None


def test_estimate_discounts_the_epoch_in_progress(frozen, tmp_path, monkeypatch, capsys):
    # Epoch 1 closed at 63 s; the look comes 62 s into epoch 2, so 125 s have been trained.
    _live_run(tmp_path)
    monkeypatch.setattr("training_tracker.store.summary.time.time", lambda: T0 + 125)
    for path in (tmp_path / "runs" / "live").rglob("*"):
        os.utime(path, (T0 + 120, T0 + 120))  # recent enough not to read as stale
    assert cli.main(["show", "live", "--json"]) == 0
    remaining = strict(capsys)["remaining"]
    assert remaining["training_s"] == 63.0
    assert remaining["seconds"] == 39 * 63 - 62


def test_no_estimate_when_the_clock_gives_no_training_time(frozen, tmp_path, capsys):
    # A run_start later than the local clock (another machine, clock ahead) clamps to zero.
    _live_run(tmp_path, events=[{"type": "run_start", "t": T0 + 500}])
    assert cli.main(["show", "live", "--json"]) == 0
    assert strict(capsys)["remaining"] is None


@pytest.mark.parametrize("json_output", [False, True])
def test_metric_summary_reads_series_once(runs, monkeypatch, capsys, json_output):
    original = RunReader.series
    calls = []

    def series(self, *args, **kwargs):
        calls.append(self.id)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RunReader, "series", series)
    words = ["metrics", "alpha", *(["--json"] if json_output else [])]
    assert cli.main(words) == 0
    assert calls == ["alpha"]
    if json_output:
        summary = strict(capsys)["summary"]["loss"]
        assert summary["count"] == 4 and summary["nonfinite"] == 1
        assert summary["min"] == -2 and summary["max"] == 9
    else:
        assert "loss" in capsys.readouterr().out
