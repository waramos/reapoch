"""The job queue, its worker, sweeps and their command line."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from training_tracker import settings
from training_tracker.launcher import queue as jobs
from training_tracker.launcher import queue_cli, sweep_cli
from training_tracker.launcher.guard import LaunchLockedError
from training_tracker.launcher.supervisor import LaunchRequest
from training_tracker.paths import queue_dir, runs_dir
from training_tracker.settings import global_config_path
from training_tracker.store import RunReader, list_runs
from training_tracker.store.reader import process_started


def _script(tmp_path: Path, body: str, name: str = "job.py") -> str:
    path = tmp_path / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return str(path)


APPEND_ARG = """
    import sys
    with open(sys.argv[1], "a", encoding="utf-8") as handle:
        handle.write(sys.argv[2] + "\\n")
"""


def _request(command: list[str], **kwargs) -> LaunchRequest:
    kwargs.setdefault("echo", False)
    kwargs.setdefault("telemetry_interval", 0.3)
    return LaunchRequest(command=command, **kwargs)


def _worker(**kwargs) -> list[dict]:
    kwargs.setdefault("echo", False)
    return jobs.run_worker(**kwargs)


def test_a_job_that_must_wait_again_is_stored_as_it_waited(store, tmp_path, monkeypatch):
    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_text("[capture]\nhost_details = false\n", encoding="utf-8")
    settings._forget()
    script = _script(tmp_path, APPEND_ARG)
    job = jobs.add(_request([sys.executable, script, str(tmp_path / "out.txt"), "a"]))
    waiting = jobs.get(job["id"])

    def locked(request):
        raise LaunchLockedError("another run holds the lock")

    monkeypatch.setattr(jobs, "launch", locked)
    with pytest.raises(LaunchLockedError):
        jobs._run_job(jobs.get(job["id"]), False)
    # The directory and the real command were dropped from the file when the job was
    # marked running. Put back to wait, it must be able to run.
    assert jobs.get(job["id"]) == waiting
    assert waiting["cwd"] and waiting["request"]["command"][1] == script


LONG_AGO = time.time() - 30 * 24 * 3600
STARTS_READABLE = process_started(os.getpid()) is not None


def test_the_queue_worker_too_removes_only_its_own_lock(store, monkeypatch):
    other = {"pid": os.getpid() + 1, "host": "elsewhere", "started": time.time()}

    def taken_over() -> None:
        jobs._lock_path().write_text(json.dumps(other), encoding="utf-8")

    monkeypatch.setattr(jobs, "_recover_crashed", taken_over)
    assert _worker() == []
    assert json.loads(jobs._lock_path().read_text(encoding="utf-8")) == other


def test_a_worker_removes_only_its_own_lock(store):
    with jobs.worker_lock():
        lock = jobs._lock_path()
        # Taken over while this worker was thought dead: the file is now another worker's.
        other = {"pid": os.getpid() + 1, "host": "elsewhere", "started": time.time()}
        lock.write_text(json.dumps(other), encoding="utf-8")
    assert json.loads(lock.read_text(encoding="utf-8")) == other


@pytest.mark.skipif(not STARTS_READABLE, reason="a process's start time is not read here")
def test_a_lock_left_by_a_process_whose_id_was_reused_is_taken_over(store):
    lock = jobs._lock_path()
    lock.parent.mkdir(parents=True, exist_ok=True)
    stale = {"pid": os.getpid(), "host": socket.gethostname(), "started": LONG_AGO}
    lock.write_text(json.dumps(stale), encoding="utf-8")
    with jobs.worker_lock():
        assert json.loads(lock.read_text(encoding="utf-8"))["started"] > LONG_AGO
    assert not lock.exists()


@pytest.mark.skipif(not STARTS_READABLE, reason="a process's start time is not read here")
def test_a_crashed_job_is_recovered_when_its_process_id_now_belongs_to_another(store, tmp_path):
    job = jobs.add(_request([sys.executable, _script(tmp_path, APPEND_ARG), "out.txt", "a"]))
    run_id = "20261116-090000-abcd"
    job.update(state="running", run_id=run_id)
    jobs._save(job)
    run_dir = runs_dir() / run_id
    run_dir.mkdir(parents=True)
    # The worker and its run died with the machine; this test's own process stands in for
    # the unrelated program that was given the run's process id afterwards.
    status = {"state": "running", "pid": os.getpid(), "started_at": LONG_AGO}
    (run_dir / "status.json").write_text(json.dumps(status), encoding="utf-8")
    jobs._recover_crashed()
    assert jobs.get(job["id"])["state"] == "failed"


def _stop_when_running(delay: float = 1.0) -> threading.Thread:
    """Request a stop for the newest run in the store once it has started."""

    def stopper() -> None:
        deadline = time.time() + 30
        while time.time() < deadline:
            runs = list_runs()
            if runs and runs[-1].status().get("state") == "running":
                time.sleep(delay)
                runs[-1].paths.stop_file.touch()
                return
            time.sleep(0.1)

    thread = threading.Thread(target=stopper, daemon=True)
    thread.start()
    return thread


# --- grids -----------------------------------------------------------------


def test_parse_grid_plain_and_bracketed_values():
    assert jobs.parse_grid_argument("lr=1e-3,3e-4") == ("lr", ["1e-3", "3e-4"])
    assert jobs.parse_grid_argument("layers=[64,64],[128]") == ("layers", ["[64,64]", "[128]"])
    assert jobs.parse_grid_argument("opt=adam") == ("opt", ["adam"])


@pytest.mark.parametrize("text", ["lr", "=1,2", "lr=", "lr=1,,2"])
def test_parse_grid_errors(text):
    with pytest.raises(ValueError):
        jobs.parse_grid_argument(text)


def test_expand_grid_product_order_is_last_key_fastest():
    combos = jobs.expand_grid({"a": ["1", "2"], "b": ["x", "y", "z"]})
    assert combos == [
        {"a": "1", "b": "x"},
        {"a": "1", "b": "y"},
        {"a": "1", "b": "z"},
        {"a": "2", "b": "x"},
        {"a": "2", "b": "y"},
        {"a": "2", "b": "z"},
    ]


def test_expand_grid_random_sample():
    grid = {"a": ["1", "2", "3", "4"], "b": ["x", "y", "z"]}
    full = jobs.expand_grid(grid)
    sample = jobs.expand_grid(grid, random_count=5, seed=7)
    assert len(sample) == 5
    assert len({tuple(c.items()) for c in sample}) == 5
    assert all(c in full for c in sample)
    assert sample == jobs.expand_grid(grid, random_count=5, seed=7)
    assert jobs.expand_grid(grid, random_count=100, seed=7) == full


# --- storage ---------------------------------------------------------------


def test_add_and_list_keep_insertion_order_with_distinct_ids(store):
    added = [jobs.add(_request(["echo", str(i)])) for i in range(5)]
    listed = jobs.list_jobs()
    assert [j["id"] for j in listed] == [j["id"] for j in added]
    assert len({j["id"] for j in listed}) == 5
    assert all(j["state"] == "queued" and Path(j["cwd"]).is_absolute() for j in listed)


def test_list_skips_unreadable_files_and_filters(store):
    job = jobs.add(_request(["echo"]))
    (queue_dir() / "broken.json").write_text('{"id": "x", "sta', encoding="utf-8")
    assert [j["id"] for j in jobs.list_jobs()] == [job["id"]]
    assert jobs.list_jobs({"done"}) == []


@pytest.mark.parametrize("created", ["yesterday", float("nan"), float("inf"), True])
def test_a_job_whose_time_is_not_a_number_is_listed_with_an_unknown_time(store, capsys, created):
    first = jobs.add(_request(["echo", "first"]))
    damaged = jobs.add(_request(["echo", "damaged"]))
    last = jobs.add(_request(["echo", "last"]))
    path = queue_dir() / f"{damaged['id']}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "created": created}), encoding="utf-8")

    assert _run_cli(["queue", "ls"]) == 0
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines()[2:]}
    # ID, STATE, BACKEND, RUN, then CREATED: a dash where the time is not known.
    assert rows[damaged["id"]][:5] == [damaged["id"], "queued", "-", "-", "-"]
    assert rows[first["id"]][4] != "-" and rows[last["id"]][4] != "-"
    # Sorted as a job with no time is, and the others keep their order.
    listed = jobs.list_jobs()
    assert [j["id"] for j in listed] == [damaged["id"], first["id"], last["id"]]
    assert listed[0]["created"] is None
    assert jobs.get(damaged["id"])["request"]["command"] == ["echo", "damaged"]
    assert _run_cli(["queue", "ls", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert [(j["id"], j["created"] is None) for j in shown] == [
        (damaged["id"], True),
        (first["id"], False),
        (last["id"], False),
    ]


@pytest.mark.parametrize("created", [1e20, 10**30], ids=["1e20", "10**30"])
def test_a_job_whose_time_no_date_can_be_made_of_is_listed_with_an_unknown_time(
    store, capsys, created
):
    # A finite number, so the job keeps it and sorts by it; no date can be made of it.
    first = jobs.add(_request(["echo", "first"]))
    damaged = jobs.add(_request(["echo", "damaged"]))
    path = queue_dir() / f"{damaged['id']}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "created": created}), encoding="utf-8")

    assert _run_cli(["queue", "ls"]) == 0
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines()[2:]}
    assert rows[damaged["id"]][:5] == [damaged["id"], "queued", "-", "-", "-"]
    assert rows[first["id"]][4] != "-"
    assert [j["id"] for j in jobs.list_jobs()] == [first["id"], damaged["id"]]


def test_get_by_suffix(store):
    job = jobs.add(_request(["echo"]))
    assert jobs.get(job["id"][-6:])["id"] == job["id"]
    with pytest.raises(LookupError, match="no queued job"):
        jobs.get("nope-nope")


# --- worker ----------------------------------------------------------------


def test_worker_runs_jobs_in_order_one_at_a_time(store, tmp_path):
    script = _script(tmp_path, APPEND_ARG)
    shared = tmp_path / "order.txt"
    for name in ("one", "two", "three"):
        jobs.add(_request([sys.executable, script, str(shared), name]))
    ran = _worker()
    assert shared.read_text(encoding="utf-8").split() == ["one", "two", "three"]
    assert [j["state"] for j in ran] == ["done"] * 3
    for job in jobs.list_jobs():
        assert job["state"] == "done" and job["exit_code"] == 0
        assert job["run_state"] == "finished"
        assert (runs_dir() / job["run_id"]).is_dir()
        assert RunReader(runs_dir() / job["run_id"]).status()["state"] == "finished"
        assert job["started_at"] and job["ended_at"]
    assert not (queue_dir() / "worker.lock").exists()


def test_failing_job_is_recorded_and_the_worker_continues(store, tmp_path, capsys):
    bad = _script(tmp_path, "import sys; sys.exit(3)", "bad.py")
    good = _script(tmp_path, APPEND_ARG, "good.py")
    shared = tmp_path / "ran.txt"
    first = jobs.add(_request([sys.executable, bad]))
    second = jobs.add(_request([sys.executable, good, str(shared), "after"]))
    _worker()
    assert jobs.get(first["id"])["state"] == "failed"
    assert jobs.get(first["id"])["exit_code"] == 3
    assert jobs.get(first["id"])["run_state"] == "failed"
    assert jobs.get(second["id"])["state"] == "done"
    assert shared.read_text(encoding="utf-8").split() == ["after"]
    capsys.readouterr()
    assert _run_cli(["queue", "ls"]) == 0
    assert "exit code 3" in capsys.readouterr().out, "the listing says why the job failed"


def test_launch_exception_marks_the_job_failed_and_continues(store, tmp_path, monkeypatch):
    script = _script(tmp_path, APPEND_ARG)
    shared = tmp_path / "ran.txt"
    first = jobs.add(_request([sys.executable, script, str(shared), "x"]))
    second = jobs.add(_request([sys.executable, script, str(shared), "y"]))
    real = jobs.launch
    calls = []

    def flaky(request):
        calls.append(request)
        if len(calls) == 1:
            raise OSError("disk on fire")
        return real(request)

    monkeypatch.setattr(jobs, "launch", flaky)
    _worker()
    failed = jobs.get(first["id"])
    assert failed["state"] == "failed" and "disk on fire" in failed["note"]
    assert jobs.get(second["id"])["state"] == "done"
    assert calls[1].run_id == jobs.get(second["id"])["run_id"]


def test_each_job_runs_in_its_recorded_cwd(store, tmp_path):
    script = _script(
        tmp_path, 'open("marker.txt", "w", encoding="utf-8").write("here")', "marker.py"
    )
    dirs = [tmp_path / "a", tmp_path / "b"]
    for directory in dirs:
        directory.mkdir()
        jobs.add(_request([sys.executable, script]), cwd=directory)
    before = Path.cwd()
    _worker()
    assert Path.cwd() == before
    for directory in dirs:
        assert (directory / "marker.txt").read_text(encoding="utf-8") == "here"
    assert not (before / "marker.txt").exists()


def test_cancel_skips_the_job_and_finished_jobs_cannot_be_cancelled(store, tmp_path):
    script = _script(tmp_path, APPEND_ARG)
    shared = tmp_path / "ran.txt"
    keep = jobs.add(_request([sys.executable, script, str(shared), "keep"]))
    drop = jobs.add(_request([sys.executable, script, str(shared), "drop"]))
    assert jobs.cancel(drop["id"])["state"] == "cancelled"
    _worker()
    assert shared.read_text(encoding="utf-8").split() == ["keep"]
    assert jobs.get(drop["id"])["state"] == "cancelled"
    with pytest.raises(ValueError, match="already done"):
        jobs.cancel(keep["id"])


def test_cancelling_a_running_job_points_at_tt_stop(store):
    job = jobs.add(_request(["echo"]))
    job["state"], job["run_id"] = "running", "20260101-000000-abcd"
    jobs._save(job)
    with pytest.raises(ValueError, match="tt stop 20260101-000000-abcd"):
        jobs.cancel(job["id"])


def test_stop_sentinel_stops_after_the_current_job(store, tmp_path):
    touch = _script(tmp_path, "import sys, pathlib; pathlib.Path(sys.argv[1]).touch()", "touch.py")
    script = _script(tmp_path, APPEND_ARG)
    shared = tmp_path / "ran.txt"
    sentinel = queue_dir() / "stop"
    first = jobs.add(_request([sys.executable, touch, str(sentinel)]))
    second = jobs.add(_request([sys.executable, script, str(shared), "later"]))
    ran = _worker()
    assert [j["id"] for j in ran] == [first["id"]]
    assert jobs.get(first["id"])["state"] == "done"
    assert jobs.get(second["id"])["state"] == "queued"
    assert not sentinel.exists() and not shared.exists()


def test_a_stopped_run_stops_the_worker(store, tmp_path):
    loop = _script(
        tmp_path,
        """
        import time
        import training_tracker as tt
        run = tt.init(project="p")
        while not run.should_stop():
            time.sleep(0.05)
        run.finish()
        """,
        "loop.py",
    )
    first = jobs.add(_request([sys.executable, loop]))
    second = jobs.add(_request([sys.executable, loop]))
    stopper = _stop_when_running()
    ran = _worker()
    stopper.join(timeout=5)
    assert [j["id"] for j in ran] == [first["id"]]
    assert jobs.get(first["id"])["state"] == "stopped"
    assert jobs.get(first["id"])["run_state"] == "stopped"
    assert jobs.get(second["id"])["state"] == "queued"


def test_second_worker_is_refused_and_the_lock_survives(store):
    queue_dir().mkdir(parents=True)
    import os
    import socket

    lock = queue_dir() / "worker.lock"
    lock.write_text(
        json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started": time.time()}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=rf"already running \(pid {os.getpid()}\)"):
        _worker()
    assert lock.exists()


def test_stale_lock_is_taken_over(store, tmp_path):
    import socket

    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait()
    queue_dir().mkdir(parents=True)
    lock = queue_dir() / "worker.lock"
    lock.write_text(
        json.dumps({"pid": done.pid, "host": socket.gethostname(), "started": 0}),
        encoding="utf-8",
    )
    script = _script(tmp_path, "pass")
    jobs.add(_request([sys.executable, script]))
    assert len(_worker()) == 1
    assert not lock.exists()


def test_job_left_running_by_a_dead_worker_is_marked_failed(store):
    orphan = jobs.add(_request(["echo"]))
    orphan["state"], orphan["run_id"], orphan["run_state"] = "running", "r1", None
    jobs._save(orphan)
    assert _worker() == []
    recovered = jobs.get(orphan["id"])
    assert recovered["state"] == "failed"
    assert recovered["note"] == "worker exited while this job was running"
    assert recovered["run_id"] == "r1"


def test_max_jobs_limits_the_worker(store, tmp_path):
    script = _script(tmp_path, "pass")
    for _ in range(3):
        jobs.add(_request([sys.executable, script]))
    assert len(_worker(max_jobs=1)) == 1
    assert len(jobs.list_jobs({"queued"})) == 2


def test_keep_alive_waits_for_a_job_added_later(store, tmp_path):
    script = _script(tmp_path, "pass")
    threading.Timer(0.5, lambda: jobs.add(_request([sys.executable, script]))).start()
    started = time.monotonic()
    ran = _worker(keep_alive=3.0, poll=0.1)
    assert len(ran) == 1
    assert time.monotonic() - started < 10


def test_clear_removes_only_finished_jobs(store):
    states = ["queued", "running", "done", "failed", "stopped", "cancelled"]
    for state in states:
        job = jobs.add(_request(["echo"]))
        job["state"] = state
        jobs._save(job)
    assert jobs.clear() == 4
    assert sorted(j["state"] for j in jobs.list_jobs()) == ["queued", "running"]


# --- command line ----------------------------------------------------------


def _run_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    queue_cli.register(sub)
    sweep_cli.register(sub)
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


def test_cli_queue_add_makes_one_job_per_backend(store, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert _run_cli(["queue", "add", "--backend", "a,b", "--", "python", "t.py", "x=1"]) == 0
    out = capsys.readouterr().out
    listed = jobs.list_jobs()
    assert [j["request"]["backend"] for j in listed] == ["a", "b"]
    assert all(j["request"]["command"] == ["python", "t.py", "x=1"] for j in listed)
    assert all(j["cwd"] == str(tmp_path.absolute()) for j in listed)
    assert [line for line in out.splitlines() if line.startswith("queued ")] == [
        f"queued {j['id']}" for j in listed
    ]


def test_cli_queue_ls_rm_clear_stop(store, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert _run_cli(["queue", "ls"]) == 0
    assert "queue is empty" in capsys.readouterr().out

    _run_cli(["queue", "add", "--", "python", "t.py"])
    _run_cli(["queue", "add", "--", "python", "u.py"])
    capsys.readouterr()
    first, second = jobs.list_jobs()

    assert _run_cli(["queue", "ls"]) == 0
    listing = capsys.readouterr().out
    assert first["id"] in listing and second["id"] in listing and "python t.py" in listing
    assert _run_cli(["queue", "ls", "--json"]) == 0
    assert [j["id"] for j in json.loads(capsys.readouterr().out)] == [first["id"], second["id"]]

    assert _run_cli(["queue", "rm", first["id"][-6:]]) == 0
    with pytest.raises(SystemExit, match="already cancelled"):
        _run_cli(["queue", "rm", first["id"]])
    with pytest.raises(SystemExit, match="no queued job"):
        _run_cli(["queue", "rm", "zzzz-nope"])

    capsys.readouterr()
    assert _run_cli(["queue", "clear"]) == 0
    assert "removed 1" in capsys.readouterr().out
    assert [j["id"] for j in jobs.list_jobs()] == [second["id"]]

    assert _run_cli(["queue", "stop"]) == 0
    assert (queue_dir() / "stop").exists()


def test_cli_queue_run_reports_and_returns_failure_status(store, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ok = _script(tmp_path, "pass", "ok.py")
    bad = _script(tmp_path, "import sys; sys.exit(2)", "bad.py")
    _run_cli(["queue", "add", "--quiet", "--", sys.executable, ok])
    assert _run_cli(["queue", "run", "--quiet"]) == 0
    err = capsys.readouterr().err
    assert "[tt] queue: starting" in err and "(0 more queued)" in err and "ran 1 job(s)" in err
    _run_cli(["queue", "add", "--quiet", "--", sys.executable, bad])
    _run_cli(["queue", "add", "--quiet", "--", sys.executable, ok])
    capsys.readouterr()
    assert _run_cli(["queue", "run", "--quiet"]) == 1
    err = capsys.readouterr().err
    assert "(1 more queued)" in err and "ran 2 job(s), 1 failed" in err


def test_cli_queue_run_with_a_live_worker_is_a_clean_error(store):
    import os
    import socket

    queue_dir().mkdir(parents=True)
    (queue_dir() / "worker.lock").write_text(
        json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started": time.time()}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="already running"):
        _run_cli(["queue", "run"])


def test_cli_sweep_queues_the_grid_in_one_group(store, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    argv = ["sweep", "--grid", "lr=0.1,0.2", "--grid", "wd=0,1", "--name", "trial"]
    assert _run_cli([*argv, "--", "python", "train.py", "--flag"]) == 0
    out = capsys.readouterr().out
    listed = jobs.list_jobs()
    assert len(listed) == 4
    groups = {j["request"]["group"] for j in listed}
    assert len(groups) == 1
    group = groups.pop()
    assert group.startswith("sweep-") and f"queued 4 jobs in group {group}" in out
    assert [j["request"]["command"][-2:] for j in listed] == [
        ["lr=0.1", "wd=0"],
        ["lr=0.1", "wd=1"],
        ["lr=0.2", "wd=0"],
        ["lr=0.2", "wd=1"],
    ]
    assert listed[0]["request"]["command"][:3] == ["python", "train.py", "--flag"]
    assert [j["request"]["name"] for j in listed] == [f"trial-{i}" for i in range(1, 5)]
    assert listed[3]["sweep"] == {"id": group, "params": {"lr": "0.2", "wd": "1"}}


def test_cli_sweep_group_name_and_errors(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_cli(["sweep", "--group", "mine", "--grid", "a=1,2", "--random", "1", "--", "x"])
    (job,) = jobs.list_jobs()
    assert job["request"]["group"] == "mine" and job["request"]["name"] is None
    with pytest.raises(SystemExit, match="--grid"):
        _run_cli(["sweep", "--", "x"])
    with pytest.raises(SystemExit, match="bad --grid"):
        _run_cli(["sweep", "--grid", "oops", "--", "x"])


def test_cli_sweep_queues_no_trial_from_a_range_with_an_infinite_end(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    message = r"bad --space: 'lr=log:1e-4:inf': LOW and HIGH must be finite numbers"
    with pytest.raises(SystemExit, match=message):
        _run_cli(["sweep", "--space", "lr=log:1e-4:inf", "--random", "2", "--", "x"])
    assert jobs.list_jobs() == [], "no job was queued with lr=inf"


def test_cli_sweep_run_executes_the_jobs(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    script = _script(tmp_path, APPEND_ARG)
    shared = tmp_path / "sweep.txt"
    code = _run_cli(
        [
            "sweep",
            "--quiet",
            "--run",
            "--grid",
            "lr=0.1,0.2",
            "--",
            sys.executable,
            script,
            str(shared),
        ]  # fmt: skip
    )
    assert code == 0
    assert shared.read_text(encoding="utf-8").split() == ["lr=0.1", "lr=0.2"]
    assert [j["state"] for j in jobs.list_jobs()] == ["done", "done"]


def _left_running(tmp_path, status):
    job = jobs.add(_request([sys.executable, _script(tmp_path, APPEND_ARG), "out.txt", "a"]))
    run_id = "20261116-090000-abcd"
    job.update(state="running", run_id=run_id)
    jobs._save(job)
    run_dir = runs_dir() / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text(json.dumps(status), encoding="utf-8")
    return job


@pytest.mark.skipif(not STARTS_READABLE, reason="a process's start time is not read here")
def test_a_script_still_alive_after_it_said_finished_holds_the_queue(store, tmp_path):
    # The script called `finish()` and works on; its worker was killed before it could
    # record the exit. This test's own process stands in for the script.
    status = {"state": "finished", "pid": os.getpid(), "started_at": time.time()}
    job = _left_running(tmp_path, status)
    with pytest.raises(RuntimeError, match="still alive") as raised:
        jobs._recover_crashed()
    assert jobs.get(job["id"])["state"] == "running"
    # `tt stop` cannot end it, so the message does not send the user there.
    assert "end it yourself" in str(raised.value) and "Stop it with" not in str(raised.value)
    assert f"id {os.getpid()}" in str(raised.value)


def test_a_run_whose_exit_the_launcher_saw_is_over_whatever_has_its_pid(store, tmp_path):
    status = {
        "state": "finished",
        "pid": os.getpid(),
        "started_at": time.time(),
        "exit_code": 0,
    }
    job = _left_running(tmp_path, status)
    jobs._recover_crashed()
    assert jobs.get(job["id"])["state"] == "failed"


@pytest.mark.skipif(not STARTS_READABLE, reason="a process's start time is not read here")
def test_the_process_named_as_alive_is_the_one_that_is(store, tmp_path):
    # The script is gone; the supervisor that took the run over is still closing it.
    status = {
        "state": "finished",
        "pid": 2**22 + 12345,
        "supervisor_pid": os.getpid(),
        "started_at": time.time(),
    }
    _left_running(tmp_path, status)
    with pytest.raises(RuntimeError, match=f"id {os.getpid()}\\)"):
        jobs._recover_crashed()


def test_an_ended_run_is_not_held_for_a_process_that_cannot_be_told_from_another(
    store, tmp_path, monkeypatch
):
    from training_tracker.store import reader as reader_module

    # The child's id was reused and its start says so; the supervisor's id is alive and
    # its start cannot be read. Neither is known to be the run's own.
    monkeypatch.setattr(jobs, "process_started", lambda pid: 9e9 if pid == 222 else None)
    monkeypatch.setattr(reader_module, "process_started", jobs.process_started)
    monkeypatch.setattr(reader_module, "pid_alive", lambda pid: pid in (222, 333))
    status = {"state": "finished", "pid": 222, "supervisor_pid": 333, "session_started_at": 1.0}
    job = _left_running(tmp_path, status)
    jobs._recover_crashed()
    assert jobs.get(job["id"])["state"] == "failed"


def test_an_ended_run_resumed_before_sessions_were_stamped_does_not_hold_the_queue(
    store, tmp_path, monkeypatch
):
    from training_tracker.store import reader as reader_module

    monkeypatch.setattr(jobs, "process_started", lambda pid: 5.0)
    monkeypatch.setattr(reader_module, "process_started", jobs.process_started)
    monkeypatch.setattr(reader_module, "pid_alive", lambda pid: pid == 222)
    status = {"state": "finished", "pid": 222, "started_at": 10.0, "resumes": 1}
    job = _left_running(tmp_path, status)
    jobs._recover_crashed()
    assert jobs.get(job["id"])["state"] == "failed"
