"""Jobs: a plan carried out in a thread of its own, with a log, a limit and a way to stop it.

No server is needed here, and no tool: a job is handed its steps, and the
programs they start are the interpreter running the tests with a line of
Python. The settings and the store are the temporary ones of `conftest.py`.
"""

from __future__ import annotations

import dataclasses
import re
import sys
import time
from pathlib import Path

import pytest
from envs_support import host_platform, make_machine, make_request, own_python

from training_tracker import settings
from training_tracker.envs import (
    Busy,
    JobManager,
    Registration,
    Step,
    model,
    plan,
    validate_request,
)
from training_tracker.envs import jobs as jobs_module

SAY = (sys.executable, "-c", "print('hello'); print('world')")
SLEEP = (sys.executable, "-c", "import time; print('waiting'); time.sleep(120)")


@pytest.fixture
def manager(store):
    jobs = JobManager(store)
    yield jobs
    jobs.close()


@pytest.fixture
def request_(tmp_path):
    """A validated request written out by hand. A job only shows it; the steps are what runs."""
    return make_request(
        "venv",
        platform=host_platform(),
        location=str(tmp_path / "env"),
        registry=str(settings.config_dir() / "envs.json"),
    )


def run(label: str, argv: tuple[str, ...]) -> Step:
    return Step("run", label, argv=argv)


def finished(manager: JobManager, job_id: str, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        job = manager.get(job_id)
        if job["state"] not in ("queued", "running"):
            return job
        assert time.monotonic() < deadline, f"the job is still {job['state']}"
        time.sleep(0.02)


def test_a_job_carries_out_its_steps_and_keeps_its_log_in_the_store(manager, store, request_):
    made = store / "made"
    job = manager.start(
        request_, [Step("mkdir", "Make a directory", path=str(made)), run("Say", SAY)]
    )
    assert re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", job["id"])
    assert job["state"] == "queued" and job["request"] == request_.as_dict()
    assert job["location"] == request_.location

    job = finished(manager, job["id"])
    assert job["state"] == "done" and job["error"] is None and job["registered"] is None
    assert job["current_step"] is None and job["created"] <= job["started"] <= job["ended"]
    assert [(step["kind"], step["state"], step["exit_code"]) for step in job["steps"]] == [
        ("mkdir", "done", None),
        ("run", "done", 0),
    ]
    assert job["steps"][1]["argv"][0] in ("python", Path(sys.executable).name), "by its bare name"
    assert made.is_dir()

    log = manager.log(job["id"])
    assert log["lines"][0] == "== Make a directory" and log["lines"][-2:] == ["hello", "world"]
    assert log["next"] == job["log_lines"] == len(log["lines"]) and log["done"] is True
    assert manager.log(job["id"], after=log["next"] - 1) == {
        "lines": ["world"],
        "next": log["next"],
        "done": True,
    }
    on_disk = store / "envs" / ".jobs" / f"{job['id']}.log"
    assert on_disk.read_text(encoding="utf-8").splitlines() == log["lines"]
    assert manager.list_jobs() == [job]


def test_only_one_job_runs_at_a_time_and_it_can_be_cancelled(manager, request_):
    job = manager.start(request_, [run("Wait", SLEEP), run("Never reached", SAY)])
    with pytest.raises(Busy, match="another environment job is running"):
        manager.start(request_, [run("Say", SAY)])
    assert len(manager.list_jobs()) == 1, "the refused job left nothing behind"
    deadline = time.monotonic() + 30
    while "waiting" not in manager.log(job["id"])["lines"]:
        assert time.monotonic() < deadline, "the program did not start"
        time.sleep(0.02)
    assert manager.get(job["id"])["current_step"] == 0
    assert manager.log(job["id"])["done"] is False

    stopped = manager.cancel(job["id"])
    assert stopped["state"] == "cancelled" and stopped["error"] == "cancelled"
    assert [step["state"] for step in stopped["steps"]] == ["failed", "skipped"]
    assert manager.cancel(job["id"]) == stopped, "cancelling again changes nothing"
    assert manager.cancel("20200101-000000-abcdef") is None
    assert finished(manager, manager.start(request_, [run("Say", SAY)])["id"])["state"] == "done"


def test_a_job_ends_at_the_time_limit(manager, request_, monkeypatch):
    monkeypatch.setattr(model, "TIMEOUT_S", 1.0)
    job = manager.start(request_, [run("Wait", SLEEP), run("Never reached", SAY)])
    job = finished(manager, job["id"])
    assert job["state"] == "timeout" and job["error"] == "stopped at the time limit"
    assert [step["state"] for step in job["steps"]] == ["failed", "skipped"]
    assert manager.log(job["id"])["lines"][-1] == "!! stopped at the time limit"


def test_the_last_twenty_jobs_are_remembered_and_older_logs_are_deleted(manager, store, request_):
    logs = store / "envs" / ".jobs"
    logs.mkdir(parents=True)
    # Left by an earlier server: a log that no job owns goes, anything else stays.
    (logs / "20200101-000000-abcdef.log").write_text("old\n", encoding="utf-8")
    (logs / "notes.txt").write_text("not a log of a job\n", encoding="utf-8")
    (logs / "20200101-000000-abcdef.log.bak").write_text("not one either\n", encoding="utf-8")

    ids = []
    for number in range(23):
        step = Step("mkdir", f"Make directory {number}", path=str(store / "made" / str(number)))
        ids.append(finished(manager, manager.start(request_, [step])["id"])["id"])
    assert len(set(ids)) == 23

    assert [job["id"] for job in manager.list_jobs()] == ids[:2:-1], "the last twenty, newest first"
    for forgotten in ids[:3]:
        assert manager.get(forgotten) is None and manager.log(forgotten) is None
    kept = sorted(entry.name for entry in logs.iterdir())
    assert kept == sorted(
        [f"{job_id}.log" for job_id in ids[3:]] + ["notes.txt", "20200101-000000-abcdef.log.bak"]
    )


@pytest.mark.parametrize(
    "job_id",
    ["", "..", "../x", "demo", "20200101-000000-ABCDEF", "20200101-000000-abcdef.log", None, 5],
)
def test_an_id_of_another_shape_names_no_job(manager, job_id):
    assert manager.get(job_id) is None
    assert manager.log(job_id) is None
    assert manager.cancel(job_id) is None


def test_a_line_is_kept_as_a_terminal_would_show_it():
    assert jobs_module._shown("plain") == "plain"
    assert jobs_module._shown("10%\r50%\r100%") == "100%"
    assert jobs_module._shown("done\r") == "done"
    assert jobs_module._shown("two\nlines") == "two lines"


def test_a_log_stops_growing_at_its_size_limit(manager, store, request_, monkeypatch):
    monkeypatch.setattr(jobs_module, "MAX_LOG_BYTES", 400)
    noisy = (sys.executable, "-c", "print('\\n'.join('line %d' % n for n in range(500)))")
    job = finished(manager, manager.start(request_, [run("Print a lot", noisy)])["id"])
    assert job["state"] == "done", "the job itself goes on"
    lines = manager.log(job["id"])["lines"]
    assert lines[-1].startswith("(the log is full") and len(lines) == job["log_lines"] < 60
    assert (store / "envs" / ".jobs" / f"{job['id']}.log").stat().st_size <= 400 + 80


# --- the one setting a job may write ------------------------------------------------------


def dashboard_request(tmp_path, store, **changes):
    """A request validated the way the server does it, and the plan made for it."""
    machine = make_machine(tmp_path, store=store)
    data = {"name": "demo", "tool": "venv", "python": own_python(), "root": "store", "path": ""}
    request, problems = validate_request({**data, **changes}, machine, dashboard=True)
    assert problems == [], problems
    return request, plan(request, machine.tools)


def test_the_plan_of_a_dashboard_request_may_register_its_own_environment(tmp_path, store):
    request, steps = dashboard_request(tmp_path, store, register_as="cpu")
    assert Path(str(steps[-1].path)) == settings.global_config_path()
    assert jobs_module.settings_write_problem(request, steps) is None
    plain, plain_steps = dashboard_request(tmp_path, store)
    assert jobs_module.settings_write_problem(plain, plain_steps) is None


def test_a_job_refuses_any_other_write_to_a_settings_file(manager, store, tmp_path):
    request, steps = dashboard_request(tmp_path, store, register_as="cpu")
    registration = steps[-1]
    local = dataclasses.replace(registration, path=str(tmp_path / "project" / "tt.local.toml"))
    elsewhere = dataclasses.replace(registration, path=str(tmp_path / "other" / "config.toml"))
    other_environment = dataclasses.replace(
        registration, text='backends.environments.cpu = { venv = "D:/ml/another" }\n'
    )
    another_setting = dataclasses.replace(registration, text='store = "D:/ml/elsewhere"\n')
    two_settings = dataclasses.replace(
        registration, text=str(registration.text) + 'store = "D:/ml/elsewhere"\n'
    )
    not_a_builtin_backend = dataclasses.replace(
        request, register=Registration("mine", "global", request.register.file)
    )
    refused = [
        (request, [*steps[:-1], local]),
        (request, [*steps[:-1], elsewhere]),
        (request, [*steps[:-1], other_environment]),
        (request, [*steps[:-1], another_setting]),
        (request, [*steps[:-1], two_settings]),
        (request, [*steps, registration]),  # twice
        (request, [registration, *steps[:-1]]),  # not as the last step
        (dataclasses.replace(request, register=None), steps),  # not asked for
        (not_a_builtin_backend, steps),
    ]
    for case, (asked, planned) in enumerate(refused):
        assert jobs_module.settings_write_problem(asked, planned), f"case {case} was allowed"
        with pytest.raises(ValueError, match="one setting only"):
            manager.start(asked, planned)
    assert manager.list_jobs() == [] and not (store / "envs").exists()
    assert not settings.global_config_path().exists()
